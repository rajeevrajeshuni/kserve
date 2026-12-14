/*
Copyright 2026 The KServe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package llmisvc

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/apis"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/event"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
)

// runtimeLoRATestTransport simulates persistent runtime effects across fresh controller instances.
type runtimeLoRATestTransport struct {
	t                 *testing.T
	client            client.Client
	service           client.ObjectKey
	states            map[string]runtimeLoRAState
	failPrepare       bool
	loseActivationAck bool
	mutations         int
}

// RoundTrip enforces persisted intent and can lose acknowledgements after applying a mutation.
func (transport *runtimeLoRATestTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	state := transport.states[request.URL.Hostname()]
	code := http.StatusOK

	if request.Method == http.MethodPost {
		var intent runtimeLoRAIntentRequest
		require.NoError(transport.t, json.NewDecoder(request.Body).Decode(&intent))

		service := &v1alpha2.LLMInferenceService{}
		require.NoError(transport.t, transport.client.Get(request.Context(), transport.service, service))
		require.NotNil(transport.t, service.Status.LoRA)
		require.GreaterOrEqual(transport.t, service.Status.LoRA.Sequence, intent.Sequence)
		require.Equal(transport.t, state.Epoch, intent.Epoch)
		require.Equal(transport.t, state.PodUID, intent.PodUID)

		switch {
		case intent.Sequence < state.Sequence || (intent.Sequence == state.Sequence && intent.DesiredHash != state.DesiredHash):
			code = http.StatusConflict
		case strings.HasSuffix(request.URL.Path, "/prepare"):
			if transport.failPrepare {
				return nil, errors.New("injected staging failure")
			}

			state.Sequence = intent.Sequence
			state.DesiredHash = intent.DesiredHash
			state.PreparedHash = intent.DesiredHash
			transport.mutations++
		default:
			require.Equal(transport.t, state.PreparedHash, intent.DesiredHash)
			state.ActiveHash = intent.DesiredHash
			state.Accepting = true
			state.ModelIDs = nil
			for _, adapter := range intent.Adapters {
				state.ModelIDs = append(state.ModelIDs, adapter.Name, fullyQualifiedModelName(intent.Namespace, adapter.Name))
			}
			transport.mutations++
			transport.states[request.URL.Hostname()] = state

			if transport.loseActivationAck {
				transport.loseActivationAck = false
				return nil, errors.New("injected lost acknowledgement")
			}
		}

		transport.states[request.URL.Hostname()] = state
	}

	data, err := json.Marshal(state)
	require.NoError(transport.t, err)

	return &http.Response{StatusCode: code, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(string(data)))}, nil
}

// runtimeLoRATestService builds a digest-pinned native service with stable runtime capacity.
func runtimeLoRATestService() *v1alpha2.LLMInferenceService {
	return &v1alpha2.LLMInferenceService{
		ObjectMeta: metav1.ObjectMeta{Name: "model", Namespace: "test", UID: "service-uid", Generation: 1},
		Spec: v1alpha2.LLMInferenceServiceSpec{
			Model: v1alpha2.LLMModelSpec{
				URI: apis.URL{Scheme: "hf", Host: "test", Path: "/base"},
				LoRA: &v1alpha2.LoRASpec{
					Runtime: &v1alpha2.RuntimeLoRASpec{Image: "runtime:1", Storage: "adapters"},
					MaxRank: ptr.To(int32(16)), MaxAdapters: ptr.To(int32(4)), MaxCpuAdapters: ptr.To(int32(8)),
					Adapters: []v1alpha2.LoRAAdapterSpec{{Name: ptr.To("adapter"), URI: apis.URL{Scheme: "s3", Host: "bucket", Path: "/one"}, ArtifactDigest: "sha256:" + strings.Repeat("a", 64)}},
				},
			},
		},
	}
}

// runtimeLoRATestPod creates an owned runtime incarnation with a running but initially unready container.
func runtimeLoRATestPod(service *v1alpha2.LLMInferenceService, name, ip string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: name, Namespace: service.Namespace, UID: types.UID(name + "-uid"),
			Labels:          GetWorkloadLabelSelector(service.ObjectMeta, &service.Spec),
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(service, v1alpha2.LLMInferenceServiceGVK)},
		},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{{Name: "KSERVE_LORA_OWNER", Value: string(service.UID)}}}}},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning, PodIP: ip,
			ContainerStatuses: []corev1.ContainerStatus{{Name: "main", ContainerID: "containerd://" + name, State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}},
		},
	}
}

// runtimeLoRATestSetup creates an API state store and two independent runtime replicas.
func runtimeLoRATestSetup(t *testing.T) (client.Client, *runtimeLoRATestTransport) {
	t.Helper()
	scheme := runtime.NewScheme()
	require.NoError(t, corev1.AddToScheme(scheme))
	require.NoError(t, appsv1.AddToScheme(scheme))
	require.NoError(t, batchv1.AddToScheme(scheme))
	require.NoError(t, v1alpha2.AddToScheme(scheme))
	service := runtimeLoRATestService()
	forgetAdapterLifecycleState(service)
	t.Cleanup(func() { forgetAdapterLifecycleState(service) })
	first := runtimeLoRATestPod(service, "first", "10.0.0.1")
	second := runtimeLoRATestPod(service, "second", "10.0.0.2")
	secret := &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Name: runtimeLoRASecretName(service), Namespace: service.Namespace, OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(service, v1alpha2.LLMInferenceServiceGVK)}},
		Data:       map[string][]byte{"token": []byte(strings.Repeat("t", 64))},
	}
	cl := fake.NewClientBuilder().WithScheme(scheme).WithStatusSubresource(service, &batchv1.Job{}, &corev1.Pod{}).WithObjects(service, first, second, secret).Build()
	transport := &runtimeLoRATestTransport{t: t, client: cl, service: client.ObjectKeyFromObject(service), states: map[string]runtimeLoRAState{}}
	for _, pod := range []*corev1.Pod{first, second} {
		transport.states[pod.Status.PodIP] = runtimeLoRAState{Owner: string(service.UID), PodUID: string(pod.UID), Epoch: pod.Name + "-epoch", Healthy: true}
	}

	return cl, transport
}

// reconcileRuntimeLoRATest rebuilds the controller and simulates successful external artifact Jobs.
func reconcileRuntimeLoRATest(t *testing.T, cl client.Client, transport *runtimeLoRATestTransport) (*v1alpha2.LLMInferenceService, error) {
	t.Helper()
	service := &v1alpha2.LLMInferenceService{}
	require.NoError(t, cl.Get(t.Context(), transport.service, service))
	controller := &LLMISVCReconciler{Client: cl, APIReader: cl, RuntimeLoRATransport: transport}

	if service.Status.LoRA != nil {
		for _, adapter := range service.Status.LoRA.Pending {
			job := &batchv1.Job{ObjectMeta: metav1.ObjectMeta{
				Name: runtimeLoRAArtifactJobName(service, adapter), Namespace: service.Namespace,
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(service, v1alpha2.LLMInferenceServiceGVK)},
			}, Status: batchv1.JobStatus{Conditions: []batchv1.JobCondition{{Type: batchv1.JobComplete, Status: corev1.ConditionTrue}}}}
			if err := cl.Create(t.Context(), job); err != nil {
				require.True(t, apierrors.IsAlreadyExists(err), "%v", err)
			}
		}
	}

	err := controller.reconcileRuntimeLoRA(t.Context(), service, &Config{})
	return service, err
}

// TestRuntimeLoRARecovery verifies lifecycle convergence across controller restarts and lost runtime acknowledgements.
func TestRuntimeLoRARecovery(t *testing.T) {
	cl, transport := runtimeLoRATestSetup(t)
	transport.loseActivationAck = true
	var service *v1alpha2.LLMInferenceService

	for range 8 {
		service, _ = reconcileRuntimeLoRATest(t, cl, transport)
	}

	require.Equal(t, service.Status.LoRA.DesiredHash, service.Status.LoRA.ActiveHash)
	require.EqualValues(t, 2, service.Status.LoRA.ReadyReplicas)
	require.Equal(t, int64(1), service.Status.LoRA.ActiveSequence)
	controller := &LLMISVCReconciler{Client: cl, APIReader: cl, RuntimeLoRATransport: transport}
	readyStatus := service.Status.DeepCopy()
	require.NoError(t, controller.reconcileRuntimeLoRA(t.Context(), service, &Config{}))
	require.Equal(t, *readyStatus, service.Status, "converged reconciliation must preserve condition timestamps")

	initialHash := service.Status.LoRA.ActiveHash
	mutations := transport.mutations

	service, err := reconcileRuntimeLoRATest(t, cl, transport)
	require.NoError(t, err)
	require.Equal(t, mutations, transport.mutations, "converged reconciliation must not mutate runtimes")

	require.NoError(t, cl.Get(t.Context(), transport.service, service))
	service.Spec.Model.LoRA.Adapters[0].ArtifactDigest = "sha256:" + strings.Repeat("b", 64)
	service.Generation++
	require.NoError(t, cl.Update(t.Context(), service))
	transport.failPrepare = true

	for range 3 {
		service, _ = reconcileRuntimeLoRATest(t, cl, transport)
	}
	require.Equal(t, initialHash, service.Status.LoRA.ActiveHash)
	for _, state := range transport.states {
		require.Equal(t, initialHash, state.ActiveHash)
	}

	transport.failPrepare = false
	for range 6 {
		service, err = reconcileRuntimeLoRATest(t, cl, transport)
		require.NoError(t, err)
	}
	require.NotEqual(t, initialHash, service.Status.LoRA.ActiveHash)

	require.NoError(t, cl.Get(t.Context(), transport.service, service))
	service.Spec.Model.LoRA.Adapters = nil
	service.Generation++
	require.NoError(t, cl.Update(t.Context(), service))
	for range 6 {
		service, err = reconcileRuntimeLoRATest(t, cl, transport)
		require.NoError(t, err)
	}
	require.Empty(t, service.Status.LoRA.Active)
	require.Equal(t, service.Status.LoRA.DesiredHash, service.Status.LoRA.ActiveHash)
}

// TestRuntimeLoRAStatusFencing rejects stale status writers before they can advance external effects.
func TestRuntimeLoRAStatusFencing(t *testing.T) {
	cl, _ := runtimeLoRATestSetup(t)
	controller := &LLMISVCReconciler{Client: cl, APIReader: cl}
	service := runtimeLoRATestService()
	stale := service.DeepCopy()

	require.NoError(t, controller.persistRuntimeLoRAStatus(t.Context(), service, &v1alpha2.RuntimeLoRAStatus{Sequence: 1, DesiredHash: "one"}))
	err := controller.persistRuntimeLoRAStatus(t.Context(), stale, &v1alpha2.RuntimeLoRAStatus{Sequence: 1, DesiredHash: "other"})

	require.True(t, apierrors.IsConflict(err))
}

// TestRuntimeLoRAPodDiscovery rejects label spoofing and observes runtime restarts and deletion.
func TestRuntimeLoRAPodDiscovery(t *testing.T) {
	cl, _ := runtimeLoRATestSetup(t)
	service := runtimeLoRATestService()
	foreign := runtimeLoRATestPod(service, "foreign", "10.0.0.3")
	foreign.OwnerReferences = nil
	require.NoError(t, cl.Create(t.Context(), foreign))
	controller := &LLMISVCReconciler{Client: cl, APIReader: cl}

	pods, err := controller.runtimeLoRAPods(t.Context(), service)
	require.NoError(t, err)
	require.Len(t, pods, 2)
	predicate := PodStatusPredicate()
	require.True(t, predicate.Create(event.CreateEvent{Object: &pods[0]}))
	require.True(t, predicate.Delete(event.DeleteEvent{Object: &pods[0]}))

	restarted := pods[0].DeepCopy()
	restarted.Status.ContainerStatuses[0].ContainerID = "containerd://replacement"
	require.True(t, predicate.Update(event.UpdateEvent{ObjectOld: &pods[0], ObjectNew: restarted}))
}

// TestRuntimeLoRAAdapterChangesDoNotRollPods compares stable pod specifications across add, update and removal.
func TestRuntimeLoRAAdapterChangesDoNotRollPods(t *testing.T) {
	service := runtimeLoRATestService()
	base := &corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Image: "vllm"}}}
	first := base.DeepCopy()
	require.NoError(t, attachRuntimeLoRA(service, first))

	service.Spec.Model.LoRA.Adapters[0].ArtifactDigest = "sha256:" + strings.Repeat("b", 64)
	updated := base.DeepCopy()
	require.NoError(t, attachRuntimeLoRA(service, updated))
	require.Equal(t, first, updated)

	service.Spec.Model.LoRA.Adapters = nil
	empty := base.DeepCopy()
	require.NoError(t, attachRuntimeLoRA(service, empty))
	require.Equal(t, first, empty)
}

// TestRuntimeLoRARestartWithPendingUpdate restores a last-known-good revision before a new revision.
func TestRuntimeLoRARestartWithPendingUpdate(t *testing.T) {
	cl, transport := runtimeLoRATestSetup(t)
	var service *v1alpha2.LLMInferenceService
	for range 6 {
		service, _ = reconcileRuntimeLoRATest(t, cl, transport)
	}
	active := service.Status.LoRA.ActiveHash

	require.NoError(t, cl.Get(context.Background(), transport.service, service))
	service.Spec.Model.LoRA.Adapters[0].ArtifactDigest = "sha256:" + strings.Repeat("b", 64)
	service.Generation++
	require.NoError(t, cl.Update(t.Context(), service))
	state := transport.states["10.0.0.1"]
	transport.states["10.0.0.1"] = runtimeLoRAState{Owner: state.Owner, PodUID: state.PodUID, Epoch: "restarted", Healthy: true}

	for range 3 {
		service, _ = reconcileRuntimeLoRATest(t, cl, transport)
	}
	require.Equal(t, active, transport.states["10.0.0.1"].ActiveHash)

	for range 6 {
		service, _ = reconcileRuntimeLoRATest(t, cl, transport)
	}
	require.Equal(t, service.Status.LoRA.DesiredHash, service.Status.LoRA.ActiveHash)
}

// TestRuntimeLoRAUsesUpstreamRegistrationTracker preserves registration evidence across dynamic changes and cache recovery.
func TestRuntimeLoRAUsesUpstreamRegistrationTracker(t *testing.T) {
	cl, transport := runtimeLoRATestSetup(t)
	var service *v1alpha2.LLMInferenceService

	for range 8 {
		var err error
		service, err = reconcileRuntimeLoRATest(t, cl, transport)
		require.NoError(t, err)
	}

	tracker := adapterLifecycleTrackerFor(service)
	require.Equal(t, 2, tracker.WarmCopyCount("adapter"), "two aliases must count as one registration per pod")

	state := transport.states["10.0.0.2"]
	state.ModelIDs = nil
	transport.states["10.0.0.2"] = state

	service, err := reconcileRuntimeLoRATest(t, cl, transport)
	require.ErrorContains(t, err, "missing adapter registrations")
	require.EqualValues(t, 1, service.Status.LoRA.ReadyReplicas)
	require.Equal(t, 1, tracker.WarmCopyCount("adapter"))

	state.ModelIDs = []string{fullyQualifiedModelName(service.Namespace, "adapter")}
	transport.states["10.0.0.2"] = state
	forgetAdapterLifecycleState(service)
	require.Zero(t, adapterLifecycleTrackerFor(service).WarmCopyCount("adapter"))

	service, err = reconcileRuntimeLoRATest(t, cl, transport)
	require.NoError(t, err)
	require.Equal(t, 2, adapterLifecycleTrackerFor(service).WarmCopyCount("adapter"))

	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "first", Namespace: service.Namespace}}
	require.NoError(t, cl.Delete(t.Context(), pod))
	service, err = reconcileRuntimeLoRATest(t, cl, transport)
	require.NoError(t, err)
	require.Equal(t, 1, adapterLifecycleTrackerFor(service).WarmCopyCount("adapter"))

	require.NoError(t, cl.Get(t.Context(), transport.service, service))
	service.Spec.Model.LoRA.Adapters = nil
	service.Generation++
	require.NoError(t, cl.Update(t.Context(), service))

	for range 6 {
		service, err = reconcileRuntimeLoRATest(t, cl, transport)
		require.NoError(t, err)
	}

	require.Zero(t, adapterLifecycleTrackerFor(service).WarmCopyCount("adapter"))
	controller := &LLMISVCReconciler{Client: cl, APIReader: cl, RuntimeLoRATransport: transport}
	result := controller.reconcileAdapterLifecycle(t.Context(), service)
	require.Positive(t, result.RequeueAfter, "empty runtime services must still discover new replicas")
}
