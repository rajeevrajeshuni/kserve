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
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"slices"
	"strings"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
)

// runtimeLoRAObservation binds a live observation to its pod and management client.
type runtimeLoRAObservation struct {
	pod     *corev1.Pod
	state   runtimeLoRAState
	runtime *runtimeLoRAHTTPClient
}

// runtimeLoRAReader uses uncached reads for intent fencing and runtime membership.
func (r *LLMISVCReconciler) runtimeLoRAReader() client.Reader {
	if r.APIReader != nil {
		return r.APIReader
	}

	return r.Client
}

// desiredRuntimeLoRA normalizes adapter order and hashes the complete immutable serving intent.
func desiredRuntimeLoRA(service *v1alpha2.LLMInferenceService) ([]v1alpha2.RuntimeLoRARevision, string, error) {
	if errs := v1alpha2.ValidateLoRAAdapters(service.Spec.Model.LoRA, ptr.Deref(service.Spec.Model.Name, service.Name), field.NewPath("spec", "model", "lora")); len(errs) > 0 {
		return nil, "", errs.ToAggregate()
	}

	adapters := make([]v1alpha2.RuntimeLoRARevision, 0, len(service.Spec.Model.LoRA.Adapters))
	for _, adapter := range service.Spec.Model.LoRA.Adapters {
		adapters = append(adapters, v1alpha2.RuntimeLoRARevision{Name: *adapter.Name, URI: adapter.URI.String(), Digest: adapter.ArtifactDigest})
	}
	slices.SortFunc(adapters, func(a, b v1alpha2.RuntimeLoRARevision) int {
		return strings.Compare(a.Name, b.Name)
	})

	data, err := json.Marshal(struct {
		Owner    string
		Base     string
		Adapters []v1alpha2.RuntimeLoRARevision
	}{string(service.UID), service.Spec.Model.URI.String(), adapters})
	if err != nil {
		return nil, "", err
	}

	hash := sha256.Sum256(data)
	return adapters, hex.EncodeToString(hash[:]), nil
}

// persistRuntimeLoRAStatus uses compare-and-swap so stale leaders cannot overwrite newer lifecycle intent.
func (r *LLMISVCReconciler) persistRuntimeLoRAStatus(ctx context.Context, service *v1alpha2.LLMInferenceService, next *v1alpha2.RuntimeLoRAStatus) error {
	if equality.Semantic.DeepEqual(service.Status.LoRA, next) {
		return nil
	}

	current := &v1alpha2.LLMInferenceService{}
	if err := r.runtimeLoRAReader().Get(ctx, client.ObjectKeyFromObject(service), current); err != nil {
		return err
	}

	if current.UID != service.UID || current.Generation != service.Generation || !equality.Semantic.DeepEqual(current.Status.LoRA, service.Status.LoRA) {
		return runtimeLoRAConflict(service)
	}

	before := current.DeepCopy()
	current.Status.LoRA = next.DeepCopy()
	if err := r.Status().Patch(ctx, current, client.MergeFromWithOptions(before, client.MergeFromWithOptimisticLock{})); err != nil {
		return err
	}

	service.Status.LoRA = next.DeepCopy()
	return nil
}

// runtimeLoRAConflict asks controller-runtime to retry from fresh desired and observed state.
func runtimeLoRAConflict(service *v1alpha2.LLMInferenceService) error {
	return apierrors.NewConflict(schema.GroupResource{Group: "serving.kserve.io", Resource: "llminferenceservices"}, service.Name, errors.New("runtime LoRA intent changed"))
}

// reconcileRuntimeLoRA restores durable intent, discovers replicas and advances verified runtime transitions.
func (r *LLMISVCReconciler) reconcileRuntimeLoRA(ctx context.Context, service *v1alpha2.LLMInferenceService, config *Config) error {
	if !runtimeLoRAEnabled(service) {
		service.MarkRuntimeLoRAUnset()
		return nil
	}

	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	adapters, hash, err := desiredRuntimeLoRA(service)
	if err != nil {
		return err
	}

	if service.Status.LoRA == nil || service.Status.LoRA.DesiredHash != hash {
		service.MarkRuntimeLoRANotReady("Reconciling", "Persisting the desired adapter revision")
		next := service.Status.LoRA.DeepCopy()
		if next == nil {
			next = &v1alpha2.RuntimeLoRAStatus{}
		}

		if next.BaseModel != service.Spec.Model.URI.String() {
			next.Active = nil
			next.ActiveHash = ""
			next.ActiveSequence = 0
		}

		next.Runtime = service.Spec.Model.LoRA.Runtime.DeepCopy()
		next.BaseModel = service.Spec.Model.URI.String()

		next.Sequence++
		next.DesiredHash = hash
		next.Pending = adapters
		next.ReadyReplicas = 0

		// Persist before any Job or runtime can observe the new intent.
		return r.persistRuntimeLoRAStatus(ctx, service, next)
	}

	token, err := r.reconcileRuntimeLoRASecret(ctx, service)
	if err != nil {
		return err
	}

	artifactsReady, artifactErr := r.reconcileRuntimeLoRAArtifacts(ctx, service, config)
	pods, err := r.runtimeLoRAPods(ctx, service)
	if err != nil {
		return errors.Join(artifactErr, err)
	}

	observedReplicas := len(pods)
	if observedReplicas > math.MaxInt32 {
		return errors.New("runtime replica count exceeds status capacity")
	}

	observations := make([]runtimeLoRAObservation, 0, len(pods))
	var observationErr error

	for i := range pods {
		pod := &pods[i]
		if pod.Status.PodIP == "" || pod.Status.Phase != corev1.PodRunning || !runtimeLoRAContainerRunning(pod) {
			continue
		}

		runtime, err := r.runtimeLoRAClient(ctx, service, pod, config, token)
		if err != nil {
			observationErr = errors.Join(observationErr, err)
			continue
		}

		state, err := runtime.State(ctx)
		if err != nil {
			observationErr = errors.Join(observationErr, fmt.Errorf("observe runtime pod %s: %w", pod.Name, err))
			continue
		}

		if state.Owner != string(service.UID) || state.PodUID != string(pod.UID) || !state.Healthy || state.Sequence > service.Status.LoRA.Sequence {
			observationErr = errors.Join(observationErr, fmt.Errorf("runtime pod %s has an unhealthy or unexpected incarnation", pod.Name))
			continue
		}

		observations = append(observations, runtimeLoRAObservation{pod: pod, state: state, runtime: runtime})
	}

	ready, registrationErr := updateRuntimeLoRARegistrations(service, pods, observations)
	observationErr = errors.Join(observationErr, registrationErr)

	restoring, err := r.restoreRuntimeLoRAActive(ctx, service, observations)
	if err != nil || restoring {
		service.MarkRuntimeLoRANotReady("Recovering", "Restoring the last completed adapter revision")
		return errors.Join(artifactErr, observationErr, err)
	}

	if artifactErr != nil || !artifactsReady {
		service.MarkRuntimeLoRANotReady("ArtifactsPending", "Waiting for adapter artifacts to download and verify")
		return errors.Join(artifactErr, observationErr)
	}

	allPrepared := len(pods) > 0 && len(observations) == len(pods)
	for _, observation := range observations {
		state := observation.state

		if state.Busy || state.PreparedHash != hash || state.Sequence != service.Status.LoRA.Sequence {
			allPrepared = false
			if !state.Busy {
				intent := runtimeLoRAIntent(service, observation, false)
				if err := observation.runtime.Prepare(ctx, intent); err != nil {
					observationErr = errors.Join(observationErr, err)
				}
			}
		}
	}

	next := service.Status.LoRA.DeepCopy()
	next.Runtime = service.Spec.Model.LoRA.Runtime.DeepCopy()
	next.ReadyReplicas = ready
	next.ObservedReplicas = int32(observedReplicas)
	if err := r.persistRuntimeLoRAStatus(ctx, service, next); err != nil {
		return err
	}

	if !allPrepared || observationErr != nil {
		service.MarkRuntimeLoRANotReady("Preparing", "Preparing verified adapters on current runtime replicas")
		return observationErr
	}

	for _, observation := range observations {
		if observation.state.ActiveHash != hash || !observation.state.Accepting {
			service.MarkRuntimeLoRANotReady("Activating", "Publishing the prepared adapter revision")
			// Transition one replica at a time to preserve the other replicas' admissions.
			return observation.runtime.Activate(ctx, runtimeLoRAIntent(service, observation, false))
		}
	}

	next = service.Status.LoRA.DeepCopy()
	next.Active = slices.Clone(next.Pending)
	next.ActiveHash = next.DesiredHash
	next.ActiveSequence = next.Sequence
	if err := r.persistRuntimeLoRAStatus(ctx, service, next); err != nil {
		return err
	}

	service.MarkRuntimeLoRAReady()
	return nil
}

// restoreRuntimeLoRAActive bootstraps replaced workers with the last completed revision before a pending update.
func (r *LLMISVCReconciler) restoreRuntimeLoRAActive(ctx context.Context, service *v1alpha2.LLMInferenceService, observations []runtimeLoRAObservation) (bool, error) {
	status := service.Status.LoRA
	if status.ActiveHash == "" || status.ActiveHash == status.DesiredHash {
		return false, nil
	}

	restoring := false
	for _, observation := range observations {
		if observation.state.ActiveHash != "" || observation.state.Busy || observation.state.Sequence > status.ActiveSequence {
			continue
		}

		restoring = true
		intent := runtimeLoRAIntent(service, observation, true)
		if observation.state.PreparedHash == status.ActiveHash {
			if err := observation.runtime.Activate(ctx, intent); err != nil {
				return true, err
			}
		} else if err := observation.runtime.Prepare(ctx, intent); err != nil {
			return true, err
		}
	}

	return restoring, nil
}

// runtimeLoRAIntent binds either pending or recovery intent to a freshly observed process epoch.
func runtimeLoRAIntent(service *v1alpha2.LLMInferenceService, observation runtimeLoRAObservation, recovery bool) runtimeLoRAIntentRequest {
	status := service.Status.LoRA
	adapters, sequence, hash := status.Pending, status.Sequence, status.DesiredHash
	if recovery {
		adapters, sequence, hash = status.Active, status.ActiveSequence, status.ActiveHash
	}

	intent := runtimeLoRAIntentRequest{
		Owner: string(service.UID), PodUID: string(observation.pod.UID), Epoch: observation.state.Epoch,
		Namespace: service.Namespace, Sequence: sequence, DesiredHash: hash,
		Adapters: make([]runtimeLoRAAdapter, 0, len(adapters)),
	}
	for _, adapter := range adapters {
		intent.Adapters = append(intent.Adapters, runtimeLoRAAdapter{Name: adapter.Name, URI: adapter.URI, Digest: adapter.Digest})
	}

	return intent
}

// runtimeLoRAContainerRunning excludes stale container identities while allowing initially unready replicas to synchronize.
func runtimeLoRAContainerRunning(pod *corev1.Pod) bool {
	for _, status := range pod.Status.ContainerStatuses {
		if status.Name == "main" {
			return status.ContainerID != "" && status.State.Running != nil
		}
	}

	return false
}

// runtimeLoRAPods discovers current owned Deployment replicas rather than persisting endpoint addresses.
func (r *LLMISVCReconciler) runtimeLoRAPods(ctx context.Context, service *v1alpha2.LLMInferenceService) ([]corev1.Pod, error) {
	list := &corev1.PodList{}
	if err := r.runtimeLoRAReader().List(ctx, list, client.InNamespace(service.Namespace), client.MatchingLabels(GetWorkloadLabelSelector(service.ObjectMeta, &service.Spec))); err != nil {
		return nil, err
	}

	result := make([]corev1.Pod, 0, len(list.Items))
	for _, pod := range list.Items {
		if !pod.DeletionTimestamp.IsZero() || pod.Status.Phase == corev1.PodSucceeded || pod.Status.Phase == corev1.PodFailed {
			continue
		}

		owned, err := r.runtimeLoRAOwnsPod(ctx, service, &pod)
		if err != nil {
			return nil, err
		}

		if owned {
			result = append(result, pod)
		}
	}
	slices.SortFunc(result, func(a, b corev1.Pod) int {
		return strings.Compare(a.Name, b.Name)
	})

	return result, nil
}

// runtimeLoRAOwnsPod verifies the owner chain before sending credentials to an endpoint selected by labels.
func (r *LLMISVCReconciler) runtimeLoRAOwnsPod(ctx context.Context, service *v1alpha2.LLMInferenceService, pod *corev1.Pod) (bool, error) {
	if metav1.IsControlledBy(pod, service) {
		return true, nil
	}

	owner := metav1.GetControllerOf(pod)
	if owner == nil || owner.Kind != "ReplicaSet" || owner.APIVersion != "apps/v1" {
		return false, nil
	}

	replicaSet := &appsv1.ReplicaSet{}
	if err := r.runtimeLoRAReader().Get(ctx, client.ObjectKey{Namespace: pod.Namespace, Name: owner.Name}, replicaSet); err != nil {
		return false, client.IgnoreNotFound(err)
	}

	if replicaSet.UID != owner.UID {
		return false, nil
	}

	owner = metav1.GetControllerOf(replicaSet)
	if owner == nil || owner.Kind != "Deployment" || owner.APIVersion != "apps/v1" {
		return false, nil
	}

	deployment := &appsv1.Deployment{}
	if err := r.runtimeLoRAReader().Get(ctx, client.ObjectKey{Namespace: pod.Namespace, Name: owner.Name}, deployment); err != nil {
		return false, client.IgnoreNotFound(err)
	}

	return deployment.UID == owner.UID && metav1.IsControlledBy(deployment, service), nil
}

// runtimeLoRAClient verifies KServe's serving certificate when workload TLS is enabled.
func (r *LLMISVCReconciler) runtimeLoRAClient(ctx context.Context, service *v1alpha2.LLMInferenceService, pod *corev1.Pod, config *Config, token string) (*runtimeLoRAHTTPClient, error) {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	transport.Proxy = nil
	transport.DisableKeepAlives = true
	scheme := "http"

	if config.EnableTLS {
		secret := &corev1.Secret{}
		if err := r.runtimeLoRAReader().Get(ctx, client.ObjectKey{Namespace: service.Namespace, Name: selfSignedCertsSecretName(service)}, secret); err != nil {
			return nil, err
		}

		roots := x509.NewCertPool()
		cert := secret.Data["ca.crt"]
		if len(cert) == 0 {
			cert = secret.Data["tls.crt"]
		}
		if !roots.AppendCertsFromPEM(cert) {
			return nil, errors.New("invalid workload serving certificate")
		}

		transport.TLSClientConfig = &tls.Config{MinVersion: tls.VersionTLS12, RootCAs: roots, ServerName: workloadServiceName(service) + "." + service.Namespace + ".svc"}
		scheme = "https"
	}

	var managementTransport http.RoundTripper = transport
	if r.RuntimeLoRATransport != nil {
		managementTransport = r.RuntimeLoRATransport
	}

	return newRuntimeLoRAHTTPClient(scheme+"://"+net.JoinHostPort(pod.Status.PodIP, "8000"), token, managementTransport)
}

// updateRuntimeLoRARegistrations rebuilds shared registration evidence and counts replicas serving the complete desired revision.
func updateRuntimeLoRARegistrations(service *v1alpha2.LLMInferenceService, pods []corev1.Pod, observations []runtimeLoRAObservation) (int32, error) {
	tracker := adapterLifecycleTrackerFor(service)
	targets := adapterRegistrationTargets(service)
	known := make([]string, 0, len(targets)+len(service.Status.LoRA.Active))
	for _, target := range targets {
		known = append(known, target.name)
	}

	for _, adapter := range service.Status.LoRA.Active {
		if !slices.Contains(known, adapter.Name) {
			targets = append(targets, adapterRegistrationTarget{
				name:    adapter.Name,
				aliases: []string{adapter.Name, fullyQualifiedModelName(service.Namespace, adapter.Name)},
			})
			known = append(known, adapter.Name)
		}
	}

	tracker.PruneAdapters(known)
	activePods := make(map[types.UID]struct{}, len(pods))
	for _, pod := range pods {
		activePods[pod.UID] = struct{}{}
		tracker.MarkPodUnknown(pod.UID, known...)
	}
	tracker.RemovePodsNotIn(activePods)

	ready := int32(0)
	var observationErr error
	for _, observation := range observations {
		state := observation.state
		if state.Busy || !state.Accepting {
			continue
		}

		registered := registeredAdapterNames(targets, state.ModelIDs)
		tracker.UpdatePodSnapshot(observation.pod.UID, known, registered)
		if state.ActiveHash != service.Status.LoRA.DesiredHash {
			continue
		}

		complete := true
		for _, adapter := range service.Status.LoRA.Pending {
			registration, _ := tracker.Registration(adapter.Name, observation.pod.UID)
			if registration != adapterRegistrationPresent {
				complete = false
				observationErr = errors.Join(observationErr, fmt.Errorf("runtime pod %s is missing adapter registrations", observation.pod.Name))
				break
			}
		}
		if complete {
			ready++
		}
	}

	return ready, observationErr
}
