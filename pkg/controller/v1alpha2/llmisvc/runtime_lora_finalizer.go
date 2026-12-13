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
	"encoding/hex"
	"errors"
	"fmt"
	"time"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/utils"
)

// finalizeRuntimeLoRA drains managed adapters before removing import Jobs and service-owned PVC data.
func (r *LLMISVCReconciler) finalizeRuntimeLoRA(ctx context.Context, service *v1alpha2.LLMInferenceService) (bool, error) {
	status := service.Status.LoRA
	if status == nil || status.Runtime == nil {
		return true, nil
	}

	digest := sha256.Sum256([]byte("deleted:" + string(service.UID)))
	deletionHash := hex.EncodeToString(digest[:])
	if status.DesiredHash != deletionHash {
		next := status.DeepCopy()
		next.Sequence++
		next.DesiredHash = deletionHash
		next.Pending = nil
		next.Active = nil
		next.ActiveHash = ""
		next.ActiveSequence = 0

		return false, r.persistRuntimeLoRAStatus(ctx, service, next)
	}

	config, err := r.loadConfig(ctx)
	if err != nil {
		return false, err
	}

	token, err := r.reconcileRuntimeLoRASecret(ctx, service)
	if err != nil {
		return false, err
	}

	pods, err := r.runtimeLoRAPods(ctx, service)
	if err != nil {
		return false, err
	}

	for i := range pods {
		pod := &pods[i]
		if !runtimeLoRAPod(pod) || !runtimeLoRAContainerRunning(pod) {
			continue
		}

		runtime, err := r.runtimeLoRAClient(ctx, service, pod, config, token)
		if err != nil {
			return false, err
		}

		state, err := runtime.State(ctx)
		if err != nil {
			return false, err
		}
		if state.Owner != string(service.UID) || state.PodUID != string(pod.UID) {
			return false, errors.New("runtime identity mismatch during finalization")
		}

		if !state.Healthy || state.Busy {
			return false, nil
		}

		intent := runtimeLoRAIntent(service, runtimeLoRAObservation{pod: pod, state: state}, false)
		if state.PreparedHash != deletionHash {
			return false, runtime.Prepare(ctx, intent)
		}
		if state.ActiveHash != deletionHash {
			return false, runtime.Activate(ctx, intent)
		}
	}

	jobs := &batchv1.JobList{}
	if err := r.runtimeLoRAReader().List(ctx, jobs, client.InNamespace(service.Namespace), client.MatchingLabels{runtimeLoRAOwnerLabel: string(service.UID)}); err != nil {
		return false, err
	}

	cleanupName := "lora-cleanup-" + string(service.UID)
	var cleanup *batchv1.Job
	importsRemain := false
	for i := range jobs.Items {
		job := &jobs.Items[i]
		if !metav1.IsControlledBy(job, service) {
			return false, errors.New("unowned Job found during runtime LoRA finalization")
		}

		if job.Name == cleanupName {
			cleanup = job
			continue
		}

		importsRemain = true
		if job.DeletionTimestamp.IsZero() {
			if err := r.Delete(ctx, job, client.PropagationPolicy(metav1.DeletePropagationForeground)); client.IgnoreNotFound(err) != nil {
				return false, err
			}
		}
	}

	if importsRemain {
		return false, nil
	}

	if cleanup == nil {
		cleanup = &batchv1.Job{
			ObjectMeta: metav1.ObjectMeta{
				Name: cleanupName, Namespace: service.Namespace,
				Labels:          map[string]string{runtimeLoRAOwnerLabel: string(service.UID)},
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(service, v1alpha2.LLMInferenceServiceGVK)},
			},
			Spec: batchv1.JobSpec{
				BackoffLimit: ptr.To(int32(3)), ActiveDeadlineSeconds: ptr.To(int64(300)),
				Template: corev1.PodTemplateSpec{Spec: corev1.PodSpec{
					RestartPolicy: corev1.RestartPolicyNever, AutomountServiceAccountToken: ptr.To(false),
					Volumes: []corev1.Volume{{Name: runtimeLoRASourceVolume, VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: status.Runtime.Storage}}}},
					Containers: []corev1.Container{{
						Name: "cleanup-adapters", Image: status.Runtime.Image,
						Command:      []string{"python3", "-m", "kserve_runtime_lora.artifact_job"},
						Args:         []string{"cleanup", "--owner", string(service.UID)},
						VolumeMounts: []corev1.VolumeMount{{Name: runtimeLoRASourceVolume, MountPath: "/mnt/kserve-lora-source"}},
					}},
				}},
			},
		}
		if service.Spec.Template != nil {
			cleanup.Spec.Template.Spec.SecurityContext = service.Spec.Template.SecurityContext.DeepCopy()
			cleanup.Spec.Template.Spec.ServiceAccountName = service.Spec.Template.ServiceAccountName
			cleanup.Spec.Template.Spec.ImagePullSecrets = service.Spec.Template.ImagePullSecrets
			if main := utils.GetContainerWithName(service.Spec.Template, "main"); main != nil {
				cleanup.Spec.Template.Spec.Containers[0].SecurityContext = main.SecurityContext.DeepCopy()
			}
		}

		if err := r.Create(ctx, cleanup); err != nil && !apierrors.IsAlreadyExists(err) {
			return false, err
		}

		return false, nil
	}

	for _, condition := range cleanup.Status.Conditions {
		if condition.Type == batchv1.JobComplete && condition.Status == corev1.ConditionTrue {
			return true, nil
		}
		if condition.Type == batchv1.JobFailed && condition.Status == corev1.ConditionTrue {
			if time.Since(condition.LastTransitionTime.Time) > time.Minute {
				if err := r.Delete(ctx, cleanup, client.PropagationPolicy(metav1.DeletePropagationForeground)); client.IgnoreNotFound(err) != nil {
					return false, err
				}
			}
			return false, fmt.Errorf("runtime LoRA cleanup Job %s failed, retrying after backoff", cleanup.Name)
		}
	}

	return false, nil
}
