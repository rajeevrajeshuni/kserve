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
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"path"
	"strconv"
	"strings"
	"time"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/controller/v1alpha1/localmodel/jobs"
	"github.com/kserve/kserve/pkg/credentials"
	"github.com/kserve/kserve/pkg/utils"
)

const runtimeLoRAOwnerLabel = "serving.kserve.io/runtime-lora-owner"

// reconcileRuntimeLoRASecret creates an immutable service-scoped management credential.
func (r *LLMISVCReconciler) reconcileRuntimeLoRASecret(ctx context.Context, service *v1alpha2.LLMInferenceService) (string, error) {
	secret := &corev1.Secret{}
	key := client.ObjectKey{Namespace: service.Namespace, Name: runtimeLoRASecretName(service)}
	err := r.runtimeLoRAReader().Get(ctx, key, secret)
	if err == nil {
		if !metav1.IsControlledBy(secret, service) || len(secret.Data["token"]) < 32 {
			return "", errors.New("invalid or unowned runtime LoRA management Secret")
		}

		return string(secret.Data["token"]), nil
	}

	if !apierrors.IsNotFound(err) {
		return "", err
	}

	random := make([]byte, 32)
	if _, err := rand.Read(random); err != nil {
		return "", err
	}

	token := hex.EncodeToString(random)
	secret = &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{
			Name: key.Name, Namespace: key.Namespace,
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(service, v1alpha2.LLMInferenceServiceGVK)},
		},
		Immutable: ptr.To(true),
		Data:      map[string][]byte{"token": []byte(token)},
	}
	if err := r.Create(ctx, secret); err != nil {
		return "", err
	}

	return token, nil
}

// runtimeLoRAArtifactJobName identifies one immutable source and manifest for this service incarnation.
func runtimeLoRAArtifactJobName(service *v1alpha2.LLMInferenceService, adapter v1alpha2.RuntimeLoRARevision) string {
	digest := sha256.Sum256([]byte(string(service.UID) + "\x00" + adapter.Digest))
	return "lora-" + hex.EncodeToString(digest[:])[:40]
}

// reconcileRuntimeLoRAArtifacts reuses KServe download containers and credentials for owned asynchronous Jobs.
func (r *LLMISVCReconciler) reconcileRuntimeLoRAArtifacts(ctx context.Context, service *v1alpha2.LLMInferenceService, config *Config) (bool, error) {
	ready := true

	for _, adapter := range service.Status.LoRA.Pending {
		name := runtimeLoRAArtifactJobName(service, adapter)
		job := &batchv1.Job{}
		err := r.runtimeLoRAReader().Get(ctx, client.ObjectKey{Namespace: service.Namespace, Name: name}, job)

		if apierrors.IsNotFound(err) {
			expected, err := r.runtimeLoRADownloadJob(ctx, service, config, adapter, name)
			if err != nil {
				return false, err
			}

			if err := r.Create(ctx, expected); err != nil && !apierrors.IsAlreadyExists(err) {
				return false, err
			}

			ready = false
			continue
		}

		if err != nil {
			return false, err
		}

		if !metav1.IsControlledBy(job, service) {
			return false, fmt.Errorf("artifact Job %s is not owned by this service", name)
		}

		complete := false
		for _, condition := range job.Status.Conditions {
			if condition.Type == batchv1.JobComplete && condition.Status == corev1.ConditionTrue {
				complete = true
			}

			if condition.Type == batchv1.JobFailed && condition.Status == corev1.ConditionTrue {
				if time.Since(condition.LastTransitionTime.Time) > time.Minute {
					if err := r.Delete(ctx, job, client.PropagationPolicy(metav1.DeletePropagationForeground)); client.IgnoreNotFound(err) != nil {
						return false, err
					}
				}

				return false, fmt.Errorf("adapter download Job %s failed, retrying after backoff", name)
			}
		}

		ready = ready && complete && job.DeletionTimestamp.IsZero()
	}

	return ready, nil
}

// runtimeLoRADownloadJob builds an import Job whose destination is independent of public adapter names.
func (r *LLMISVCReconciler) runtimeLoRADownloadJob(ctx context.Context, service *v1alpha2.LLMInferenceService, config *Config, adapter v1alpha2.RuntimeLoRARevision, name string) (*batchv1.Job, error) {
	container, err := jobs.ResolveDownloadContainer(ctx, r.Client, config.StorageConfig, adapter.URI)
	if err != nil {
		return nil, err
	}

	container.Args = []string{adapter.URI, "/mnt/models"}
	container.VolumeMounts = append(container.VolumeMounts, corev1.VolumeMount{
		Name: runtimeLoRASourceVolume, MountPath: "/mnt/models",
		SubPath: path.Join(string(service.UID), ".downloads", strings.TrimPrefix(adapter.Digest, "sha256:")),
	})
	volumes := []corev1.Volume{{
		Name:         runtimeLoRASourceVolume,
		VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: service.Spec.Model.LoRA.Runtime.Storage}},
	}}
	account := "default"
	var pullSecrets []corev1.LocalObjectReference
	var securityContext *corev1.PodSecurityContext
	if service.Spec.Template != nil {
		if service.Spec.Template.ServiceAccountName != "" {
			account = service.Spec.Template.ServiceAccountName
		}

		pullSecrets = service.Spec.Template.ImagePullSecrets
		securityContext = service.Spec.Template.SecurityContext.DeepCopy()
	}

	if config.CredentialConfig != nil && !strings.HasPrefix(adapter.URI, "pvc://") {
		builder := credentials.NewCredentialBuilderFromConfig(r.Client, r.Clientset, *config.CredentialConfig)
		if err := jobs.InjectCredentials(ctx, builder, log.FromContext(ctx), container, &volumes, account, nil, service.Namespace); err != nil {
			return nil, err
		}
	}

	settings := service.Spec.Model.LoRA.Runtime
	maxBytes := settings.MaxArtifactBytes
	if maxBytes == 0 {
		maxBytes = 1 << 30
	}
	verifier := corev1.Container{
		Name:    "verify-adapter",
		Image:   settings.Image,
		Command: []string{"python3", "-m", "kserve_runtime_lora.artifact_job"},
		Args: []string{
			"publish", "--owner", string(service.UID), "--digest", adapter.Digest,
			"--base-model", service.Spec.Model.URI.String(),
			"--max-rank", strconv.Itoa(int(*service.Spec.Model.LoRA.MaxRank)),
			"--max-bytes", strconv.FormatInt(maxBytes, 10),
		},
		VolumeMounts: []corev1.VolumeMount{
			{Name: runtimeLoRASourceVolume, MountPath: "/mnt/kserve-lora-source"},
			{
				Name: runtimeLoRASourceVolume, MountPath: "/mnt/models", ReadOnly: true,
				SubPath: path.Join(string(service.UID), ".downloads", strings.TrimPrefix(adapter.Digest, "sha256:")),
			},
		},
	}

	initContainers := []corev1.Container{*container}
	if strings.HasPrefix(adapter.URI, "pvc://") {
		claim, subPath, err := utils.ParsePvcURI(adapter.URI)
		if err != nil {
			return nil, err
		}
		const sourceVolume = "kserve-runtime-lora-import"
		volumes = append(volumes, corev1.Volume{
			Name:         sourceVolume,
			VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: claim, ReadOnly: true}},
		})
		verifier.VolumeMounts[1] = corev1.VolumeMount{Name: sourceVolume, MountPath: "/mnt/models", SubPath: strings.TrimPrefix(subPath, "/"), ReadOnly: true}
		initContainers = nil
	}

	if service.Spec.Template != nil {
		if main := utils.GetContainerWithName(service.Spec.Template, "main"); main != nil {
			verifier.SecurityContext = main.SecurityContext.DeepCopy()
		}
	}

	return &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name: name, Namespace: service.Namespace,
			Labels:          map[string]string{runtimeLoRAOwnerLabel: string(service.UID)},
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(service, v1alpha2.LLMInferenceServiceGVK)},
		},
		Spec: batchv1.JobSpec{
			BackoffLimit: ptr.To(int32(3)), ActiveDeadlineSeconds: ptr.To(int64(900)),
			Template: corev1.PodTemplateSpec{Spec: corev1.PodSpec{
				RestartPolicy: corev1.RestartPolicyNever, ServiceAccountName: account,
				AutomountServiceAccountToken: ptr.To(false), ImagePullSecrets: pullSecrets,
				SecurityContext: securityContext, InitContainers: initContainers, Containers: []corev1.Container{verifier}, Volumes: volumes,
			}},
		},
	}, nil
}
