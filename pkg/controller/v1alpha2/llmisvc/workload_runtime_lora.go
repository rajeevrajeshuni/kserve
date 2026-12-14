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
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/intstr"
	"knative.dev/pkg/kmeta"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	"github.com/kserve/kserve/pkg/utils"
)

const (
	runtimeLoRASourceVolume = "kserve-runtime-lora-source"
	runtimeLoRACacheVolume  = "kserve-runtime-lora-cache"
	runtimeLoRAAuthVolume   = "kserve-runtime-lora-auth"
)

// runtimeLoRAEnabled distinguishes managed updates from existing startup-only adapters.
func runtimeLoRAEnabled(service *v1alpha2.LLMInferenceService) bool {
	return service.Spec.Model.LoRA != nil && service.Spec.Model.LoRA.Runtime != nil
}

// runtimeLoRASecretName gives each service one stable management credential reference.
func runtimeLoRASecretName(service *v1alpha2.LLMInferenceService) string {
	return kmeta.ChildName(service.Name, "-runtime-lora")
}

// attachRuntimeLoRA configures stable storage and capacity without including adapter revisions in pods.
func attachRuntimeLoRA(service *v1alpha2.LLMInferenceService, pod *corev1.PodSpec) error {
	main := utils.GetContainerWithName(pod, "main")
	if main == nil {
		return errors.New("runtime LoRA requires a main container")
	}

	spec := service.Spec.Model.LoRA
	if spec.MaxRank == nil || spec.MaxAdapters == nil || spec.MaxCpuAdapters == nil {
		return errors.New("runtime LoRA requires explicit capacity")
	}

	if service.Spec.Prefill != nil || service.Spec.Worker != nil {
		return errors.New("runtime LoRA requires independent single-node engines, distributed prefill and worker groups need a coordinated drain implementation")
	}

	if userSuppliedLoRAConfig(main) || hasValueFromLoRAConfig(main) {
		return errors.New("runtime LoRA cannot share ownership with custom LoRA arguments")
	}

	for _, volume := range pod.Volumes {
		if volume.Name == runtimeLoRASourceVolume || volume.Name == runtimeLoRACacheVolume || volume.Name == runtimeLoRAAuthVolume {
			return fmt.Errorf("reserved runtime LoRA volume name %q", volume.Name)
		}
	}

	settings := spec.Runtime
	maxBytes := settings.MaxArtifactBytes
	if maxBytes == 0 {
		maxBytes = 1 << 30
	}

	if *spec.MaxCpuAdapters <= 0 || maxBytes > math.MaxInt64/int64(*spec.MaxCpuAdapters) {
		return errors.New("runtime LoRA cache capacity exceeds the supported size")
	}
	cacheBytes := maxBytes * int64(*spec.MaxCpuAdapters)

	drainTimeout := settings.DrainTimeoutSeconds
	if drainTimeout == 0 {
		drainTimeout = 300
	}

	main.Image = settings.Image
	main.Args = append(main.Args,
		"--enable-lora",
		fmt.Sprintf("--max-lora-rank=%d", *spec.MaxRank),
		fmt.Sprintf("--max-loras=%d", *spec.MaxAdapters),
		fmt.Sprintf("--max-cpu-loras=%d", *spec.MaxCpuAdapters),
		"--api-server-count=1",
	)

	env := []corev1.EnvVar{
		{Name: "VLLM_PLUGINS", Value: "kserve_runtime_lora"},
		{Name: "VLLM_ALLOW_RUNTIME_LORA_UPDATING", Value: "0"},
		{Name: "VLLM_SERVER_DEV_MODE", Value: "0"},
		{Name: "KSERVE_LORA_OWNER", Value: string(service.UID)},
		{Name: "KSERVE_LORA_BASE_MODEL", Value: service.Spec.Model.URI.String()},
		{Name: "KSERVE_LORA_MAX_RANK", Value: strconv.Itoa(int(*spec.MaxRank))},
		{Name: "KSERVE_LORA_MAX_BYTES", Value: strconv.FormatInt(maxBytes, 10)},
		{Name: "KSERVE_LORA_DRAIN_TIMEOUT", Value: strconv.Itoa(int(drainTimeout))},
		{Name: "KSERVE_LORA_POD_UID", ValueFrom: &corev1.EnvVarSource{FieldRef: &corev1.ObjectFieldSelector{FieldPath: "metadata.uid"}}},
		{Name: "KSERVE_LORA_TOKEN_FILE", Value: "/var/run/kserve-lora/token"},
	}

	for _, existing := range main.Env {
		if strings.HasPrefix(existing.Name, "KSERVE_LORA_") || existing.Name == "VLLM_PLUGINS" || existing.Name == "VLLM_ALLOW_RUNTIME_LORA_UPDATING" || existing.Name == "VLLM_SERVER_DEV_MODE" {
			return fmt.Errorf("runtime LoRA owns environment variable %s", existing.Name)
		}
	}

	main.Env = append(main.Env, env...)
	main.VolumeMounts = append(main.VolumeMounts,
		corev1.VolumeMount{Name: runtimeLoRASourceVolume, MountPath: "/mnt/kserve-lora-source", ReadOnly: true},
		corev1.VolumeMount{Name: runtimeLoRACacheVolume, MountPath: "/mnt/kserve-lora-cache"},
		corev1.VolumeMount{Name: runtimeLoRAAuthVolume, MountPath: "/var/run/kserve-lora", ReadOnly: true},
	)
	pod.Volumes = append(pod.Volumes,
		corev1.Volume{Name: runtimeLoRASourceVolume, VolumeSource: corev1.VolumeSource{PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: settings.Storage, ReadOnly: true}}},
		corev1.Volume{Name: runtimeLoRACacheVolume, VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{SizeLimit: resource.NewQuantity(cacheBytes, resource.BinarySI)}}},
		corev1.Volume{Name: runtimeLoRAAuthVolume, VolumeSource: corev1.VolumeSource{Secret: &corev1.SecretVolumeSource{SecretName: runtimeLoRASecretName(service)}}},
	)

	scheme := corev1.URISchemeHTTP
	if main.ReadinessProbe != nil && main.ReadinessProbe.HTTPGet != nil {
		scheme = main.ReadinessProbe.HTTPGet.Scheme
	}

	main.ReadinessProbe = runtimeLoRAProbe("ready", scheme)
	main.LivenessProbe = runtimeLoRAProbe("live", scheme)

	return nil
}

// runtimeLoRAProbe makes readiness and recovery depend on the plugin's actual admission state.
func runtimeLoRAProbe(path string, scheme corev1.URIScheme) *corev1.Probe {
	return &corev1.Probe{
		ProbeHandler: corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{
			Path: "/kserve/lora/" + path, Port: intstr.FromInt32(8000), Scheme: scheme,
		}},
		PeriodSeconds: 5, TimeoutSeconds: 2, FailureThreshold: 3,
	}
}

// runtimeLoRAPod identifies pods whose runtime transitions require additional watch events.
func runtimeLoRAPod(pod *corev1.Pod) bool {
	main := utils.GetContainerWithName(&pod.Spec, "main")
	if main == nil {
		return false
	}

	for _, env := range main.Env {
		if env.Name == "KSERVE_LORA_OWNER" {
			return true
		}
	}

	return false
}
