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

package v1alpha2

// RuntimeLoRASpec configures the authenticated KServe vLLM endpoint plugin.
// The artifact PVC must support all workload replicas and download Jobs.
// Each runtime copies verified bytes into private storage before loading them.
type RuntimeLoRASpec struct {
	// Image contains the KServe runtime LoRA plugin and its pinned vLLM version.
	// +kubebuilder:validation:MinLength=1
	Image string `json:"image"`

	// Storage is the name of a PVC in the service namespace used for adapter downloads.
	// The controller writes only under a directory named after the service UID.
	// +kubebuilder:validation:MinLength=1
	Storage string `json:"storage"`

	// MaxArtifactBytes bounds the total uncompressed bytes of each adapter.
	// +kubebuilder:default=1073741824
	// +kubebuilder:validation:Minimum=1
	MaxArtifactBytes int64 `json:"maxArtifactBytes,omitempty"`

	// DrainTimeoutSeconds bounds a replica transition. A timed-out runtime becomes
	// unhealthy and must restart before serving again, without unloading active weights.
	// +kubebuilder:default=300
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=3600
	DrainTimeoutSeconds int32 `json:"drainTimeoutSeconds,omitempty"`
}

// RuntimeLoRARevision identifies the verified bytes and public name of one adapter.
type RuntimeLoRARevision struct {
	Name string `json:"name"`

	URI string `json:"uri"`

	Digest string `json:"digest"`
}

// RuntimeLoRAStatus persists intent before management requests can change a runtime.
// Observations are rebuilt from live runtime incarnations after controller restart.
type RuntimeLoRAStatus struct {
	// Runtime retains cleanup settings when referenced configuration is later removed.
	// +optional
	Runtime *RuntimeLoRASpec `json:"runtime,omitempty"`

	// BaseModel prevents recovery of adapters belonging to a replaced base checkpoint.
	// +optional
	BaseModel string `json:"baseModel,omitempty"`

	// Sequence increases whenever the desired adapter set changes, including rollback.
	Sequence int64 `json:"sequence"`

	// DesiredHash identifies Pending, including the owning service UID and base model.
	DesiredHash string `json:"desiredHash"`

	// ActiveHash identifies the revision confirmed on every discovered runtime.
	// +optional
	ActiveHash string `json:"activeHash,omitempty"`

	// ActiveSequence lets a restarted replica restore the last completed revision
	// before attempting a newer pending update.
	// +optional
	ActiveSequence int64 `json:"activeSequence,omitempty"`

	// Pending retains the intended revision through partial publication or controller failure.
	// +optional
	// +listType=atomic
	Pending []RuntimeLoRARevision `json:"pending,omitempty"`

	// Active retains the last completed revision until all replicas confirm Pending.
	// +optional
	// +listType=atomic
	Active []RuntimeLoRARevision `json:"active,omitempty"`

	// ReadyReplicas counts current runtime incarnations serving DesiredHash.
	ReadyReplicas int32 `json:"readyReplicas"`

	// ObservedReplicas counts current non-terminating runtime incarnations.
	ObservedReplicas int32 `json:"observedReplicas"`
}
