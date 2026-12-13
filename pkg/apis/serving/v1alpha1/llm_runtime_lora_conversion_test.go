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

package v1alpha1

import (
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/apis"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
)

// TestRuntimeLoRAConversion preserves recovery intent and artifact identity through either served API version.
func TestRuntimeLoRAConversion(t *testing.T) {
	source := &v1alpha2.LLMInferenceService{
		Spec: v1alpha2.LLMInferenceServiceSpec{Model: v1alpha2.LLMModelSpec{
			URI: apis.URL{Scheme: "hf", Host: "base"},
			LoRA: &v1alpha2.LoRASpec{
				Runtime:  &v1alpha2.RuntimeLoRASpec{Image: "runtime:1", Storage: "adapters"},
				Adapters: []v1alpha2.LoRAAdapterSpec{{Name: ptr.To("adapter"), ArtifactDigest: "sha256:artifact"}},
			},
		}},
		Status: v1alpha2.LLMInferenceServiceStatus{LoRA: &v1alpha2.RuntimeLoRAStatus{
			Sequence: 2, ActiveSequence: 1, DesiredHash: "pending", ActiveHash: "previous",
			Runtime: &v1alpha2.RuntimeLoRASpec{Image: "runtime:1", Storage: "adapters"},
			Active:  []v1alpha2.RuntimeLoRARevision{{Name: "adapter", URI: "s3://bucket/old", Digest: "old"}},
			Pending: []v1alpha2.RuntimeLoRARevision{{Name: "adapter", URI: "s3://bucket/new", Digest: "new"}},
		}},
	}
	spoke := &LLMInferenceService{}
	restored := &v1alpha2.LLMInferenceService{}

	require.NoError(t, spoke.ConvertFrom(source))
	require.NoError(t, spoke.ConvertTo(restored))

	require.Equal(t, source.Spec.Model.LoRA, restored.Spec.Model.LoRA)
	require.Equal(t, source.Status.LoRA, restored.Status.LoRA)
	spoke.Status.LoRA.Pending[0].Digest = "changed"
	require.Equal(t, "new", restored.Status.LoRA.Pending[0].Digest)
}
