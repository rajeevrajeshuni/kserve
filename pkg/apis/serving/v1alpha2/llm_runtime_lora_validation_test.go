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

import (
	"strings"
	"testing"

	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/apis"
)

// TestRuntimeLoRAValidation rejects incomplete runtime contracts without changing static defaults.
func TestRuntimeLoRAValidation(t *testing.T) {
	valid := &LoRASpec{
		Runtime: &RuntimeLoRASpec{Image: "test/plugin:1", Storage: "adapters"},
		MaxRank: ptr.To(int32(16)), MaxAdapters: ptr.To(int32(4)), MaxCpuAdapters: ptr.To(int32(8)),
		Adapters: []LoRAAdapterSpec{{Name: ptr.To("adapter"), URI: apis.URL{Scheme: "s3", Host: "bucket", Path: "/adapter"}, ArtifactDigest: "sha256:" + strings.Repeat("a", 64)}},
	}

	for _, test := range []struct {
		name    string
		change  func(*LoRASpec)
		invalid bool
	}{
		{name: "valid", change: func(*LoRASpec) {}},
		{name: "missing digest", change: func(spec *LoRASpec) { spec.Adapters[0].ArtifactDigest = "" }, invalid: true},
		{name: "missing capacity", change: func(spec *LoRASpec) { spec.MaxCpuAdapters = nil }, invalid: true},
		{name: "missing storage", change: func(spec *LoRASpec) { spec.Runtime.Storage = "" }, invalid: true},
		{name: "invalid scheme", change: func(spec *LoRASpec) { spec.Adapters[0].URI.Scheme = "http" }, invalid: true},
		{name: "unsafe alias", change: func(spec *LoRASpec) { spec.Adapters[0].Name = ptr.To("../adapter") }, invalid: true},
		{name: "empty desired set", change: func(spec *LoRASpec) { spec.Adapters = nil }},
		{name: "static remains compatible", change: func(spec *LoRASpec) { spec.Runtime = nil; spec.Adapters[0].ArtifactDigest = "" }},
	} {
		t.Run(test.name, func(t *testing.T) {
			spec := valid.DeepCopy()
			test.change(spec)

			errors := ValidateLoRAAdapters(spec, "base", field.NewPath("lora"))

			if (len(errors) != 0) != test.invalid {
				t.Fatalf("validation errors = %v, invalid = %v", errors, test.invalid)
			}
		})
	}
}
