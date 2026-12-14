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
	"regexp"
	"strings"

	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

var (
	runtimeLoRADigest = regexp.MustCompile(`^sha256:[a-f0-9]{64}$`)
	runtimeLoRAName   = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`)
)

// ValidateRuntimeLoRAUpdate preserves storage and lifecycle ownership for an existing service.
func ValidateRuntimeLoRAUpdate(previous, current *LoRASpec, path *field.Path) field.ErrorList {
	if previous == nil || previous.Runtime == nil {
		return nil
	}

	if current == nil || current.Runtime == nil {
		return field.ErrorList{field.Forbidden(path.Child("runtime"), "recreate the service to disable runtime management")}
	}

	if previous.Runtime.Storage != current.Runtime.Storage {
		return field.ErrorList{field.Forbidden(path.Child("runtime", "storage"), "the runtime artifact PVC is immutable for the service lifetime")}
	}

	return nil
}

// validateRuntimeLoRA requires explicit capacity, authenticated artifacts and bounded runtime settings.
func validateRuntimeLoRA(spec *LoRASpec, path *field.Path) field.ErrorList {
	var result field.ErrorList

	if spec.Runtime == nil {
		return result
	}

	runtime := spec.Runtime
	if runtime.Image == "" {
		result = append(result, field.Required(path.Child("runtime", "image"), "a runtime image containing the KServe LoRA plugin is required"))
	}

	if runtime.Storage == "" || len(validation.IsDNS1123Subdomain(runtime.Storage)) != 0 {
		result = append(result, field.Invalid(path.Child("runtime", "storage"), runtime.Storage, "must name a PVC in the service namespace"))
	}

	if runtime.MaxArtifactBytes < 0 || runtime.DrainTimeoutSeconds < 0 || runtime.DrainTimeoutSeconds > 3600 {
		result = append(result, field.Invalid(path.Child("runtime"), runtime, "artifact and drain limits must be positive, with at most 3600 seconds to drain"))
	}

	if spec.MaxRank == nil || spec.MaxAdapters == nil || spec.MaxCpuAdapters == nil {
		result = append(result, field.Required(path, "runtime mode requires explicit maxRank, maxAdapters and maxCpuAdapters so adapter updates cannot change pod capacity"))
	} else if *spec.MaxCpuAdapters < *spec.MaxAdapters || int(*spec.MaxCpuAdapters) < 2*len(spec.Adapters) {
		result = append(result, field.Invalid(path.Child("maxCpuAdapters"), *spec.MaxCpuAdapters, "must cover maxAdapters and two complete adapter revisions"))
	}

	if len(spec.Adapters) > 128 {
		result = append(result, field.TooMany(path.Child("adapters"), len(spec.Adapters), 128))
	}

	for i, adapter := range spec.Adapters {
		entry := path.Child("adapters").Index(i)

		if adapter.Name != nil && (!runtimeLoRAName.MatchString(*adapter.Name) || strings.HasPrefix(*adapter.Name, "kserve-internal-")) {
			result = append(result, field.Invalid(entry.Child("name"), *adapter.Name, "must be a simple public model name without path components or the reserved kserve-internal- prefix"))
		}

		if !runtimeLoRADigest.MatchString(adapter.ArtifactDigest) {
			result = append(result, field.Invalid(entry.Child("artifactDigest"), adapter.ArtifactDigest, "must pin the SHA-256 of kserve-lora-manifest.json"))
		}

		if adapter.URI.Scheme != "s3" && adapter.URI.Scheme != "hf" && adapter.URI.Scheme != "pvc" {
			result = append(result, field.NotSupported(entry.Child("uri"), adapter.URI.Scheme, []string{"s3", "hf", "pvc"}))
		}

		if adapter.URI.User != nil || adapter.URI.RawQuery != "" || adapter.URI.Fragment != "" {
			result = append(result, field.Invalid(entry.Child("uri"), adapter.URI.String(), "credentials, queries and fragments are not supported in adapter URIs"))
		}
		if adapter.URI.Scheme == "pvc" {
			if len(validation.IsDNS1123Subdomain(adapter.URI.Host)) != 0 {
				result = append(result, field.Invalid(entry.Child("uri"), adapter.URI.String(), "PVC URI must name a claim in the service namespace"))
			}
			for _, segment := range strings.Split(strings.TrimPrefix(adapter.URI.Path, "/"), "/") {
				if segment == "." || segment == ".." {
					result = append(result, field.Invalid(entry.Child("uri"), adapter.URI.String(), "PVC paths cannot traverse directories"))
					break
				}
			}
		}

		if adapter.LoRA != nil || adapter.Confidential != nil {
			result = append(result, field.Forbidden(entry, "nested adapters and confidential adapters are not supported by the runtime plugin"))
		}
	}

	return result
}
