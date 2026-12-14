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

import "knative.dev/pkg/apis"

// RuntimeLoRAReady reports convergence of verified adapters on current runtime replicas.
const RuntimeLoRAReady apis.ConditionType = "RuntimeLoRAReady"

// MarkRuntimeLoRAReady records that every observed runtime serves the current adapter intent.
func (in *LLMInferenceService) MarkRuntimeLoRAReady() {
	in.GetConditionSet().Manage(in.GetStatus()).MarkTrue(RuntimeLoRAReady)
	in.DetermineWorkloadReadiness()
}

// MarkRuntimeLoRANotReady keeps workload readiness from claiming an unapplied adapter revision.
func (in *LLMInferenceService) MarkRuntimeLoRANotReady(reason, message string) {
	in.GetConditionSet().Manage(in.GetStatus()).MarkFalse(RuntimeLoRAReady, reason, "%s", message)
	in.DetermineWorkloadReadiness()
}

// MarkRuntimeLoRAUnset removes the runtime-specific condition for startup-only services.
func (in *LLMInferenceService) MarkRuntimeLoRAUnset() {
	_ = in.GetConditionSet().Manage(in.GetStatus()).ClearCondition(RuntimeLoRAReady)
}
