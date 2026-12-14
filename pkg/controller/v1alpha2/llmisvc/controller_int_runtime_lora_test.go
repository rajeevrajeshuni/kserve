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

package llmisvc_test

import (
	"context"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	appsv1 "k8s.io/api/apps/v1"
	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"
	"k8s.io/utils/ptr"
	"knative.dev/pkg/apis"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/kserve/kserve/pkg/apis/serving/v1alpha2"
	. "github.com/kserve/kserve/pkg/controller/v1alpha2/llmisvc/fixture"
)

var _ = Describe("Runtime LoRA native integration", func() {
	It("persists adapter intent, owns artifact Jobs and preserves pod templates through updates", func(ctx SpecContext) {
		namespace := NewTestNamespace(ctx, envTest)
		service := LLMInferenceService("runtime-lora", InNamespace[*v1alpha2.LLMInferenceService](namespace.Name), WithModelURI("hf://test/base"))
		service.Spec.Model.LoRA = &v1alpha2.LoRASpec{
			Runtime: &v1alpha2.RuntimeLoRASpec{Image: "test/runtime-lora:1", Storage: "adapters"},
			MaxRank: ptr.To(int32(16)), MaxAdapters: ptr.To(int32(4)), MaxCpuAdapters: ptr.To(int32(8)),
			Adapters: []v1alpha2.LoRAAdapterSpec{{Name: ptr.To("adapter"), URI: apis.URL{Scheme: "s3", Host: "bucket", Path: "/adapter"}, ArtifactDigest: "sha256:" + strings.Repeat("a", 64)}},
		}
		Expect(envTest.Create(ctx, service)).To(Succeed())

		deployment := &appsv1.Deployment{}
		Eventually(func(g Gomega, ctx context.Context) {
			g.Expect(envTest.Get(ctx, client.ObjectKey{Namespace: namespace.Name, Name: service.Name + "-kserve"}, deployment)).To(Succeed())
			current := &v1alpha2.LLMInferenceService{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(service), current)).To(Succeed())
			g.Expect(current.Status.LoRA).NotTo(BeNil())
			g.Expect(current.Status.LoRA.Sequence).To(Equal(int64(1)))
			jobs := &batchv1.JobList{}
			g.Expect(envTest.List(ctx, jobs, client.InNamespace(namespace.Name))).To(Succeed())
			g.Expect(jobs.Items).To(HaveLen(1))
			g.Expect(metav1.IsControlledBy(&jobs.Items[0], current)).To(BeTrue())
			g.Expect(jobs.Items[0].Spec.Template.Spec.InitContainers).To(HaveLen(1))
			g.Expect(jobs.Items[0].Spec.Template.Spec.Containers[0].Name).To(Equal("verify-adapter"))
		}).WithContext(ctx).Should(Succeed())
		originalTemplate := deployment.Spec.Template.DeepCopy()

		Expect(retry.RetryOnConflict(retry.DefaultRetry, func() error {
			current := &v1alpha2.LLMInferenceService{}
			if err := envTest.Get(ctx, client.ObjectKeyFromObject(service), current); err != nil {
				return err
			}
			current.Spec.Model.LoRA.Adapters[0].ArtifactDigest = "sha256:" + strings.Repeat("b", 64)

			return envTest.Update(ctx, current)
		})).To(Succeed())

		Eventually(func(g Gomega, ctx context.Context) {
			current := &v1alpha2.LLMInferenceService{}
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(service), current)).To(Succeed())
			g.Expect(current.Status.LoRA.Sequence).To(Equal(int64(2)))
			g.Expect(envTest.Get(ctx, client.ObjectKeyFromObject(deployment), deployment)).To(Succeed())
			g.Expect(deployment.Spec.Template).To(Equal(*originalTemplate))
		}).WithContext(ctx).Should(Succeed())

		Expect(envTest.Delete(ctx, service)).To(Succeed())
		Eventually(func(g Gomega, ctx context.Context) {
			jobs := &batchv1.JobList{}
			g.Expect(envTest.List(ctx, jobs, client.InNamespace(namespace.Name))).To(Succeed())
			for i := range jobs.Items {
				job := &jobs.Items[i]
				if !job.DeletionTimestamp.IsZero() {
					job.Finalizers = nil
					g.Expect(envTest.Update(ctx, job)).To(Succeed())
				} else if strings.HasPrefix(job.Name, "lora-cleanup-") {
					now := metav1.Now()
					job.Status.StartTime = &now
					job.Status.CompletionTime = &now
					job.Status.Succeeded = 1
					job.Status.Conditions = []batchv1.JobCondition{
						{Type: batchv1.JobSuccessCriteriaMet, Status: corev1.ConditionTrue},
						{Type: batchv1.JobComplete, Status: corev1.ConditionTrue},
					}
					g.Expect(envTest.Status().Update(ctx, job)).To(Succeed())
				}
			}
			current := &v1alpha2.LLMInferenceService{}
			g.Expect(apierrors.IsNotFound(envTest.Get(ctx, client.ObjectKeyFromObject(service), current))).To(BeTrue())
		}).WithContext(ctx).Should(Succeed())
	})
})
