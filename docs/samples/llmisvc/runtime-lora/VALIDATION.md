# Validation evidence

## Executed locally

- Built the endpoint-plugin image on Linux ARM64 using the official
  `vllm/vllm-openai-cpu:v0.34.0` image.
- Real vLLM CPU acceptance: empty initial revision, add, replacement, rollback,
  removal, stale sequence rejection, idempotent activation, and base-model inference.
  Short and publisher-qualified aliases produce identical inference and disappear together.
  Replacement changed generation log probabilities. Rollback reproduced the original
  log probabilities. These are synthetic adapter tests, not a model-quality benchmark.
- Python unit tests cover artifact corruption, traversal and symlinks, base/rank/size
  mismatch, incomplete publication repair, request draining, lost acknowledgements,
  authentication, fenced operations, API restart cleanup and timeout recovery.
- Focused Go tests with the race detector cover controller reconstruction, two-replica
  convergence, lost activation acknowledgements, failed staging, rollback recovery,
  ownership checks, stale status writes and unchanged pod templates.
  Integration with #6679 covers alias deduplication, missing registrations, deleted pods,
  empty adapter sets and reconstruction after the in-memory tracker is lost.
- Both serving API packages and the complete LLMInferenceService controller package pass.
- Real Kubernetes API server/etcd integration verifies CRD admission, durable status,
  owned artifact Jobs, unchanged Deployment templates and deletion finalization.
  This uses envtest, which has no kubelet, scheduler, Deployment controller or Job runner.
- `make precommit` passes, including generation, lint, vet and end-to-end test collection.
  Its normal platform checks skip the unrelated `kernelcache/mcv` CGO checks without gpgme.

## Reproduce

Run the CPU demonstration in [README.md](README.md), then:

```sh
PYTHONPATH=python/runtime_lora pytest -q python/runtime_lora/tests

go test -race ./pkg/apis/serving/v1alpha1 ./pkg/apis/serving/v1alpha2 \
  ./pkg/controller/v1alpha2/llmisvc -run '^TestRuntimeLoRA'

make test-focus PKG=./pkg/controller/v1alpha2/llmisvc \
  RUN=TestLLMInferenceServiceController FOCUS='Runtime LoRA native integration'
```

The real runtime test is opt-in through `KSERVE_LORA_TEST_URL` and
`KSERVE_LORA_TEST_FIXTURE`. The Python CI job runs the unit tests without a model server.

## Remaining production acceptance

The following are not established by the local tests and block a production-ready claim:

- Run the native controller, real vLLM replicas, real PVC import/cleanup Jobs and router
  together in Kubernetes. CPU nodes are sufficient for functional acceptance.
- Scale out and replace pods while streaming requests. Kill the controller, API process
  and engine at each transition boundary. Verify convergence and stale epoch rejection.
- Exercise process termination during actual PVC publication, node loss, unavailable
  storage, disk exhaustion, failed imports, network partitions and deletion retries.
- Validate workload TLS, Secret replacement, service-account storage credentials, pod
  security settings and storage access modes in the deployment environment.
- Soak under concurrent adapter updates and inference. Measure transition errors,
  recovery duration, latency and memory use with realistic adapters.
- Validate CUDA behavior, GPU memory pressure and tensor parallel configurations before
  making GPU-specific support or performance claims. GPUs are not a prerequisite for
  the CPU functional acceptance above.

Scope limits are intentional and visible: single-node engines only, incremental
per-replica publication, chat/completions APIs only, and retained shared PVC history
until deletion. Distributed worker/prefill draining and an automatic history retention
policy would require additional implementation and tests.
