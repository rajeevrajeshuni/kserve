# Runtime LoRA lifecycle

This opt-in implementation updates adapters through `LLMInferenceService.spec.model.lora`
without changing the workload pod template. It uses the existing controller, storage
credential helpers, owned Kubernetes Jobs, readiness conditions and router integration.
The runtime is a vLLM endpoint plugin. It does not introduce an inference proxy.

## Upstream integration

This change builds on [KServe #6679](https://github.com/kserve/kserve/pull/6679)
at `cd9f532ad31f61f6fd8a8b8bffebc15ea30af7d5`. The fork's
`review/upstream-6679` branch combines that PR with the fork's existing master.
The runtime PR is compared against that branch so its diff excludes the prerequisite.

The current #6679 code provides `LoRAAdapterSpec` and per-pod registration tracking.
Its earlier `minReplicas` and lifecycle-condition proposal was removed in `c4039fea1`.
Runtime mode adds `artifactDigest` to that adapter type. Authenticated runtime snapshots
feed the existing registration tracker instead of starting a second registration poller.
Registration evidence remains transient and is reconstructed after restart. Durable
intent, version acknowledgements and routing readiness remain in `status.lora`.
A registration count does not establish GPU cache residency.

The [new maintainer comment on #6686](https://github.com/kserve/kserve/issues/6686#issuecomment-7680074047)
also identifies two related dependencies:

- [#6391](https://github.com/kserve/kserve/pull/6391) adds HTTPRoute sharding. It remains
  a separate prerequisite when exact adapter routing exceeds Gateway API route limits.
  This PR does not include it or increase those limits. Keep deployments within the
  current limits, or use KServe's existing regex routing only on a gateway that supports it.
- [vLLM #71297](https://github.com/vllm-project/vllm/issues/71297) requests native adapter
  aliases and is closed as not planned. The pinned endpoint plugin registers the short
  name and `publishers/<namespace>/models/<adapter>` against one engine LoRA ID. Both
  names appear in `/v1/models` and are removed together. This path requires no vLLM core
  patch and does not add a dependency on a request rewrite component. Rebuild the plugin
  image when adopting this branch so its authenticated snapshots include registrations.

## Scope

The plugin targets vLLM 0.34.0 and independent single-node engine replicas. CPU and GPU
use the same lifecycle protocol. Worker groups and disaggregated prefill are rejected.
Only native chat completions and completions are admitted. Raw vLLM adapter management
and development endpoints must remain disabled. One API process owns each engine.

This is a review implementation, not a production qualification. See [VALIDATION.md](VALIDATION.md)
for executed checks and remaining acceptance work.

## Build

Run from the repository root. Python image builds use `python/` as their build context.

```sh
docker build -f python/runtime_lora.Dockerfile \
  -t YOUR_REGISTRY/kserve-runtime-lora:review python
```

For CPU, select the matching official CPU image:

```sh
docker build -f python/runtime_lora.Dockerfile \
  --build-arg VLLM_BASE_IMAGE=vllm/vllm-openai-cpu:v0.34.0 \
  -t kserve-runtime-lora:cpu-review python
```

Publish the image to a registry your cluster can pull. Install this branch's generated
CRDs, controller and RBAC before applying [llmisvc-cpu.yaml](llmisvc-cpu.yaml).
Set the image, PVC, source URI and real manifest digest in that example first.

## Artifact contract

An adapter directory contains `adapter_config.json`, safetensors weights and
`kserve-lora-manifest.json`. Pickle weights, symlinks, undeclared files and path
traversal are rejected. The manifest binds the exact base model URI, maximum rank,
file sizes and SHA-256 checksums. The CRD pins the SHA-256 of the manifest bytes.
The PEFT configuration must identify the same base model (without the `hf://` prefix).

Prepare a directory containing only the intended JSON and safetensors files:

```sh
python3 -m kserve_runtime_lora.manifest ./adapter \
  --base-model hf://facebook/opt-125m
```

Use the printed digest as `artifactDigest`. Upload the complete directory to S3,
Hugging Face or a namespace-local PVC. Storage credentials use the existing KServe
service account credential path. Inline credentials and query parameters are rejected.
Treat permission to edit the CRD or management Secret as permission to select model code
and artifacts. Digest verification provides integrity against the declared digest,
not publisher authentication.

Import Jobs verify and atomically publish `PVC/<service-UID>/<digest>`. Each runtime
verifies a private copy before loading it. Runtime cache capacity is bounded. The shared
PVC retains prior verified revisions for rollback until service deletion, so provision
and monitor enough space for revision history. There is no automatic shared PVC history
retention policy in this implementation. Do not edit published directories manually.

## Update, rollback and recovery

Set `maxRank`, `maxAdapters` and `maxCpuAdapters` explicitly. CPU adapter capacity must
hold both the active and replacement revisions. Changing capacity, runtime image or
base model can roll pods. Editing only adapter names, URIs or digests does not.

1. Add or replace entries in `spec.model.lora.adapters`.
2. Observe `status.lora` and the `RuntimeLoRAReady` condition.
3. Restore a prior URI and digest to roll back. This creates a newer sequence.
4. Remove an entry to drain and unload it. An empty list keeps the base model serving.
5. Delete the service to drain adapters and remove only its owned PVC directory.

The controller persists intent before effects and rediscovers owned live pods on
reconciliation. Service UID, pod UID, runtime epoch and monotonic sequence fence stale
requests. Restarted replicas restore the last completed revision before attempting a
pending update. Lost HTTP acknowledgements are recovered by observing runtime state.

Publication drains the full frontend request lifetime and then the engine before
retired weights are removed. Each replica briefly returns HTTP 503 during its transition.
Clients must retry with backoff. Publication across replicas is incremental, not an
atomic cluster-wide switch. Existing aliases can serve different completed revisions
during that interval. New routes are published after all observed replicas confirm.
An ambiguous transition fails liveness and requires a runtime restart.

An unreachable running pod can hold deletion until connectivity is restored or the
pod is removed. Do not remove the finalizer to claim successful cleanup. Runtime mode
and the artifact PVC cannot be changed back in place. Recreate the service to disable it.

## Real CPU demonstration

The fixture below uses a tiny random Llama and two nonzero LoRA adapters. It tests
runtime mechanics and inference changes, not model quality or production performance.
It downloads no model weights and requests no GPU.

```sh
mkdir -p /tmp/kserve-lora-fixture
docker run --rm --entrypoint python3 \
  -v "$PWD/docs/samples/llmisvc/runtime-lora/create-fixture.py:/create-fixture.py:ro" \
  -v /tmp/kserve-lora-fixture:/fixtures \
  kserve-runtime-lora:cpu-review /create-fixture.py /fixtures

docker run -d --name kserve-lora-cpu-demo \
  -p 127.0.0.1:18080:8000 --shm-size=2g \
  -v /tmp/kserve-lora-fixture:/fixtures:ro \
  -v /tmp/kserve-lora-fixture/source:/mnt/kserve-lora-source:ro \
  -e KSERVE_LORA_TOKEN_FILE=/fixtures/token \
  -e KSERVE_LORA_OWNER=demo-owner -e KSERVE_LORA_POD_UID=demo-pod \
  -e KSERVE_LORA_BASE_MODEL=hf://kserve/tiny-lora-fixture \
  -e KSERVE_LORA_MAX_RANK=8 -e KSERVE_LORA_MAX_BYTES=1048576 \
  -e KSERVE_LORA_DRAIN_TIMEOUT=30 \
  -e VLLM_CPU_KVCACHE_SPACE=1 -e VLLM_CPU_OMP_THREADS_BIND=nobind \
  -e OMP_NUM_THREADS=4 \
  kserve-runtime-lora:cpu-review /fixtures/base \
  --served-model-name base --dtype float32 --max-model-len 128 \
  --max-num-seqs 4 --enable-lora --max-loras 2 --max-cpu-loras 4 \
  --max-lora-rank 8 --api-server-count 1 --enforce-eager
```

Wait for `curl -f http://127.0.0.1:18080/kserve/lora/live` to succeed. Readiness stays
false until the test activates its first desired revision. In a Python environment
with pytest and httpx installed:

```sh
KSERVE_LORA_TEST_URL=http://127.0.0.1:18080 \
KSERVE_LORA_TEST_FIXTURE=/tmp/kserve-lora-fixture \
pytest -q python/runtime_lora/tests/test_vllm_runtime.py
```

The test checks real generation after add, replacement, rollback and removal, plus
stale sequence rejection and continued base-model inference. Stop the container when
finished with `docker stop kserve-lora-cpu-demo`. The fixture token is local test data,
not a deployment credential.
