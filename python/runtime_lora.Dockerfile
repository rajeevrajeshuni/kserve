ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.34.0
FROM ${VLLM_BASE_IMAGE}

COPY runtime_lora /opt/kserve-runtime-lora
RUN python3 -m pip install --no-cache-dir --no-deps /opt/kserve-runtime-lora

ENV VLLM_PLUGINS=kserve_runtime_lora
