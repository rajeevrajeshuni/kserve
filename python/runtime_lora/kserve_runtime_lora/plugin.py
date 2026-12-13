# Copyright 2026 The KServe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Expose a bounded authenticated lifecycle protocol inside the native vLLM API server."""

import asyncio
import hmac
import logging
import os
import shutil
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse

from .lifecycle import Conflict, Lifecycle

LOGGER = logging.getLogger(__name__)
PREFIX = "/kserve/lora"
PUBLIC_READS = {"/health", "/metrics", "/version", "/v1/models"}
INFERENCE_PATHS = {"/v1/completions", "/v1/chat/completions"}


class Adapter(BaseModel):
    """Describe one digest-pinned adapter without accepting an arbitrary runtime path."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    digest: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    uri: str = Field(max_length=4096)


class Operation(BaseModel):
    """Bind a monotonic operation to the exact owning service and runtime process."""

    model_config = ConfigDict(extra="forbid")
    owner: str = Field(min_length=1, max_length=64)
    podUID: str = Field(min_length=1, max_length=64)
    epoch: str = Field(min_length=1, max_length=64)
    namespace: str = Field(min_length=1, max_length=63)
    sequence: int = Field(ge=1)
    desiredHash: str = Field(pattern=r"^[a-f0-9]{64}$")
    adapters: list[Adapter] = Field(max_length=128)


class AdmissionMiddleware:
    """Gate native inference requests for their complete ASGI lifetime during transitions."""

    def __init__(self, app, plugin):
        """Retain the underlying native application and its lifecycle state provider."""
        self.app = app
        self.plugin = plugin

    async def __call__(self, scope, receive, send):
        """Reject unmanaged engine access and count admitted generation requests until completion."""
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope["path"]

        if path.startswith(PREFIX + "/") or (
            scope["method"] == "GET" and path in PUBLIC_READS
        ):
            await self.app(scope, receive, send)
            return

        if path not in INFERENCE_PATHS or scope["method"] != "POST":
            await JSONResponse(
                {"error": "unsupported runtime operation"}, status_code=404
            )(scope, receive, send)
            return

        state = self.plugin.state

        if state is None or not state.enter():
            await JSONResponse(
                {"error": "adapter runtime is transitioning"},
                status_code=503,
                headers={"Retry-After": "1"},
            )(scope, receive, send)
            return

        try:
            await self.app(scope, receive, send)
        finally:
            state.leave()


class RuntimeLoRAPlugin:
    """Implement the pinned vLLM endpoint-plugin contract without a separate inference proxy."""

    name = "kserve_runtime_lora"
    required_tasks = ("generate",)

    def __init__(self):
        """Initialize a plugin whose admissions remain closed until engine initialization."""
        self.state = None
        self.task = None
        self.error = ""
        self.token = ""
        self.token_file = None

    def attach_router(self, app: FastAPI):
        """Register management and health handlers before the ASGI middleware stack is built."""
        router = APIRouter(prefix=PREFIX)
        router.add_api_route("/state", self.get_state, methods=["GET"])
        router.add_api_route(
            "/prepare", self.prepare, methods=["POST"], status_code=202
        )
        router.add_api_route(
            "/activate", self.activate, methods=["POST"], status_code=202
        )
        router.add_api_route("/live", self.live, methods=["GET"])
        router.add_api_route("/ready", self.ready, methods=["GET"])
        app.include_router(router)
        app.add_middleware(AdmissionMiddleware, plugin=self)

    async def init_state(self, engine_client, state, args):
        """Require the tested runtime version, exclusive LoRA ownership and a single API process."""
        import vllm

        if vllm.__version__.split("+", 1)[0] != "0.34.0" or engine_client is None:
            raise RuntimeError(
                "KServe runtime LoRA requires vLLM 0.34.0 with a live engine"
            )

        # vLLM normalizes the in-process single-server CLI path to None.
        if getattr(args, "api_server_count", 1) not in (None, 1):
            raise RuntimeError(
                "KServe runtime LoRA requires exactly one API process per engine"
            )

        if (
            os.getenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0") != "0"
            or os.getenv("VLLM_SERVER_DEV_MODE", "0") != "0"
        ):
            raise RuntimeError(
                "unfenced vLLM management endpoints must remain disabled"
            )

        models = state.openai_serving_models

        if models.lora_requests or models.lora_resolvers:
            raise RuntimeError(
                "KServe runtime LoRA requires exclusive adapter ownership"
            )

        self.token_file = os.environ["KSERVE_LORA_TOKEN_FILE"]
        self.token = self.read_token()

        if len(self.token) < 32:
            raise RuntimeError("KServe runtime LoRA management token is too short")

        # An API process can restart while its engine still holds previous LoRA IDs.
        # Drain that engine before reusing IDs or admitting requests in the new process.
        async with asyncio.timeout(int(os.environ["KSERVE_LORA_DRAIN_TIMEOUT"])):
            await engine_client.pause_generation(mode="wait", clear_cache=False)

            for identity in await engine_client.list_loras():
                await engine_client.remove_lora(identity)

            await engine_client.reset_prefix_cache()
            await engine_client.resume_generation()

        cache = Path("/mnt/kserve-lora-cache")

        if cache.exists():
            for directory in cache.iterdir():
                shutil.rmtree(directory)

        self.state = Lifecycle(
            engine_client,
            models,
            os.environ["KSERVE_LORA_OWNER"],
            os.environ["KSERVE_LORA_POD_UID"],
            os.environ["KSERVE_LORA_BASE_MODEL"],
            "/mnt/kserve-lora-source",
            "/mnt/kserve-lora-cache",
            int(os.environ["KSERVE_LORA_MAX_RANK"]),
            int(os.environ["KSERVE_LORA_MAX_BYTES"]),
            int(os.environ["KSERVE_LORA_DRAIN_TIMEOUT"]),
        )

    def authorize(self, request):
        """Authenticate every management request independently of public inference credentials."""
        if self.token_file is not None:
            self.token = self.read_token()

        supplied = request.headers.get("x-kserve-lora-token", "")

        if not self.token or not hmac.compare_digest(supplied, self.token):
            raise HTTPException(401, "invalid management credentials")

        if self.state is None:
            raise HTTPException(503, "runtime is initializing")

    def read_token(self):
        """Observe projected Secret replacements without restarting the engine."""
        try:
            with open(self.token_file, encoding="utf-8") as stream:
                token = stream.read(4097)
        except OSError as error:
            raise HTTPException(
                503, "management credentials are unavailable"
            ) from error

        if not 32 <= len(token) <= 4096:
            raise HTTPException(503, "invalid management credentials")

        return token

    async def get_state(self, request: Request):
        """Observe asynchronous effects so lost HTTP acknowledgements are safely recoverable."""
        self.authorize(request)
        result = self.state.snapshot()
        result["busy"] = self.task is not None and not self.task.done()
        result["error"] = self.error

        return result

    async def prepare(self, request: Request):
        """Start or observe verification and loading without tying it to an HTTP connection."""
        return await self.start(request, "prepare")

    async def activate(self, request: Request):
        """Start or observe a fenced drain and alias publication operation."""
        return await self.start(request, "activate")

    async def start(self, request, action):
        """Validate bounded input and retain one asynchronous mutation until it completes."""
        self.authorize(request)
        body = bytearray()

        async for chunk in request.stream():
            body.extend(chunk)

            if len(body) > 256 * 1024:
                raise HTTPException(413, "management request is too large")

        try:
            operation = Operation.model_validate_json(bytes(body)).model_dump()
        except ValueError as error:
            raise HTTPException(422, "invalid adapter operation") from error

        if (
            operation["owner"] != self.state.owner
            or operation["podUID"] != self.state.pod_uid
            or operation["epoch"] != self.state.epoch
        ):
            raise HTTPException(409, "runtime incarnation changed")

        if self.task is not None and not self.task.done():
            raise HTTPException(409, "runtime operation is still in progress")

        try:
            self.state.check(operation)
        except Conflict as error:
            raise HTTPException(409, str(error)) from error

        self.error = ""
        self.task = asyncio.create_task(self.run(action, operation))

        return self.state.snapshot()

    async def run(self, action, operation):
        """Bound background work and expose failed transitions through health and observable status."""
        try:
            async with asyncio.timeout(self.state.timeout):
                await getattr(self.state, action)(operation)
        except Exception as error:
            self.error = (
                "PreparationFailed" if action == "prepare" else "ActivationFailed"
            )
            LOGGER.exception(
                "KServe LoRA operation failed",
                extra={"action": action, "sequence": operation["sequence"]},
            )

            if action == "activate" or isinstance(error, TimeoutError):
                self.state.healthy = False
                self.state.accepting = False

    async def live(self):
        """Restart after an ambiguous transition or an unhealthy underlying engine."""
        if self.state is not None and not self.state.healthy:
            raise HTTPException(503, "runtime requires restart")

        if self.state is not None:
            try:
                await self.state.engine.check_health()
            except Exception as error:
                raise HTTPException(503, "engine is unhealthy") from error

        return {"live": True}

    async def ready(self):
        """Keep new or transitioning replicas out of native Kubernetes serving endpoints."""
        if self.state is None or not self.state.healthy or not self.state.accepting:
            raise HTTPException(503, "runtime is not accepting requests")

        return {"ready": True}
