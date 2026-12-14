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

import asyncio
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from kserve_runtime_lora.plugin import RuntimeLoRAPlugin
from test_lifecycle import runtime
from test_lifecycle import Engine


@pytest.mark.asyncio
async def test_management_authentication_and_public_endpoint_isolation(tmp_path):
    """Public inference credentials cannot reach lifecycle state or alternate mutation endpoints."""
    state, operation = runtime(tmp_path)
    operation["desiredHash"] = "a" * 64
    operation["adapters"][0]["uri"] = "s3://bucket/adapter"
    plugin = RuntimeLoRAPlugin()
    plugin.state = state
    plugin.token = "t" * 64
    app = FastAPI()
    plugin.attach_router(app)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime"
    ) as client:
        response = await client.get("/kserve/lora/state")
        assert response.status_code == 401

        response = await client.post("/v1/load_lora_adapter", json={})
        assert response.status_code == 404

        response = await client.post("/v1/completions", json={"model": "adapter"})
        assert response.status_code == 503

        headers = {"x-kserve-lora-token": plugin.token}
        response = await client.post(
            "/kserve/lora/prepare", json=operation, headers=headers
        )
        assert response.status_code == 202
        await plugin.task

        response = await client.post(
            "/kserve/lora/activate", json=operation, headers=headers
        )
        assert response.status_code == 202
        await plugin.task

        response = await client.get("/kserve/lora/state", headers=headers)
        assert response.json()["activeHash"] == "a" * 64
        assert not response.json()["busy"]
        assert (await client.get("/kserve/lora/ready")).status_code == 200

        state.healthy = False
        assert (await client.get("/kserve/lora/live")).status_code == 503
        assert (await client.get("/kserve/lora/ready")).status_code == 503


@pytest.mark.asyncio
async def test_lost_http_connection_does_not_cancel_activation(tmp_path):
    """An accepted transition survives the requesting client's lifetime and remains observable."""
    state, operation = runtime(tmp_path)
    operation["desiredHash"] = "b" * 64
    operation["adapters"][0]["uri"] = "s3://bucket/adapter"
    await state.prepare(operation)
    await state.activate(operation)
    assert state.enter()
    removal = dict(operation, adapters=[], sequence=2, desiredHash="c" * 64)
    await state.prepare(removal)
    plugin = RuntimeLoRAPlugin()
    plugin.state = state
    plugin.token = "t" * 64
    app = FastAPI()
    plugin.attach_router(app)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime"
    ) as client:
        response = await client.post(
            "/kserve/lora/activate",
            json=removal,
            headers={"x-kserve-lora-token": plugin.token},
        )
        assert response.status_code == 202

    await asyncio.sleep(0)
    assert not plugin.task.done()
    state.leave()
    await plugin.task

    assert state.active_hash == "c" * 64
    assert not state.engine.loaded


@pytest.mark.asyncio
async def test_prepare_timeout_closes_admissions_for_recovery(tmp_path):
    """A timed-out mutation cannot continue serving after an unknown engine outcome."""
    state, operation = runtime(tmp_path)
    state.timeout = 0
    plugin = RuntimeLoRAPlugin()
    plugin.state = state

    await plugin.run("prepare", operation)

    assert not state.healthy
    assert not state.accepting
    assert plugin.error == "PreparationFailed"


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["0.34.0", "0.34.0+cpu"])
@pytest.mark.parametrize("api_server_count", [None, 1])
async def test_api_restart_drains_residual_engine_state(
    monkeypatch, tmp_path, version, api_server_count
):
    """An API-only restart clears old engine IDs before creating a new lifecycle epoch."""
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=version))

    token_file = tmp_path / "token"
    token_file.write_text("t" * 64)

    for name, value in {
        "KSERVE_LORA_TOKEN_FILE": str(token_file),
        "KSERVE_LORA_OWNER": "owner",
        "KSERVE_LORA_POD_UID": "pod",
        "KSERVE_LORA_BASE_MODEL": "hf://test/base",
        "KSERVE_LORA_MAX_RANK": "16",
        "KSERVE_LORA_MAX_BYTES": "1024",
        "KSERVE_LORA_DRAIN_TIMEOUT": "30",
    }.items():
        monkeypatch.setenv(name, value)

    engine = Engine()
    engine.loaded = {1, 2}
    models = SimpleNamespace(lora_requests={}, lora_resolvers=[])
    plugin = RuntimeLoRAPlugin()

    await plugin.init_state(
        engine,
        SimpleNamespace(openai_serving_models=models),
        SimpleNamespace(api_server_count=api_server_count),
    )

    assert engine.loaded == set()
    assert engine.effects == [
        "pause",
        "remove",
        "remove",
        "reset-prefix-cache",
        "resume",
    ]
    assert not plugin.state.accepting


@pytest.mark.asyncio
async def test_liveness_observes_engine_failure(tmp_path):
    """A dead engine fails the probe even when no adapter transition is running."""
    from unittest.mock import AsyncMock

    state, _ = runtime(tmp_path)
    state.engine.check_health = AsyncMock(side_effect=RuntimeError("engine stopped"))
    plugin = RuntimeLoRAPlugin()
    plugin.state = state
    app = FastAPI()
    plugin.attach_router(app)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime"
    ) as client:
        response = await client.get("/kserve/lora/live")

    assert response.status_code == 503
