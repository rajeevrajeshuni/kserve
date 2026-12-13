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
from types import SimpleNamespace

import pytest

from kserve_runtime_lora.lifecycle import Conflict, Lifecycle
from test_artifacts import make_artifact


class Engine:
    """Record engine effects and permit failures at safety boundaries."""

    def __init__(self):
        """Create an empty engine with successful operations by default."""
        self.loaded = set()
        self.effects = []
        self.fail_pause = False

    async def check_health(self):
        """Report health for the normal fake engine."""
        return None

    async def add_lora(self, lora):
        """Idempotently add a known adapter identity."""
        self.loaded.add(lora.lora_int_id)

    async def pause_generation(self, **kwargs):
        """Record drain or simulate an ambiguous drain failure."""
        self.effects.append("pause")

        if self.fail_pause:
            raise RuntimeError("lost acknowledgement")

    async def resume_generation(self):
        """Record resumption after a completed transition."""
        self.effects.append("resume")

    async def remove_lora(self, identity):
        """Record removal so tests can assert drain ordering."""
        self.effects.append("remove")
        self.loaded.discard(identity)

    async def list_loras(self):
        """Observe residual engine registrations after an API process restart."""
        return self.loaded.copy()

    async def reset_prefix_cache(self):
        """Record cache invalidation before reused runtime IDs can serve requests."""
        self.effects.append("reset-prefix-cache")


class Runtime(Lifecycle):
    """Exercise the lifecycle without importing vLLM modules."""

    def make_request(self, name, path):
        """Allocate a fake LoRARequest with a unique stable ID."""
        return SimpleNamespace(
            lora_name=name, lora_int_id=len(self.managed) + 1, path=path
        )

    async def probe(self, lora):
        """Require that the simulated engine received the prepared weights."""
        assert lora.lora_int_id in self.engine.loaded


def runtime(tmp_path):
    """Construct a runtime and its first authenticated desired revision."""
    source = tmp_path / "source"
    source.mkdir()
    owner = source / "owner"
    owner.mkdir()
    digest = make_artifact(owner / "staging")
    (owner / "staging").rename(owner / digest[7:])
    models = SimpleNamespace(
        lora_requests={}, is_base_model=lambda name: name == "base"
    )
    state = Runtime(
        Engine(),
        models,
        "owner",
        "pod",
        "hf://test/base",
        source,
        tmp_path / "cache",
        16,
        1024,
        1,
    )
    request = {
        "owner": "owner",
        "podUID": "pod",
        "epoch": state.epoch,
        "namespace": "test",
        "sequence": 1,
        "desiredHash": "first",
        "adapters": [{"name": "adapter", "digest": digest}],
    }

    return state, request


@pytest.mark.asyncio
async def test_replay_removal_and_stale_operations(tmp_path):
    """Lost acknowledgements replay safely and a newer removal fences stale activations."""
    state, request = runtime(tmp_path)
    await state.prepare(request)
    assert not state.accepting

    await state.activate(request)
    await state.activate(request)
    assert state.active_hash == "first"
    assert set(state.models.lora_requests) == {
        "adapter",
        "publishers/test/models/adapter",
    }
    assert (
        state.models.lora_requests["adapter"].lora_int_id
        == state.models.lora_requests["publishers/test/models/adapter"].lora_int_id
    )
    assert len(state.engine.loaded) == 1
    assert state.snapshot()["modelIDs"] == ["adapter", "publishers/test/models/adapter"]

    removal = dict(request, sequence=2, desiredHash="removed", adapters=[])
    await state.prepare(removal)
    assert "adapter" in state.models.lora_requests

    await state.activate(removal)
    assert state.models.lora_requests == {}
    assert state.engine.loaded == set()
    assert state.engine.effects == ["pause", "resume", "pause", "remove", "resume"]

    with pytest.raises(Conflict):
        await state.activate(request)


@pytest.mark.asyncio
async def test_drain_waits_for_frontend_and_rejects_new_requests(tmp_path):
    """No adapter is removed while an admitted streaming frontend is still alive."""
    state, request = runtime(tmp_path)
    await state.prepare(request)
    await state.activate(request)
    assert state.enter()
    removal = dict(request, sequence=2, desiredHash="removed", adapters=[])
    await state.prepare(removal)

    task = asyncio.create_task(state.activate(removal))
    await asyncio.sleep(0)
    assert not task.done()
    assert not state.enter()
    assert "remove" not in state.engine.effects

    state.leave()
    await task
    assert state.accepting
    assert state.engine.loaded == set()


@pytest.mark.asyncio
async def test_ambiguous_drain_requires_restart_without_unload(tmp_path):
    """An uncertain engine outcome closes admissions and preserves potentially active weights."""
    state, request = runtime(tmp_path)
    await state.prepare(request)
    await state.activate(request)
    removal = dict(request, sequence=2, desiredHash="removed", adapters=[])
    await state.prepare(removal)
    state.engine.fail_pause = True

    with pytest.raises(RuntimeError):
        await state.activate(removal)

    assert not state.healthy
    assert not state.enter()
    assert "remove" not in state.engine.effects

    with pytest.raises(Conflict):
        await state.activate(removal)


@pytest.mark.asyncio
async def test_restart_rejects_old_epoch(tmp_path):
    """A replacement API process cannot accept a previous incarnation's management call."""
    state, request = runtime(tmp_path)
    request["epoch"] = "previous-process"

    with pytest.raises(Conflict):
        await state.prepare(request)

    assert state.engine.loaded == set()


@pytest.mark.asyncio
async def test_initial_empty_revision_admits_base_model(tmp_path):
    """A newly started service can activate with no adapters and no preexisting cache."""
    state, operation = runtime(tmp_path)
    operation["adapters"] = []

    await state.prepare(operation)
    await state.activate(operation)

    assert state.accepting
    assert state.active_hash == operation["desiredHash"]
    assert not state.engine.loaded
