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

"""Serialize fenced adapter updates and drain the engine before releasing weights."""

import asyncio
import copy
import hashlib
import re
import shutil
import uuid
from pathlib import Path

from .artifacts import publish


class Conflict(ValueError):
    """Reject a stale management operation or mismatched runtime incarnation."""


class Lifecycle:
    """Own one API process and its coupled engine for the lifetime of a runtime incarnation."""

    def __init__(
        self,
        engine,
        models,
        owner,
        pod_uid,
        base_model,
        source,
        cache,
        max_rank,
        max_bytes,
        timeout,
    ):
        """Initialize a closed runtime that serves only after its first authenticated activation."""
        self.engine = engine
        self.models = models
        self.owner = owner
        self.pod_uid = pod_uid
        self.base_model = base_model
        self.source = Path(source)
        self.cache = Path(cache)
        self.max_rank = max_rank
        self.max_bytes = max_bytes
        self.timeout = timeout
        self.epoch = str(uuid.uuid4())
        self.sequence = 0
        self.desired_hash = ""
        self.active_hash = ""
        self.prepared_hash = ""
        self.managed = {}
        self.aliases = {}
        self.pending = {}
        self.accepting = False
        self.healthy = True
        self.requests = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.lock = asyncio.Lock()

    def snapshot(self):
        """Return observable protocol state without credentials or filesystem paths."""
        return {
            "modelIDs": sorted(self.models.lora_requests),
            "owner": self.owner,
            "podUID": self.pod_uid,
            "epoch": self.epoch,
            "sequence": self.sequence,
            "desiredHash": self.desired_hash,
            "preparedHash": self.prepared_hash,
            "activeHash": self.active_hash,
            "healthy": self.healthy,
            "accepting": self.accepting,
        }

    def check(self, request):
        """Fence requests to this service, pod, process and monotonically increasing intent."""
        if (
            request["owner"] != self.owner
            or request["podUID"] != self.pod_uid
            or request["epoch"] != self.epoch
        ):
            raise Conflict("runtime incarnation changed")

        if not self.healthy:
            raise Conflict("runtime requires restart")

        sequence = request["sequence"]

        if sequence < self.sequence or (
            sequence == self.sequence and request["desiredHash"] != self.desired_hash
        ):
            raise Conflict("stale or conflicting adapter intent")

        if sequence > self.sequence:
            self.sequence = sequence
            self.desired_hash = request["desiredHash"]
            self.prepared_hash = ""
            self.pending = {}

    async def prepare(self, request):
        """Verify, load and probe a replacement set while keeping current public aliases intact."""
        async with self.lock:
            self.check(request)

            if self.prepared_hash == self.desired_hash:
                return self.snapshot()

            self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            active_ids = {lora.lora_int_id for lora in self.aliases.values()}

            for key, lora in list(self.managed.items()):
                if lora.lora_int_id not in active_ids:
                    await self.engine.remove_lora(lora.lora_int_id)
                    del self.managed[key]

            retained_paths = {Path(lora.path).name for lora in self.aliases.values()}
            retained_paths.update(
                adapter["digest"].removeprefix("sha256:")
                for adapter in request["adapters"]
            )

            if self.cache.exists():
                for directory in self.cache.iterdir():
                    if directory.name not in retained_paths:
                        shutil.rmtree(directory)

            pending = {}

            for adapter in request["adapters"]:
                alias = adapter["name"]

                if not re.fullmatch(
                    r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", alias
                ) or alias.startswith("kserve-internal-"):
                    raise ValueError("invalid adapter alias")

                if alias in pending or self.models.is_base_model(alias):
                    raise ValueError("duplicate or reserved adapter alias")

                digest = adapter["digest"]
                path = await asyncio.to_thread(
                    publish,
                    self.source / self.owner / digest.removeprefix("sha256:"),
                    self.cache,
                    digest,
                    self.base_model,
                    self.max_rank,
                    self.max_bytes,
                )
                key = (
                    "kserve-internal-"
                    + hashlib.sha256((alias + "\0" + digest).encode()).hexdigest()
                )

                if key not in self.managed:
                    self.managed[key] = self.make_request(key, path)

                lora = self.managed[key]
                await self.engine.add_lora(lora)
                await self.probe(lora)
                pending[alias] = lora

            self.pending = pending
            self.prepared_hash = self.desired_hash

            return self.snapshot()

    def make_request(self, name, path):
        """Allocate an immutable runtime adapter identity before loading can have side effects."""
        from vllm.lora.request import LoRARequest

        return LoRARequest(name, self.models.lora_id_counter.inc(1), str(path))

    async def probe(self, lora):
        """Require a complete one-token engine generation using the staged adapter."""
        from vllm import SamplingParams

        produced = False
        request_id = "kserve-lora-probe-" + str(uuid.uuid4())

        try:
            async for output in self.engine.generate(
                {"prompt_token_ids": [1]},
                SamplingParams(max_tokens=1, temperature=0),
                request_id,
                lora_request=lora,
            ):
                produced = produced or any(
                    choice.token_ids for choice in output.outputs
                )
        finally:
            await self.engine.abort(request_id)

        if not produced:
            raise ValueError("adapter probe produced no tokens")

    async def activate(self, request):
        """Close admissions, drain frontend and engine work, publish aliases, then reclaim retired weights."""
        async with self.lock:
            self.check(request)

            if self.active_hash == self.desired_hash and self.accepting:
                return self.snapshot()

            if self.prepared_hash != self.desired_hash:
                raise Conflict("adapter intent has not been prepared")

            self.accepting = False

            try:
                async with asyncio.timeout(self.timeout):
                    await self.idle.wait()
                    await self.engine.pause_generation(mode="wait", clear_cache=False)

                    aliases = {}

                    for name, lora in self.pending.items():
                        public = copy.copy(lora)
                        public.lora_name = name
                        aliases[name] = public

                        qualified = copy.copy(lora)
                        qualified.lora_name = (
                            "publishers/" + request["namespace"] + "/models/" + name
                        )
                        aliases[qualified.lora_name] = qualified

                    self.models.lora_requests = aliases
                    self.aliases = self.pending.copy()
                    retained = {lora.lora_int_id for lora in self.aliases.values()}

                    for key, lora in list(self.managed.items()):
                        if lora.lora_int_id not in retained:
                            await self.engine.remove_lora(lora.lora_int_id)
                            del self.managed[key]

                    await self.engine.resume_generation()
                    self.active_hash = self.desired_hash
                    self.accepting = True

                    retained_paths = {
                        Path(lora.path).name for lora in self.aliases.values()
                    }

                    for directory in self.cache.iterdir():
                        if directory.name not in retained_paths:
                            shutil.rmtree(directory)
            except BaseException:
                # A failed or cancelled engine operation has an ambiguous outcome.
                # Only a coupled API/engine restart may reopen admissions.
                self.healthy = False
                raise

            return self.snapshot()

    def enter(self):
        """Admit a frontend request atomically with respect to the transition gate."""
        if not self.accepting or not self.healthy:
            return False

        self.requests += 1
        self.idle.clear()

        return True

    def leave(self):
        """Release a frontend request only after its complete ASGI invocation ends."""
        self.requests -= 1

        if self.requests == 0:
            self.idle.set()
