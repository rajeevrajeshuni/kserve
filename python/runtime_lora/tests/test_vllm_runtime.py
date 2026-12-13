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

"""Opt-in acceptance test against the real, isolated runtime described in the sample."""

import hashlib
import json
import os
import time
from pathlib import Path

import httpx
import pytest


@pytest.mark.skipif(
    not os.getenv("KSERVE_LORA_TEST_URL"),
    reason="requires the real vLLM sample runtime",
)
def test_real_runtime_lifecycle():
    """Verify real inference changes, rollback, stale fencing and removal through HTTP."""
    directory = Path(os.environ["KSERVE_LORA_TEST_FIXTURE"])
    first, second = json.loads((directory / "digests.json").read_text())
    headers = {"x-kserve-lora-token": (directory / "token").read_text()}

    with httpx.Client(
        base_url=os.environ["KSERVE_LORA_TEST_URL"], headers=headers, timeout=60
    ) as client:
        state = client.get("/kserve/lora/state").raise_for_status().json()
        initial_sequence = state["sequence"]
        operation = {
            "owner": state["owner"],
            "podUID": state["podUID"],
            "epoch": state["epoch"],
            "namespace": "demo",
        }
        outputs = []

        for offset, digest in enumerate((None, first, second, first, None), start=1):
            operation.update(
                sequence=initial_sequence + offset,
                desiredHash=hashlib.sha256(
                    f"revision-{initial_sequence + offset}".encode()
                ).hexdigest(),
                adapters=[]
                if digest is None
                else [
                    {"name": "adapter", "digest": digest, "uri": "pvc://demo/fixture"}
                ],
            )

            for action, observed in (
                ("prepare", "preparedHash"),
                ("activate", "activeHash"),
            ):
                response = client.post(f"/kserve/lora/{action}", json=operation)
                assert response.status_code == 202, response.text
                deadline = time.monotonic() + 60

                while True:
                    state = client.get("/kserve/lora/state").raise_for_status().json()
                    assert state["healthy"], state
                    assert not state.get("error"), state

                    if (
                        state[observed] == operation["desiredHash"]
                        and not state["busy"]
                    ):
                        break

                    assert time.monotonic() < deadline, state
                    time.sleep(0.1)

            response = client.post(
                "/v1/completions",
                json={
                    "model": "adapter",
                    "prompt": "word1 word2",
                    "max_tokens": 8,
                    "temperature": 0,
                    "logprobs": 5,
                },
            )

            if digest is None:
                assert response.status_code == 404, response.text
                assert state["modelIDs"] == []
                response = client.post(
                    "/v1/completions",
                    json={
                        "model": "publishers/demo/models/adapter",
                        "prompt": "word1",
                        "max_tokens": 1,
                    },
                )
                assert response.status_code == 404, response.text
            else:
                response.raise_for_status()
                outputs.append(response.json()["choices"][0]["logprobs"])
                qualified = "publishers/demo/models/adapter"
                assert state["modelIDs"] == ["adapter", qualified]
                models = client.get("/v1/models").raise_for_status().json()
                assert {model["id"] for model in models["data"]} == {
                    "base",
                    "adapter",
                    qualified,
                }
                response = client.post(
                    "/v1/completions",
                    json={
                        "model": qualified,
                        "prompt": "word1 word2",
                        "max_tokens": 8,
                        "temperature": 0,
                        "logprobs": 5,
                    },
                )
                response.raise_for_status()
                assert response.json()["choices"][0]["logprobs"] == outputs[-1]
                replay = client.post("/kserve/lora/activate", json=operation)
                assert replay.status_code == 202, replay.text

            assert client.get("/kserve/lora/ready").status_code == 200

        assert outputs[0] != outputs[1], (
            "the adapter replacement did not affect inference"
        )
        assert outputs[0] == outputs[2], (
            "rollback did not restore the original inference"
        )

        stale = dict(operation, sequence=initial_sequence + 1)
        assert client.post("/kserve/lora/prepare", json=stale).status_code == 409

        response = client.post(
            "/v1/completions",
            json={"model": "base", "prompt": "word1", "max_tokens": 1},
        )
        response.raise_for_status()
        assert client.post("/v1/load_lora_adapter", json={}).status_code == 404
