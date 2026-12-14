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

import hashlib
import json
from pathlib import Path

import pytest

from kserve_runtime_lora.artifacts import publish


def make_artifact(root: Path) -> str:
    """Create a digest-pinned adapter fixture with configuration and weights."""
    root.mkdir()
    config = {"peft_type": "LORA", "r": 8, "base_model_name_or_path": "test/base"}
    (root / "adapter_config.json").write_text(json.dumps(config))
    (root / "adapter_model.safetensors").write_bytes(b"test weights")
    files = [
        {
            "path": path.name,
            "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(root.iterdir())
    ]
    manifest = json.dumps(
        {"version": 1, "base_model": "hf://test/base", "rank": 8, "files": files},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    (root / "kserve-lora-manifest.json").write_bytes(manifest)

    return "sha256:" + hashlib.sha256(manifest).hexdigest()


def test_verified_copy_is_independent_and_revalidated(tmp_path):
    """Published bytes survive source mutation and corrupt cached copies are rejected."""
    source = tmp_path / "source"
    digest = make_artifact(source)
    cache = tmp_path / "cache"

    result = publish(source, cache, digest, "hf://test/base", 16, 1024)
    (source / "adapter_model.safetensors").write_bytes(b"changed")

    assert (result / "adapter_model.safetensors").read_bytes() == b"test weights"
    assert publish(source, cache, digest, "hf://test/base", 16, 1024) == result

    (result / "adapter_model.safetensors").chmod(0o600)
    (result / "adapter_model.safetensors").write_bytes(b"corrupt")

    with pytest.raises(ValueError):
        publish(source, cache, digest, "hf://test/base", 16, 1024)


@pytest.mark.parametrize(
    "failure", ["digest", "weights", "base", "rank", "size", "extra", "symlink"]
)
def test_invalid_artifact_is_never_published(tmp_path, failure):
    """Integrity, compatibility and filesystem failures leave no published artifact."""
    source = tmp_path / "source"
    digest = make_artifact(source)
    base, rank, size = "hf://test/base", 16, 1024

    if failure == "digest":
        digest = "sha256:" + "0" * 64
    elif failure == "weights":
        (source / "adapter_model.safetensors").write_bytes(b"tampered")
    elif failure == "base":
        base = "hf://other/base"
    elif failure == "rank":
        rank = 4
    elif failure == "size":
        size = 1
    elif failure == "extra":
        (source / "unverified.bin").write_bytes(b"unverified")
    elif failure == "symlink":
        (source / "adapter_model.safetensors").unlink()
        (source / "adapter_model.safetensors").symlink_to(
            source / "adapter_config.json"
        )

    with pytest.raises((ValueError, OSError)):
        publish(source, tmp_path / "cache", digest, base, rank, size)

    assert not (tmp_path / "cache" / digest.removeprefix("sha256:")).exists()


@pytest.mark.parametrize(
    "path", ["../escape", "/absolute", "a/../escape", "a\\escape", "a//b", ".", ""]
)
def test_manifest_paths_cannot_escape(tmp_path, path):
    """Even a trusted manifest cannot request traversal or ambiguous filenames."""
    source = tmp_path / "source"
    make_artifact(source)
    manifest_path = source / "kserve-lora-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"][0]["path"] = path
    data = json.dumps(manifest).encode()
    manifest_path.write_bytes(data)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()

    with pytest.raises(ValueError):
        publish(source, tmp_path / "cache", digest, "hf://test/base", 16, 1024)


def test_import_repairs_incomplete_published_directory(tmp_path):
    """A retried import can repair a partial PVC directory left by a storage crash."""
    source = tmp_path / "source"
    digest = make_artifact(source)
    cache = tmp_path / "cache"
    incomplete = cache / digest[7:]
    incomplete.mkdir(parents=True)
    (incomplete / "adapter_model.safetensors").write_bytes(b"partial")

    result = publish(source, cache, digest, "hf://test/base", 16, 1024, repair=True)

    assert result == incomplete
    assert (result / "adapter_model.safetensors").read_bytes() == b"test weights"
    assert publish(source, cache, digest, "hf://test/base", 16, 1024) == result
