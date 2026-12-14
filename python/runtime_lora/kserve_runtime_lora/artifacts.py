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

"""Verify complete adapter manifests and publish private, immutable copies."""

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath

MANIFEST = "kserve-lora-manifest.json"
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_FILES = 1024
DIGEST = re.compile(r"sha256:[a-f0-9]{64}\Z")


def unique_object(pairs):
    """Reject duplicate JSON keys instead of silently trusting the last value."""
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate manifest key")

        result[key] = value

    return result


def relative_path(value):
    """Accept only canonical, nonempty POSIX relative file paths."""
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("invalid artifact path")

    path = PurePosixPath(value)

    if (
        path.is_absolute()
        or str(path) != value
        or any(part in (".", "..") for part in value.split("/"))
    ):
        raise ValueError("noncanonical artifact path")

    return path


def open_regular(root, name):
    """Open a regular file without following symlinks in any path component."""
    parts = relative_path(name).parts
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    try:
        for part in parts[:-1]:
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            os.close(directory)
            directory = child

        descriptor = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )

        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise ValueError("artifact must contain regular files")

        return os.fdopen(descriptor, "rb")
    finally:
        os.close(directory)


def read_manifest(source, digest, base_model, max_rank, max_bytes):
    """Authenticate the exact manifest bytes and validate their bounded schema."""
    if not DIGEST.fullmatch(digest):
        raise ValueError("invalid manifest digest")

    with open_regular(source, MANIFEST) as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)

    if len(raw) > MAX_MANIFEST_BYTES or hashlib.sha256(raw).hexdigest() != digest[7:]:
        raise ValueError("manifest integrity check failed")

    manifest = json.loads(raw, object_pairs_hook=unique_object)

    if not isinstance(manifest, dict) or set(manifest) != {
        "version",
        "base_model",
        "rank",
        "files",
    }:
        raise ValueError("invalid manifest schema")

    if manifest["version"] != 1 or manifest["base_model"] != base_model:
        raise ValueError("manifest version or base model mismatch")

    rank = manifest["rank"]

    if type(rank) is not int or not 1 <= rank <= max_rank:
        raise ValueError("adapter rank exceeds configured capacity")

    files = manifest["files"]

    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError("invalid manifest file count")

    seen = set()
    total = 0

    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise ValueError("invalid manifest file entry")

        name = str(relative_path(entry["path"]))

        if (
            name in seen
            or name == MANIFEST
            or not (name.endswith(".json") or name.endswith(".safetensors"))
        ):
            raise ValueError("duplicate or unsupported artifact file")

        if type(entry["size"]) is not int or entry["size"] < 0:
            raise ValueError("invalid artifact size")

        if not isinstance(entry["sha256"], str) or not re.fullmatch(
            r"[a-f0-9]{64}", entry["sha256"]
        ):
            raise ValueError("invalid file digest")

        total += entry["size"]
        seen.add(name)

    if (
        total > max_bytes
        or "adapter_config.json" not in seen
        or not any(name.endswith(".safetensors") for name in seen)
    ):
        raise ValueError("adapter is incomplete or exceeds its size limit")

    return raw, manifest


def verify_files(source, manifest, destination=None):
    """Hash every file, reject undeclared content, and optionally copy authenticated bytes."""
    expected = {entry["path"] for entry in manifest["files"]} | {MANIFEST}
    actual = set()

    for directory, directories, files in os.walk(source, followlinks=False):
        if any((Path(directory) / name).is_symlink() for name in directories):
            raise ValueError("symlinked artifact directory")

        for name in files:
            actual.add((Path(directory) / name).relative_to(source).as_posix())

            if len(actual) > MAX_FILES + 1:
                raise ValueError("too many artifact files")

    if actual != expected:
        raise ValueError("artifact contains missing or undeclared files")

    for entry in manifest["files"]:
        target = None
        checksum = hashlib.sha256()
        size = 0

        if destination is not None:
            path = destination / entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            target = path.open("xb")

        try:
            with open_regular(source, entry["path"]) as stream:
                if os.fstat(stream.fileno()).st_size != entry["size"]:
                    raise ValueError("artifact size mismatch")

                while chunk := stream.read(min(1024 * 1024, entry["size"] - size + 1)):
                    size += len(chunk)

                    if size > entry["size"]:
                        raise ValueError("artifact grew during verification")

                    checksum.update(chunk)

                    if target is not None:
                        target.write(chunk)

            if size != entry["size"] or checksum.hexdigest() != entry["sha256"]:
                raise ValueError("artifact integrity check failed")

            if target is not None:
                target.flush()
                os.fsync(target.fileno())
        finally:
            if target is not None:
                target.close()


def verify_config(source, manifest):
    """Check the authenticated PEFT configuration against the declared model and rank."""
    with open_regular(source, "adapter_config.json") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)

    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("adapter configuration is too large")

    config = json.loads(raw, object_pairs_hook=unique_object)
    ranks = [config.get("r")] + list(config.get("rank_pattern", {}).values())

    if config.get("peft_type") != "LORA" or any(
        type(rank) is not int or rank < 1 for rank in ranks
    ):
        raise ValueError("invalid LoRA configuration")

    if max(ranks) != manifest["rank"] or config.get(
        "base_model_name_or_path"
    ) != manifest["base_model"].removeprefix("hf://"):
        raise ValueError("adapter configuration disagrees with authenticated manifest")


def sync_directory(directory):
    """Persist directory entries before acknowledging an artifact publication."""
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)

    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(source, cache, digest, base_model, max_rank, max_bytes, repair=False):
    """Copy verified bytes into a digest directory and atomically publish only complete adapters."""
    source, cache = Path(source), Path(cache)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)

    if cache.is_symlink() or not DIGEST.fullmatch(digest):
        raise ValueError("invalid cache or digest")

    final = cache / digest[7:]

    if final.exists() or final.is_symlink():
        try:
            _, manifest = read_manifest(final, digest, base_model, max_rank, max_bytes)
            verify_files(final, manifest)
            verify_config(final, manifest)

            return final
        except (ValueError, OSError):
            if not repair:
                raise

            if final.is_symlink():
                final.unlink()
            else:
                shutil.rmtree(final)

    raw, manifest = read_manifest(source, digest, base_model, max_rank, max_bytes)
    staging = Path(tempfile.mkdtemp(prefix=".staging-" + digest[7:] + "-", dir=cache))

    try:
        verify_files(source, manifest, staging)
        with (staging / MANIFEST).open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        verify_config(staging, manifest)

        for path in staging.rglob("*"):
            if path.is_file():
                path.chmod(0o400)

        for directory in staging.rglob("*"):
            if directory.is_dir():
                sync_directory(directory)

        sync_directory(staging)

        try:
            os.rename(staging, final)
        except FileExistsError:
            _, existing = read_manifest(final, digest, base_model, max_rank, max_bytes)
            verify_files(final, existing)
            verify_config(final, existing)

        sync_directory(cache)

        return final
    finally:
        if staging.exists():
            shutil.rmtree(staging)
