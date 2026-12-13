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

"""Create an explicit digest-pinned manifest for a prepared LoRA artifact directory."""

import argparse
import hashlib
import json
from pathlib import Path

from .artifacts import (
    MANIFEST,
    open_regular,
    read_manifest,
    verify_config,
    verify_files,
)


def main():
    """Write a deterministic manifest and print the digest to put in the KServe CRD."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--base-model", required=True)
    args = parser.parse_args()
    config = json.loads((args.directory / "adapter_config.json").read_bytes())
    rank = max([config["r"]] + list(config.get("rank_pattern", {}).values()))
    entries = []

    for path in sorted(args.directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("artifact cannot contain symlinks")

        if not path.is_file() or path.name == MANIFEST:
            continue

        name = path.relative_to(args.directory).as_posix()
        checksum = hashlib.sha256()
        size = 0

        with open_regular(args.directory, name) as stream:
            while chunk := stream.read(1024 * 1024):
                checksum.update(chunk)
                size += len(chunk)

        entries.append({"path": name, "size": size, "sha256": checksum.hexdigest()})

    manifest = {
        "version": 1,
        "base_model": args.base_model,
        "rank": rank,
        "files": entries,
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    (args.directory / MANIFEST).write_bytes(raw)
    _, verified = read_manifest(
        args.directory,
        digest,
        args.base_model,
        rank,
        sum(entry["size"] for entry in entries),
    )
    verify_files(args.directory, verified)
    verify_config(args.directory, verified)

    print(digest)


if __name__ == "__main__":
    main()
