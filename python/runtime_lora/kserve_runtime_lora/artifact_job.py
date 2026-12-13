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

"""Publish downloaded artifacts or remove a deleted service's owned storage directory."""

import argparse
import re
import shutil
from pathlib import Path

from .artifacts import publish


def main():
    """Validate Job arguments before accessing an explicitly owned PVC directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["publish", "cleanup"])
    parser.add_argument("--owner", required=True)
    parser.add_argument("--digest")
    parser.add_argument("--base-model")
    parser.add_argument("--max-rank", type=int)
    parser.add_argument("--max-bytes", type=int)
    args = parser.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", args.owner):
        raise ValueError("invalid service UID")

    directory = Path("/mnt/kserve-lora-source") / args.owner

    if args.action == "cleanup":
        if directory.is_symlink():
            raise ValueError("owned directory cannot be a symlink")

        if directory.exists():
            shutil.rmtree(directory)

        return

    if (
        not args.digest
        or not args.base_model
        or not args.max_rank
        or not args.max_bytes
    ):
        parser.error("publish requires digest, base model, rank and size limits")

    if not re.fullmatch(r"sha256:[a-f0-9]{64}", args.digest):
        raise ValueError("invalid artifact digest")

    # One controller-owned Job imports each digest, including its retry attempts.
    # Earlier attempts must not leave copies that permanently exhaust the PVC.
    for staging in directory.glob(".staging-" + args.digest[7:] + "-*"):
        if staging.is_symlink():
            staging.unlink()
        else:
            shutil.rmtree(staging)

    publish(
        "/mnt/models",
        directory,
        args.digest,
        args.base_model,
        args.max_rank,
        args.max_bytes,
        repair=True,
    )
    download = directory / ".downloads" / args.digest.removeprefix("sha256:")

    if download.exists():
        shutil.rmtree(download)


if __name__ == "__main__":
    main()
