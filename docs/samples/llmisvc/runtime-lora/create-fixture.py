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

"""Create deterministic, small real model weights for runtime LoRA protocol testing."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def main():
    """Write a tiny base model and two nonzero adapters without contacting a model registry."""
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)

    base = args.directory / "base"
    vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2}
    vocab.update({f"word{i}": i + 3 for i in range(125)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
    )
    tokenizer.save_pretrained(base)

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).save_pretrained(base)
    digests = []

    for revision in (1, 2):
        torch.manual_seed(revision)
        directory = args.directory / "source" / "demo-owner" / f"revision-{revision}"
        directory.mkdir(parents=True, exist_ok=True)
        adapter_config = {
            "base_model_name_or_path": "kserve/tiny-lora-fixture",
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": 8,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": ["q_proj", "v_proj"],
        }
        (directory / "adapter_config.json").write_text(json.dumps(adapter_config))
        weights = {}

        for layer in range(2):
            for projection in ("q_proj", "v_proj"):
                prefix = f"base_model.model.model.layers.{layer}.self_attn.{projection}"
                weights[prefix + ".lora_A.weight"] = torch.randn(8, 128) * 0.2
                weights[prefix + ".lora_B.weight"] = torch.randn(128, 8) * 0.2

        save_file(weights, directory / "adapter_model.safetensors")
        digest = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "kserve_runtime_lora.manifest",
                str(directory),
                "--base-model",
                "hf://kserve/tiny-lora-fixture",
            ],
            text=True,
        ).strip()
        directory.rename(directory.parent / digest[7:])
        digests.append(digest)

    (args.directory / "digests.json").write_text(json.dumps(digests))
    (args.directory / "token").write_text("local-cpu-demo-credential-0000000000000000")


if __name__ == "__main__":
    main()
