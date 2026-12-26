#!/usr/bin/env python3
"""A published LoRA adapter per family, merged by bfi at load, against the same adapter merged into
the Hugging Face weights before llama.cpp's converter made the GGUF: what LORA_ARCHITECTURES
(crates/bfi-models/src/lora/names.rs) needs before a family is added.

    python scripts/lora-check.py --llama-cpp <checkout> --bfi <examples/lora_parity> --dir <work> <family>...

The merge here is PEFT's own rule, W + lora_alpha / r * B @ A, on the checkpoint's tensors in f32,
under the names they have there: no bfi code takes part in it.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

# family: base and adapter, each with its revision. `layers` cuts the model to its first ones.
FAMILIES = {
    "qwen3": {
        "base": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
        "adapter": ("phh/Qwen3-0.6B-TLDR-Lora", "0f39534202828516c2645f1aeb8c5e9e9a0f6801"),
    },
    "llama": {
        "base": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
        "adapter": ("Miladsaeedi70/smollm2-135m-scientific-sft-lora", "c344de0f75239d4de9341f7d38a580cdd8b10d25"),
    },
    "gemma3": {
        "base": ("unsloth/gemma-3-270m-it", "23cf460f6bb16954176b3ddcc8d4f250501458a9"),
        "adapter": ("mehrantsi/ecoai-memory-tags-gemma3-270m", "5c3cb94f53a2b5fc00da9e60160edbc1c4495fd2"),
    },
    "phi3": {
        "base": ("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e"),
        "adapter": ("zhhan/adapter-Phi-3-mini-4k-instruct_code_writing", "fdabd0c9eaaa3bf6ce180f15f76adf62e1d57166"),
        "layers": 4,
    },
    "qwen35": {
        "base": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
        "adapter": ("G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA", "c21814ee88160487219685db10392d2f6f8f0808"),
        "convert": ["--no-mtp"],
    },
}
PROMPT = "The sea is home to many animals. Three of them, and one thing about each:"
ADAPTER_CONFIG, ADAPTER_WEIGHTS = "adapter_config.json", "adapter_model.safetensors"


def tensors(folder):
    """Every tensor of the safetensors files in `folder`, as f32."""
    for path in sorted(folder.glob("*.safetensors*")):
        if path.suffix == ".json":
            continue
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                yield name, f.get_tensor(name).to(torch.float32)


def beyond(name, layers):
    """Whether a tensor belongs to a layer after the first `layers`."""
    parts = name.split(".")
    return layers is not None and "layers" in parts and int(parts[parts.index("layers") + 1]) >= layers


def deltas(folder, names):
    """The adapter's change to each checkpoint tensor it targets."""
    config = json.loads((folder / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    plain = not (config.get("use_dora") or config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern"))
    assert plain and not config.get("fan_in_fan_out"), "an adapter this rule does not cover"
    halves = dict(tensors(folder))
    out = {}
    for key in [k for k in halves if k.endswith(".lora_A.weight")]:
        module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        # A text-only checkpoint's names in one that has a vision part too.
        spelled = [f"{module}.weight", f"{module.replace('model.', 'model.language_model.', 1)}.weight"]
        target = next(name for name in spelled if name in names)
        b = halves[key.replace(".lora_A.", ".lora_B.")]
        out[target] = config["lora_alpha"] / config["r"] * (b @ halves[key])
    assert 2 * len(out) == len(halves), "an adapter tensor that is no lora_A or lora_B"
    return out


def write_checkpoint(source, folder, weights, layers):
    """`source` with other weights: its config and tokenizer files beside `weights`."""
    folder.mkdir(parents=True)
    for path in source.iterdir():
        if path.is_file() and ".safetensors" not in path.name:
            shutil.copy(path, folder / path.name)
    if layers is not None:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config["num_hidden_layers"] = layers
        (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})


def check(family, args):
    spec = FAMILIES[family]
    layers = spec.get("layers")
    work = args.dir / family
    shutil.rmtree(work, ignore_errors=True)

    (repo, revision), (adapter_repo, adapter_revision) = spec["base"], spec["adapter"]
    source = Path(snapshot_download(repo, revision=revision, local_dir=work / "hf", ignore_patterns=["onnx/*", "runs/*", "*.bin", "*.py"]))
    published = Path(snapshot_download(adapter_repo, revision=adapter_revision, local_dir=work / "published", allow_patterns=[ADAPTER_CONFIG, ADAPTER_WEIGHTS]))
    adapter = work / "adapter"
    adapter.mkdir()
    shutil.copy(published / ADAPTER_CONFIG, adapter)
    with safe_open(str(published / ADAPTER_WEIGHTS), framework="pt") as f:
        # In the types they were published in, which bfi has to read.
        save_file({k: f.get_tensor(k) for k in f.keys() if not beyond(k, layers)}, adapter / ADAPTER_WEIGHTS)

    weights = {name: w for name, w in tensors(source) if not beyond(name, layers)}
    ggufs = {}
    changes = deltas(adapter, weights)
    for kind in ["base", "merged"]:
        if kind == "merged":
            for name, change in changes.items():
                assert change.shape == weights[name].shape, name
                weights[name] = weights[name] + change
        folder = work / kind
        write_checkpoint(source, folder, weights, layers)
        ggufs[kind] = work / f"{kind}.gguf"
        convert = [sys.executable, args.llama_cpp / "convert_hf_to_gguf.py", folder, "--outtype", "f32", "--outfile", ggufs[kind]]
        subprocess.run([str(a) for a in convert + spec.get("convert", [])], check=True)
        shutil.rmtree(folder)

    ids = Tokenizer.from_file(str(source / "tokenizer.json")).encode(PROMPT).ids
    shutil.rmtree(source)
    run = [args.bfi, ggufs["base"], adapter, ggufs["merged"], ",".join(map(str, ids))]
    code = subprocess.run([str(a) for a in run]).returncode
    shutil.rmtree(work)
    return code == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--bfi", type=Path, required=True)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("families", nargs="+", choices=list(FAMILIES))
    args = parser.parse_args()
    results = {}
    for family in args.families:
        print(f"\n== {family}: {FAMILIES[family]['adapter'][0]} on {FAMILIES[family]['base'][0]}", flush=True)
        results[family] = check(family, args)
    for family, ok in results.items():
        print(f"{'ok  ' if ok else 'FAIL'} {family}")
    sys.exit(0 if all(results.values()) else 1)


main()
