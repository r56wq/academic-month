"""Self evaluation for base and LoRA-adapted Gemma SVG generators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from student_kit.common import prompt_text, read_jsonl, render_prompt
from student_kit.reward import extract_svg, score_svg


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this deep-learning run; CPU fallback is disabled.")
    return torch.device("cuda")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_model(base_model: str, adapter: str | None = None) -> tuple[Any, Any, torch.device]:
    device = require_cuda()
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, trust_remote_code=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return model, tokenizer, device


class StopOnSvgClose(StoppingCriteria):
    def __init__(self, tokenizer: Any, prompt_len: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        start = max(self.prompt_len, input_ids.shape[1] - 24)
        tail = self.tokenizer.decode(input_ids[0, start:], skip_special_tokens=False)
        return "</svg>" in tail.lower()


@torch.no_grad()
def generate_one(model: Any, tokenizer: Any, device: torch.device, prompt: str, gen_cfg: dict[str, Any]) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = inputs["input_ids"].shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=int(gen_cfg["max_new_tokens"]),
        do_sample=bool(gen_cfg["do_sample"]),
        temperature=float(gen_cfg["temperature"]),
        top_p=float(gen_cfg["top_p"]),
        repetition_penalty=float(gen_cfg["repetition_penalty"]),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        stopping_criteria=StoppingCriteriaList([StopOnSvgClose(tokenizer, prompt_len)]),
    )
    new_tokens = outputs[0, prompt_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=False)
    text = text.split("<end_of_turn>", 1)[0]
    if tokenizer.eos_token:
        text = text.split(tokenizer.eos_token, 1)[0]
    return text.strip()


def evaluate_model(
    name: str,
    base_model: str,
    rows: list[dict[str, Any]],
    gen_cfg: dict[str, Any],
    adapter: str | None,
    examples_dir: Path,
) -> dict[str, Any]:
    model, tokenizer, device = load_model(base_model, adapter)
    items: list[dict[str, Any]] = []
    examples_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(tqdm(rows, desc=f"generate {name}")):
        rendered = render_prompt(row)
        generated = generate_one(model, tokenizer, device, rendered, gen_cfg)
        svg = extract_svg(generated)
        reward = score_svg(generated, prompt_text(row))
        suffix = "svg" if svg.startswith("<svg") and svg.endswith("</svg>") else "txt"
        (examples_dir / f"{idx:02d}_{name}.{suffix}").write_text(svg or generated, encoding="utf-8")
        items.append(
            {
                "index": idx,
                "prompt": prompt_text(row),
                "generation": generated,
                "extracted_svg": svg,
                "reward": reward,
            }
        )

    del model
    torch.cuda.empty_cache()

    scalar_keys = ["total", "validity", "safety", "geometry", "palette", "prompt", "anti_degenerate"]
    summary = {
        key: sum(float(item["reward"][key]) for item in items) / max(1, len(items)) for key in scalar_keys
    }
    summary["count"] = len(items)
    return {"name": name, "summary": summary, "items": items}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_config.yaml")
    parser.add_argument("--output", default="results.json")
    parser.add_argument("--examples-dir", default="examples")
    parser.add_argument("--models", choices=["both", "base", "finetuned"], default="both")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    rows = read_jsonl(cfg["valid_path"])
    gen_cfg = cfg["generation"]
    examples_dir = Path(args.examples_dir)

    base = None
    finetuned = None
    if args.models in {"both", "base"}:
        base = evaluate_model("base", cfg["base_model"], rows, gen_cfg, None, examples_dir)
    if args.models in {"both", "finetuned"}:
        finetuned = evaluate_model("finetuned", cfg["base_model"], rows, gen_cfg, cfg["output_dir"], examples_dir)
    delta = {}
    if base is not None and finetuned is not None:
        delta = {
            key: finetuned["summary"][key] - base["summary"][key]
            for key in finetuned["summary"]
            if key != "count"
        }
    result = {
        "base_model_id": cfg["base_model_id"],
        "valid_path": cfg["valid_path"],
        "generation_config": gen_cfg,
        "base": base,
        "finetuned": finetuned,
        "delta": delta,
    }
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    printable = {"delta": delta}
    if base is not None:
        printable["base"] = base["summary"]
    if finetuned is not None:
        printable["finetuned"] = finetuned["summary"]
    print(json.dumps(printable, indent=2), flush=True)


if __name__ == "__main__":
    main()
