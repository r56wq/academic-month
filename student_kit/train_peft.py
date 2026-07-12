"""LoRA fine-tuning for Gemma 3 270M on prompt-to-SVG examples."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from student_kit.common import read_jsonl, render_prompt, target_svg


@dataclass
class TrainConfig:
    base_model: str
    base_model_id: str
    train_path: str
    valid_path: str
    output_dir: str
    seed: int
    max_length: int
    epochs: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    max_grad_norm: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    eval_steps: int
    logging_steps: int
    patience: int


def load_config(path: str | Path) -> TrainConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    allowed = {field.name for field in fields(TrainConfig)}
    return TrainConfig(**{key: value for key, value in data.items() if key in allowed})


class SvgDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int):
        self.features: list[dict[str, torch.Tensor]] = []
        eos = tokenizer.eos_token or "<eos>"
        for row in rows:
            prompt = render_prompt(row)
            answer = target_svg(row) + eos
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(prompt + answer, add_special_tokens=False)["input_ids"][:max_length]
            if len(full_ids) <= len(prompt_ids):
                continue
            labels = full_ids.copy()
            prompt_len = min(len(prompt_ids), len(labels))
            labels[:prompt_len] = [-100] * prompt_len
            self.features.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
        if not self.features:
            raise ValueError("No usable training examples after tokenization.")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.features[idx]


def collate(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].numel() for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for idx, item in enumerate(batch):
        length = item["input_ids"].numel()
        input_ids[idx, :length] = item["input_ids"]
        labels[idx, :length] = item["labels"]
        attention_mask[idx, :length] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this deep-learning run; CPU fallback is disabled.")
    return torch.device("cuda")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(cfg: TrainConfig) -> tuple[Any, Any, torch.device]:
    device = require_cuda()
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.to(device)
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg.target_modules,
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tokenizer, device


@torch.no_grad()
def evaluate_loss(model: Any, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses: list[float] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))


def patch_adapter_base_model(output_dir: Path, base_model_id: str) -> None:
    config_path = output_dir / "adapter_config.json"
    if not config_path.exists():
        return
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["base_model_name_or_path"] = base_model_id
    config_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def train(cfg: TrainConfig) -> dict[str, Any]:
    set_seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer, device = load_model_and_tokenizer(cfg)
    train_data = SvgDataset(read_jsonl(cfg.train_path), tokenizer, cfg.max_length)
    valid_data = SvgDataset(read_jsonl(cfg.valid_path), tokenizer, cfg.max_length)
    pad_id = int(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_data,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, pad_id),
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate(batch, pad_id),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    total_update_steps = math.ceil(len(train_loader) / cfg.grad_accum_steps) * cfg.epochs
    warmup_steps = int(total_update_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_update_steps)

    best_loss = float("inf")
    best_step = 0
    bad_evals = 0
    global_step = 0
    running_loss = 0.0
    history: list[dict[str, Any]] = []
    model.train()

    for epoch in range(cfg.epochs):
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{cfg.epochs}")
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(progress, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            out = model(**batch)
            loss = out.loss / cfg.grad_accum_steps
            loss.backward()
            running_loss += float(loss.detach().cpu()) * cfg.grad_accum_steps

            if batch_idx % cfg.grad_accum_steps == 0 or batch_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.logging_steps == 0:
                    avg_loss = running_loss / (cfg.logging_steps * cfg.grad_accum_steps)
                    progress.set_postfix({"step": global_step, "loss": f"{avg_loss:.4f}"})
                    print(f"train step={global_step} loss={avg_loss:.6f}", flush=True)
                    running_loss = 0.0

                if global_step % cfg.eval_steps == 0 or global_step == total_update_steps:
                    valid_loss = evaluate_loss(model, valid_loader, device)
                    record = {"step": global_step, "epoch": epoch + 1, "valid_loss": valid_loss}
                    history.append(record)
                    print(f"eval step={global_step} valid_loss={valid_loss:.6f}", flush=True)
                    if valid_loss < best_loss:
                        best_loss = valid_loss
                        best_step = global_step
                        bad_evals = 0
                        tmp_dir = output_dir.with_name(output_dir.name + "_tmp")
                        if tmp_dir.exists():
                            shutil.rmtree(tmp_dir)
                        model.save_pretrained(tmp_dir)
                        tokenizer.save_pretrained(tmp_dir)
                        if output_dir.exists():
                            shutil.rmtree(output_dir)
                        tmp_dir.rename(output_dir)
                        patch_adapter_base_model(output_dir, cfg.base_model_id)
                        print(f"saved best adapter at step={global_step}", flush=True)
                    else:
                        bad_evals += 1
                        if bad_evals >= cfg.patience:
                            print("early stopping triggered", flush=True)
                            metrics = {
                                "best_valid_loss": best_loss,
                                "best_step": best_step,
                                "history": history,
                                "train_examples": len(train_data),
                                "valid_examples": len(valid_data),
                            }
                            (output_dir / "train_metrics.json").write_text(
                                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
                            )
                            return metrics

    metrics = {
        "best_valid_loss": best_loss,
        "best_step": best_step,
        "history": history,
        "train_examples": len(train_data),
        "valid_examples": len(valid_data),
    }
    if not (output_dir / "adapter_model.safetensors").exists():
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        patch_adapter_base_model(output_dir, cfg.base_model_id)
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    metrics = train(cfg)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
