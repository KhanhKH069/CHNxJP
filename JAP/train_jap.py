"""
LoRA fine-tuning pipeline (BF16) for JAP: Qwen/Qwen3-ASR-1.7B-hf
Optimized for 100h training on NVIDIA RTX A4000 (16GB VRAM) on Windows Native.

Features:
- Shares the single local Qwen/Qwen3-ASR-1.7B-hf base model with CHN (zero disk duplication).
- Tracks BOTH Raw & ITN Morph-WER (MeCab + UniDic) and CER on validation; saves best_lora by lowest ITN Morph-WER.
- Evaluates Step-0 Base on validation before training so LoRA improvement is verified from the start.
- Periodic checkpointing & batched validation (--save-steps / --eval-steps) + --resume-lora support.
- Safe gradient checkpointing + BF16 + gradient clipping + ETA logging.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128,garbage_collection_threshold:0.6",
)

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoProcessor,
    Qwen3ASRForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import (
    AudioSample,
    compute_metrics,
    load_audio_16k_mono,
    load_samples_from_dir,
    split_train_val,
)

HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class JapTrainConfig:
    model_dir: Path = ROOT_DIR / "CHN" / "models" / "Qwen3-ASR-1.7B-hf"
    data_dir: Path = ROOT_DIR / "JAP" / "train_audio"
    manifest_path: Path | None = None
    val_manifest_path: Path | None = None
    output_dir: Path = ROOT_DIR / "JAP" / "checkpoints"
    resume_lora: Path | None = None
    epochs: int = 1
    max_steps: int = -1
    batch_size: int = 2
    grad_accum: int = 8
    lr: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    min_duration: float = 0.5
    max_duration: float = 30.0
    val_ratio: float = 0.03
    max_eval_samples: int = 40
    save_steps: int = 250
    eval_steps: int = 500
    log_steps: int = 25
    allowed_categories: set[str] | None = None
    seed: int = 42
    merge_lora: bool = False
    dry_run: bool = False


class JapAsrDataset(Dataset):
    def __init__(self, samples: list[AudioSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> AudioSample:
        return self.samples[idx]


def make_jap_collator(processor: Any):
    def collate(batch: list[AudioSample]) -> dict[str, torch.Tensor]:
        conversations = []
        for s in batch:
            clean_txt = HTML_TAG_RE.sub("", s.text).strip()
            conversations.append(
                [
                    {"role": "user", "content": [{"type": "audio", "path": str(s.audio_path)}]},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"language Japanese<asr_text>{clean_txt}"}],
                    },
                ]
            )
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            processor_kwargs={"output_labels": True, "padding": True},
        )
        return dict(inputs)

    return collate


@torch.inference_mode()
def evaluate_jap(
    model: torch.nn.Module,
    processor: Any,
    val_samples: list[AudioSample],
    max_samples: int = 40,
    eval_batch_size: int = 2,
) -> dict[str, float]:
    model.eval()
    subset = val_samples[:max_samples]
    refs: list[str] = []
    preds: list[str] = []
    for i in range(0, len(subset), eval_batch_size):
        batch = subset[i : i + eval_batch_size]
        audios = [load_audio_16k_mono(s.audio_path) for s in batch]
        inputs = processor.apply_transcription_request(
            audio=audios, language=["Japanese"] * len(audios)
        ).to("cuda", torch.bfloat16)
        out_ids = model.generate(**inputs, max_new_tokens=384)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        txts = processor.decode(gen_ids, return_format="transcription_only")
        for s, pred in zip(batch, txts):
            refs.append(s.text)
            preds.append(pred.strip())
        del inputs, out_ids, gen_ids
    metrics = compute_metrics(refs, preds, lang="JAP")
    torch.cuda.empty_cache()
    model.train()
    return {
        "val_morph_wer": metrics["morph_wer"],
        "val_cer": metrics["cer"],
        "val_itn_morph_wer": metrics["itn_morph_wer"],
        "val_itn_cer": metrics["itn_cer"],
        "eval_count": len(subset),
    }


def _enable_ckpt(model: torch.nn.Module) -> None:
    model.config.use_cache = False
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return
        except TypeError:
            pass
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def train_jap(cfg: JapTrainConfig) -> Path | None:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    model_dir = cfg.model_dir.resolve()
    print("\n================ [JAP] Qwen3-ASR-1.7B-hf LoRA Training ================")
    print(f"Model dir : {model_dir}")
    print(f"Data dir  : {cfg.data_dir}")

    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    samples, stats = load_samples_from_dir(
        data_dir=cfg.data_dir,
        manifest_path=cfg.manifest_path,
        min_duration=cfg.min_duration,
        max_duration=cfg.max_duration,
        allowed_categories=cfg.allowed_categories,
    )
    print(f"Dataset scan: {stats}")
    if not samples:
        raise RuntimeError(
            f"Không tìm thấy dữ liệu train hợp lệ ({cfg.min_duration}s–{cfg.max_duration}s) trong {cfg.data_dir}."
        )

    if cfg.val_manifest_path and cfg.val_manifest_path.exists():
        val_samples, _ = load_samples_from_dir(
            data_dir=cfg.val_manifest_path.parent,
            manifest_path=cfg.val_manifest_path,
            min_duration=cfg.min_duration,
            max_duration=cfg.max_duration,
        )
        train_samples = samples
    else:
        train_samples, val_samples = split_train_val(samples, val_ratio=cfg.val_ratio, seed=cfg.seed)

    total_train_h = sum(s.duration for s in train_samples) / 3600.0
    print(f"Train samples: {len(train_samples):,} ({total_train_h:.2f}h) | Val samples: {len(val_samples):,}")

    if cfg.dry_run:
        print("[DRY RUN] Dữ liệu hợp lệ — dừng trước khi nạp model lên GPU.")
        return None

    run_name = f"qwen3_asr_jap_lora_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = cfg.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    base_model = Qwen3ASRForConditionalGeneration.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    _enable_ckpt(base_model)
    base_model.enable_input_require_grads()

    if cfg.resume_lora and cfg.resume_lora.exists():
        print(f"[JAP] Resuming LoRA adapter weights from: {cfg.resume_lora}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(cfg.resume_lora), is_trainable=True).to("cuda")
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "out_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(base_model, lora_cfg).to("cuda")
    model.print_trainable_parameters()

    loader = DataLoader(
        JapAsrDataset(train_samples),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=make_jap_collator(processor),
        num_workers=0,
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / cfg.grad_accum))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"Training plan: epochs={cfg.epochs}, total_opt_steps={total_steps:,}, "
        f"batch={cfg.batch_size} x accum={cfg.grad_accum} (eff={cfg.batch_size * cfg.grad_accum}), "
        f"lr={cfg.lr}, save_steps={cfg.save_steps}, eval_steps={cfg.eval_steps}, bf16=True",
        flush=True,
    )

    global_step = 0
    best_itn_mwer = 999.0
    best_morph_wer = 999.0
    best_cer = 999.0
    best_itn_cer = 999.0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def run_val_and_save(tag: str) -> None:
        nonlocal best_itn_mwer, best_morph_wer, best_cer, best_itn_cer
        eval_res = evaluate_jap(model, processor, val_samples, max_samples=cfg.max_eval_samples)
        mwer = eval_res["val_morph_wer"]
        cer = eval_res["val_cer"]
        itn_mwer = eval_res["val_itn_morph_wer"]
        itn_cer = eval_res["val_itn_cer"]
        print(
            f"  [JAP] Eval ({tag}) | raw_mwer={mwer*100:.2f}% | raw_cer={cer*100:.2f}% | "
            f"itn_mwer={itn_mwer*100:.2f}% | itn_cer={itn_cer*100:.2f}% (on {eval_res['eval_count']} val clips)",
            flush=True,
        )
        history.append(
            {
                "event": "eval",
                "tag": tag,
                "step": global_step,
                "val_morph_wer": round(mwer, 5),
                "val_cer": round(cer, 5),
                "val_itn_morph_wer": round(itn_mwer, 5),
                "val_itn_cer": round(itn_cer, 5),
            }
        )
        if itn_mwer < best_itn_mwer:
            best_itn_mwer = itn_mwer
            best_morph_wer = mwer
            best_cer = cer
            best_itn_cer = itn_cer
            best_dir = run_dir / "best_lora"
            model.save_pretrained(str(best_dir))
            processor.save_pretrained(str(best_dir))

    # Step-0 baseline eval on val split before training updates
    run_val_and_save("step_0_base")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0

        for step_idx, batch in enumerate(loader, start=1):
            batch_gpu = {
                k: (v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda"))
                for k, v in batch.items()
            }
            outputs = model(**batch_gpu)
            loss = outputs.loss / cfg.grad_accum
            loss.backward()
            accum_loss += float(outputs.loss.item())
            micro_count += 1
            del outputs, loss, batch_gpu

            is_update = (step_idx % cfg.grad_accum == 0) or (step_idx == len(loader))
            if is_update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if torch.cuda.memory_reserved() > 8.0 * (1024**3):
                    torch.cuda.empty_cache()

                avg_loss = accum_loss / max(micro_count, 1)
                cur_lr = scheduler.get_last_lr()[0]
                if global_step == 1 or global_step % cfg.log_steps == 0 or global_step == total_steps:
                    elapsed_s = time.perf_counter() - t_start
                    eta_min = ((elapsed_s / global_step) * max(0, total_steps - global_step)) / 60.0
                    alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
                    resv_gib = torch.cuda.memory_reserved() / (1024**3)
                    print(
                        f"  [JAP] ep {epoch}/{cfg.epochs} | step {global_step:,}/{total_steps:,} | "
                        f"loss={avg_loss:.4f} | lr={cur_lr:.2e} | vram={alloc_gib:.2f}/{resv_gib:.2f} GiB | ETA={eta_min:.1f}m",
                        flush=True,
                    )
                history.append({"epoch": epoch, "step": global_step, "loss": round(avg_loss, 5), "lr": cur_lr})
                accum_loss = 0.0
                micro_count = 0

                if cfg.save_steps > 0 and global_step % cfg.save_steps == 0 and global_step < total_steps:
                    latest_dir = run_dir / "latest_lora"
                    model.save_pretrained(str(latest_dir))
                    processor.save_pretrained(str(latest_dir))
                if cfg.eval_steps > 0 and global_step % cfg.eval_steps == 0 and global_step < total_steps:
                    run_val_and_save(f"step_{global_step}")

                if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                    break

        run_val_and_save(f"epoch_{epoch}")
        if cfg.max_steps > 0 and global_step >= cfg.max_steps:
            break

    final_dir = run_dir / "final_lora"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))

    if cfg.merge_lora:
        merged_dir = run_dir / "merged_model"
        print(f"[JAP] Merging LoRA adapter into full model -> {merged_dir} ...", flush=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "language": "JAP",
        "base_model": "Qwen/Qwen3-ASR-1.7B-hf",
        "elapsed_sec": elapsed,
        "global_steps": global_step,
        "best_val_itn_morph_wer": round(best_itn_mwer, 5),
        "best_val_itn_cer": round(best_itn_cer, 5),
        "best_val_morph_wer": round(best_morph_wer, 5),
        "best_val_cer": round(best_cer, 5),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "best_lora_dir": str((run_dir / "best_lora").resolve()),
        "final_lora_dir": str(final_dir.resolve()),
        "config": {k: str(v) if isinstance(v, (Path, set)) else v for k, v in asdict(cfg).items()},
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[JAP] Done! Checkpoints saved to: {run_dir} "
        f"(best_val_itn_mwer={best_itn_mwer*100:.2f}%, best_val_itn_cer={best_itn_cer*100:.2f}%, {elapsed/60:.1f}m)",
        flush=True,
    )

    del model, base_model, processor, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return run_dir
