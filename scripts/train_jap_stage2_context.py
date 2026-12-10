"""
Stage-2 Long-Form Context-Aware LoRA Fine-Tuning for JAP (Qwen/Qwen3-ASR-1.7B-hf)
strictly tuned for NVIDIA RTX A4000 16GB (peak VRAM ~6-8 GiB).

Trained on:
  - Continuous 14-28s complete-sentence segments sliced from ~300 real 7-10 min
    Japanese talks (JAP/train_audio_stage2_long/segments_train.jsonl) with real
    previous-segment rolling context (prev_context), talk topic, and MeCab hotwords.
  - Replay buffer (~12h clean Stage-1 clips) to preserve razor-sharp short/medium/long accuracy.

Key capabilities unlocked by Stage-2:
  1. Native Rolling-Context decoding across 28s chunks in 7-10+ min talks (zero OOD blowup).
  2. Native Conference Topic & Hotword Prompting directly inside Qwen3-ASR (with hotword
     dropout + distractor robustness during training so the model never hallucinates prompt words).
  3. Resumes from Stage-1 best_lora (keeps the single ~80 MB standalone adapter on top of the
     shared untouched Qwen3-ASR-1.7B-hf base model).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.6")

import torch
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration, get_cosine_schedule_with_warmup

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import compute_metrics, load_audio_16k_mono

HTML_TAG_RE = re.compile(r"<[^>]+>")
STAGE2_DIR = ROOT_DIR / "JAP" / "train_audio_stage2_long"
STATE_FILE = ROOT_DIR / "scripts" / "pipeline_state.json"


@dataclass
class Stage2Config:
    model_dir: Path = ROOT_DIR / "CHN" / "models" / "Qwen3-ASR-1.7B-hf"
    train_manifest: Path = STAGE2_DIR / "segments_train.jsonl"
    val_manifest: Path = STAGE2_DIR / "segments_val.jsonl"
    output_dir: Path = ROOT_DIR / "JAP" / "checkpoints"
    resume_lora: Path | None = None
    epochs: int = 2
    max_steps: int = -1
    batch_size: int = 1
    grad_accum: int = 16
    lr: float = 6e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_eval_samples: int = 60
    save_steps: int = 150
    eval_steps: int = 150
    log_steps: int = 20
    seed: int = 42


def resolve_stage1_lora() -> Path:
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        p = st.get("checkpoints", {}).get("JAP")
        if p and Path(p).exists():
            return Path(p)
    cands = sorted((ROOT_DIR / "JAP" / "checkpoints").glob("qwen3_asr_jap_lora_*/best_lora"))
    if not cands:
        raise FileNotFoundError("Không tìm thấy checkpoint Stage-1 best_lora của JAP.")
    return cands[-1]


def build_context_prompt(
    rec: dict[str, Any],
    rng: random.Random,
    global_hw_pool: list[str],
    deterministic_mode: str | None = None,
) -> str:
    """
    Build training/eval system prompt with dropout + distractor robustness:
      - deterministic_mode == 'empty': ""
      - deterministic_mode == 'full': topic + hotwords + prev_context
      - deterministic_mode is None (training):
          * Stage-2 long-form segs: 30% empty / 35% rolling prev_context / 35% topic+hotwords+prev_context
          * Stage-1 replay clips:   70% empty / 30% hotwords (with distractors)
    """
    if deterministic_mode == "empty":
        return ""

    topic = (rec.get("topic") or "").strip()[:80]
    prev_ctx = (rec.get("prev_context") or "").strip()[-100:]
    hws = list(rec.get("hotwords") or [])
    is_replay = str(rec.get("source", "")).startswith("stage1_replay")

    if deterministic_mode == "full":
        parts = []
        if topic:
            parts.append(f"テーマ: {topic}")
        if hws:
            parts.append(f"用語: {'、'.join(hws[:6])}")
        if prev_ctx:
            parts.append(f"前文: {prev_ctx}")
        return " / ".join(parts)

    r = rng.random()
    if is_replay:
        if r < 0.70 or not hws:
            return ""
        kept = [w for w in hws if rng.random() < 0.65]
        # Add 1-2 random distractors so model learns NOT to blindly hallucinate unused hotwords
        if global_hw_pool:
            kept.extend(rng.sample(global_hw_pool, k=min(2, len(global_hw_pool))))
        rng.shuffle(kept)
        return f"用語: {'、'.join(kept[:6])}" if kept else ""

    # Stage-2 7-10 min long-form segments
    if r < 0.30:
        return ""
    if r < 0.65:
        if prev_ctx:
            # Random tail length 50-100 chars for realistic rolling window variation
            cut = rng.randint(50, 100)
            return f"前文: {prev_ctx[-cut:]}"
        return f"テーマ: {topic}" if topic else ""

    parts = []
    if topic and rng.random() < 0.85:
        parts.append(f"テーマ: {topic}")
    if hws:
        kept = [w for w in hws if rng.random() < 0.70]
        if global_hw_pool and rng.random() < 0.50:
            kept.extend(rng.sample(global_hw_pool, k=min(2, len(global_hw_pool))))
        rng.shuffle(kept)
        if kept:
            parts.append(f"用語: {'、'.join(kept[:7])}")
    if prev_ctx and rng.random() < 0.85:
        cut = rng.randint(50, 100)
        parts.append(f"前文: {prev_ctx[-cut:]}")
    return " / ".join(parts)


class Stage2Dataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


def make_stage2_collator(processor: Any, rng: random.Random, global_hw_pool: list[str]):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        conversations = []
        for rec in batch:
            clean_txt = HTML_TAG_RE.sub("", rec["text"]).strip()
            sys_prompt = build_context_prompt(rec, rng, global_hw_pool, deterministic_mode=None)
            msgs: list[dict[str, Any]] = []
            if sys_prompt:
                msgs.append({"role": "system", "content": [{"type": "text", "text": sys_prompt}]})
            msgs.append({"role": "user", "content": [{"type": "audio", "path": str(rec["audio_filepath"])}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"language Japanese<asr_text>{clean_txt}"}]})
            conversations.append(msgs)
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            processor_kwargs={"output_labels": True, "padding": True},
        )
        return dict(inputs)

    return collate


@torch.inference_mode()
def evaluate_stage2_dual(
    model: torch.nn.Module,
    processor: Any,
    val_records: list[dict[str, Any]],
    max_samples: int = 60,
) -> dict[str, float]:
    """Evaluate BOTH prompt-free (empty) AND context+hotword prompted decoding on held-out 7-10m talks."""
    model.eval()
    subset = val_records[:max_samples]
    rng = random.Random(0)
    results: dict[str, float] = {"eval_count": len(subset)}

    for mode_key in ("empty", "full"):
        refs: list[str] = []
        preds: list[str] = []
        for i in range(0, len(subset), 2):
            batch = subset[i : i + 2]
            audios = [load_audio_16k_mono(Path(r["audio_filepath"])) for r in batch]
            prompts = [build_context_prompt(r, rng, [], deterministic_mode=mode_key) or None for r in batch]
            req_kwargs: dict[str, Any] = {"audio": audios, "language": ["Japanese"] * len(audios)}
            if any(p is not None for p in prompts):
                req_kwargs["prompt"] = [p or "" for p in prompts]
            inputs = processor.apply_transcription_request(**req_kwargs).to("cuda", torch.bfloat16)
            out_ids = model.generate(**inputs, max_new_tokens=384)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            txts = processor.decode(gen_ids, return_format="transcription_only")
            for r, pred in zip(batch, txts):
                refs.append(r["text"])
                preds.append(pred.strip())
            del inputs, out_ids, gen_ids
            if torch.cuda.memory_reserved() > 7.5 * (1024**3):
                torch.cuda.empty_cache()

        m = compute_metrics(refs, preds, lang="JAP")
        results[f"{mode_key}_raw_mwer"] = m["morph_wer"]
        results[f"{mode_key}_itn_mwer"] = m["itn_morph_wer"]
        results[f"{mode_key}_itn_cer"] = m["itn_cer"]

    results["combined_itn_mwer"] = 0.5 * (results["empty_itn_mwer"] + results["full_itn_mwer"])
    torch.cuda.empty_cache()
    model.train()
    return results


def train_stage2(cfg: Stage2Config) -> Path:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()

    train_recs = [
        json.loads(l) for l in cfg.train_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip() and Path(json.loads(l)["audio_filepath"]).exists()
    ]
    val_recs = [
        json.loads(l) for l in cfg.val_manifest.read_text(encoding="utf-8").splitlines()
        if l.strip() and Path(json.loads(l)["audio_filepath"]).exists()
    ]
    if not train_recs or not val_recs:
        raise RuntimeError("Stage-2 segments_train.jsonl / segments_val.jsonl rỗng hoặc chưa được tạo.")

    # Evenly sample across held-out val talks for representative validation
    rng_val = random.Random(cfg.seed)
    rng_val.shuffle(val_recs)

    global_hw_pool = list({w for r in train_recs for w in (r.get("hotwords") or []) if 2 <= len(w) <= 14})
    tot_train_h = sum(float(r["duration"]) for r in train_recs) / 3600.0
    tot_val_h = sum(float(r["duration"]) for r in val_recs) / 3600.0

    resume_p = cfg.resume_lora if cfg.resume_lora else resolve_stage1_lora()
    run_name = f"qwen3_asr_jap_stage2_ctx_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = cfg.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\n================ [JAP STAGE-2] Context-Aware Long-Form LoRA Training ================", flush=True)
    print(f"Base model  : {cfg.model_dir}", flush=True)
    print(f"Resume LoRA : {resume_p}", flush=True)
    print(f"Train segs  : {len(train_recs):,} ({tot_train_h:.2f}h) | Val segs: {len(val_recs):,} ({tot_val_h:.2f}h)", flush=True)
    print(f"Hotword pool: {len(global_hw_pool):,} unique terms | Output: {run_dir}", flush=True)

    processor = AutoProcessor.from_pretrained(str(cfg.model_dir), local_files_only=True)
    base_model = Qwen3ASRForConditionalGeneration.from_pretrained(
        str(cfg.model_dir), dtype=torch.bfloat16, local_files_only=True
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    model = PeftModel.from_pretrained(base_model, str(resume_p), is_trainable=True).to("cuda")
    model.print_trainable_parameters()

    rng_train = random.Random(cfg.seed)
    loader = DataLoader(
        Stage2Dataset(train_recs),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=make_stage2_collator(processor, rng_train, global_hw_pool),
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
        f"Plan: epochs={cfg.epochs}, total_opt_steps={total_steps:,}, batch={cfg.batch_size}x{cfg.grad_accum}, "
        f"lr={cfg.lr:.1e}, eval_steps={cfg.eval_steps}, bf16=True",
        flush=True,
    )

    global_step = 0
    best_combined = 999.0
    best_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def run_val_and_save(tag: str) -> None:
        nonlocal best_combined, best_metrics
        ev = evaluate_stage2_dual(model, processor, val_recs, max_samples=cfg.max_eval_samples)
        print(
            f"  [JAP-S2] Eval ({tag}) | EMPTY ITN MWER={ev['empty_itn_mwer']*100:5.2f}% (CER={ev['empty_itn_cer']*100:5.2f}%) | "
            f"CTX+HW ITN MWER={ev['full_itn_mwer']*100:5.2f}% (CER={ev['full_itn_cer']*100:5.2f}%) | "
            f"COMB={ev['combined_itn_mwer']*100:5.2f}% ({ev['eval_count']} clips)",
            flush=True,
        )
        history.append({"event": "eval", "tag": tag, "step": global_step, **{k: round(v, 5) for k, v in ev.items()}})
        if ev["combined_itn_mwer"] < best_combined:
            best_combined = ev["combined_itn_mwer"]
            best_metrics = ev
            best_dir = run_dir / "best_lora"
            model.save_pretrained(str(best_dir))
            processor.save_pretrained(str(best_dir))
            print(f"    -> New BEST Stage-2 checkpoint saved! (combined={best_combined*100:.2f}%)", flush=True)

    run_val_and_save("step_0_stage1_baseline")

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

                if torch.cuda.memory_reserved() > 7.5 * (1024**3):
                    torch.cuda.empty_cache()

                avg_loss = accum_loss / max(micro_count, 1)
                cur_lr = scheduler.get_last_lr()[0]
                if global_step == 1 or global_step % cfg.log_steps == 0 or global_step == total_steps:
                    el_s = time.perf_counter() - t_start
                    eta_m = ((el_s / global_step) * max(0, total_steps - global_step)) / 60.0
                    alloc_g = torch.cuda.max_memory_allocated() / (1024**3)
                    resv_g = torch.cuda.memory_reserved() / (1024**3)
                    print(
                        f"  [JAP-S2] ep {epoch}/{cfg.epochs} | step {global_step:,}/{total_steps:,} | "
                        f"loss={avg_loss:.4f} | lr={cur_lr:.2e} | vram={alloc_g:.2f}/{resv_g:.2f} GiB | ETA={eta_m:.1f}m",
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

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "language": "JAP",
        "stage": "stage2_context_aware_long_form",
        "base_model": "Qwen/Qwen3-ASR-1.7B-hf",
        "resumed_from": str(resume_p),
        "elapsed_sec": elapsed,
        "global_steps": global_step,
        "best_combined_itn_mwer": round(best_combined, 5),
        "best_metrics": {k: round(v, 5) for k, v in best_metrics.items()},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "best_lora_dir": str((run_dir / "best_lora").resolve()),
        "final_lora_dir": str(final_dir.resolve()),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "history": history,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[JAP-S2] Training COMPLETE in {elapsed/60:.1f}m! Best checkpoint: {run_dir / 'best_lora'}", flush=True)

    del model, base_model, processor, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return run_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-2 Long-Form Context-Aware LoRA training for JAP")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=150)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--resume-lora", type=Path, default=None)
    args = p.parse_args()

    cfg = Stage2Config(
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        eval_steps=args.eval_steps,
        max_steps=args.max_steps,
        resume_lora=args.resume_lora,
    )
    train_stage2(cfg)


if __name__ == "__main__":
    main()
