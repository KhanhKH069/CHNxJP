"""
Full sequential execution pipeline for JAPxCHN (Unified Qwen/Qwen3-ASR-1.7B-hf):
  Option A (default --lang JAP):
    - Ensure Base Benchmark JAP (Qwen3-ASR-1.7B-hf) exists in scripts/pipeline_state.json
    - Train 100h JAP LoRA (Qwen3-ASR-1.7B-hf, BF16, 1 epoch)
    - Benchmark JAP after LoRA (all 320 cleaned files, Raw & ITN Morph-WER + CER)
  Optional CHN (--lang CHN or --lang BOTH):
    - Train 100h CHN LoRA (Qwen3-ASR-1.7B-hf, BF16, 1 epoch)
    - Benchmark CHN after LoRA (all 320 cleaned files, Raw & ITN Morph-WER + CER)

Resumable across restarts via scripts/pipeline_state.json + per-file benchmark live logs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128,garbage_collection_threshold:0.6",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
for p in (ROOT_DIR / "scripts", ROOT_DIR / "CHN", ROOT_DIR / "JAP"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmark_asr import run_benchmark, write_combined_summary
from train_chn import ChnTrainConfig, train_chn
from train_jap import JapTrainConfig, train_jap

STATE_FILE = ROOT_DIR / "scripts" / "pipeline_state.json"


def load_pstate() -> dict[str, Any]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"stage": "init", "results": {"CHN": {}, "JAP": {}}, "checkpoints": {}}


def save_pstate(st: dict[str, Any]) -> None:
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def flush_summary(st: dict[str, Any]) -> None:
    non_empty = {k: v for k, v in st["results"].items() if v}
    if non_empty:
        write_combined_summary(non_empty, ROOT_DIR / "benchmark_summary.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="JAPxCHN Unified Qwen3-ASR 100h LoRA + Benchmark Pipeline")
    parser.add_argument("--lang", choices=["JAP", "CHN", "BOTH"], default="JAP", help="Option A default: JAP first")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--merge-lora", action="store_true", help="Also export merged 3.8GB weights (off by default to keep ~80MB hot-swap adapters)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    st = load_pstate()
    langs = ["JAP", "CHN"] if args.lang == "BOTH" else [args.lang]

    for lang in langs:
        # Step 1: Ensure Base Benchmark exists
        if "before_base" not in st["results"].setdefault(lang, {}):
            st["stage"] = f"benchmark_base_{lang}"
            save_pstate(st)
            rep = run_benchmark(lang=lang, lora_path=None, tag="before_base", max_per_category=0)
            st["results"][lang]["before_base"] = rep
            save_pstate(st)
            flush_summary(st)

        # Step 2: Train 100h LoRA on Qwen3-ASR-1.7B-hf
        if lang not in st["checkpoints"]:
            st["stage"] = f"train_100h_{lang}"
            save_pstate(st)
            if lang == "JAP":
                cfg = JapTrainConfig(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    lr=args.lr,
                    lora_r=16,
                    lora_alpha=32,
                    save_steps=250,
                    eval_steps=500,
                    max_eval_samples=40,
                    merge_lora=args.merge_lora,
                )
                run_dir = train_jap(cfg)
            else:
                cfg = ChnTrainConfig(
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    lr=args.lr,
                    lora_r=16,
                    lora_alpha=32,
                    save_steps=250,
                    eval_steps=500,
                    max_eval_samples=40,
                    merge_lora=args.merge_lora,
                )
                run_dir = train_chn(cfg)
            best_lora = run_dir / "best_lora"
            st["checkpoints"][lang] = str(best_lora if best_lora.exists() else run_dir / "final_lora")
            save_pstate(st)

        # Step 3: Benchmark after LoRA (all 320 cleaned files)
        if "after_lora" not in st["results"][lang]:
            st["stage"] = f"benchmark_after_{lang}"
            save_pstate(st)
            rep = run_benchmark(
                lang=lang,
                lora_path=Path(st["checkpoints"][lang]),
                tag="after_lora",
                max_per_category=0,
            )
            st["results"][lang]["after_lora"] = rep
            save_pstate(st)
            flush_summary(st)

    st["stage"] = f"completed_{args.lang}"
    st["total_elapsed_hours"] = round((time.perf_counter() - t0) / 3600.0, 2)
    save_pstate(st)
    flush_summary(st)
    print(f"\n=== PIPELINE ({args.lang}) COMPLETED in {st['total_elapsed_hours']:.2f}h! See benchmark_summary.md ===", flush=True)


if __name__ == "__main__":
    main()
