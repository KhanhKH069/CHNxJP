"""
JAPxCHN ASR Training & Benchmark Launcher (uv / .venv) — Unified Qwen/Qwen3-ASR-1.7B-hf

Interactive & CLI entrypoint to train JAP, CHN, or BOTH sequentially on 100h+ data
using the unified Qwen/Qwen3-ASR-1.7B-hf base model (per-language LoRA adapters)
and automatically benchmark Raw & ITN Morph-WER / CER across short/medium/long/super_long.

Examples:
  Interactive menu:
      uv run python main.py
  Option A (Train 100h JAP LoRA + benchmark 320 files after):
      uv run python main.py --lang JAP --epochs 1 --eval-after-train
  Train CHN only + benchmark after:
      uv run python main.py --lang CHN --epochs 1 --eval-after-train
  Train BOTH sequentially (JAP -> CHN):
      uv run python main.py --lang BOTH --epochs 1 --eval-after-train
  Benchmark existing model/LoRA only:
      uv run python main.py --lang JAP --benchmark-only --lora-path JAP/checkpoints/.../best_lora
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:128,garbage_collection_threshold:0.6",
)

import torch
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parent
for p in (ROOT_DIR / "scripts", ROOT_DIR / "CHN", ROOT_DIR / "JAP"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from asr_data_utils import inspect_data_dir_quick
from benchmark_asr import run_benchmark, write_combined_summary
from train_chn import ChnTrainConfig, train_chn
from train_jap import JapTrainConfig, train_jap

console = Console()


def load_lang_info(lang: str) -> dict:
    folder = ROOT_DIR / lang
    cfg_path = folder / "model_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    local_model = (folder / cfg.get("local_model_dir", "models")).resolve()
    train_dir = folder / cfg.get("train_audio_dir", "train_audio")
    test_dir = folder / cfg.get("test_audio_dir", "test_audio")
    n_train, train_desc = inspect_data_dir_quick(train_dir)
    n_test, test_desc = inspect_data_dir_quick(test_dir)
    return {
        "lang": lang,
        "base_model": cfg.get("base_model", "N/A"),
        "local_model_dir": local_model,
        "model_ready": local_model.exists() and any(local_model.glob("*.safetensors")),
        "train_dir": train_dir,
        "n_train": n_train,
        "train_desc": train_desc,
        "test_dir": test_dir,
        "n_test": n_test,
        "test_desc": test_desc,
    }


def print_status_dashboard() -> dict[str, dict]:
    gpu_info = (
        f"{torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GiB, "
        f"BF16={'OK' if torch.cuda.is_bf16_supported() else 'NO'})"
        if torch.cuda.is_available()
        else "CPU only (CUDA unavailable!)"
    )
    console.print(
        Panel.fit(
            f"[bold cyan]JAPxCHN — Unified Qwen3-ASR-1.7B LoRA Training & Benchmark Launcher[/bold cyan]\n"
            f"Python: [green]{sys.version.split()[0]}[/green] | "
            f"PyTorch: [green]{torch.__version__}[/green] | "
            f"GPU: [yellow]{gpu_info}[/yellow]",
            border_style="cyan",
        )
    )

    infos = {lang: load_lang_info(lang) for lang in ("CHN", "JAP")}
    table = Table(title="Trạng thái các thư mục ngôn ngữ", show_lines=True)
    table.add_column("Chọn", style="bold cyan", justify="center")
    table.add_column("Folder", style="bold")
    table.add_column("Base Model (Shared)")
    table.add_column("Weights Local", justify="center")
    table.add_column("Data Train (`train_audio/`)")
    table.add_column("Data Test (`test_audio/`)")

    for idx, lang in enumerate(("CHN", "JAP"), start=1):
        inf = infos[lang]
        m_status = "[green]Sẵn sàng[/green]" if inf["model_ready"] else "[red]Chưa tải[/red]"
        t_status = (
            f"[green]{inf['n_train']:,} file[/green] ({inf['train_desc']})"
            if inf["n_train"] > 0
            else f"[yellow]0 file ({inf['train_desc']})[/yellow]"
        )
        table.add_row(
            str(idx),
            lang,
            inf["base_model"],
            m_status,
            t_status,
            f"{inf['n_test']} file ({inf['test_desc']})",
        )
    table.add_row("3", "BOTH", "Train lần lượt JAP -> CHN", "-", "-", "-")
    console.print(table)
    return infos


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="JAPxCHN Unified Qwen3-ASR LoRA Training & Benchmark Launcher")
    p.add_argument("--lang", choices=["CHN", "JAP", "BOTH", "chn", "jap", "both"], help="Chọn folder ngôn ngữ")
    p.add_argument("--data-dir", type=Path, default=None, help="Thư mục data train (mặc định: <LANG>/train_audio)")
    p.add_argument("--manifest", type=Path, default=None, help="Đường dẫn manifest.jsonl / manifest.csv")
    p.add_argument("--val-manifest", type=Path, default=None, help="File manifest validation riêng (tùy chọn)")
    p.add_argument("--output-dir", type=Path, default=None, help="Thư mục lưu checkpoint (mặc định: <LANG>/checkpoints)")
    p.add_argument("--resume-lora", type=Path, default=None, help="Tiếp tục train từ adapter LoRA đã lưu")
    p.add_argument("--use-test-short", action="store_true", help="Dùng tạm short+medium trong test_audio để smoke-test")

    # Hyperparameters (tuned for 100h Qwen3-ASR-1.7B-hf BF16 LoRA on RTX A4000 16GB)
    p.add_argument("--epochs", type=int, default=1, help="Số epoch train (mặc định: 1 cho bộ 100h)")
    p.add_argument("--max-steps", type=int, default=-1, help="Giới hạn optimizer step (-1 = chạy hết epochs)")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size mỗi GPU step (mặc định: 1 — không pad thừa, giữ VRAM ~6-8GB)")
    p.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation (mặc định: 16 -> eff_batch=16)")
    p.add_argument("--lr", type=float, default=None, help="Learning rate (mặc định: 1.5e-4)")
    p.add_argument("--lora-r", type=int, default=16, help="LoRA rank r (mặc định: 16)")
    p.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (mặc định: 32)")
    p.add_argument("--max-duration", type=float, default=30.0, help="Giới hạn độ dài audio train (giây)")
    p.add_argument("--save-steps", type=int, default=250, help="Lưu checkpoint latest_lora mỗi N step")
    p.add_argument("--eval-steps", type=int, default=500, help="Chạy validation Morph-WER/CER mỗi N step")
    p.add_argument("--max-eval-samples", type=int, default=40, help="Số mẫu val để tính Morph-WER/CER trong lúc train")
    p.add_argument("--merge-lora", action="store_true", help="Tự động merge LoRA vào full model sau khi train xong")
    p.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra dữ liệu, không nạp model lên GPU")

    # Benchmark options (Raw & ITN Morph-WER / CER)
    p.add_argument("--benchmark-only", action="store_true", help="Chỉ chạy benchmark trên test_audio, không train")
    p.add_argument("--lora-path", type=Path, default=None, help="Adapter LoRA dùng cho --benchmark-only")
    p.add_argument("--eval-before-train", action="store_true", help="Chấm Morph-WER/CER của Base model trước khi train")
    p.add_argument("--eval-after-train", action="store_true", help="Tự động chấm Morph-WER/CER sau khi train xong từng tiếng")
    p.add_argument("--bench-categories", type=str, default="short,medium,long,super_long", help="Nhóm test cần benchmark")
    p.add_argument("--bench-max-per-cat", type=int, default=0, help="Giới hạn số file mỗi nhóm khi benchmark (0 = đủ 80/nhóm)")
    p.add_argument("--bench-output-dir", type=Path, default=None, help="Thư mục lưu báo cáo benchmark (tùy chọn)")
    return p


def run_for_language(lang: str, args: argparse.Namespace) -> dict[str, Any]:
    info = load_lang_info(lang)
    bench_cats = [c.strip() for c in args.bench_categories.split(",") if c.strip()]
    lang_bench_results: dict[str, Any] = {}

    if args.benchmark_only:
        tag = "lora" if args.lora_path else "base"
        lang_bench_results[tag] = run_benchmark(
            lang=lang,
            lora_path=args.lora_path,
            tag=tag,
            categories=bench_cats,
            max_per_category=args.bench_max_per_cat,
            output_dir=args.bench_output_dir,
        )
        return lang_bench_results

    if args.eval_before_train and not args.dry_run:
        lang_bench_results["before_base"] = run_benchmark(
            lang=lang,
            lora_path=None,
            tag="before_base",
            categories=bench_cats,
            max_per_category=args.bench_max_per_cat,
            output_dir=args.bench_output_dir,
        )

    data_dir = args.data_dir if args.data_dir is not None else info["train_dir"]
    allowed_cats = None
    if args.use_test_short:
        data_dir = info["test_dir"]
        allowed_cats = {"short", "medium"}
        console.print(f"[yellow][{lang}] Đang dùng tạm short+medium từ {data_dir} để smoke-test.[/yellow]")

    output_dir = args.output_dir if args.output_dir is not None else (ROOT_DIR / lang / "checkpoints")

    if lang == "CHN":
        cfg = ChnTrainConfig(
            model_dir=info["local_model_dir"],
            data_dir=data_dir,
            manifest_path=args.manifest,
            val_manifest_path=args.val_manifest,
            output_dir=output_dir,
            resume_lora=args.resume_lora,
            epochs=args.epochs,
            max_steps=args.max_steps,
            batch_size=args.batch_size if args.batch_size is not None else 2,
            grad_accum=args.grad_accum if args.grad_accum is not None else 8,
            lr=args.lr if args.lr is not None else 1.5e-4,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_duration=args.max_duration,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            max_eval_samples=args.max_eval_samples,
            allowed_categories=allowed_cats,
            merge_lora=args.merge_lora,
            dry_run=args.dry_run,
        )
        run_dir = train_chn(cfg)
    else:
        cfg = JapTrainConfig(
            model_dir=info["local_model_dir"],
            data_dir=data_dir,
            manifest_path=args.manifest,
            val_manifest_path=args.val_manifest,
            output_dir=output_dir,
            resume_lora=args.resume_lora,
            epochs=args.epochs,
            max_steps=args.max_steps,
            batch_size=args.batch_size if args.batch_size is not None else 2,
            grad_accum=args.grad_accum if args.grad_accum is not None else 8,
            lr=args.lr if args.lr is not None else 1.5e-4,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_duration=args.max_duration,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            max_eval_samples=args.max_eval_samples,
            allowed_categories=allowed_cats,
            merge_lora=args.merge_lora,
            dry_run=args.dry_run,
        )
        run_dir = train_jap(cfg)

    if args.eval_after_train and run_dir is not None and not args.dry_run:
        best_lora = run_dir / "best_lora"
        lora_to_eval = best_lora if best_lora.exists() else (run_dir / "final_lora")
        lang_bench_results["after_lora"] = run_benchmark(
            lang=lang,
            lora_path=lora_to_eval,
            tag="after_lora",
            categories=bench_cats,
            max_per_category=args.bench_max_per_cat,
            output_dir=args.bench_output_dir,
        )

    return lang_bench_results


def interactive_flow(args: argparse.Namespace, infos: dict[str, dict]) -> list[str]:
    choice = Prompt.ask(
        "\nChọn folder ngôn ngữ muốn chạy",
        choices=["1", "2", "3", "CHN", "JAP", "BOTH", "chn", "jap", "both"],
        default="2",
    ).upper()
    mapping = {
        "1": ["CHN"],
        "2": ["JAP"],
        "3": ["JAP", "CHN"],
        "CHN": ["CHN"],
        "JAP": ["JAP"],
        "BOTH": ["JAP", "CHN"],
    }
    selected = mapping[choice]

    mode = Prompt.ask("Chế độ (1 = Train LoRA + Benchmark, 2 = Chỉ Benchmark Base)", choices=["1", "2"], default="1")
    if mode == "2":
        args.benchmark_only = True
        args.bench_max_per_cat = IntPrompt.ask("Số file tối đa mỗi nhóm (0 = đủ 80/nhóm)", default=20)
        return selected

    empty_langs = [l for l in selected if infos[l]["n_train"] == 0]
    if empty_langs and args.data_dir is None and not args.use_test_short:
        console.print(
            f"\n[yellow]Lưu ý: Thư mục `train_audio/` của {', '.join(empty_langs)} hiện chưa có dữ liệu.[/yellow]\n"
            "  [cyan]1[/cyan] = Nhập đường dẫn thư mục data khác\n"
            "  [cyan]2[/cyan] = Chạy thử trên nhóm short+medium của `test_audio/`\n"
            "  [cyan]3[/cyan] = Hủy"
        )
        src = Prompt.ask("Chọn phương án", choices=["1", "2", "3"], default="3")
        if src == "1":
            args.data_dir = Path(Prompt.ask("Nhập đường dẫn thư mục data").strip())
        elif src == "2":
            args.use_test_short = True
        else:
            sys.exit(0)

    args.epochs = IntPrompt.ask("Số epochs (100h khuyên dùng 1-2)", default=args.epochs)
    args.lora_r = IntPrompt.ask("LoRA rank (r)", default=args.lora_r)
    args.eval_before_train = Confirm.ask("Benchmark Base model TRƯỚC khi train để so sánh?", default=False)
    args.eval_after_train = Confirm.ask("Tự động Benchmark (Morph-WER & CER) SAU khi train xong?", default=True)
    if args.eval_before_train or args.eval_after_train:
        args.bench_max_per_cat = IntPrompt.ask("Số file test tối đa mỗi nhóm short/med/long/super_long (0 = toàn bộ 80)", default=0)
    args.merge_lora = Confirm.ask("Merge LoRA vào full model sau khi train xong? (Không = giữ adapter ~80MB để hot-swap)", default=False)

    if not Confirm.ask(f"\nXác nhận chạy [bold cyan]{' -> '.join(selected)}[/bold cyan]?", default=True):
        console.print("[yellow]Đã hủy bởi người dùng.[/yellow]")
        sys.exit(0)
    return selected


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    infos = print_status_dashboard()

    if args.lang is None:
        selected = interactive_flow(args, infos)
    else:
        lang_upper = args.lang.upper()
        selected = ["JAP", "CHN"] if lang_upper == "BOTH" else [lang_upper]

    all_bench: dict[str, dict[str, Any]] = {}
    for lang in selected:
        res = run_for_language(lang, args)
        if res:
            all_bench[lang] = res

    if all_bench:
        summary_dir = args.bench_output_dir if args.bench_output_dir is not None else ROOT_DIR
        summary_dir.mkdir(parents=True, exist_ok=True)
        summary_path = write_combined_summary(all_bench, summary_dir / "benchmark_summary.md")
        console.print(f"\n[bold green]Đã xuất bảng tổng hợp Morph-WER & CER tại: {summary_path}[/bold green]")


if __name__ == "__main__":
    main()
