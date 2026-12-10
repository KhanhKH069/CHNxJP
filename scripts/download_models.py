"""
Download the unified pretrained ASR base model (Qwen/Qwen3-ASR-1.7B-hf)
directly into CHN/models/Qwen3-ASR-1.7B-hf (shared by both CHN & JAP)
for offline inference and per-language LoRA fine-tuning on RTX A4000 16GB.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent

MODELS = [
    {
        "label": "CHN + JAP (Unified Base)",
        "repo_id": "Qwen/Qwen3-ASR-1.7B-hf",
        "local_dir": ROOT_DIR / "CHN" / "models" / "Qwen3-ASR-1.7B-hf",
    },
]


def main() -> None:
    for item in MODELS:
        repo_id = item["repo_id"]
        local_dir: Path = item["local_dir"]
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{item['label']}] Downloading {repo_id} -> {local_dir} ===")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            max_workers=8,
        )
        files = [p for p in local_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
        total_gb = sum(p.stat().st_size for p in files) / (1024**3)
        print(f"Done [{item['label']}]: {len(files)} files, {total_gb:.2f} GiB in {local_dir}")


if __name__ == "__main__":
    main()
