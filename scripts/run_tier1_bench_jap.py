"""
Run full 320-file JAP Tier-1 benchmark using the ablation-verified winning settings:
  - Merged LoRA blend scale=0.70 (fixes short/long Katakana drift AND improves super_long!)
  - Silero VAD max_chunk_sec=28.0 + 1.5s overlap-stitching on forced mid-speech splits
  - Beam Search num_beams=2 (early_stopping=True), empty system prompt (matches LoRA training)
  - Preserves all prior stages in scripts/pipeline_state.json & benchmark_summary.md.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from benchmark_asr import run_benchmark, write_combined_summary

STATE_FILE = ROOT_DIR / "scripts" / "pipeline_state.json"


def main() -> None:
    t0 = time.perf_counter()
    st: dict[str, Any] = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    lora_path = Path(st["checkpoints"]["JAP"])

    st["stage"] = "benchmark_after_lora_t1_JAP"
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    rep = run_benchmark(
        lang="JAP",
        lora_path=lora_path,
        tag="after_lora_t1",
        max_per_category=0,
        lora_scale=0.70,
        max_chunk_sec=28.0,
        overlap_sec=1.5,
        num_beams=2,
    )

    st["results"].setdefault("JAP", {})["after_lora_t1"] = rep
    st["stage"] = "completed_JAP_tier1"
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")

    non_empty = {k: v for k, v in st["results"].items() if v}
    write_combined_summary(non_empty, ROOT_DIR / "benchmark_summary.md")
    print(f"\n=== JAP TIER-1 BENCHMARK COMPLETE in {(time.perf_counter()-t0)/60:.1f} min! ===", flush=True)


if __name__ == "__main__":
    main()
