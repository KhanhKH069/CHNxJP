"""
Execute Option 1 + Option 2 cleanly on cleaned 320+320 test sets:
  1. Re-score & infer only the 1 replaced CHN file (chn_super_long_02) -> clean CHN before_base (Raw + ITN)
  2. Re-score & infer only the 6 replaced JAP files -> clean JAP Kotoba before_base (Raw + ITN)
  3. Cross-benchmark local Qwen/Qwen3-ASR-1.7B-hf on all 320 cleaned JAP test files -> JAP before_qwen3_base (Raw + ITN)
  4. Persist all 3 complete 320-file reports to scripts/pipeline_state.json & benchmark_summary.md.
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


def load_pstate() -> dict[str, Any]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"stage": "init", "results": {"CHN": {}, "JAP": {}}, "checkpoints": {}}


def save_pstate(st: dict[str, Any]) -> None:
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    st = load_pstate()

    # 1. Clean CHN before_base (319 cached + 1 replaced GPU inference)
    print("\n>>> [STEP 1/3] Updating CHN before_base (cleaned manifest + Raw & ITN metrics)...", flush=True)
    rep_chn = run_benchmark(lang="CHN", lora_path=None, tag="before_base", max_per_category=0)
    st["results"].setdefault("CHN", {})["before_base"] = rep_chn
    save_pstate(st)
    write_combined_summary({k: v for k, v in st["results"].items() if v}, ROOT_DIR / "benchmark_summary.md")

    # 2. Clean JAP Kotoba before_base (314 cached + 6 replaced GPU inferences)
    print("\n>>> [STEP 2/3] Updating JAP Kotoba-Whisper before_base (cleaned manifest + Raw & ITN metrics)...", flush=True)
    rep_jap_kotoba = run_benchmark(lang="JAP", lora_path=None, tag="before_base", max_per_category=0)
    st["results"].setdefault("JAP", {})["before_base"] = rep_jap_kotoba
    save_pstate(st)
    write_combined_summary({k: v for k, v in st["results"].items() if v}, ROOT_DIR / "benchmark_summary.md")

    # 3. Cross-benchmark Qwen3-ASR-1.7B-hf on all 320 cleaned JAP test files
    print("\n>>> [STEP 3/3] Cross-benchmarking Qwen3-ASR-1.7B-hf on all 320 cleaned JAP test files...", flush=True)
    st["stage"] = "cross_benchmark_qwen3_JAP"
    save_pstate(st)
    rep_jap_qwen3 = run_benchmark(
        lang="JAP",
        lora_path=None,
        tag="before_qwen3_base",
        max_per_category=0,
        model_override="qwen3_asr",
    )
    st["results"].setdefault("JAP", {})["before_qwen3_base"] = rep_jap_qwen3
    st["stage"] = "paused_after_clean_and_qwen3_jap_benchmark"
    save_pstate(st)
    write_combined_summary({k: v for k, v in st["results"].items() if v}, ROOT_DIR / "benchmark_summary.md")

    print(f"\n=== DONE ALL 3 BENCHMARKS in {(time.perf_counter() - t0)/60:.1f} min! ===", flush=True)


if __name__ == "__main__":
    main()
