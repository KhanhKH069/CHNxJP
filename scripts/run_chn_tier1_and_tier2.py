"""
Execute the empirically optimal CHN upgrade pipeline across all 320 cleaned CHN test files:
  Stage 1: Tier-1 Decoding on Qwen/Qwen3-ASR-1.7B-hf (VAD 28s / 1.5s Overlap-Stitch + num_beams=2)
           -> saves CHN.after_t1
  Stage 2: Tier-2 Local Context GER (Qwen/Qwen3-4B-Instruct-2507 BF16)
           - 'conservative' (max_edit=0.16) for short/medium/long (preserves 99.4% accuracy, fixes Arabic ITN digits)
           - 'cabin_clean'  (max_edit=0.22) for super_long (fixes homophones, ITN digits, & spoken filler bloat)
           -> saves CHN.after_t1_t2_ger
  Updates scripts/pipeline_state.json & benchmark_summary.md cleanly after each stage.
"""

from __future__ import annotations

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
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import compute_metrics
from benchmark_asr import run_benchmark, write_combined_summary
from ger_post_correct import DEFAULT_LLM_DIR, LocalGerCorrector

STATE_FILE = ROOT_DIR / "scripts" / "pipeline_state.json"


def save_state_and_summary(st: dict[str, Any]) -> None:
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    STATE_FILE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    write_combined_summary({k: v for k, v in st["results"].items() if v}, ROOT_DIR / "benchmark_summary.md")


def run_chn_ger_adaptive(src_preds_path: Path, tag: str = "after_t1_t2_ger") -> dict[str, Any]:
    lang = "CHN"
    man = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT_DIR / lang / "test_audio" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    src_rows = [json.loads(l) for l in src_preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bench_dir = ROOT_DIR / lang / "benchmarks"
    live_p = bench_dir / f"preds_chn_{tag}_live.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if live_p.exists():
        for l in live_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached[r["id"]] = r

    ger = LocalGerCorrector(model_dir=DEFAULT_LLM_DIR, batch_size=4)
    t_all = time.perf_counter()
    out_rows: list[dict[str, Any]] = []
    refs_by_cat: dict[str, list[str]] = {}
    preds_by_cat: dict[str, list[str]] = {}
    dur_by_cat: dict[str, float] = {}
    inf_by_cat: dict[str, float] = {}

    try:
        with live_p.open("a", encoding="utf-8") as fh:
            for idx, r in enumerate(src_rows, start=1):
                rid = r["id"]
                cat = r["category"]
                ref = man[rid]["text"]
                if rid in cached:
                    pr = cached[rid]
                    pred = pr["pred"]
                    ger_s = float(pr.get("ger_sec", 0.0))
                    m1 = compute_metrics([ref], [pred], lang)
                    pr["morph_wer"] = round(m1["morph_wer"], 5)
                    pr["cer"] = round(m1["cer"], 5)
                    pr["itn_morph_wer"] = round(m1["itn_morph_wer"], 5)
                    pr["itn_cer"] = round(m1["itn_cer"], 5)
                else:
                    mode = "cabin_clean" if cat == "super_long" else "conservative"
                    max_ed = 0.22 if cat == "super_long" else 0.16
                    t0 = time.perf_counter()
                    pred, g_st = ger.correct_text(
                        r["pred"],
                        lang=lang,
                        topic=man[rid].get("topic", ""),
                        mode=mode,
                        max_cer_edit=max_ed,
                    )
                    ger_s = time.perf_counter() - t0
                    m1 = compute_metrics([ref], [pred], lang)
                    tot_inf = float(r["infer_sec"]) + ger_s
                    dur = float(r["duration"])
                    pr = {
                        "id": rid,
                        "category": cat,
                        "duration": dur,
                        "infer_sec": round(tot_inf, 3),
                        "asr_sec": float(r["infer_sec"]),
                        "ger_sec": round(ger_s, 3),
                        "rtf": round(tot_inf / max(dur, 0.01), 4),
                        "morph_wer": round(m1["morph_wer"], 5),
                        "cer": round(m1["cer"], 5),
                        "itn_morph_wer": round(m1["itn_morph_wer"], 5),
                        "itn_cer": round(m1["itn_cer"], 5),
                        "ger_mode": mode,
                        "ger_stats": g_st,
                        "ref": ref,
                        "pred": pred,
                    }
                    fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
                    fh.flush()

                out_rows.append(pr)
                refs_by_cat.setdefault(cat, []).append(ref)
                preds_by_cat.setdefault(cat, []).append(pred)
                dur_by_cat[cat] = dur_by_cat.get(cat, 0.0) + float(pr["duration"])
                inf_by_cat[cat] = inf_by_cat.get(cat, 0.0) + float(pr["infer_sec"])

                if idx == 1 or idx % 20 == 0 or idx == len(src_rows):
                    print(
                        f"  [CHN/{tag}] {idx:3d}/{len(src_rows)} | {rid:<18} (ger={ger_s:4.1f}s) | "
                        f"Raw MWER={pr['morph_wer']*100:5.2f}% | ITN MWER={pr['itn_morph_wer']*100:5.2f}% | ITN CER={pr['itn_cer']*100:5.2f}%",
                        flush=True,
                    )
    finally:
        ger.close()

    by_cat: dict[str, Any] = {}
    all_refs: list[str] = []
    all_preds: list[str] = []
    tot_a = tot_i = 0.0
    for c in ("short", "medium", "long", "super_long"):
        if c not in refs_by_cat:
            continue
        m = compute_metrics(refs_by_cat[c], preds_by_cat[c], lang)
        a_s, i_s = dur_by_cat[c], inf_by_cat[c]
        by_cat[c] = {
            "files": len(refs_by_cat[c]),
            "audio_min": round(a_s / 60.0, 2),
            "morph_wer_pct": round(m["morph_wer"] * 100.0, 2),
            "cer_pct": round(m["cer"] * 100.0, 2),
            "itn_morph_wer_pct": round(m["itn_morph_wer"] * 100.0, 2),
            "itn_cer_pct": round(m["itn_cer"] * 100.0, 2),
            "rtf": round(i_s / max(a_s, 0.01), 4),
        }
        all_refs.extend(refs_by_cat[c])
        all_preds.extend(preds_by_cat[c])
        tot_a += a_s
        tot_i += i_s

    ov_m = compute_metrics(all_refs, all_preds, lang)
    overall = {
        "files": len(all_refs),
        "audio_min": round(tot_a / 60.0, 2),
        "morph_wer_pct": round(ov_m["morph_wer"] * 100.0, 2),
        "cer_pct": round(ov_m["cer"] * 100.0, 2),
        "itn_morph_wer_pct": round(ov_m["itn_morph_wer"] * 100.0, 2),
        "itn_cer_pct": round(ov_m["itn_cer"] * 100.0, 2),
        "rtf": round(tot_i / max(tot_a, 0.01), 4),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }

    report = {
        "language": lang,
        "tag": tag,
        "model": "Qwen/Qwen3-ASR-1.7B-hf + GER(Qwen3-4B-Instruct-2507)",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "by_category": by_cat,
    }
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_p = bench_dir / f"bench_{tag}_{ts}.json"
    md_p = bench_dir / f"report_{tag}_{ts}.md"
    json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Benchmark Report — CHN ({tag})",
        f"- **Pipeline:** `{report['model']}`",
        "- **ASR Decode:** VAD `max_chunk=28.0s`, overlap=`1.5s`, `num_beams=2`",
        "- **GER Mode:** `conservative` (`short/medium/long`), `cabin_clean` (`super_long`)",
        f"- **Date:** {report['timestamp']}",
        "",
        "| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (ASR+GER) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c, vals in by_cat.items():
        md_lines.append(
            f"| `{c}` | {vals['files']} | {vals['audio_min']:.2f} | {vals['morph_wer_pct']:.2f}% | {vals['cer_pct']:.2f}% | **{vals['itn_morph_wer_pct']:.2f}%** | **{vals['itn_cer_pct']:.2f}%** | {vals['rtf']:.4f} |"
        )
    md_lines.append(
        f"| **OVERALL** | **{overall['files']}** | **{overall['audio_min']:.2f}** | **{overall['morph_wer_pct']:.2f}%** | **{overall['cer_pct']:.2f}%** | **{overall['itn_morph_wer_pct']:.2f}%** | **{overall['itn_cer_pct']:.2f}%** | **{overall['rtf']:.4f}** |"
    )
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_md"] = str(md_p)
    report["report_json"] = str(json_p)

    with live_p.open("w", encoding="utf-8") as fh:
        for pr in out_rows:
            fh.write(json.dumps(pr, ensure_ascii=False) + "\n")

    print(
        f"\n[CHN/{tag}] OVERALL: Raw MWER={overall['morph_wer_pct']:.2f}% | Raw CER={overall['cer_pct']:.2f}% | "
        f"ITN MWER={overall['itn_morph_wer_pct']:.2f}% | ITN CER={overall['itn_cer_pct']:.2f}% | RTF={overall['rtf']:.4f}",
        flush=True,
    )
    return report


def main() -> None:
    t0 = time.perf_counter()
    st: dict[str, Any] = json.loads(STATE_FILE.read_text(encoding="utf-8"))

    # Stage 1: CHN Tier-1 (VAD 28s / OV 1.5s + num_beams=2)
    if "after_t1" not in st["results"].setdefault("CHN", {}):
        st["stage"] = "benchmark_chn_tier1"
        save_state_and_summary(st)
        rep_t1 = run_benchmark(
            lang="CHN",
            lora_path=None,
            tag="after_t1",
            max_per_category=0,
            max_chunk_sec=28.0,
            overlap_sec=1.5,
            num_beams=2,
        )
        st["results"]["CHN"]["after_t1"] = rep_t1
        save_state_and_summary(st)

    # Stage 2: CHN Tier-2 GER (Qwen3-4B-Instruct-2507) on top of CHN Tier-1
    if "after_t1_t2_ger" not in st["results"]["CHN"]:
        st["stage"] = "benchmark_chn_tier2_ger"
        save_state_and_summary(st)
        src_p = ROOT_DIR / "CHN" / "benchmarks" / "preds_chn_after_t1_live.jsonl"
        rep_t2 = run_chn_ger_adaptive(src_p, tag="after_t1_t2_ger")
        st["results"]["CHN"]["after_t1_t2_ger"] = rep_t2

    st["stage"] = "completed_JAP_and_CHN_optimized"
    save_state_and_summary(st)
    print(f"\n=== CHN TIER-1 + TIER-2 GER COMPLETE in {(time.perf_counter()-t0)/60:.1f} min! ===", flush=True)


if __name__ == "__main__":
    main()
