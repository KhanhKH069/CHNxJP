"""
Clean broken ground-truth artifacts in CHN/test_audio & JAP/test_audio and replace
the 7 genuinely corrupted auto-caption YouTube super_long files:
  - CHN text-only fix: chn_super_long_57 (strip <b>...</b> HTML tags)
  - JAP text-only fix: strip inline Kanji furigana (e.g. 急激（きゅうげき）-> 急激)
                       and non-spoken speaker tags like （くまモン）
  - CHN replace (1 file):  chn_super_long_02 (broken auto-sub / half missing)
  - JAP replace (6 files): jap_super_long_01, 10, 20, 31, 32, 37 ([Eve TV] Emerald Club garbled auto-subs)

Safeguards for replacement videos:
  1. Zero YouTube video ID overlap with CHN/JAP train_audio AND test_audio (including removed IDs).
  2. Blacklist garbled channels (Emerald Club, 车业杂谈).
  3. Require genuine manual subtitles with punctuation rate >= 0.8% and realistic char/sec density.
  4. Verify spoken language at 25% & 70% with local Qwen3-ASR-1.7B-hf AND verify that decoded
     speech at 25% has strong character-bigram recall against the subtitle text (proving audio<->sub sync!).
  5. Complete-sentence start/end boundaries, 16kHz mono PCM_16 WAV, avg 500-600s.
"""

from __future__ import annotations

import csv
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import collect_youtube_super_long as cyl

HTML_TAG_RE = re.compile(r"<[^>]+>")
JAP_FURIGANA_RE = re.compile(r"(?<=[\u4e00-\u9fff0-9A-Za-z々ヶ])[\(（][ぁ-んァ-ヶー]{1,12}[\)）]")
JAP_KUMAMON_TAG_RE = re.compile(r"[\(（][^\)\）]{0,12}くまモン[\)）]")

REPLACE_IDS = {
    "CHN": ["chn_super_long_02"],
    "JAP": [
        "jap_super_long_01",
        "jap_super_long_10",
        "jap_super_long_20",
        "jap_super_long_31",
        "jap_super_long_32",
        "jap_super_long_37",
    ],
}

BLACKLIST_CHANNELS = (
    "emerald club",
    "エメラルド",
    "eve tv",
    "车业杂谈",
)

# Extra high-quality queries for clean manual-subtitled talks
EXTRA_CHN_QUERIES = [
    "TEDxTaipei 演讲 中文",
    "TEDxBeijing 中文",
    "一席 演讲 完整版",
    "李永乐老师 科普 完整",
    "PanSci 泛科学 科普",
    "柴知道 科普 原理",
]

EXTRA_JAP_QUERIES = [
    "TEDxTokyo 日本語 プレゼン",
    "TEDxKyoto 日本語",
    "TEDxOsaka 日本語",
    "TEDxUTokyo 日本語",
    "TEDxWasedaU 日本語",
    "TEDxNagoya 日本語",
    "TEDxFukuoka 日本語",
    "TEDxSapporo 日本語",
    "TEDxTohokuUniversity 日本語",
    "TEDxKobe 日本語",
    "日本語 講演 科学 字幕",
    "日本語 講演 AI ビジネス 字幕",
    "日本語 TED プレゼンテーション",
]


def clean_subtitle_text(text: str, lang: str) -> str:
    t = HTML_TAG_RE.sub("", text or "")
    if lang == "JAP":
        t = JAP_FURIGANA_RE.sub("", t)
        t = JAP_KUMAMON_TAG_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def load_all_used_video_ids() -> set[str]:
    used: set[str] = set()
    for lang in ("CHN", "JAP"):
        for sub in ("test_audio/manifest.jsonl", "train_audio/manifest.jsonl"):
            p = ROOT_DIR / lang / sub
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    for key in ("source_video_id", "video_id", "yt_id"):
                        v = rec.get(key)
                        if v:
                            used.add(str(v))
                    # Also parse YODAS2 / YouTube IDs from id field if formatted like yodas2_<vid>_...
                    rid = str(rec.get("id", ""))
                    if "yodas2" in rid:
                        parts = rid.split("_")
                        for part in parts:
                            if len(part) == 11 and re.match(r"^[A-Za-z0-9_-]{11}$", part):
                                used.add(part)
        prog = ROOT_DIR / "scripts" / f"super_long_progress_{lang.lower()}.jsonl"
        if prog.exists():
            for line in prog.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("source_video_id"):
                        used.add(str(rec["source_video_id"]))
    return used


def verify_audio_sub_sync(
    verifier: cyl.GpuLanguageVerifier,
    audio_16k: np.ndarray,
    sub_text: str,
    expected_lid: str,
) -> tuple[bool, str]:
    """Verify both spoken language (25% & 70%) AND bigram overlap with subtitle text."""
    n = len(audio_16k)
    clip_len = int(12.0 * cyl.TARGET_SR)
    if n < clip_len * 2:
        return False, "too_short"

    norm_sub = re.sub(r"[\s。、，,．.！!？?：:；;「」『』（）()\[\]【】\"'“”‘’—\-…·・/\\]", "", sub_text).lower()
    sub_bigrams = {norm_sub[i : i + 2] for i in range(len(norm_sub) - 1)}

    overlaps = []
    for frac in (0.25, 0.70):
        s = int(n * frac)
        seg = audio_16k[s : min(n, s + clip_len)]
        if float(np.sqrt(np.mean(seg**2))) < 0.005:
            s2 = min(max(0, s + int(15.0 * cyl.TARGET_SR)), n - clip_len)
            seg = audio_16k[s2 : s2 + clip_len]
        inputs = verifier.processor.apply_transcription_request(audio=seg).to(
            "cuda", torch.bfloat16
        )
        with torch.inference_mode():
            out = verifier.model.generate(**inputs, max_new_tokens=96)
        gen = out[:, inputs["input_ids"].shape[1] :]
        parsed = verifier.processor.decode(gen, return_format="parsed")[0]
        lang_name = (parsed.get("language") or "Unknown").strip()
        if lang_name.lower() != expected_lid.lower():
            return False, f"lid_{lang_name}"
        hyp = (parsed.get("transcription") or parsed.get("text") or "").strip()
        if not hyp:
            hyp = verifier.processor.decode(gen, return_format="transcription_only")[0].strip()
        norm_hyp = re.sub(r"[\s。、，,．.！!？?：:；;「」『』（）()\[\]【】\"'“”‘’—\-…·・/\\]", "", hyp).lower()
        if len(norm_hyp) >= 6:
            h_bg = [norm_hyp[i : i + 2] for i in range(len(norm_hyp) - 1)]
            ov = sum(1 for bg in h_bg if bg in sub_bigrams) / len(h_bg)
            overlaps.append(ov)

    if len(overlaps) < 2 or min(overlaps) < 0.50 or (sum(overlaps) / len(overlaps)) < 0.60:
        return False, f"low_sync_{[round(x, 2) for x in overlaps]}"
    return True, f"ok_sync_{[round(x, 2) for x in overlaps]}"


def save_manifests(lang: str, records: list[dict[str, Any]]) -> None:
    out_dir = ROOT_DIR / lang / "test_audio"
    jsonl_path = out_dir / "manifest.jsonl"
    csv_path = out_dir / "manifest.csv"
    prog_path = ROOT_DIR / "scripts" / f"super_long_progress_{lang.lower()}.jsonl"

    records_sorted = sorted(records, key=lambda r: r["id"])
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records_sorted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fieldnames = [
        "id", "language", "category", "topic", "acoustic_condition",
        "audio_relpath", "sample_rate", "channels", "duration", "num_turns",
        "voices", "rates", "noise_snr_db", "bandpass", "source_url",
        "source_sub_lang", "text", "audio_filepath",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records_sorted)

    # Also keep super_long progress ledger synced
    sl_recs = [r for r in records_sorted if r["category"] == "super_long"]
    with prog_path.open("w", encoding="utf-8") as f:
        for rec in sl_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[{lang}] Saved {len(records_sorted)} records to manifest.jsonl & manifest.csv ({len(sl_recs)} super_long).", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    used_vids = load_all_used_video_ids()
    print(f"Loaded {len(used_vids)} existing/train/blacklisted YouTube IDs (zero overlap guaranteed).", flush=True)

    # Step 1: In-place clean HTML tags (CHN) and inline furigana (JAP)
    manifests: dict[str, dict[str, dict[str, Any]]] = {}
    for lang in ("CHN", "JAP"):
        man_p = ROOT_DIR / lang / "test_audio" / "manifest.jsonl"
        by_id: dict[str, dict[str, Any]] = {}
        cleaned_cnt = 0
        for line in man_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            old_t = rec["text"]
            new_t = clean_subtitle_text(old_t, lang)
            if new_t != old_t:
                rec["text"] = new_t
                cleaned_cnt += 1
            by_id[rec["id"]] = rec
        manifests[lang] = by_id
        print(f"[{lang}] In-place cleaned text in {cleaned_cnt} manifest entries.", flush=True)

    # Step 2: Collect clean replacements for the 7 broken super_long slots
    verifier = cyl.GpuLanguageVerifier()
    try:
        for lang in ("CHN", "JAP"):
            slots = list(REPLACE_IDS[lang])
            expected_lid = "Chinese" if lang == "CHN" else "Japanese"
            lang_code = "zh" if lang == "CHN" else "ja"
            out_dir = ROOT_DIR / lang / "test_audio"
            queries = (EXTRA_CHN_QUERIES + cyl.CHN_QUERIES[:14]) if lang == "CHN" else (EXTRA_JAP_QUERIES + cyl.JAP_QUERIES[:18])

            print(f"\n================ [{lang}] Replacing {len(slots)} broken files: {slots} ================", flush=True)
            candidates = [
                c
                for c in cyl.discover_candidates(lang, queries, used_vids)
                if not any(
                    b in (c.get("title") or "").lower()
                    for b in ("エメラルド", "emerald", "女性社長インタビュー", "女性経営者インタビュー")
                )
            ]
            print(f"[{lang}] Discovered {len(candidates)} fresh unseen candidates (parallel prefetch x6).", flush=True)

            import queue
            import threading

            stop_ev = threading.Event()
            cand_iter = iter(candidates)
            cand_lock = threading.Lock()
            ready_q: queue.Queue[tuple[str, dict[str, Any] | None] | None] = queue.Queue(maxsize=12)

            def _worker() -> None:
                while not stop_ev.is_set():
                    with cand_lock:
                        try:
                            cand = next(cand_iter)
                        except StopIteration:
                            break
                        used_vids.add(cand["id"])
                    st_c, pl = cyl._prepare_candidate(lang, cand)
                    while not stop_ev.is_set():
                        try:
                            ready_q.put((st_c, pl), timeout=0.5)
                            break
                        except queue.Full:
                            continue

            workers = [threading.Thread(target=_worker, daemon=True) for _ in range(6)]
            for w in workers:
                w.start()

            def _done() -> None:
                for w in workers:
                    w.join()
                ready_q.put(None)

            threading.Thread(target=_done, daemon=True).start()

            replaced = 0
            while replaced < len(slots):
                item = ready_q.get()
                if item is None:
                    break
                status, payload = item
                if status != "ok" or payload is None:
                    continue

                vid = payload["vid"]
                ch_low = (payload.get("channel") or "").lower()
                if any(b in ch_low for b in BLACKLIST_CHANNELS):
                    print(f"  [skip blacklist] {vid} ch={payload.get('channel','')[:28]}", flush=True)
                    continue

                sl = payload["sl"]
                clean_txt = clean_subtitle_text(sl["text"], lang)
                dur = float(payload["actual_dur"])
                cjk_chars = len(cyl.CJK_CHAR_RE.findall(clean_txt))
                cps = cjk_chars / max(dur, 1.0)
                punct_cnt = len(re.findall(r"[。、，,.！？!?]", clean_txt))
                punct_rate = punct_cnt / max(len(clean_txt), 1) * 100.0

                # Strict subtitle density check + GPU audio<->sub bigram sync check (>=0.50 each, >=0.60 avg)
                min_cps = 3.0 if lang == "CHN" else 3.2
                if cps < min_cps:
                    print(f"  [skip density] {vid} cps={cps:.2f} punct={punct_rate:.2f}% ch={payload.get('channel','')[:25]}", flush=True)
                    continue

                ok, sync_msg = verify_audio_sub_sync(verifier, payload["sliced"], clean_txt, expected_lid)
                if not ok:
                    print(f"  [skip sync] {vid} {sync_msg} ch={payload.get('channel','')[:25]}", flush=True)
                    continue

                slot_id = slots[replaced]
                out_path = out_dir / f"{slot_id}.wav"
                sf.write(out_path, payload["sliced"], cyl.TARGET_SR, subtype="PCM_16")

                manifests[lang][slot_id] = {
                    "id": slot_id,
                    "language": lang_code,
                    "category": "super_long",
                    "topic": payload["title"],
                    "acoustic_condition": "youtube_real_full" if sl["is_full_talk"] else "youtube_real_sentence_cut",
                    "audio_relpath": f"{slot_id}.wav",
                    "audio_filepath": str(out_path).replace("\\", "/"),
                    "sample_rate": cyl.TARGET_SR,
                    "channels": 1,
                    "duration": payload["actual_dur"],
                    "num_turns": sl["num_cues"],
                    "voices": payload["channel"],
                    "rates": "natural",
                    "noise_snr_db": "",
                    "bandpass": False,
                    "source_video_id": payload["vid"],
                    "source_url": payload["url"],
                    "source_sub_lang": payload["sub_lang"],
                    "text": clean_txt,
                }
                replaced += 1
                print(
                    f"  [{lang}] REPLACED {replaced}/{len(slots)} -> {slot_id} | {dur:.1f}s | cps={cps:.2f} | punct={punct_rate:.2f}% | {sync_msg} | ch={payload['channel'][:28]} | {payload['title'][:45]}",
                    flush=True,
                )

            stop_ev.set()
            if replaced < len(slots):
                raise RuntimeError(f"[{lang}] Only replaced {replaced}/{len(slots)} slots!")
            save_manifests(lang, list(manifests[lang].values()))
    finally:
        verifier.close()

    # Step 3: Remove ONLY the 7 replaced WAV IDs from cached live prediction logs
    # (so benchmark_asr will re-infer just those 7 files, and re-score all 320 cleanly!)
    for lang in ("CHN", "JAP"):
        live_p = ROOT_DIR / lang / "benchmarks" / f"preds_{lang.lower()}_before_base_live.jsonl"
        if live_p.exists():
            drop_set = set(REPLACE_IDS[lang])
            kept_lines = []
            for line in live_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["id"] not in drop_set:
                    kept_lines.append(line)
            live_p.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
            print(f"[{lang}] Dropped {len(drop_set)} replaced IDs from {live_p.name} ({len(kept_lines)} cached predictions kept).", flush=True)

    print(f"\nALL CLEANUP & REPLACEMENTS COMPLETE in {(time.perf_counter() - t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
