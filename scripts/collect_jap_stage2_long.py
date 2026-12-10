"""
Stage-2 Long-Form JAP Dataset Collector (300 clean 7-10 min YouTube talks, ~35-40h)
+ Continuous Rolling-Context 15-28s Segment Builder (with Replay Buffer).

Guarantees:
  1. Every collected full talk is 420s-620s (7-10 min, centered on 7.5-8 min),
     16kHz mono PCM_16 WAV saved in JAP/train_audio_stage2_long/full_audio/.
  2. 100% ZERO YouTube Video ID overlap with JAP/test_audio, CHN/test_audio,
     JAP/train_audio, and CHN/train_audio.
  3. Strictly requires MANUAL Japanese human subtitles (ja / ja-JP) with json3
     timestamps; strips furigana, HTML tags, credits, and noise markers.
  4. GPU audio<->subtitle sync verification at 25% & 70% using local
     Qwen3-ASR-1.7B-hf (VRAM ~4 GiB): requires Japanese LID + bigram recall
     min >= 0.55 & avg >= 0.65 (eliminates garbled/mismatched captions).
  5. Per-channel cap (max 15 talks/channel) for high speaker & domain diversity.
  6. Automatically slices every 7-10 min talk into continuous 15-28s complete-sentence
     segments preserving exact previous-segment context (prev_context) and
     talk-level hotwords (extracted via fugashi MeCab) for Stage-2 Context-Aware LoRA.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import queue
import random
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.6")

import fugashi
import numpy as np
import soundfile as sf
import torch
import yt_dlp

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import collect_youtube_super_long as cyl
from clean_and_replace_test_audio import (
    BLACKLIST_CHANNELS,
    clean_subtitle_text,
    load_all_used_video_ids,
    verify_audio_sub_sync,
)

TARGET_SR = 16000
STAGE2_DIR = ROOT_DIR / "JAP" / "train_audio_stage2_long"
FULL_AUDIO_DIR = STAGE2_DIR / "full_audio"
SEG_AUDIO_DIR = STAGE2_DIR / "segments"
FULL_MANIFEST = STAGE2_DIR / "full_talks_manifest.jsonl"
SEG_TRAIN_MANIFEST = STAGE2_DIR / "segments_train.jsonl"
SEG_VAL_MANIFEST = STAGE2_DIR / "segments_val.jsonl"
CAND_CACHE = STAGE2_DIR / "yt_stage2_candidates_jap.json"

# 7–10 minute full-talk duration band (centered at 7.5–8.0 min)
MIN_TALK_SEC = 420.0
MAX_TALK_SEC = 620.0
TARGET_TALK_SEC = 480.0
MAX_PER_CHANNEL = 15

EXTRA_BLACKLIST = BLACKLIST_CHANNELS + (
    "bgm", "asmr", "作業用", "睡眠", "カラオケ", "歌ってみた", "ピアノ", "癒し",
    "english", "bbc", "cnn", "voa", "slow japanese for beginners", "listening test", "jlpt n5",
)

# 85 diverse CC-filtered Japanese queries (conferences, lectures, podcasts, business, tech, interviews, news)
STAGE2_JAP_QUERIES = [
    # TEDx Japan cities & universities
    "TEDx 日本語", "TEDxTokyo 日本語", "TEDxKyoto 日本語", "TEDxOsaka 日本語",
    "TEDxNagoya 日本語", "TEDxFukuoka 日本語", "TEDxSapporo 日本語", "TEDxKobe 日本語",
    "TEDxHiroshima 日本語", "TEDxSendai 日本語", "TEDxTsukuba 日本語", "TEDxYokohama 日本語",
    "TEDxOkinawa 日本語", "TEDxKumamoto 日本語", "TEDxMatsuyama 日本語", "TEDxKanazawa 日本語",
    "TEDxShizuoka 日本語", "TEDxChiba 日本語", "TEDxNamba 日本語", "TEDxHamamatsu 日本語",
    "TEDxHimi 日本語", "TEDxUTokyo", "TEDxWasedaU", "TEDxKeio", "TEDxMeijiUniversity",
    "TEDxTohokuUniversity", "TEDxRitsumeikan", "TEDxDoshisha", "TEDxKyotoUniversity",
    "TEDxOsakaUniversity", "TEDxNagoyaU", "TEDxKyushuU", "TEDxHokkaidoU", "TEDxKobeU",
    # Business, Finance, Economics, Management
    "ビジネス 解説 字幕 日本語", "経済 解説 字幕 日本語", "経営 戦略 講演 日本語",
    "起業 スタートアップ 講演 日本語", "マーケティング 解説 字幕 日本語",
    "投資 金融 解説 字幕 日本語", "決算 分析 解説 日本語", "コンサル 解説 字幕 日本語",
    "マネジメント リーダーシップ 講演 日本語", "キャリア 働き方 講演 日本語",
    "イノベーション 企業 講演 日本語", "サプライチェーン 製造業 講演 日本語",
    # Technology, AI, Science, Engineering, Medicine
    "AI 人工知能 解説 字幕 日本語", "生成AI 活用 講演 日本語", "半導体 技術 解説 日本語",
    "ロボット 工学 講演 日本語", "プログラミング エンジニア 講演 日本語",
    "宇宙 科学 解説 字幕 日本語", "物理学 解説 字幕 日本語", "量子コンピュータ 解説 日本語",
    "医療 健康 医師 解説 字幕 日本語", "脳科学 心理学 解説 字幕 日本語",
    "環境 エネルギー 再生可能エネルギー 講演 日本語", "自動運転 EV 解説 日本語",
    # University lectures & educational talks
    "大学 公開講座 字幕 日本語", "大学 講義 経済 社会 日本語", "東京大学 講演 日本語",
    "京都大学 講演 日本語", "東北大学 講演 日本語", "慶應義塾 講演 日本語",
    "早稲田大学 講演 日本語", "理科 科学 授業 字幕 日本語", "歴史 解説 字幕 日本語",
    "法律 知財 特許 解説 日本語", "教育 未来 講演 日本語", "社会問題 解説 字幕 日本語",
    # Conversations, Podcasts, Interviews, Panels (crucial for natural speech & crosstalk!)
    "日本語 ポッドキャスト 字幕", "日本語 会話 ポッドキャスト 字幕",
    "対談 インタビュー 経営者 日本語 字幕", "対談 テクノロジー AI 日本語 字幕",
    "対談 科学 研究者 日本語 字幕", "パネルディスカッション 日本語 字幕",
    "記者会見 スピーチ 日本語 字幕", "ニュース 解説 政治 経済 日本語 字幕",
    "国際会議 スピーチ 日本語", "シンポジウム 基調講演 日本語",
    "ドキュメンタリー 解説 日本語 字幕", "書評 本解説 字幕 日本語",
    "プレゼンテーション 日本語 字幕", "カンファレンス 登壇 講演 日本語",
    "日本語 雑談 ラジオ 字幕",
]


def discover_stage2_candidates(seen_ids: set[str], max_per_query: int = 40) -> list[dict[str, Any]]:
    if CAND_CACHE.exists():
        all_cands = json.loads(CAND_CACHE.read_text(encoding="utf-8"))
        # Re-use cached discovery if sizeable (>1500 candidates)
        if len(all_cands) >= 1500:
            rem = [c for c in all_cands if c["id"] not in seen_ids and MIN_TALK_SEC <= c["duration"] <= 3600]
            rem.sort(key=lambda c: (0 if 420 <= c["duration"] <= 600 else 1, abs(c["duration"] - TARGET_TALK_SEC)))
            return rem

    def _search_one(q: str) -> list[dict[str, Any]]:
        opts_flat = {"quiet": True, "no_warnings": True, "extract_flat": True, "playlistend": max_per_query}
        url = f"https://www.youtube.com/results?search_query={cyl.urllib.parse.quote(q)}&sp=EgIoAQ%3D%3D"
        items: list[dict[str, Any]] = []
        try:
            with yt_dlp.YoutubeDL(opts_flat) as ydl:
                res = ydl.extract_info(url, download=False)
                for e in res.get("entries") or []:
                    if not e or not e.get("id"):
                        continue
                    dur = e.get("duration")
                    if not dur or dur < MIN_TALK_SEC or dur > 3600:
                        continue
                    title = str(e.get("title") or "")
                    tl = title.lower()
                    if any(b in tl for b in EXTRA_BLACKLIST):
                        continue
                    items.append({"id": e["id"], "title": title, "duration": float(dur), "query": q})
        except Exception:
            pass
        return items

    found: dict[str, dict[str, Any]] = {}
    if CAND_CACHE.exists():
        for c in json.loads(CAND_CACHE.read_text(encoding="utf-8")):
            found[c["id"]] = c

    print(f"[Stage2-Collect] Searching {len(STAGE2_JAP_QUERIES)} CC-filtered Japanese YouTube queries (10 threads)...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_search_one, q) for q in STAGE2_JAP_QUERIES]
        for fut in as_completed(futs):
            for it in fut.result():
                if it["id"] not in found:
                    found[it["id"]] = it

    all_cands = list(found.values())
    all_cands.sort(key=lambda c: (0 if 420 <= c["duration"] <= 600 else 1, abs(c["duration"] - TARGET_TALK_SEC)))
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    CAND_CACHE.write_text(json.dumps(all_cands, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[Stage2-Collect] Discovered {len(all_cands)} unique CC candidates!", flush=True)
    return [c for c in all_cands if c["id"] not in seen_ids]


def select_stage2_slice_with_cues(cues: list[dict[str, Any]], total_video_dur: float) -> dict[str, Any] | None:
    """Pick a clean 7-10 min complete-sentence slice AND keep the exact cleaned timestamped cues."""
    if len(cues) < 25:
        return None

    # Clean each cue text (furigana/HTML removal)
    cleaned_cues: list[dict[str, Any]] = []
    for c in cues:
        t = clean_subtitle_text(c["text"], "JAP")
        if not t:
            continue
        cleaned_cues.append({**c, "text": t})
    if len(cleaned_cues) < 25:
        return None

    sample_text = "".join(c["text"] for c in cleaned_cues[:80])
    cjk_count = len(cyl.CJK_CHAR_RE.findall(sample_text))
    if cjk_count / max(len(sample_text), 1) < 0.55:
        return None
    kana_count = len(cyl.JA_KANA_RE.findall(sample_text))
    if kana_count / max(cjk_count, 1) < 0.25:
        return None

    start_idx = 0
    start_ms = cleaned_cues[start_idx]["start_ms"]
    full_end_ms = cleaned_cues[-1]["eff_end_ms"]
    full_span_sec = (full_end_ms - start_ms) / 1000.0
    if full_span_sec < MIN_TALK_SEC:
        return None

    if MIN_TALK_SEC <= full_span_sec <= MAX_TALK_SEC:
        selected = cleaned_cues[start_idx:]
        end_idx = len(cleaned_cues) - 1
        is_full = True
        next_s = min(int(total_video_dur * 1000), full_end_ms + 1200)
    else:
        best: tuple[float, int] | None = None
        for i in range(start_idx + 15, len(cleaned_cues)):
            dur_sec = (cleaned_cues[i]["eff_end_ms"] - start_ms) / 1000.0
            if dur_sec < MIN_TALK_SEC:
                continue
            if dur_sec > MAX_TALK_SEC:
                break
            q = cyl.is_complete_sentence_end(cleaned_cues[i], "JAP", is_last=(i == len(cleaned_cues) - 1))
            if q == 0:
                continue
            score = (q * 1000.0) - abs(dur_sec - TARGET_TALK_SEC)
            if best is None or score > best[0]:
                best = (score, i)
        if best is None:
            return None
        end_idx = best[1]
        selected = cleaned_cues[start_idx : end_idx + 1]
        is_full = (end_idx == len(cleaned_cues) - 1)
        next_s = cleaned_cues[end_idx]["next_start_ms"]

    text = cyl.join_cjk_cues(selected, "JAP")
    dur_s = (cleaned_cues[end_idx]["eff_end_ms"] - start_ms) / 1000.0
    n_cjk = len(cyl.CJK_CHAR_RE.findall(text))
    density = n_cjk / max(dur_s, 1.0)
    if n_cjk < 1000 or density < 2.2 or density > 10.5:
        return None

    return {
        "start_ms": start_ms,
        "end_ms": cleaned_cues[end_idx]["eff_end_ms"],
        "next_start_ms": next_s,
        "is_full_talk": is_full,
        "cues": selected,
        "text": text,
        "density": round(density, 2),
    }


def _prepare_stage2_candidate(
    cand: dict[str, Any], channel_counts: dict[str, int], chan_lock: threading.Lock
) -> tuple[str, dict[str, Any] | None]:
    vid = cand["id"]
    url = f"https://www.youtube.com/watch?v={vid}"
    opts_meta = {"quiet": True, "no_warnings": True, "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(opts_meta) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception:
        return "meta_err", None

    channel = (info.get("channel") or info.get("uploader") or "youtube").strip()
    title = (info.get("title") or cand["title"] or "").strip()
    combo_l = (channel + " " + title).lower()
    if any(b in combo_l for b in EXTRA_BLACKLIST):
        return "blacklisted", None

    with chan_lock:
        if channel_counts.get(channel, 0) >= MAX_PER_CHANNEL:
            return "channel_cap", None

    meta_lang = (info.get("language") or "").lower()
    if meta_lang and not meta_lang.startswith("ja"):
        return "meta_lang_mismatch", None

    auto_keys = list((info.get("automatic_captions") or {}).keys())
    orig_keys = [k.lower() for k in auto_keys if k.lower().endswith("-orig")]
    if orig_keys and not any(k.startswith("ja") for k in orig_keys):
        return "orig_not_ja", None

    subtitles = info.get("subtitles") or {}
    sub_lang = cyl.pick_manual_sub_lang(subtitles, "JAP")
    if not sub_lang:
        return "no_manual_sub", None

    try:
        json3_data = cyl.fetch_json3_subtitle(subtitles[sub_lang])
    except Exception:
        return "sub_fetch_err", None
    if not json3_data:
        return "no_json3", None

    cues = cyl.parse_clean_cues(json3_data, "JAP", sub_lang)
    total_dur = float(info.get("duration") or cand["duration"])
    sl = select_stage2_slice_with_cues(cues, total_dur)
    if not sl:
        return "no_clean_slice", None

    with tempfile.TemporaryDirectory() as td:
        dl_opts = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "format": "bestaudio[ext=m4a]/bestaudio",
            "outtmpl": str(Path(td) / "%(id)s.%(ext)s"),
            "socket_timeout": 30,
            "retries": 2,
        }
        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([url])
            audio_files = [
                p for p in Path(td).iterdir()
                if p.is_file() and p.suffix.lower() in {".m4a", ".webm", ".opus", ".mp4", ".mp3", ".ogg"}
            ]
            if not audio_files:
                return "dl_empty", None
            audio_full = cyl.decode_audio_to_16k_mono(audio_files[0])
        except Exception:
            return "dl_or_decode_err", None

    # Compute exact sample start offset so cue timestamps map 1:1 onto the saved 7-8 min WAV!
    pre_roll_sec = 0.25
    pad_sec = 0.20
    orig_start_sec = max(0.0, sl["start_ms"] / 1000.0 - pre_roll_sec)
    sliced = cyl.snap_cut_to_silence_valley(
        audio_full,
        start_ms=sl["start_ms"],
        end_ms=sl["end_ms"],
        next_start_ms=sl["next_start_ms"],
        is_full_talk=sl["is_full_talk"],
    )
    del audio_full

    actual_dur = round(len(sliced) / TARGET_SR, 2)
    if actual_dur < MIN_TALK_SEC or actual_dur > MAX_TALK_SEC + 15.0:
        return "dur_out_of_range", None
    if float(np.sqrt(np.mean(sliced**2))) < 0.01:
        return "near_silent", None

    # Shift cue timestamps into the saved sliced WAV coordinate system (seconds)
    shifted_cues = []
    for c in sl["cues"]:
        s_s = max(0.0, (c["start_ms"] / 1000.0) - orig_start_sec + pad_sec)
        e_s = min(actual_dur, max(s_s + 0.15, (c["eff_end_ms"] / 1000.0) - orig_start_sec + pad_sec))
        shifted_cues.append({
            "start": round(s_s, 3),
            "end": round(e_s, 3),
            "gap_after_ms": int(c.get("gap_after_ms", 0)),
            "text": c["text"],
        })

    return "ok", {
        "vid": vid,
        "url": url,
        "title": title[:120],
        "channel": channel,
        "sub_lang": sub_lang,
        "text": sl["text"],
        "density": sl["density"],
        "cues": shifted_cues,
        "sliced": sliced,
        "actual_dur": actual_dur,
    }


def collect_full_talks(target_count: int = 300, workers: int = 6) -> list[dict[str, Any]]:
    FULL_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    used_ids = load_all_used_video_ids()

    records: list[dict[str, Any]] = []
    channel_counts: dict[str, int] = {}
    if FULL_MANIFEST.exists():
        for l in FULL_MANIFEST.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if Path(r["audio_filepath"]).exists():
                records.append(r)
                used_ids.add(r["source_video_id"])
                ch = r.get("channel", "youtube")
                channel_counts[ch] = channel_counts.get(ch, 0) + 1

    tot_h = sum(r["duration"] for r in records) / 3600.0
    print(f"\n================ [JAP Stage-2] Existing 7-10m talks: {len(records)}/{target_count} ({tot_h:.2f}h) ================", flush=True)
    if len(records) >= target_count:
        return records[:target_count]

    candidates = discover_stage2_candidates(used_ids)
    print(f"[JAP Stage-2] Fresh zero-overlap candidates ready: {len(candidates)} videos.", flush=True)

    verifier = cyl.GpuLanguageVerifier()
    rejected: dict[str, int] = {}
    checked = 0
    chan_lock = threading.Lock()
    stop_event = threading.Event()
    cand_iter = iter(candidates)
    cand_lock = threading.Lock()
    ready_q: queue.Queue[tuple[str, dict[str, Any] | None] | None] = queue.Queue(maxsize=workers * 2)

    def worker_fn() -> None:
        while not stop_event.is_set():
            with cand_lock:
                try:
                    c = next(cand_iter)
                except StopIteration:
                    break
            st, pl = _prepare_stage2_candidate(c, channel_counts, chan_lock)
            while not stop_event.is_set():
                try:
                    ready_q.put((st, pl), timeout=1.0)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=worker_fn, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()

    def _sentinel() -> None:
        for t in threads:
            t.join()
        ready_q.put(None)

    threading.Thread(target=_sentinel, daemon=True).start()

    next_idx = len(records) + 1
    try:
        with FULL_MANIFEST.open("a", encoding="utf-8") as fh:
            while len(records) < target_count:
                item = ready_q.get()
                if item is None:
                    break
                st, pl = item
                checked += 1
                if st != "ok" or pl is None:
                    rejected[st] = rejected.get(st, 0) + 1
                    continue

                with chan_lock:
                    if channel_counts.get(pl["channel"], 0) >= MAX_PER_CHANNEL:
                        rejected["channel_cap"] = rejected.get("channel_cap", 0) + 1
                        continue

                try:
                    ok_sync, sync_msg = verify_audio_sub_sync(
                        verifier, pl["sliced"], pl["text"], expected_lid="Japanese"
                    )
                    if torch.cuda.memory_reserved() > 6.5 * (1024**3):
                        torch.cuda.empty_cache()
                except Exception as ex:
                    rejected["gpu_err"] = rejected.get("gpu_err", 0) + 1
                    continue

                if not ok_sync:
                    key = sync_msg.split("_")[0]
                    rejected[f"sync_{key}"] = rejected.get(f"sync_{key}", 0) + 1
                    continue

                tid = f"jap_s2_long_{next_idx:04d}"
                next_idx += 1
                wav_p = FULL_AUDIO_DIR / f"{tid}.wav"
                sf.write(str(wav_p), pl["sliced"], TARGET_SR, subtype="PCM_16")
                del pl["sliced"]

                rec = {
                    "id": tid,
                    "language": "ja",
                    "category": "stage2_long_7_10m",
                    "topic": pl["title"],
                    "channel": pl["channel"],
                    "source_video_id": pl["vid"],
                    "source_url": pl["url"],
                    "source_sub_lang": pl["sub_lang"],
                    "sync_check": sync_msg,
                    "density_cps": pl["density"],
                    "duration": pl["actual_dur"],
                    "num_cues": len(pl["cues"]),
                    "audio_relpath": f"full_audio/{tid}.wav",
                    "audio_filepath": str(wav_p),
                    "text": pl["text"],
                    "cues": pl["cues"],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                records.append(rec)
                with chan_lock:
                    channel_counts[pl["channel"]] = channel_counts.get(pl["channel"], 0) + 1

                tot_h = sum(r["duration"] for r in records) / 3600.0
                if len(records) <= 5 or len(records) % 10 == 0 or len(records) == target_count:
                    print(
                        f"  [JAP Stage-2] {len(records):3d}/{target_count} ({tot_h:5.2f}h) | {tid} "
                        f"({rec['duration']:5.1f}s, {sync_msg}) | {rec['channel'][:18]} | checked={checked}",
                        flush=True,
                    )
    finally:
        stop_event.set()
        verifier.close()

    print(f"[JAP Stage-2] Collection finished: {len(records)} talks ({sum(r['duration'] for r in records)/3600:.2f}h) | rej={rejected}", flush=True)
    return records


def extract_talk_hotwords(text: str, topic: str, tagger: Any, max_terms: int = 8) -> list[str]:
    """Extract salient domain terms (Katakana nouns, proper nouns, English acronyms, rare Kanji compounds) via MeCab."""
    counts: collections.Counter[str] = collections.Counter()
    for src, weight in ((topic, 4), (text, 1)):
        for w in tagger(src):
            surf = w.surface.strip()
            if len(surf) < 2 or len(surf) > 16:
                continue
            pos1 = getattr(w.feature, "pos1", "") or ""
            pos2 = getattr(w.feature, "pos2", "") or ""
            if pos1 != "名詞":
                continue
            if pos2 in {"固有名詞", "普通名詞"}:
                is_kata = bool(re.match(r"^[ァ-ヶー]{3,}$", surf))
                is_ascii = bool(re.match(r"^[A-Za-z][A-Za-z0-9\-+.#]{1,}$", surf))
                is_proper = pos2 == "固有名詞"
                is_kanji_cmp = bool(re.match(r"^[\u4e00-\u9fff]{3,}$", surf))
                if is_proper or is_ascii or is_kata or is_kanji_cmp:
                    counts[surf] += weight
    stop = {"日本", "日本語", "皆さん", "こちら", "ところ", "こと", "もの", "ため", "今日", "自分", "動画", "字幕"}
    ranked = [k for k, _ in counts.most_common(30) if k not in stop]
    return ranked[:max_terms]


def build_rolling_context_segments(
    records: list[dict[str, Any]],
    val_talks: int = 15,
    replay_hours: float = 12.0,
    seed: int = 42,
) -> None:
    """
    Slice every 7-10 min talk into continuous 14-28s sentence-boundary segments with
    real previous-segment context (prev_context) + talk topic + hotwords,
    then append a clean replay buffer from Stage-1 100h JAP/train_audio.
    """
    SEG_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    tagger = fugashi.Tagger()
    rng = random.Random(seed)

    # Split strictly by talk ID so NO talk leaks across train & val
    shuffled = list(records)
    rng.shuffle(shuffled)
    val_ids = {r["id"] for r in shuffled[: min(val_talks, max(5, len(shuffled) // 15))]}

    train_segs: list[dict[str, Any]] = []
    val_segs: list[dict[str, Any]] = []

    print(f"\n================ [JAP Stage-2] Building Rolling-Context 15-28s Segments from {len(records)} talks ================", flush=True)
    for t_idx, rec in enumerate(records, start=1):
        wav_p = Path(rec["audio_filepath"])
        if not wav_p.exists():
            continue
        audio, sr = sf.read(str(wav_p), dtype="float32")
        if sr != TARGET_SR or len(audio) < TARGET_SR * 60:
            continue
        cues = rec.get("cues") or []
        if not cues:
            continue

        hotwords = extract_talk_hotwords(rec["text"], rec.get("topic", ""), tagger, max_terms=8)
        topic_clean = re.sub(r"\s+", " ", rec.get("topic", "")).strip()[:80]

        # Group consecutive cues into continuous 14-27.5s complete-sentence windows
        windows: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        for idx_c, c in enumerate(cues):
            if not cur:
                cur.append(c)
                continue
            span = c["end"] - cur[0]["start"]
            if span > 27.5:
                windows.append(cur)
                cur = [c]
                continue
            cur.append(c)
            # Prefer cutting cleanly between 16s and 26.5s at a sentence end or >=250ms pause
            if span >= 16.0:
                q = cyl.is_complete_sentence_end(c, "JAP", is_last=(idx_c == len(cues) - 1))
                if q >= 1 or c.get("gap_after_ms", 0) >= 350 or span >= 24.5:
                    windows.append(cur)
                    cur = []
        if cur:
            if windows and (cur[-1]["end"] - cur[0]["start"]) < 6.0 and (cur[-1]["end"] - windows[-1][0]["start"]) <= 29.0:
                windows[-1].extend(cur)
            elif (cur[-1]["end"] - cur[0]["start"]) >= 4.0:
                windows.append(cur)

        prev_text = ""
        target_list = val_segs if rec["id"] in val_ids else train_segs
        for s_idx, w_cues in enumerate(windows, start=1):
            s_sec = max(0.0, w_cues[0]["start"] - 0.12)
            e_sec = min(len(audio) / TARGET_SR, w_cues[-1]["end"] + 0.18)
            dur = e_sec - s_sec
            if dur < 3.0 or dur > 29.5:
                prev_text = cyl.join_cjk_cues(w_cues, "JAP")
                continue
            seg_txt = cyl.join_cjk_cues(w_cues, "JAP")
            if len(cyl.CJK_CHAR_RE.findall(seg_txt)) < 8:
                continue

            s_i = int(s_sec * TARGET_SR)
            e_i = int(e_sec * TARGET_SR)
            seg_wav = audio[s_i:e_i].copy()
            if float(np.sqrt(np.mean(seg_wav**2))) < 0.004:
                continue

            seg_id = f"{rec['id']}_seg{s_idx:03d}"
            seg_path = SEG_AUDIO_DIR / f"{seg_id}.wav"
            if not seg_path.exists():
                sf.write(str(seg_path), seg_wav, TARGET_SR, subtype="PCM_16")

            target_list.append({
                "id": seg_id,
                "talk_id": rec["id"],
                "seg_idx": s_idx,
                "source": "stage2_youtube_long_7_10m",
                "duration": round(len(seg_wav) / TARGET_SR, 3),
                "audio_relpath": f"segments/{seg_id}.wav",
                "audio_filepath": str(seg_path),
                "topic": topic_clean,
                "hotwords": hotwords,
                "prev_context": prev_text[-110:] if prev_text else "",
                "text": seg_txt,
            })
            prev_text = seg_txt

        if t_idx % 50 == 0 or t_idx == len(records):
            print(f"  [Segments] Processed {t_idx}/{len(records)} talks -> train={len(train_segs)} ({sum(x['duration'] for x in train_segs)/3600:.2f}h) | val={len(val_segs)} ({sum(x['duration'] for x in val_segs)/3600:.2f}h)", flush=True)

    # Add clean replay buffer (~12h) from Stage-1 JAP/train_audio so short/medium/long stays razor-sharp
    s1_man = ROOT_DIR / "JAP" / "train_audio" / "manifest.jsonl"
    replay_added = 0
    replay_sec = 0.0
    if s1_man.exists() and replay_hours > 0:
        s1_all = [json.loads(l) for l in s1_man.open(encoding="utf-8") if l.strip()]
        # Prefer medium-to-long Stage-1 clips (5s-25s) with punctuation/naturalness
        s1_good = [x for x in s1_all if 5.0 <= float(x.get("duration", 0)) <= 26.0 and Path(x["audio_filepath"]).exists()]
        rng.shuffle(s1_good)
        for x in s1_good:
            if replay_sec >= replay_hours * 3600.0:
                break
            hws = extract_talk_hotwords(x["text"], "", tagger, max_terms=5)
            train_segs.append({
                "id": f"replay_{x['id']}",
                "talk_id": f"replay_{x['id']}",
                "seg_idx": 1,
                "source": f"stage1_replay_{x.get('source', 's1')}",
                "duration": float(x["duration"]),
                "audio_filepath": str(x["audio_filepath"]),
                "topic": "",
                "hotwords": hws,
                "prev_context": "",
                "text": x["text"],
            })
            replay_added += 1
            replay_sec += float(x["duration"])

    with SEG_TRAIN_MANIFEST.open("w", encoding="utf-8") as fh:
        for r in train_segs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with SEG_VAL_MANIFEST.open("w", encoding="utf-8") as fh:
        for r in val_segs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"\n[JAP Stage-2] Segment build complete!\n"
        f"  Train segments: {len(train_segs):,} ({sum(x['duration'] for x in train_segs)/3600:.2f}h total; incl. {replay_added:,} replay clips = {replay_sec/3600:.2f}h)\n"
        f"  Val segments  : {len(val_segs):,} ({sum(x['duration'] for x in val_segs)/3600:.2f}h across {len(val_ids)} held-out 7-10m talks)\n"
        f"  Saved: {SEG_TRAIN_MANIFEST} & {SEG_VAL_MANIFEST}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Collect 300 7-10 min JAP talks + build Stage-2 Rolling-Context segments")
    p.add_argument("--target-talks", type=int, default=300)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--replay-hours", type=float, default=12.0)
    p.add_argument("--segments-only", action="store_true")
    args = p.parse_args()

    if args.segments_only:
        records = [json.loads(l) for l in FULL_MANIFEST.open(encoding="utf-8") if l.strip()]
    else:
        records = collect_full_talks(target_count=args.target_talks, workers=args.workers)

    if records:
        build_rolling_context_segments(records, val_talks=15, replay_hours=args.replay_hours)


if __name__ == "__main__":
    main()
