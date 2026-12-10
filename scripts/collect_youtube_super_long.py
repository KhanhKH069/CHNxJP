"""
Collect 80 super_long (avg 500–600s) real human YouTube audio files each for
CHN (Mandarin) and JAP (Japanese) with verified manual human subtitles and
guaranteed complete-sentence start/end boundaries (NEVER cut mid-sentence).

Pipeline safeguards:
1. Searches diverse YouTube conference/TEDx/lecture/seminar/podcast queries with
   server-side Subtitles/CC filter (&sp=EgIoAQ%3D%3D).
2. Strictly requires MANUAL human subtitles (not YouTube automatic captions).
3. Verifies actual spoken audio language at 2 timestamps (25% & 70%) using local
   Qwen3-ASR-1.7B-hf on RTX A4000 (rejects English talks with translated subs,
   Cantonese talks for CHN, or music-only videos).
4. Prefers full talks naturally in [460s, 660s]; for longer talks, cuts strictly
   at verified complete-sentence boundaries (sentence-ending punctuation / JA
   polite endings + inter-cue pause) snapped to the acoustic RMS silence valley
   with smooth cosine fade-out.
5. Saves 16kHz, 16-bit PCM, mono WAV directly into CHN/test_audio/ and JAP/test_audio/
   with incremental resume ledger so interrupted runs never lose progress.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import queue
import re
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
import torch
import yt_dlp
from opencc import OpenCC
from transformers import AutoModelForMultimodalLM, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent
TARGET_SR = 16000
OPENCC_T2S = OpenCC("t2s")

# Target duration band for super_long (avg 500–600s)
MIN_DUR_SEC = 475.0
MAX_DUR_SEC = 650.0
TARGET_DUR_SEC = 560.0

# Diverse CC-filtered YouTube queries per language (conferences, lectures, talks, seminars)
CHN_QUERIES = [
    "TEDx 中文 演讲",
    "TEDx Beijing 演讲",
    "TEDx Shanghai 演讲",
    "TEDx Shenzhen 演讲",
    "TEDx Chengdu 演讲",
    "TEDx Suzhou 演讲",
    "TEDx Guangzhou 演讲",
    "TEDx Hangzhou 演讲",
    "TEDx Nanjing 演讲",
    "TEDx Xiamen 演讲",
    "TEDx Wuhan 演讲",
    "TEDx Taipei 中文",
    "TEDx NCCU 演讲",
    "TEDx NTU 中文",
    "TEDx Xinyi",
    "TEDx 人工智能 中文",
    "TEDx 科技 未来 中文",
    "TEDx 教育 心理 中文",
    "TEDx 商业 创业 中文",
    "TEDx 医学 健康 中文",
    "TEDx 环保 能源 中文",
    "TEDx 设计 艺术 中文",
    "一席 演讲",
    "造就 演讲",
    "李永乐老师 科普",
    "柴知道 科普",
    "回形针 科普",
    "小Lin说 经济",
    "商业 财经 分析 中文 字幕",
    "人工智能 大模型 讲座 中文",
    "半导体 芯片 科普 中文",
    "新能源 电动车 分析 中文",
    "纪录片 科技 历史 中文字幕",
    "人物 访谈 企业家 中文",
    "清华大学 公开课 讲座",
    "北京大学 讲座 演讲",
    "经济学 金融 科普 中文",
    "医学 科普 讲座 中文",
    "管理 职场 思维 演讲 中文",
    "历史 文化 讲解 中文",
]

JAP_QUERIES = [
    "TEDx 日本語",
    "TEDxTokyo 日本語",
    "TEDxKyoto 日本語",
    "TEDxOsaka 日本語",
    "TEDxNagoya 日本語",
    "TEDxMeijiUniversity",
    "TEDxWasedaU",
    "TEDxKeio",
    "TEDxUTokyo",
    "TEDxTohokuUniversity",
    "TEDxFukuoka",
    "TEDxSapporo",
    "TEDxKobe",
    "TEDxHiroshima",
    "TEDxTsukuba",
    "TEDxYokohama",
    "TEDxHimi",
    "TEDxSendai",
    "TEDxHamamatsu",
    "TEDxNamba",
    "TEDxRitsumeikan",
    "TEDxDoshisha",
    "TEDxKumamoto",
    "TEDxOkinawa",
    "講演 ビジネス セミナー 日本語",
    "講演 テクノロジー AI 日本語",
    "講演 経営 起業 日本語",
    "講演 教育 心理学 日本語",
    "講演 医療 健康 日本語",
    "講演 環境 エネルギー 日本語",
    "大学 公開講座 経済 日本語",
    "大学 講義 科学 技術 日本語",
    "ビジネス 解説 経済 日本語",
    "半導体 AI 解説 日本語",
    "インタビュー 経営者 対談 日本語",
    "日本語 ポッドキャスト 字幕",
    "歴史 解説 ドキュメンタリー 日本語",
    "プレゼンテーション 日本語 スピーチ",
    "スタートアップ ピッチ 日本語",
    "NHK 解説 科学 社会",
]

# Regexes to strip non-speech credits & stage directions
CREDIT_PATTERNS = re.compile(
    r"(听打|转录|校对|譯者|審譯|译者|审译|翻訳|校正|字幕制作|字幕組|字幕组|"
    r"Translator|Reviewer|Transcriber|Subtitles by|TEDx\s*Talks|http://|https://|www\.)",
    re.IGNORECASE,
)
BRACKET_NOISE = re.compile(
    r"[\(（\[【][^\)）\]】]{0,25}(拍手|掌声|笑声|笑|音楽|音乐|Music|Applause|Laughter|Cheer|Sigh|♪)[^\)）\]】]{0,15}[\)）\]】]|♪[^♪]*♪",
    re.IGNORECASE,
)
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]")
JA_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")

ZH_SENTENCE_END_RE = re.compile(r"[。！？!?…]+[”’」』）\)\"']*$|谢谢大家$|谢谢各位$|谢谢$")
ZH_BAD_END_RE = re.compile(r"[，、；：,:—\-]$|(的|了|和|与|及|在|把|被|将|向|对|于|给|从|因为|所以|但是|可是|如果|虽然|而且|或者|以及|不仅|然后|那么|就是|一个|这个|那个)$")

JA_SENTENCE_END_RE = re.compile(
    r"([。！？!?…]+|"
    r"(です|ます|ました|でした|ません|ませんでした|でしょう|ください|下さい|"
    r"思います|思いました|あります|ありました|います|いました|"
    r"なります|なりました|できます|できました|いきます|いきました|"
    r"きました|きます|ございます|ございました|いただきました|"
    r"ありがとうございました|ありがとうございます|お願いします|お願いいたします|"
    r"なんです|なのです|わけです|ものです|はずです|つもりです|と思います|"
    r"ですね|ますね|ですよ|ますよ|ですか|ますか|でしょうか|ましょう|"
    r"んだ|のだ|った|した|いる|ある|なる|できる))[」』”’）\)\"']*$"
)
JA_BAD_END_RE = re.compile(r"[、，,:：\-—]$|(の|が|を|に|へ|と|で|や|から|まで|より|けど|けれど|けれども|ので|のに|ながら|たり|て|って|という|ような|ような気|そして|しかし|または|あるいは)$")


class GpuLanguageVerifier:
    """Uses local Qwen3-ASR-1.7B-hf on RTX A4000 to verify actual spoken language."""

    def __init__(self) -> None:
        model_dir = ROOT_DIR / "CHN" / "models" / "Qwen3-ASR-1.7B-hf"
        print(f"[LID] Loading local Qwen3-ASR-1.7B-hf from {model_dir} (bf16)...", flush=True)
        self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, local_files_only=True
        ).to("cuda").eval()

    def detect_language(self, audio_16k: np.ndarray, expected: str) -> tuple[bool, list[str]]:
        """Check spoken language at 25% and 70% timestamps (12s clips each)."""
        n = len(audio_16k)
        clip_len = int(12.0 * TARGET_SR)
        if n < clip_len * 2:
            return False, ["too_short"]

        starts = [int(n * 0.25), int(n * 0.70)]
        detected: list[str] = []
        for s in starts:
            seg = audio_16k[s : min(n, s + clip_len)]
            # Skip near-silent window by shifting slightly if needed
            if float(np.sqrt(np.mean(seg**2))) < 0.005:
                s2 = min(max(0, s + int(15.0 * TARGET_SR)), n - clip_len)
                seg = audio_16k[s2 : s2 + clip_len]
            inputs = self.processor.apply_transcription_request(audio=seg).to(
                "cuda", torch.bfloat16
            )
            with torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=32)
            gen = out[:, inputs["input_ids"].shape[1] :]
            parsed = self.processor.decode(gen, return_format="parsed")[0]
            lang_name = (parsed.get("language") or "Unknown").strip()
            detected.append(lang_name)
        ok = all(d.lower() == expected.lower() for d in detected)
        return ok, detected

    def close(self) -> None:
        del self.model, self.processor
        gc.collect()
        torch.cuda.empty_cache()


def decode_audio_to_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode any container (m4a/webm/opus/mp3/wav) to 16kHz mono float32 via PyAV."""
    container = av.open(str(audio_path))
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=TARGET_SR
    )
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1).astype(np.float32))
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def pick_manual_sub_lang(subtitles: dict[str, Any], lang: str) -> str | None:
    if not subtitles:
        return None
    keys = list(subtitles.keys())
    if lang == "CHN":
        # Strongly prefer Simplified Chinese first, then Taiwan Mandarin; exclude Cantonese zh-HK
        prefs = ["zh-CN", "zh-Hans", "zh", "zh-SG", "zh-TW", "zh-Hant"]
        for p in prefs:
            if p in subtitles:
                return p
        for k in keys:
            kl = k.lower()
            if kl.startswith("zh") and "hk" not in kl and "yue" not in kl:
                return k
        return None
    else:
        prefs = ["ja", "ja-JP"]
        for p in prefs:
            if p in subtitles:
                return p
        for k in keys:
            if k.lower().startswith("ja"):
                return k
        return None


def fetch_json3_subtitle(sub_formats: list[dict[str, Any]]) -> dict[str, Any] | None:
    url = None
    for fmt in sub_formats:
        if fmt.get("ext") == "json3" and fmt.get("url"):
            url = fmt["url"]
            break
    if not url:
        return None
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_clean_cues(json3_data: dict[str, Any], lang: str, sub_lang: str) -> list[dict[str, Any]]:
    """Parse json3 events into clean spoken cues with non-overlapping timestamps."""
    raw_cues: list[dict[str, Any]] = []
    for ev in json3_data.get("events", []):
        segs = ev.get("segs")
        if not segs or "tStartMs" not in ev:
            continue
        text = "".join(s.get("utf8", "") for s in segs)
        text = re.sub(r"<[^>]+>", "", text)
        text = text.replace("\r", " ").replace("\n", " ")
        text = BRACKET_NOISE.sub("", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        if CREDIT_PATTERNS.search(text):
            continue
        # Remove pure punctuation/music markers
        if not CJK_CHAR_RE.search(text) and len(re.sub(r"[^A-Za-z0-9]", "", text)) < 2:
            continue
        # Normalize Traditional Chinese -> Simplified Chinese for CHN consistency
        if lang == "CHN" and ("tw" in sub_lang.lower() or "hant" in sub_lang.lower()):
            text = OPENCC_T2S.convert(text)
        start_ms = int(ev["tStartMs"])
        dur_ms = int(ev.get("dDurationMs", 2000))
        raw_cues.append(
            {"start_ms": start_ms, "end_ms": start_ms + max(dur_ms, 200), "text": text}
        )

    raw_cues.sort(key=lambda c: c["start_ms"])
    # Deduplicate overlapping identical cues & compute effective end_ms
    cues: list[dict[str, Any]] = []
    for c in raw_cues:
        if cues and c["text"] == cues[-1]["text"] and abs(c["start_ms"] - cues[-1]["start_ms"]) < 500:
            continue
        cues.append(c)

    for i in range(len(cues)):
        if i + 1 < len(cues):
            next_s = cues[i + 1]["start_ms"]
            cues[i]["eff_end_ms"] = min(cues[i]["end_ms"], next_s) if next_s > cues[i]["start_ms"] else cues[i]["end_ms"]
            cues[i]["gap_after_ms"] = max(0, next_s - cues[i]["eff_end_ms"])
            cues[i]["next_start_ms"] = next_s
        else:
            cues[i]["eff_end_ms"] = cues[i]["end_ms"]
            cues[i]["gap_after_ms"] = 2000
            cues[i]["next_start_ms"] = cues[i]["end_ms"] + 2000
    return cues


def is_complete_sentence_end(cue: dict[str, Any], lang: str, is_last: bool) -> int:
    """
    Return quality score (0 = NOT safe to cut, 1 = good, 2 = ideal)
    for ending a clip after this cue without cutting mid-sentence.
    """
    txt = cue["text"].strip()
    gap = cue["gap_after_ms"]

    if is_last:
        # Even on last cue, reject obvious trailing conjunction/comma
        if lang == "CHN" and ZH_BAD_END_RE.search(txt):
            return 0
        if lang == "JAP" and JA_BAD_END_RE.search(txt):
            return 0
        return 2

    if lang == "CHN":
        if ZH_SENTENCE_END_RE.search(txt):
            return 2 if gap >= 150 else 1
        # Unpunctuated manual captions: require clear pause >= 750ms and no trailing connector
        if gap >= 750 and not ZH_BAD_END_RE.search(txt) and len(txt) >= 4:
            return 1
        return 0
    else:
        if re.search(r"[。！？!?…]+[」』”’）\)\"']*$", txt):
            return 2 if gap >= 150 else 1
        if JA_SENTENCE_END_RE.search(txt) and not JA_BAD_END_RE.search(txt):
            if gap >= 350:
                return 2
            if gap >= 120:
                return 1
        return 0


def join_cjk_cues(cues: list[dict[str, Any]], lang: str) -> str:
    """Join subtitle cues cleanly without injecting unnatural spaces between CJK chars."""
    parts: list[str] = []
    for c in cues:
        t = c["text"].strip()
        if not t:
            continue
        if not parts:
            parts.append(t)
            continue
        prev = parts[-1]
        # Keep space only if ASCII alphanumeric meets ASCII alphanumeric
        if prev[-1].isascii() and prev[-1].isalnum() and t[0].isascii() and t[0].isalnum():
            parts.append(" " + t)
        else:
            parts.append(t)
    joined = "".join(parts)
    # Clean stray spaces between CJK characters (common in TEDx captions)
    joined = re.sub(r"(?<=[\u4e00-\u9fff\u3040-\u30ff。、！？，：；「」『』（）])\s+(?=[\u4e00-\u9fff\u3040-\u30ff。、！？，：；「」『』（）])", "", joined)
    return joined.strip()


def select_sentence_safe_slice(
    cues: list[dict[str, Any]], lang: str, total_video_dur: float
) -> dict[str, Any] | None:
    """
    Pick a complete-sentence [start_ms, end_ms] slice with duration in [MIN_DUR_SEC, MAX_DUR_SEC].
    Returns slice metadata dict or None if no clean complete-sentence slice exists.
    """
    if len(cues) < 20:
        return None

    # Validate language script ratio in captions before downloading audio
    sample_text = "".join(c["text"] for c in cues[:80])
    cjk_count = len(CJK_CHAR_RE.findall(sample_text))
    if cjk_count / max(len(sample_text), 1) < 0.55:
        return None
    if lang == "JAP":
        kana_count = len(JA_KANA_RE.findall(sample_text))
        if kana_count / max(cjk_count, 1) < 0.25:
            return None
    else:
        kana_count = len(JA_KANA_RE.findall(sample_text))
        if kana_count > 10:
            return None

    start_idx = 0
    start_ms = cues[start_idx]["start_ms"]
    full_end_ms = cues[-1]["eff_end_ms"]
    full_span_sec = (full_end_ms - start_ms) / 1000.0

    # Case 1: Entire speech is already in our sweet spot [450s, 660s] -> take FULL talk!
    if MIN_DUR_SEC <= full_span_sec <= MAX_DUR_SEC:
        selected = cues[start_idx:]
        text = join_cjk_cues(selected, lang)
        if len(CJK_CHAR_RE.findall(text)) < 1100:
            return None
        return {
            "start_ms": start_ms,
            "end_ms": full_end_ms,
            "next_start_ms": min(int(total_video_dur * 1000), full_end_ms + 1200),
            "is_full_talk": True,
            "num_cues": len(selected),
            "text": text,
        }

    if full_span_sec < MIN_DUR_SEC:
        return None

    # Case 2: Longer video -> find the best verified complete-sentence boundary near TARGET_DUR_SEC
    best: tuple[float, int] | None = None
    for i in range(start_idx + 10, len(cues)):
        dur_sec = (cues[i]["eff_end_ms"] - start_ms) / 1000.0
        if dur_sec < MIN_DUR_SEC:
            continue
        if dur_sec > MAX_DUR_SEC:
            break
        q = is_complete_sentence_end(cues[i], lang, is_last=(i == len(cues) - 1))
        if q == 0:
            continue
        # Score: strongly prefer q=2 (explicit punctuation / clear polite ending + pause), closest to 550s
        score = (q * 1000.0) - abs(dur_sec - TARGET_DUR_SEC)
        if best is None or score > best[0]:
            best = (score, i)

    if best is None:
        return None

    end_idx = best[1]
    selected = cues[start_idx : end_idx + 1]
    text = join_cjk_cues(selected, lang)
    if len(CJK_CHAR_RE.findall(text)) < 1100:
        return None

    return {
        "start_ms": start_ms,
        "end_ms": cues[end_idx]["eff_end_ms"],
        "next_start_ms": cues[end_idx]["next_start_ms"],
        "is_full_talk": (end_idx == len(cues) - 1),
        "num_cues": len(selected),
        "text": text,
    }


def snap_cut_to_silence_valley(
    audio: np.ndarray,
    start_ms: int,
    end_ms: int,
    next_start_ms: int,
    is_full_talk: bool,
) -> np.ndarray:
    """Slice audio with safe pre-roll and silence-valley end snapping + cosine fade."""
    n = len(audio)
    s_idx = max(0, int((start_ms / 1000.0 - 0.25) * TARGET_SR))

    if is_full_talk:
        e_target = min(n, int((end_ms / 1000.0 + 0.65) * TARGET_SR))
        win_lo = max(s_idx + TARGET_SR, int((end_ms / 1000.0 + 0.05) * TARGET_SR))
        win_hi = min(n, e_target + int(0.4 * TARGET_SR))
    else:
        # Search for quietest 50ms frame right after sentence end, strictly before next sentence
        win_lo = max(s_idx + TARGET_SR, int((end_ms / 1000.0 - 0.05) * TARGET_SR))
        cap_ms = min(end_ms + 750, max(end_ms + 150, next_start_ms - 40))
        win_hi = min(n, int((cap_ms / 1000.0) * TARGET_SR))

    if win_hi > win_lo + int(0.06 * TARGET_SR):
        frame = int(0.05 * TARGET_SR)
        hop = int(0.01 * TARGET_SR)
        best_pos = win_lo
        best_rms = 1e9
        for pos in range(win_lo, win_hi - frame, hop):
            rms = float(np.sqrt(np.mean(audio[pos : pos + frame] ** 2)))
            if rms < best_rms:
                best_rms = rms
                best_pos = pos + frame // 2
        e_idx = best_pos
    else:
        e_idx = min(n, max(win_lo, win_hi))

    seg = audio[s_idx:e_idx].copy()
    if len(seg) < TARGET_SR:
        return np.zeros(0, dtype=np.float32)

    # Smooth 25ms fade-in and 35ms fade-out to eliminate clicks
    fi = min(int(0.025 * TARGET_SR), len(seg) // 4)
    fo = min(int(0.035 * TARGET_SR), len(seg) // 4)
    seg[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    seg[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    # Peak normalize safely to 0.90
    peak = float(np.max(np.abs(seg)))
    if peak > 1e-6:
        seg = seg * (0.90 / peak)

    # Pad 200ms clean leading & trailing silence
    pad = np.zeros(int(0.20 * TARGET_SR), dtype=np.float32)
    return np.concatenate([pad, seg, pad])


def discover_candidates(
    lang: str, queries: list[str], seen_ids: set[str], max_per_query: int = 35
) -> list[dict[str, Any]]:
    """Parallel flat-search across YouTube queries with CC filter, cached to disk."""
    cache_path = ROOT_DIR / "scripts" / f"yt_candidates_{lang.lower()}.json"
    if cache_path.exists():
        cands = json.loads(cache_path.read_text(encoding="utf-8"))
        cands = [c for c in cands if c["id"] not in seen_ids and MIN_DUR_SEC <= c["duration"] <= 2700]
        cands.sort(key=lambda c: (0 if 480 <= c["duration"] <= 650 else 1, abs(c["duration"] - TARGET_DUR_SEC)))
        return cands

    def _search_one(q: str) -> list[dict[str, Any]]:
        opts_flat = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "playlistend": max_per_query,
        }
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(q)}&sp=EgIoAQ%3D%3D"
        items: list[dict[str, Any]] = []
        try:
            with yt_dlp.YoutubeDL(opts_flat) as ydl:
                res = ydl.extract_info(url, download=False)
                for e in res.get("entries") or []:
                    if not e or not e.get("id"):
                        continue
                    dur = e.get("duration")
                    if not dur or dur < MIN_DUR_SEC or dur > 2700:
                        continue
                    items.append(
                        {
                            "id": e["id"],
                            "title": e.get("title") or "",
                            "duration": float(dur),
                            "query": q,
                        }
                    )
        except Exception as ex:
            print(f"  [search warn] {q}: {ex}", flush=True)
        return items

    found: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_search_one, q) for q in queries]
        for fut in as_completed(futs):
            for item in fut.result():
                vid = item["id"]
                if vid not in found:
                    found[vid] = item

    all_cands = list(found.values())
    all_cands.sort(key=lambda c: (0 if 480 <= c["duration"] <= 650 else 1, abs(c["duration"] - TARGET_DUR_SEC)))
    cache_path.write_text(json.dumps(all_cands, ensure_ascii=False, indent=1), encoding="utf-8")
    return [c for c in all_cands if c["id"] not in seen_ids]


def load_progress(progress_path: Path) -> list[dict[str, Any]]:
    if not progress_path.exists():
        return []
    recs: list[dict[str, Any]] = []
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return recs


def append_progress(progress_path: Path, rec: dict[str, Any]) -> None:
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _prepare_candidate(lang: str, cand: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """Worker-thread task: fetch metadata, validate manual sub + sentence slice, download & decode audio."""
    vid = cand["id"]
    url = f"https://www.youtube.com/watch?v={vid}"
    opts_meta = {"quiet": True, "no_warnings": True, "skip_download": True}

    try:
        with yt_dlp.YoutubeDL(opts_meta) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception:
        return "meta_err", None

    meta_lang = (info.get("language") or "").lower()
    if meta_lang:
        if lang == "CHN" and not meta_lang.startswith("zh"):
            return "meta_lang_mismatch", None
        if lang == "JAP" and not meta_lang.startswith("ja"):
            return "meta_lang_mismatch", None

    auto_keys = list((info.get("automatic_captions") or {}).keys())
    orig_keys = [k.lower() for k in auto_keys if k.lower().endswith("-orig")]
    if orig_keys:
        if lang == "CHN" and not any(k.startswith("zh") for k in orig_keys):
            return "orig_not_zh", None
        if lang == "JAP" and not any(k.startswith("ja") for k in orig_keys):
            return "orig_not_ja", None
        if "en-orig" in orig_keys and len(orig_keys) > 2:
            return "multidub_en", None

    subtitles = info.get("subtitles") or {}
    sub_lang = pick_manual_sub_lang(subtitles, lang)
    if not sub_lang:
        return "no_manual_sub", None

    try:
        json3_data = fetch_json3_subtitle(subtitles[sub_lang])
    except Exception:
        return "sub_fetch_err", None
    if not json3_data:
        return "no_json3", None

    cues = parse_clean_cues(json3_data, lang, sub_lang)
    total_dur = float(info.get("duration") or cand["duration"])
    sl = select_sentence_safe_slice(cues, lang, total_dur)
    if not sl:
        return "no_clean_sentence_slice", None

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
            audio_full = decode_audio_to_16k_mono(audio_files[0])
        except Exception:
            return "dl_or_decode_err", None

    sliced = snap_cut_to_silence_valley(
        audio_full,
        start_ms=sl["start_ms"],
        end_ms=sl["end_ms"],
        next_start_ms=sl["next_start_ms"],
        is_full_talk=sl["is_full_talk"],
    )
    del audio_full
    actual_dur = round(len(sliced) / TARGET_SR, 2)
    if actual_dur < MIN_DUR_SEC or actual_dur > MAX_DUR_SEC + 15:
        return "dur_out_of_range", None
    if float(np.sqrt(np.mean(sliced**2))) < 0.01:
        return "near_silent", None

    return "ok", {
        "vid": vid,
        "url": url,
        "title": (info.get("title") or cand["title"])[:80],
        "channel": info.get("channel") or info.get("uploader") or "youtube",
        "sub_lang": sub_lang,
        "sl": sl,
        "sliced": sliced,
        "actual_dur": actual_dur,
    }


def collect_for_language(
    lang: str,
    target_count: int,
    verifier: GpuLanguageVerifier,
    workers: int = 4,
) -> list[dict[str, Any]]:
    expected_lid = "Chinese" if lang == "CHN" else "Japanese"
    queries = CHN_QUERIES if lang == "CHN" else JAP_QUERIES
    lang_code = "zh" if lang == "CHN" else "ja"
    prefix = "chn_super_long" if lang == "CHN" else "jap_super_long"
    out_dir = ROOT_DIR / lang / "test_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = ROOT_DIR / "scripts" / f"super_long_progress_{lang.lower()}.jsonl"

    records = load_progress(progress_path)
    records = [r for r in records if (out_dir / r["audio_relpath"]).exists()]
    seen_video_ids = {r["source_video_id"] for r in records if r.get("source_video_id")}
    used_indices = {int(r["id"].split("_")[-1]) for r in records}

    print(f"\n================ [{lang}] Existing super_long: {len(records)}/{target_count} ================", flush=True)
    if len(records) >= target_count:
        return records[:target_count]

    print(f"[{lang}] Discovering YouTube CC candidates across {len(queries)} queries (8 threads)...", flush=True)
    candidates = discover_candidates(lang, queries, seen_video_ids)
    print(f"[{lang}] Candidate pool ready: {len(candidates)} unique videos (475s–2700s).", flush=True)

    checked = 0
    rejected_reasons: dict[str, int] = {}

    def rej(reason: str) -> None:
        rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1

    # Producer-consumer: worker threads prefetch & decode; main thread runs GPU LID & writes WAVs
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
            status, payload = _prepare_candidate(lang, c)
            while not stop_event.is_set():
                try:
                    ready_q.put((status, payload), timeout=1.0)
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

    while len(records) < target_count:
        item = ready_q.get()
        if item is None:
            break
        status, payload = item
        checked += 1
        if status != "ok" or payload is None:
            rej(status)
            continue

        sliced = payload["sliced"]
        try:
            lid_ok, lid_preds = verifier.detect_language(sliced, expected_lid)
        except Exception:
            rej("lid_err")
            continue
        if not lid_ok:
            rej(f"lid_{'_'.join(lid_preds)}")
            continue

        next_idx = 1
        while next_idx in used_indices:
            next_idx += 1
        used_indices.add(next_idx)

        sample_id = f"{prefix}_{next_idx:02d}"
        out_path = out_dir / f"{sample_id}.wav"
        sf.write(out_path, sliced, TARGET_SR, subtype="PCM_16")
        sl = payload["sl"]

        rec = {
            "id": sample_id,
            "language": lang_code,
            "category": "super_long",
            "topic": payload["title"],
            "acoustic_condition": "youtube_real_full" if sl["is_full_talk"] else "youtube_real_sentence_cut",
            "audio_relpath": f"{sample_id}.wav",
            "audio_filepath": str(out_path).replace("\\", "/"),
            "sample_rate": TARGET_SR,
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
            "text": sl["text"],
        }
        append_progress(progress_path, rec)
        records.append(rec)
        seen_video_ids.add(payload["vid"])

        end_preview = sl["text"][-26:]
        mode = "FULL" if sl["is_full_talk"] else "CUT "
        print(
            f"  [{lang}] {len(records):02d}/{target_count} | {sample_id} | {payload['actual_dur']:6.1f}s | {mode} | sub={payload['sub_lang']:<7} | ...{end_preview}",
            flush=True,
        )
        if len(records) % 20 == 0:
            merge_into_manifests(lang)

    stop_event.set()
    print(f"[{lang}] Finished pass: collected={len(records)}/{target_count}, checked={checked}, rejects={rejected_reasons}", flush=True)
    return records


def merge_into_manifests(lang: str) -> None:
    """Merge existing short/medium/long manifest + super_long progress into manifest.jsonl & manifest.csv."""
    out_dir = ROOT_DIR / lang / "test_audio"
    jsonl_path = out_dir / "manifest.jsonl"
    csv_path = out_dir / "manifest.csv"
    progress_path = ROOT_DIR / "scripts" / f"super_long_progress_{lang.lower()}.jsonl"

    by_id: dict[str, dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if (out_dir / rec["audio_relpath"]).exists():
                    by_id[rec["id"]] = rec
    for rec in load_progress(progress_path):
        if (out_dir / rec["audio_relpath"]).exists():
            by_id[rec["id"]] = rec

    records_sorted = sorted(by_id.values(), key=lambda r: r["id"])
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records_sorted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fieldnames = [
        "id",
        "language",
        "category",
        "topic",
        "acoustic_condition",
        "audio_relpath",
        "sample_rate",
        "channels",
        "duration",
        "num_turns",
        "voices",
        "rates",
        "noise_snr_db",
        "bandpass",
        "source_url",
        "source_sub_lang",
        "text",
        "audio_filepath",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records_sorted)

    by_cat: dict[str, list[float]] = {}
    for r in records_sorted:
        by_cat.setdefault(r["category"], []).append(float(r["duration"]))
    print(f"\n[{lang}] Updated manifest: {len(records_sorted)} total files")
    for cat in ("short", "medium", "long", "super_long"):
        durs = by_cat.get(cat, [])
        if durs:
            print(
                f"  - {cat:<10}: {len(durs):2d} files | min={min(durs):5.1f}s | max={max(durs):5.1f}s | avg={sum(durs)/len(durs):5.1f}s"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["CHN", "JAP", "both"], default="both")
    parser.add_argument("--limit", type=int, default=80)
    args = parser.parse_args()

    t0 = time.perf_counter()
    verifier = GpuLanguageVerifier()
    try:
        langs = ["CHN", "JAP"] if args.lang == "both" else [args.lang]
        for lang in langs:
            collect_for_language(lang, target_count=args.limit, verifier=verifier)
            merge_into_manifests(lang)
    finally:
        verifier.close()
    print(f"\nAll done in {(time.perf_counter() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
