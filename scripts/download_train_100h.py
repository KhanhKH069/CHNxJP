"""
Stream-download and build 100 hours of CHN and 100 hours of JAP ASR training data
directly into CHN/train_audio/ and JAP/train_audio/ (16kHz mono lossless FLAC + manifest.jsonl).

Key design features:
- Shards output clips into clips/000/, clips/001/, ... (1,000 files/folder) so Windows NTFS stays fast.
- Downloads ONE source shard at a time via huggingface_hub (hf-xet), extracts filtered 2–25s clips,
  flushes manifest.jsonl & state, then immediately deletes the temporary shard file (zero disk bloat).
- Full crash/resume support via scripts/train_100h_state.json.
- Prevents train/test leakage by excluding any YouTube video IDs present in test_audio/manifest.jsonl.

Default 100h mixes:
  CHN (100h):
    - Common Voice 22 (zh-CN): 8h  (CC0 punctuated anchor)
    - KeSpeech (8 accents):   12h  (regional Mandarin accents)
    - YODAS2 (zh000 manual):  20h  (YouTube talks, merged 5-22s, t2s normalized)
    - WenetSpeech (L_fixed):  60h+ (multi-domain meetings/podcasts/talks, auto top-up to 100h)

  JAP (100h):
    - Common Voice 22 (ja):   10h  (CC0 punctuated diverse speakers)
    - YODAS2 (ja000 manual):  35h  (YouTube talks, music-filtered, merged 5-22s)
    - ReazonSpeech wer_10.0:  55h+ (punctuated TV/talk/news WER<10%, auto top-up to 100h)
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download
from opencc import OpenCC
from scipy.signal import resample_poly

ROOT_DIR = Path(__file__).resolve().parent.parent
TARGET_SR = 16000
MIN_DUR = 2.0
MAX_DUR = 25.0
CLIPS_PER_DIR = 1000

OPENCC_T2S = OpenCC("t2s")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]")
JA_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
MUSIC_RE = re.compile(r"(♪|♫|\[音楽\]|\[音乐\]|\[Music\]|\(音楽\)|\(音乐\)|\(Music\)|（音楽）|（音乐）)", re.IGNORECASE)
CREDIT_RE = re.compile(r"(听打|转录|校对|譯者|翻訳|校正|字幕|Amara\.org|http://|https://)", re.IGNORECASE)


def state_path_for(lang: str) -> Path:
    return ROOT_DIR / "scripts" / f"train_100h_state_{lang.lower()}.json"


def load_state(lang: str) -> dict[str, Any]:
    p = state_path_for(lang)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"next_idx": 0, "total_sec": 0.0, "source_sec": {}, "done_shards": {}}


def save_state(lang: str, state: dict[str, Any]) -> None:
    p = state_path_for(lang)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def load_test_blacklist(lang: str) -> set[str]:
    p = ROOT_DIR / lang / "test_audio" / "manifest.jsonl"
    ids: set[str] = set()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                vid = rec.get("source_video_id")
                if vid:
                    ids.add(str(vid))
    return ids


def to_16k_mono(data: np.ndarray, sr: int) -> np.ndarray:
    if data.ndim > 1:
        data = np.mean(data, axis=1, dtype=np.float32)
    else:
        data = data.astype(np.float32, copy=False)
    if sr != TARGET_SR and len(data) > 0:
        from math import gcd
        g = gcd(sr, TARGET_SR)
        data = resample_poly(data, TARGET_SR // g, sr // g).astype(np.float32)
    return data


def decode_audio_bytes(raw: bytes, hint_ext: str = "") -> np.ndarray | None:
    """Decode audio bytes (wav/flac/mp3/ogg/opus/m4a) into 16kHz mono float32."""
    if not raw or len(raw) < 128:
        return None
    # Fast path via soundfile (handles WAV, FLAC, OGG)
    if hint_ext.lower() not in {".mp3", ".m4a", ".mp4", ".webm"}:
        try:
            data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            return to_16k_mono(data, sr)
        except Exception:
            pass
    # Universal fallback via PyAV (handles MP3, M4A, Opus, WebM, etc.)
    try:
        container = av.open(io.BytesIO(raw))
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
            return None
        return np.concatenate(chunks)
    except Exception:
        return None


def clean_and_validate_text(text: str, lang: str, duration: float) -> str | None:
    if not text:
        return None
    t = text.replace("\r", " ").replace("\n", " ")
    if MUSIC_RE.search(t) or CREDIT_RE.search(t):
        return None
    t = re.sub(r"\s+", " ", t).strip()
    if lang == "CHN":
        t = OPENCC_T2S.convert(t)
        # Remove stray spaces between CJK chars
        t = re.sub(r"(?<=[\u4e00-\u9fff。、！？，：；])\s+(?=[\u4e00-\u9fff。、！？，：；])", "", t)
    else:
        t = re.sub(r"(?<=[\u4e00-\u9fff\u3040-\u30ff。、！？「」])\s+(?=[\u4e00-\u9fff\u3040-\u30ff。、！？「」])", "", t)

    cjk_n = len(CJK_RE.findall(t))
    if cjk_n < 3:
        return None
    if cjk_n / max(len(t), 1) < 0.45:
        return None
    if lang == "JAP":
        if len(JA_KANA_RE.findall(t)) < 2:
            return None
    else:
        if len(JA_KANA_RE.findall(t)) > 3:
            return None
    # Reject abnormal char-per-second ratios (corrupted alignment / music / silent padding)
    cps = cjk_n / max(duration, 0.1)
    if cps < 0.8 or cps > 15.0:
        return None
    return t


class TrainCorpusWriter:
    def __init__(self, lang: str, state: dict[str, Any]) -> None:
        self.lang = lang
        self.lang_code = "zh" if lang == "CHN" else "ja"
        self.state = state
        self.base_dir = ROOT_DIR / lang / "train_audio"
        self.clips_dir = self.base_dir / "clips"
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.base_dir / "manifest.jsonl"
        self.fh = self.manifest_path.open("a", encoding="utf-8")
        self._written_since_flush = 0

    @property
    def total_hours(self) -> float:
        return self.state["total_sec"] / 3600.0

    def source_hours(self, src: str) -> float:
        return self.state["source_sec"].get(src, 0.0) / 3600.0

    def is_shard_done(self, src: str, shard_name: str) -> bool:
        return shard_name in self.state["done_shards"].get(src, [])

    def mark_shard_done(self, src: str, shard_name: str) -> None:
        self.flush()
        done = self.state["done_shards"].setdefault(src, [])
        if shard_name not in done:
            done.append(shard_name)
        save_state(self.lang, self.state)

    def write_clip(
        self, audio: np.ndarray, text: str, source: str, orig_id: str = ""
    ) -> bool:
        dur = len(audio) / TARGET_SR
        if dur < MIN_DUR or dur > MAX_DUR:
            return False
        rms = float(np.sqrt(np.mean(audio**2)))
        if rms < 0.005:
            return False
        clean_text = clean_and_validate_text(text, self.lang, dur)
        if not clean_text:
            return False

        # Safe peak clip prevention
        peak = float(np.max(np.abs(audio)))
        if peak > 0.98:
            audio = audio * (0.95 / peak)

        idx = self.state["next_idx"]
        bucket = idx // CLIPS_PER_DIR
        sub_dir = self.clips_dir / f"{bucket:03d}"
        sub_dir.mkdir(parents=True, exist_ok=True)

        clip_id = f"{self.lang.lower()}_{source}_{idx:06d}"
        rel_path = f"clips/{bucket:03d}/{clip_id}.flac"
        out_path = self.base_dir / rel_path
        sf.write(str(out_path), audio, TARGET_SR, format="FLAC", subtype="PCM_16")

        rec = {
            "id": clip_id,
            "language": self.lang_code,
            "category": source,
            "audio_relpath": rel_path,
            "audio_filepath": str(out_path).replace("\\", "/"),
            "duration": round(dur, 2),
            "source": source,
            "orig_id": orig_id,
            "text": clean_text,
        }
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self.state["next_idx"] = idx + 1
        self.state["total_sec"] += dur
        src_map = self.state["source_sec"]
        src_map[source] = src_map.get(source, 0.0) + dur

        self._written_since_flush += 1
        if self._written_since_flush >= 250:
            self.flush()
        return True

    def flush(self) -> None:
        self.fh.flush()
        save_state(self.lang, self.state)
        self._written_since_flush = 0

    def close(self) -> None:
        self.flush()
        self.fh.close()


def hf_download_temp(repo_id: str, filename: str, tmp_dir: Path) -> Path:
    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(tmp_dir),
    )
    return Path(local)


def list_hf_files(repo_id: str, subdir: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{subdir}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
    return sorted(x["path"] for x in data if x.get("type") == "file")


# ---------------------------------------------------------------------------
# Source 1: Common Voice 22.0 (zh-CN / ja) — CC0 punctuated speech
# ---------------------------------------------------------------------------
def ingest_common_voice(writer: TrainCorpusWriter, lang_code_cv: str, quota_hours: float) -> None:
    src = "common_voice"
    if writer.source_hours(src) >= quota_hours:
        return
    shard_key = f"{lang_code_cv}_train_0.tar"
    if writer.is_shard_done(src, shard_key):
        return

    print(f"\n[{writer.lang}] >>> Ingesting Common Voice 22 ({lang_code_cv}), quota={quota_hours:.1f}h ...", flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        tsv_path = hf_download_temp("fsicoli/common_voice_22_0", f"transcript/{lang_code_cv}/train.tsv", td_path)
        tar_path = hf_download_temp("fsicoli/common_voice_22_0", f"audio/{lang_code_cv}/train/{shard_key}", td_path)

        text_map: dict[str, str] = {}
        with tsv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                fn = Path(row.get("path", "")).name
                sent = (row.get("sentence") or "").strip()
                if fn and sent:
                    text_map[fn] = sent

        added = 0
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if writer.source_hours(src) >= quota_hours:
                    break
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                text = text_map.get(fname)
                if not text:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                audio = decode_audio_bytes(fobj.read(), hint_ext=Path(fname).suffix)
                if audio is not None and writer.write_clip(audio, text, src, orig_id=fname):
                    added += 1
                    if added % 1000 == 0:
                        print(f"  [{writer.lang}/{src}] +{added} clips | src={writer.source_hours(src):.2f}h | total={writer.total_hours:.2f}h", flush=True)

    writer.mark_shard_done(src, shard_key)
    print(f"  [{writer.lang}/{src}] Done: src={writer.source_hours(src):.2f}h | total={writer.total_hours:.2f}h", flush=True)


# ---------------------------------------------------------------------------
# Source 2: Parquet ASR datasets (KeSpeech, WenetSpeech, ReazonSpeech wer_10.0)
# ---------------------------------------------------------------------------
def extract_audio_bytes_from_cell(cell: Any) -> tuple[bytes | None, str]:
    if isinstance(cell, dict):
        b = cell.get("bytes")
        p = str(cell.get("path") or "")
        return (bytes(b) if b is not None else None), Path(p).suffix
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell), ""
    return None, ""


def ingest_parquet_dataset(
    writer: TrainCorpusWriter,
    src: str,
    repo_id: str,
    subdir: str,
    audio_col: str,
    text_col: str,
    id_col: str | None,
    quota_hours: float,
    max_shards: int = 100,
) -> None:
    if writer.source_hours(src) >= quota_hours:
        return
    print(f"\n[{writer.lang}] >>> Ingesting {repo_id}/{subdir} as '{src}', quota={quota_hours:.1f}h (have {writer.source_hours(src):.2f}h)...", flush=True)
    files = [f for f in list_hf_files(repo_id, subdir) if f.endswith(".parquet")][:max_shards]

    for idx_s, remote_file in enumerate(files):
        if writer.source_hours(src) >= quota_hours:
            break
        shard_name = Path(remote_file).name
        if writer.is_shard_done(src, shard_name):
            continue

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            pf = None
            added_shard = 0
            try:
                pq_path = hf_download_temp(repo_id, remote_file, Path(td))
                pf = pq.ParquetFile(pq_path)
                top_cols = set(pf.schema_arrow.names)
                cols = [c for c in [audio_col, text_col, id_col] if c and c in top_cols]
                if audio_col not in top_cols or text_col not in top_cols:
                    raise KeyError(f"Missing cols ({audio_col}, {text_col}) in {sorted(top_cols)}")
                for batch in pf.iter_batches(batch_size=256, columns=cols):
                    py_dict = batch.to_pydict()
                    n_rows = len(py_dict[audio_col])
                    for i in range(n_rows):
                        if writer.source_hours(src) >= quota_hours:
                            break
                        text_val = py_dict[text_col][i]
                        if isinstance(text_val, list):
                            text_val = "".join(str(x) for x in text_val)
                        if not isinstance(text_val, str) or not text_val.strip():
                            continue
                        raw_b, ext = extract_audio_bytes_from_cell(py_dict[audio_col][i])
                        if not raw_b:
                            continue
                        audio = decode_audio_bytes(raw_b, hint_ext=ext)
                        if audio is None:
                            continue
                        oid = str(py_dict[id_col][i]) if (id_col and id_col in py_dict) else f"{shard_name}_{i}"
                        if writer.write_clip(audio, text_val, src, orig_id=oid):
                            added_shard += 1
                    if writer.source_hours(src) >= quota_hours:
                        break
            except Exception as ex:
                print(f"  [{writer.lang}/{src}] WARN shard {shard_name} failed: {ex}", flush=True)
                continue
            finally:
                if pf is not None:
                    del pf
                gc.collect()

        # Only mark shard fully done if we consumed it completely (or hit quota)
        writer.mark_shard_done(src, shard_name)
        dt = time.perf_counter() - t0
        print(
            f"  [{writer.lang}/{src}] shard {idx_s+1}/{len(files)} ({shard_name}) | +{added_shard} clips in {dt:.1f}s | "
            f"src={writer.source_hours(src):.2f}h/{quota_hours:.1f}h | total={writer.total_hours:.2f}h",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Source 3: YODAS2 (zh000 / ja000) — Real YouTube Creative Commons w/ Manual Subs
# Merges adjacent short cues from the same video into natural 5–22s speech chunks!
# ---------------------------------------------------------------------------
def ingest_yodas2(
    writer: TrainCorpusWriter,
    subset: str,
    quota_hours: float,
    blacklist_vids: set[str],
    max_shards: int = 30,
) -> None:
    src = f"yodas2_{subset}"
    if writer.source_hours(src) >= quota_hours:
        return
    print(f"\n[{writer.lang}] >>> Ingesting espnet/yodas2 ({subset}), quota={quota_hours:.1f}h (have {writer.source_hours(src):.2f}h)...", flush=True)
    text_files = [f for f in list_hf_files("espnet/yodas2", f"data/{subset}/text") if f.endswith(".json")][:max_shards]

    for idx_s, tf_remote in enumerate(text_files):
        if writer.source_hours(src) >= quota_hours:
            break
        shard_id = Path(tf_remote).stem  # e.g. 00000000
        if writer.is_shard_done(src, shard_id):
            continue

        t0 = time.perf_counter()
        audio_remote = f"data/{subset}/audio/{shard_id}.tar.gz"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_path = Path(td)
            try:
                json_path = hf_download_temp("espnet/yodas2", tf_remote, td_path)
                tar_path = hf_download_temp("espnet/yodas2", audio_remote, td_path)
            except Exception as ex:
                print(f"  [{writer.lang}/{src}] WARN download shard {shard_id}: {ex}", flush=True)
                continue

            meta_list = json.loads(json_path.read_text(encoding="utf-8"))
            utts_by_vid: dict[str, list[tuple[float, float, str]]] = {}
            for item in meta_list:
                vid = str(item.get("audio_id") or "")
                if not vid or vid in blacklist_vids:
                    continue
                cues: list[tuple[float, float, str]] = []
                for utt_key, txt in (item.get("text") or {}).items():
                    parts = utt_key.rsplit("-", 2)
                    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                        s_sec = int(parts[1]) / 100.0
                        e_sec = int(parts[2]) / 100.0
                        if e_sec > s_sec + 0.3 and txt and txt.strip():
                            cues.append((s_sec, e_sec, txt.strip()))
                cues.sort(key=lambda x: x[0])
                if len(cues) >= 5:
                    # Skip music/song videos where >20% cues have musical symbols or super sparse text
                    music_hits = sum(1 for _, _, t in cues if MUSIC_RE.search(t))
                    if music_hits / len(cues) > 0.15:
                        continue
                    utts_by_vid[vid] = cues

            added_shard = 0
            try:
                with tarfile.open(tar_path, "r:gz") as tf:
                    for member in tf:
                        if writer.source_hours(src) >= quota_hours:
                            break
                        if not member.isfile():
                            continue
                        vid = Path(member.name).stem
                        cues = utts_by_vid.get(vid)
                        if not cues:
                            continue
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        full_audio = decode_audio_bytes(fobj.read(), hint_ext=Path(member.name).suffix)
                        if full_audio is None or len(full_audio) < TARGET_SR * 5:
                            continue
                        total_len_sec = len(full_audio) / TARGET_SR

                        # Group adjacent cues (gap <= 1.5s) into natural 6–22s training chunks!
                        groups: list[tuple[float, float, str]] = []
                        cur_s, cur_e, cur_texts = cues[0][0], cues[0][1], [cues[0][2]]
                        for s_sec, e_sec, txt in cues[1:]:
                            gap = s_sec - cur_e
                            new_dur = e_sec - cur_s
                            if gap <= 1.5 and new_dur <= 21.0 and gap >= -0.2:
                                cur_e = max(cur_e, e_sec)
                                cur_texts.append(txt)
                            else:
                                groups.append((cur_s, cur_e, "".join(cur_texts)))
                                cur_s, cur_e, cur_texts = s_sec, e_sec, [txt]
                        groups.append((cur_s, cur_e, "".join(cur_texts)))

                        for g_idx, (gs, ge, gtxt) in enumerate(groups):
                            if writer.source_hours(src) >= quota_hours:
                                break
                            if ge > total_len_sec + 0.5 or (ge - gs) < 2.5 or (ge - gs) > 24.5:
                                continue
                            s_i = max(0, int((gs - 0.10) * TARGET_SR))
                            e_i = min(len(full_audio), int((ge + 0.15) * TARGET_SR))
                            seg = full_audio[s_i:e_i]
                            if writer.write_clip(seg, gtxt, src, orig_id=f"{vid}_{g_idx:03d}"):
                                added_shard += 1
                        del full_audio
            except Exception as ex:
                print(f"  [{writer.lang}/{src}] WARN tar {shard_id}: {ex}", flush=True)

        writer.mark_shard_done(src, shard_id)
        dt = time.perf_counter() - t0
        print(
            f"  [{writer.lang}/{src}] shard {idx_s+1}/{len(text_files)} ({shard_id}) | +{added_shard} clips in {dt:.1f}s | "
            f"src={writer.source_hours(src):.2f}h/{quota_hours:.1f}h | total={writer.total_hours:.2f}h",
            flush=True,
        )


def build_chn(target_hours: float, state: dict[str, Any]) -> None:
    writer = TrainCorpusWriter("CHN", state)
    blacklist = load_test_blacklist("CHN")
    scale = target_hours / 100.0
    try:
        # 1. Common Voice 22 zh-CN (CC0 punctuated anchor: ~8%)
        ingest_common_voice(writer, "zh-CN", quota_hours=max(0.25, 8.0 * scale))
        # 2. KeSpeech (8 regional accents: ~12%)
        ingest_parquet_dataset(
            writer, "kespeech", "TwinkStart/KeSpeech", "data",
            audio_col="audio", text_col="Text", id_col="ID",
            quota_hours=max(0.25, 12.0 * scale), max_shards=8,
        )
        # 3. YODAS2 zh000 (YouTube manual-sub talks: ~20%)
        ingest_yodas2(writer, "zh000", quota_hours=max(0.25, 20.0 * scale), blacklist_vids=blacklist, max_shards=15)
        # 4. WenetSpeech L_fixed (multi-domain meetings/podcasts/talks: fill remainder to target_hours!)
        rem = max(0.0, target_hours - writer.total_hours)
        if rem > 0.01:
            ws_quota = writer.source_hours("wenetspeech") + rem
            ingest_parquet_dataset(
                writer, "wenetspeech", "zxsddcs/wenetspeech", "L_fixed",
                audio_col="audio", text_col="text", id_col="audio_path",
                quota_hours=ws_quota, max_shards=80,
            )
    finally:
        writer.close()
    print(f"\n[CHN] === COMPLETE: {writer.total_hours:.2f} hours ({state['next_idx']} clips) | breakdown={ {k: round(v/3600, 2) for k, v in state['source_sec'].items()} } ===", flush=True)


def build_jap(target_hours: float, state: dict[str, Any]) -> None:
    writer = TrainCorpusWriter("JAP", state)
    blacklist = load_test_blacklist("JAP")
    scale = target_hours / 100.0
    try:
        # 1. Common Voice 22 ja (CC0 punctuated diverse speakers: ~10%)
        ingest_common_voice(writer, "ja", quota_hours=max(0.25, 10.0 * scale))
        # 2. YODAS2 ja000 (YouTube manual-sub talks: ~35%)
        ingest_yodas2(writer, "ja000", quota_hours=max(0.25, 35.0 * scale), blacklist_vids=blacklist, max_shards=25)
        # 3. ReazonSpeech wer_10.0 (punctuated clean broadcast/talk: fill remainder to target_hours!)
        rem = max(0.0, target_hours - writer.total_hours)
        if rem > 0.01:
            rz_quota = writer.source_hours("reazonspeech_wer10") + rem
            ingest_parquet_dataset(
                writer, "reazonspeech_wer10",
                "japanese-asr/whisper_transcriptions.reazonspeech.all.wer_10.0", "split_0",
                audio_col="audio", text_col="text", id_col=None,
                quota_hours=rz_quota, max_shards=60,
            )
    finally:
        writer.close()
    print(f"\n[JAP] === COMPLETE: {writer.total_hours:.2f} hours ({state['next_idx']} clips) | breakdown={ {k: round(v/3600, 2) for k, v in state['source_sec'].items()} } ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["CHN", "JAP", "both"], default="both")
    parser.add_argument("--target-hours", type=float, default=100.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.lang in ("CHN", "both"):
        build_chn(args.target_hours, load_state("CHN"))
    if args.lang in ("JAP", "both"):
        build_jap(args.target_hours, load_state("JAP"))
    print(f"\nAll training data preparation finished in {(time.perf_counter() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
