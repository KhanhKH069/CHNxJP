"""
Comprehensive ASR Benchmark Engine for unified CHN & JAP Qwen/Qwen3-ASR-1.7B-hf (+ LoRA).

Evaluates test_audio/manifest.jsonl across short / medium / long / super_long using:
- Silero VAD (ONNX) chunking up to max_chunk_sec (default 28s) with overlap-stitching on forced mid-speech splits.
- In-memory LoRA scaling + merge_and_unload() for full base inference speed (~2x faster than unmerged PeftModel).
- Optional Beam Search decoding (--num-beams).
- Raw & ITN Morph-WER (MeCab+UniDic for JAP, Jieba for CHN) and Raw & ITN CER + RTF.
"""

from __future__ import annotations

import argparse
import collections
import gc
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

import torch
from peft import PeftModel
from rich.console import Console
from rich.table import Table
from transformers import AutoModelForMultimodalLM, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import (
    TARGET_SR,
    compute_metrics,
    has_repetition_loop,
    is_premature_eos_collapse,
    load_audio_16k_mono,
    normalize_cjk_text,
    segment_audio_vad_with_overlap,
    stitch_overlapped_texts,
)

console = Console()


def _split_chunk_in_half_with_overlap(audio, overlap_sec: float = 1.0):
    """Split a single problematic long chunk into two halves at its quietest RMS valley."""
    import numpy as np

    n = len(audio)
    lo = int(n * 0.35)
    hi = int(n * 0.65)
    win = int(0.05 * TARGET_SR)
    hop = int(0.02 * TARGET_SR)
    best_pos = n // 2
    best_rms = 1e9
    for pos in range(lo, max(lo + 1, hi - win), hop):
        rms = float(np.sqrt(np.mean(audio[pos : pos + win] ** 2)))
        if rms < best_rms:
            best_rms = rms
            best_pos = pos + win // 2
    half_ov = int(0.5 * overlap_sec * TARGET_SR)
    h1 = audio[: min(n, best_pos + half_ov)]
    h2 = audio[max(0, best_pos - half_ov) :]
    return h1, h2


def _decode_one_safe(
    model: Any,
    processor: Any,
    ch_audio,
    lang_name: str,
    max_new_tokens: int,
    num_beams: int = 2,
    prompt: str | None = None,
    repetition_penalty: float = 1.12,
    no_repeat_ngram_size: int = 4,
) -> str:
    rk: dict[str, Any] = {"audio": ch_audio, "language": lang_name}
    if prompt:
        rk["prompt"] = prompt
    gen_kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": repetition_penalty,
        "no_repeat_ngram_size": no_repeat_ngram_size,
    }
    if num_beams > 1:
        gen_kw["num_beams"] = num_beams
        gen_kw["early_stopping"] = True
    inputs = processor.apply_transcription_request(**rk).to("cuda", torch.bfloat16)
    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kw)
    gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
    txt = processor.decode(gen_ids, return_format="transcription_only")[0].strip()
    del inputs, out_ids, gen_ids
    if torch.cuda.memory_reserved() > 7.5 * (1024**3):
        torch.cuda.empty_cache()
    return txt


def _rescue_degenerate_chunk(
    model: Any,
    processor: Any,
    ch_audio,
    lang_name: str,
    max_new_tokens: int,
    num_beams: int = 2,
    prompt: str | None = None,
    orig_text: str = "",
) -> str:
    """
    Rescue a chunk whose output suffered either a repetition loop OR severe premature-<eos>
    truncation on a long active-speech segment (>=15s):
      - If looping: retry once with repetition_penalty=1.12 + no_repeat_ngram_size=4 + beam>=4.
      - If still looping or collapsed: split the chunk in half at its quietest RMS valley
        (1.0s overlap), decode each half with light anti-loop decoding, and stitch phonetically.
    """
    dur_s = len(ch_audio) / TARGET_SR
    retry_beams = max(num_beams, 4)
    is_loop = has_repetition_loop(orig_text)
    cand_single = orig_text

    if is_loop:
        t1 = _decode_one_safe(
            model,
            processor,
            ch_audio,
            lang_name=lang_name,
            max_new_tokens=max_new_tokens,
            num_beams=retry_beams,
            prompt=prompt,
            repetition_penalty=1.12,
            no_repeat_ngram_size=4,
        )
        if t1 and not has_repetition_loop(t1):
            cand_single = t1
            if not is_premature_eos_collapse(t1, dur_s, lang_name):
                return t1

    if dur_s >= 10.0 and (has_repetition_loop(cand_single) or is_premature_eos_collapse(cand_single, dur_s, lang_name)):
        h1, h2 = _split_chunk_in_half_with_overlap(ch_audio, overlap_sec=1.0)
        s1 = _decode_one_safe(
            model,
            processor,
            h1,
            lang_name=lang_name,
            max_new_tokens=max_new_tokens,
            num_beams=retry_beams,
            prompt=prompt,
            repetition_penalty=1.08,
            no_repeat_ngram_size=5,
        )
        s2 = _decode_one_safe(
            model,
            processor,
            h2,
            lang_name=lang_name,
            max_new_tokens=max_new_tokens,
            num_beams=retry_beams,
            prompt=prompt,
            repetition_penalty=1.08,
            no_repeat_ngram_size=5,
        )
        stitched = stitch_overlapped_texts(s1, s2, lang=lang_name)
        if stitched and not has_repetition_loop(stitched):
            orig_clean_len = len(normalize_cjk_text(cand_single))
            new_clean_len = len(normalize_cjk_text(stitched))
            if has_repetition_loop(cand_single) or new_clean_len >= orig_clean_len + 8:
                return stitched

    return cand_single or orig_text


def _needs_chunk_rescue(text: str, ch_audio, lang_name: str) -> bool:
    dur_s = len(ch_audio) / TARGET_SR
    return has_repetition_loop(text) or is_premature_eos_collapse(text, dur_s, lang_name)


def _transcribe_qwen3_audio(
    model: Any,
    processor: Any,
    audio_16k,
    lang_name: str = "Chinese",
    chunk_batch_size: int = 4,
    max_new_tokens: int = 384,
    max_chunk_sec: float = 28.0,
    overlap_sec: float = 1.5,
    num_beams: int = 1,
    prompt: str | None = None,
    rolling_context: bool = False,
) -> str:
    chunks_meta = segment_audio_vad_with_overlap(
        audio_16k, max_chunk_sec=max_chunk_sec, overlap_sec=overlap_sec
    )
    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
    if num_beams > 1:
        gen_kwargs["num_beams"] = num_beams
        gen_kwargs["early_stopping"] = True

    base_prompt = (prompt or "").strip()

    # Sequential chunk-by-chunk decoding when Stage-2 rolling_context is enabled
    if rolling_context:
        out_text = ""
        prev_tail = ""
        for ch_audio, is_ov in chunks_meta:
            parts = []
            if base_prompt:
                parts.append(base_prompt)
            if prev_tail:
                parts.append(f"前文: {prev_tail}" if lang_name == "Japanese" else f"前文: {prev_tail}")
            p_str = " / ".join(parts) if parts else None
            rk: dict[str, Any] = {"audio": ch_audio, "language": lang_name}
            if p_str:
                rk["prompt"] = p_str
            inputs = processor.apply_transcription_request(**rk).to("cuda", torch.bfloat16)
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            t = processor.decode(gen_ids, return_format="transcription_only")[0].strip()
            del inputs, out_ids, gen_ids
            if torch.cuda.memory_reserved() > 7.5 * (1024**3):
                torch.cuda.empty_cache()
            if _needs_chunk_rescue(t, ch_audio, lang_name):
                t = _rescue_degenerate_chunk(
                    model,
                    processor,
                    ch_audio,
                    lang_name=lang_name,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    prompt=p_str,
                    orig_text=t,
                )
            if t:
                out_text = stitch_overlapped_texts(out_text, t, lang=lang_name) if is_ov else (out_text + t)
                prev_tail = t[-85:]
        return out_text

    effective_bs = min(chunk_batch_size, 2) if num_beams > 1 else chunk_batch_size
    audios = [c for c, _ in chunks_meta]
    texts: list[str] = []
    for i in range(0, len(audios), effective_bs):
        sub = audios[i : i + effective_bs]
        try:
            rk = {"audio": sub, "language": [lang_name] * len(sub)}
            if base_prompt:
                rk["prompt"] = [base_prompt] * len(sub)
            inputs = processor.apply_transcription_request(**rk).to("cuda", torch.bfloat16)
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            txts = processor.decode(gen_ids, return_format="transcription_only")
            texts.extend([t.strip() for t in txts])
            del inputs, out_ids, gen_ids
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for ch in sub:
                rk1 = {"audio": ch, "language": lang_name}
                if base_prompt:
                    rk1["prompt"] = base_prompt
                inputs = processor.apply_transcription_request(**rk1).to("cuda", torch.bfloat16)
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kwargs)
                gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
                texts.append(processor.decode(gen_ids, return_format="transcription_only")[0].strip())
                del inputs, out_ids, gen_ids
        if torch.cuda.memory_reserved() > 7.5 * (1024**3):
            torch.cuda.empty_cache()

    # Zero-overhead degeneration guard: only retries the rare chunk with loop or premature-<eos> collapse
    for idx, t in enumerate(texts):
        if _needs_chunk_rescue(t, audios[idx], lang_name):
            texts[idx] = _rescue_degenerate_chunk(
                model,
                processor,
                audios[idx],
                lang_name=lang_name,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                prompt=base_prompt or None,
                orig_text=t,
            )

    out_text = ""
    for t, (_, is_ov) in zip(texts, chunks_meta):
        if not t:
            continue
        out_text = stitch_overlapped_texts(out_text, t, lang=lang_name) if is_ov else (out_text + t)
    return out_text


def _transcribe_qwen3_nbest_chunks(
    model: Any,
    processor: Any,
    audio_16k,
    lang_name: str = "Japanese",
    chunk_batch_size: int = 2,
    max_new_tokens: int = 384,
    max_chunk_sec: float = 28.0,
    overlap_sec: float = 1.5,
    num_beams: int = 4,
) -> list[dict[str, Any]]:
    """
    Extract deduplicated Top-K acoustic beam hypotheses + sequence log-scores per VAD chunk
    for zero-hallucination LLM Log-Prob N-Best Rescoring, with repetition-loop rescue.
    """
    chunks_meta = segment_audio_vad_with_overlap(
        audio_16k, max_chunk_sec=max_chunk_sec, overlap_sec=overlap_sec
    )
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": num_beams,
        "num_return_sequences": num_beams,
        "early_stopping": True,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    audios = [c for c, _ in chunks_meta]
    is_ovs = [bool(ov) for _, ov in chunks_meta]
    results: list[dict[str, Any]] = []

    def _decode_group(seqs_tensor, scores_tensor, batch_n: int) -> list[list[dict[str, Any]]]:
        txts = [t.strip() for t in processor.decode(seqs_tensor, return_format="transcription_only")]
        if scores_tensor is not None:
            sc_list = [float(s) for s in scores_tensor.detach().cpu().tolist()]
        else:
            sc_list = [-0.05 * (k % num_beams) for k in range(len(txts))]
        grouped: list[list[dict[str, Any]]] = []
        for b_idx in range(batch_n):
            seen: dict[str, float] = {}
            for k in range(num_beams):
                idx = b_idx * num_beams + k
                t = txts[idx]
                sc = sc_list[idx]
                if t not in seen or sc > seen[t]:
                    seen[t] = sc
            cands = sorted(
                [{"text": t, "asr_score": sc} for t, sc in seen.items()],
                key=lambda x: -x["asr_score"],
            )
            grouped.append(cands if cands else [{"text": "", "asr_score": 0.0}])
        return grouped

    eff_bs = max(1, min(chunk_batch_size, 2))
    for i in range(0, len(audios), eff_bs):
        sub = audios[i : i + eff_bs]
        sub_ov = is_ovs[i : i + eff_bs]
        try:
            inputs = processor.apply_transcription_request(
                audio=sub, language=[lang_name] * len(sub)
            ).to("cuda", torch.bfloat16)
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(**inputs, **gen_kwargs)
            seqs = out.sequences[:, in_len:]
            grouped = _decode_group(seqs, getattr(out, "sequences_scores", None), len(sub))
            for ch_aud, ov, cands in zip(sub, sub_ov, grouped):
                clean_cands = [c for c in cands if not _needs_chunk_rescue(c["text"], ch_aud, lang_name)]
                if clean_cands:
                    cands = clean_cands
                elif cands and _needs_chunk_rescue(cands[0]["text"], ch_aud, lang_name):
                    rescued = _rescue_degenerate_chunk(
                        model,
                        processor,
                        ch_aud,
                        lang_name=lang_name,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                        orig_text=cands[0]["text"],
                    )
                    cands = [{"text": rescued, "asr_score": cands[0]["asr_score"]}]
                results.append({"is_ov": ov, "cands": cands})
            del inputs, out, seqs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for ch, ov in zip(sub, sub_ov):
                inputs = processor.apply_transcription_request(
                    audio=ch, language=lang_name
                ).to("cuda", torch.bfloat16)
                in_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    out = model.generate(**inputs, **gen_kwargs)
                seqs = out.sequences[:, in_len:]
                cands = _decode_group(seqs, getattr(out, "sequences_scores", None), 1)[0]
                clean_cands = [c for c in cands if not _needs_chunk_rescue(c["text"], ch, lang_name)]
                if clean_cands:
                    cands = clean_cands
                elif cands and _needs_chunk_rescue(cands[0]["text"], ch, lang_name):
                    rescued = _rescue_degenerate_chunk(
                        model,
                        processor,
                        ch,
                        lang_name=lang_name,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                        orig_text=cands[0]["text"],
                    )
                    cands = [{"text": rescued, "asr_score": cands[0]["asr_score"]}]
                results.append({"is_ov": ov, "cands": cands})
                del inputs, out, seqs
        if torch.cuda.memory_reserved() > 8.5 * (1024**3):
            torch.cuda.empty_cache()

    return results


def run_benchmark(
    lang: str,
    lora_path: Path | None = None,
    tag: str = "eval",
    categories: list[str] | None = None,
    max_per_category: int = 0,
    output_dir: Path | None = None,
    lora_scale: float = 1.0,
    max_chunk_sec: float = 28.0,
    overlap_sec: float = 1.5,
    num_beams: int = 1,
) -> dict[str, Any]:
    lang = lang.upper()
    assert lang in {"CHN", "JAP"}

    folder = ROOT_DIR / lang
    cfg = json.loads((folder / "model_config.json").read_text(encoding="utf-8"))
    model_dir = (folder / cfg["local_model_dir"]).resolve()
    model_display = cfg["base_model"]

    test_dir = folder / cfg.get("test_audio_dir", "test_audio")
    manifest_path = test_dir / "manifest.jsonl"

    all_recs = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cat_order = categories or ["short", "medium", "long", "super_long"]

    selected: list[dict[str, Any]] = []
    by_cat_tmp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_recs:
        c = r.get("category", "unknown")
        if c in cat_order:
            by_cat_tmp[c].append(r)
    for c in cat_order:
        items = by_cat_tmp.get(c, [])
        if max_per_category > 0:
            items = items[:max_per_category]
        selected.extend(items)

    print(
        f"\n================ [{lang}] Benchmark ({tag}) | Model={model_display} | {len(selected)} files | "
        f"LoRA={lora_path if lora_path else 'BASE'} (scale={lora_scale}) | VAD={max_chunk_sec}s/ov={overlap_sec}s | beams={num_beams} ================",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    )

    if lora_path is not None and lora_path.exists() and lora_scale > 0.0:
        peft_m = PeftModel.from_pretrained(base_model, str(lora_path))
        if abs(lora_scale - 1.0) > 1e-6:
            for mod in peft_m.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in list(mod.scaling.keys()):
                        mod.scaling[k] = mod.scaling[k] * lora_scale
        model = peft_m.merge_and_unload().to("cuda").eval()
    else:
        model = base_model.to("cuda").eval()

    lang_name = "Chinese" if lang == "CHN" else "Japanese"
    max_new_tokens = 256 if lang == "CHN" else 384

    bench_dir = output_dir if output_dir is not None else (folder / "benchmarks")
    bench_dir.mkdir(parents=True, exist_ok=True)
    live_preds_path = bench_dir / f"preds_{lang.lower()}_{tag}_live.jsonl"

    cached_by_id: dict[str, dict[str, Any]] = {}
    if live_preds_path.exists():
        for line in live_preds_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                pr = json.loads(line)
                cached_by_id[pr["id"]] = pr
        if cached_by_id:
            print(f"  [{lang}/{tag}] Resuming from {len(cached_by_id)} cached predictions in {live_preds_path.name}", flush=True)

    preds_records: list[dict[str, Any]] = []
    refs_by_cat: dict[str, list[str]] = collections.defaultdict(list)
    preds_by_cat: dict[str, list[str]] = collections.defaultdict(list)
    dur_by_cat: dict[str, float] = collections.defaultdict(float)
    inf_by_cat: dict[str, float] = collections.defaultdict(float)

    t_all = time.perf_counter()
    with live_preds_path.open("a", encoding="utf-8") as live_fh:
        for idx, rec in enumerate(selected, start=1):
            rec_id = rec["id"]
            cat = rec["category"]
            ref = rec["text"]

            if rec_id in cached_by_id:
                old_pr = cached_by_id[rec_id]
                pred = old_pr["pred"]
                audio_dur = float(old_pr["duration"])
                inf_s = float(old_pr["infer_sec"])
                m_one = compute_metrics([ref], [pred], lang=lang)
                pr = {
                    "id": rec_id,
                    "category": cat,
                    "duration": round(audio_dur, 2),
                    "infer_sec": round(inf_s, 3),
                    "rtf": round(inf_s / max(audio_dur, 0.01), 4),
                    "morph_wer": round(m_one["morph_wer"], 5),
                    "cer": round(m_one["cer"], 5),
                    "itn_morph_wer": round(m_one["itn_morph_wer"], 5),
                    "itn_cer": round(m_one["itn_cer"], 5),
                    "ref": ref,
                    "pred": pred,
                }
            else:
                wav_path = test_dir / rec["audio_relpath"]
                audio = load_audio_16k_mono(wav_path)
                audio_dur = len(audio) / TARGET_SR

                t0 = time.perf_counter()
                pred = _transcribe_qwen3_audio(
                    model,
                    processor,
                    audio,
                    lang_name=lang_name,
                    chunk_batch_size=2 if num_beams > 1 else 4,
                    max_new_tokens=max_new_tokens,
                    max_chunk_sec=max_chunk_sec,
                    overlap_sec=overlap_sec,
                    num_beams=num_beams,
                )
                if torch.cuda.memory_reserved() > 7.5 * (1024**3):
                    torch.cuda.empty_cache()
                inf_s = time.perf_counter() - t0
                m_one = compute_metrics([ref], [pred], lang=lang)
                pr = {
                    "id": rec_id,
                    "category": cat,
                    "duration": round(audio_dur, 2),
                    "infer_sec": round(inf_s, 3),
                    "rtf": round(inf_s / max(audio_dur, 0.01), 4),
                    "morph_wer": round(m_one["morph_wer"], 5),
                    "cer": round(m_one["cer"], 5),
                    "itn_morph_wer": round(m_one["itn_morph_wer"], 5),
                    "itn_cer": round(m_one["itn_cer"], 5),
                    "ref": ref,
                    "pred": pred,
                }
                live_fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
                live_fh.flush()

            refs_by_cat[cat].append(ref)
            preds_by_cat[cat].append(pred)
            dur_by_cat[cat] += audio_dur
            inf_by_cat[cat] += inf_s
            preds_records.append(pr)

            if idx == 1 or idx % 10 == 0 or idx == len(selected):
                print(
                    f"  [{lang}/{tag}] {idx:3d}/{len(selected)} | {rec_id:<18} ({audio_dur:5.1f}s -> {inf_s:4.1f}s) | "
                    f"Raw MWER={m_one['morph_wer']*100:5.2f}% | ITN MWER={m_one['itn_morph_wer']*100:5.2f}% | ITN CER={m_one['itn_cer']*100:5.2f}%",
                    flush=True,
                )

    summary_by_cat: dict[str, dict[str, Any]] = {}
    all_refs: list[str] = []
    all_preds: list[str] = []
    tot_audio_s = 0.0
    tot_inf_s = 0.0

    for c in cat_order:
        if not refs_by_cat[c]:
            continue
        m = compute_metrics(refs_by_cat[c], preds_by_cat[c], lang=lang)
        a_s = dur_by_cat[c]
        i_s = inf_by_cat[c]
        summary_by_cat[c] = {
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
        tot_audio_s += a_s
        tot_inf_s += i_s

    overall_m = compute_metrics(all_refs, all_preds, lang=lang)
    overall = {
        "files": len(all_refs),
        "audio_min": round(tot_audio_s / 60.0, 2),
        "morph_wer_pct": round(overall_m["morph_wer"] * 100.0, 2),
        "cer_pct": round(overall_m["cer"] * 100.0, 2),
        "itn_morph_wer_pct": round(overall_m["itn_morph_wer"] * 100.0, 2),
        "itn_cer_pct": round(overall_m["itn_cer"] * 100.0, 2),
        "rtf": round(tot_inf_s / max(tot_audio_s, 0.01), 4),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }

    report = {
        "language": lang,
        "tag": tag,
        "model": model_display,
        "lora_path": str(lora_path) if lora_path else None,
        "lora_scale": lora_scale,
        "decode_cfg": {"max_chunk_sec": max_chunk_sec, "overlap_sec": overlap_sec, "num_beams": num_beams},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "by_category": summary_by_cat,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = bench_dir / f"bench_{tag}_{ts}.json"
    preds_path = bench_dir / f"preds_{tag}_{ts}.jsonl"
    md_path = bench_dir / f"report_{tag}_{ts}.md"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with preds_path.open("w", encoding="utf-8") as f:
        for pr in preds_records:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    md_lines = [
        f"# Benchmark Report — {lang} ({tag})",
        f"- **Model:** `{model_display}`",
        f"- **LoRA:** `{lora_path or 'None (Base)'}` (scale=`{lora_scale}`)",
        f"- **Decode:** VAD `max_chunk={max_chunk_sec}s`, overlap=`{overlap_sec}s`, `num_beams={num_beams}`",
        f"- **Date:** {report['timestamp']}",
        "",
        "| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c, vals in summary_by_cat.items():
        md_lines.append(
            f"| `{c}` | {vals['files']} | {vals['audio_min']:.2f} | {vals['morph_wer_pct']:.2f}% | {vals['cer_pct']:.2f}% | **{vals['itn_morph_wer_pct']:.2f}%** | **{vals['itn_cer_pct']:.2f}%** | {vals['rtf']:.4f} |"
        )
    md_lines.append(
        f"| **OVERALL** | **{overall['files']}** | **{overall['audio_min']:.2f}** | **{overall['morph_wer_pct']:.2f}%** | **{overall['cer_pct']:.2f}%** | **{overall['itn_morph_wer_pct']:.2f}%** | **{overall['itn_cer_pct']:.2f}%** | **{overall['rtf']:.4f}** |"
    )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_md"] = str(md_path)
    report["report_json"] = str(json_path)

    with live_preds_path.open("w", encoding="utf-8") as f:
        for pr in preds_records:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")

    tbl = Table(title=f"[{lang}] Benchmark Results ({tag} | {model_display})", show_lines=True)
    tbl.add_column("Category", style="bold cyan")
    tbl.add_column("Files", justify="right")
    tbl.add_column("Audio (min)", justify="right")
    tbl.add_column("Raw MWER", justify="right")
    tbl.add_column("Raw CER", justify="right")
    tbl.add_column("ITN MWER", justify="right", style="bold yellow")
    tbl.add_column("ITN CER", justify="right", style="bold green")
    tbl.add_column("RTF", justify="right")
    for c, vals in summary_by_cat.items():
        tbl.add_row(
            c,
            str(vals["files"]),
            f"{vals['audio_min']:.2f}",
            f"{vals['morph_wer_pct']:.2f}%",
            f"{vals['cer_pct']:.2f}%",
            f"{vals['itn_morph_wer_pct']:.2f}%",
            f"{vals['itn_cer_pct']:.2f}%",
            f"{vals['rtf']:.4f}",
        )
    tbl.add_row(
        "OVERALL",
        str(overall["files"]),
        f"{overall['audio_min']:.2f}",
        f"{overall['morph_wer_pct']:.2f}%",
        f"{overall['cer_pct']:.2f}%",
        f"{overall['itn_morph_wer_pct']:.2f}%",
        f"{overall['itn_cer_pct']:.2f}%",
        f"{overall['rtf']:.4f}",
        style="bold",
    )
    console.print(tbl)
    console.print(f"[dim]Saved report: {md_path}[/dim]")

    del model, base_model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return report


def write_combined_summary(results: dict[str, dict[str, Any]], out_path: Path) -> Path:
    lines = [
        "# JAPxCHN — Tổng hợp Benchmark (Raw & ITN Morph-WER / CER)",
        f"- **Cập nhật:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| Ngôn ngữ | Model | Giai đoạn | Category | Files | Raw MWER | Raw CER | ITN MWER | ITN CER | RTF |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lang, stages in results.items():
        for stage_name, rep in stages.items():
            mname = rep.get("model", "")
            for c, vals in rep["by_category"].items():
                itn_w = vals.get("itn_morph_wer_pct", vals["morph_wer_pct"])
                itn_c = vals.get("itn_cer_pct", vals["cer_pct"])
                lines.append(
                    f"| **{lang}** | `{mname}` | `{stage_name}` | `{c}` | {vals['files']} | {vals['morph_wer_pct']:.2f}% | {vals['cer_pct']:.2f}% | {itn_w:.2f}% | {itn_c:.2f}% | {vals['rtf']:.4f} |"
                )
            ov = rep["overall"]
            itn_w = ov.get("itn_morph_wer_pct", ov["morph_wer_pct"])
            itn_c = ov.get("itn_cer_pct", ov["cer_pct"])
            lines.append(
                f"| **{lang}** | `{mname}` | **`{stage_name}`** | **OVERALL** | **{ov['files']}** | **{ov['morph_wer_pct']:.2f}%** | **{ov['cer_pct']:.2f}%** | **{itn_w:.2f}%** | **{itn_c:.2f}%** | **{ov['rtf']:.4f}** |"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CHN & JAP Qwen3-ASR models (Raw & ITN Morph-WER / CER)")
    parser.add_argument("--lang", choices=["CHN", "JAP", "BOTH", "chn", "jap", "both"], required=True)
    parser.add_argument("--lora-path", type=Path, default=None, help="Đường dẫn adapter LoRA (bỏ trống để chấm Base model)")
    parser.add_argument("--lora-scale", type=float, default=1.0, help="Hệ số trộn LoRA khi merge (ví dụ 0.70)")
    parser.add_argument("--max-chunk-sec", type=float, default=28.0)
    parser.add_argument("--overlap-sec", type=float, default=1.5)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--tag", type=str, default="eval")
    parser.add_argument("--categories", type=str, default="short,medium,long,super_long")
    parser.add_argument("--max-per-category", type=int, default=0, help="0 = chấm toàn bộ 80 file mỗi nhóm")
    args = parser.parse_args()

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    langs = ["CHN", "JAP"] if args.lang.upper() == "BOTH" else [args.lang.upper()]
    all_res: dict[str, dict[str, Any]] = {}
    for lang in langs:
        rep = run_benchmark(
            lang=lang,
            lora_path=args.lora_path,
            tag=args.tag,
            categories=cats,
            max_per_category=args.max_per_category,
            lora_scale=args.lora_scale,
            max_chunk_sec=args.max_chunk_sec,
            overlap_sec=args.overlap_sec,
            num_beams=args.num_beams,
        )
        all_res[lang] = {args.tag: rep}
    summary_p = write_combined_summary(all_res, ROOT_DIR / "benchmark_summary.md")
    print(f"\nCombined summary saved to: {summary_p}")


if __name__ == "__main__":
    main()
