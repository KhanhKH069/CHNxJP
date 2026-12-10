"""
Unified Production Cabin ASR Inference CLI for JAPxCHN (RTX A4000 / CUDA BF16).

Automatically applies the empirically verified optimal pipeline for each language:
  - JAP: Qwen/Qwen3-ASR-1.7B-hf + Stage-2 Long-Form Context LoRA (blend scale=0.80 merged)
         + VAD 28s / 1.5s Overlap-Stitch + native --hotwords / --rolling-context support
         + --llm-refine (beam=4 + Zero-Hallucination Qwen3-4B Log-Prob Rescoring, lambda=0.12)
  - CHN: Qwen/Qwen3-ASR-1.7B-hf + VAD 28s / 1.5s Overlap-Stitch + num_beams=2
         + --llm-refine / --ger (Phonetic-Locked Surgical Qwen3-4B Refiner v2 with Global Glossary & pypinyin Cherry-Picker)

Usage examples:
  .venv\\Scripts\\python.exe transcribe_cabin.py --lang JAP --audio JAP/test_audio/jap_short_01.wav
  .venv\\Scripts\\python.exe transcribe_cabin.py --lang JAP --audio path\\to\\talk.wav --topic "知財戦略" --hotwords "渡辺浩司,ワンクリック特許" --rolling-context
  .venv\\Scripts\\python.exe transcribe_cabin.py --lang JAP --audio JAP/test_audio/jap_super_long_04.wav --llm-refine --topic "知的財産戦略"
  .venv\\Scripts\\python.exe transcribe_cabin.py --lang CHN --audio CHN/test_audio/chn_short_03.wav --llm-refine --ger-mode strict --topic "财报发布"
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.6")

import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import TARGET_SR, load_audio_16k_mono
from benchmark_asr import _transcribe_qwen3_audio, _transcribe_qwen3_nbest_chunks

STATE_FILE = ROOT_DIR / "scripts" / "pipeline_state.json"


def resolve_jap_lora() -> Path | None:
    if STATE_FILE.exists():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        p = st.get("checkpoints", {}).get("JAP")
        if p and Path(p).exists():
            return Path(p)
    s2 = sorted((ROOT_DIR / "JAP" / "checkpoints").glob("qwen3_asr_jap_stage2_ctx_*/best_lora"))
    if s2:
        return s2[-1]
    cands = sorted((ROOT_DIR / "JAP" / "checkpoints").glob("qwen3_asr_jap_lora_*/best_lora"))
    return cands[-1] if cands else None


def load_asr(lang: str, lora_path: Path | None = None, lora_scale: float = 0.80) -> tuple[Any, Any]:
    model_dir = (ROOT_DIR / "CHN" / "models" / "Qwen3-ASR-1.7B-hf").resolve()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    )
    if lang == "JAP" and lora_path is not None and lora_path.exists() and lora_scale > 0.0:
        peft_m = PeftModel.from_pretrained(base_model, str(lora_path))
        if abs(lora_scale - 1.0) > 1e-6:
            for mod in peft_m.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in list(mod.scaling.keys()):
                        mod.scaling[k] = mod.scaling[k] * lora_scale
        model = peft_m.merge_and_unload().to("cuda").eval()
    else:
        model = base_model.to("cuda").eval()
    return model, processor


def main() -> None:
    p = argparse.ArgumentParser(description="JAPxCHN Unified Cabin ASR Inference CLI (Stage-2 Context LoRA + LLM Refine v2)")
    p.add_argument("--lang", choices=["JAP", "CHN", "jap", "chn"], required=True)
    p.add_argument("--audio", type=Path, required=True, help="Đường dẫn file audio (.wav/.mp3/.flac/.m4a/...)")
    p.add_argument("--out", type=Path, default=None, help="Lưu transcript ra file .txt (tùy chọn)")
    p.add_argument("--lora-path", type=Path, default=None, help="Override adapter LoRA (mặc định tự chọn Stage-2 best_lora của JAP)")
    p.add_argument("--lora-scale", type=float, default=0.80, help="Hệ số blend Stage-2 LoRA cho JAP (mặc định: 0.80)")
    p.add_argument("--max-chunk-sec", type=float, default=28.0)
    p.add_argument("--overlap-sec", type=float, default=1.5)
    p.add_argument("--num-beams", type=int, default=2)
    p.add_argument("--topic", type=str, default="", help="Chủ đề / tên hội nghị (truyền cho Stage-2 ASR prompt hoặc LLM Refine)")
    p.add_argument("--hotwords", type=str, default="", help="Danh sách từ điển/thuật ngữ hội nghị cách nhau bởi dấu phẩy (Stage-2 JAP ASR native hotword biasing)")
    p.add_argument("--rolling-context", action="store_true", help="Bật nối ngữ cảnh câu trước (前文) trực tiếp trong Stage-2 JAP ASR giữa các cửa sổ 28s")
    p.add_argument(
        "--llm-refine", "--ger", dest="llm_refine", action="store_true",
        help="Bật tinh chỉnh LLM v2 (JAP: Beam=4 + Qwen3-4B Log-Prob Rescoring; CHN: Phonetic-Locked Surgical GER v2)",
    )
    p.add_argument(
        "--ger-mode", choices=["strict", "cabin_clean", "homophone_only"], default="strict",
        help="Chế độ lọc CHN Phonetic-GER v2: strict (đồng âm + 呃/嗯/哦/哎, 0 hồi quy), cabin_clean (+ 啊/呢, WER thấp nhất), homophone_only",
    )
    p.add_argument("--lm-weight", type=float, default=0.12, help="Trọng số lambda cho JAP N-Best Log-Prob Rescoring (mặc định: 0.12)")
    p.add_argument("--phonetic-pass", action="store_true", help="Chạy thêm bước Phonetic-Lock v2 sau N-Best Rescoring trên JAP (tùy chọn)")
    args = p.parse_args()

    lang = args.lang.upper()
    audio_path = args.audio.resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file audio: {audio_path}")

    lora_p = args.lora_path if args.lora_path is not None else (resolve_jap_lora() if lang == "JAP" else None)
    audio = load_audio_16k_mono(audio_path)
    dur_s = len(audio) / TARGET_SR

    # Build optional native Stage-2 ASR system prompt (only when user explicitly passes --hotwords or --rolling-context)
    asr_prompt_parts = []
    if lang == "JAP" and (args.hotwords.strip() or args.rolling_context):
        if args.topic.strip():
            asr_prompt_parts.append(f"テーマ: {args.topic.strip()[:80]}")
        if args.hotwords.strip():
            hws = "、".join([w.strip() for w in args.hotwords.replace("、", ",").split(",") if w.strip()][:12])
            if hws:
                asr_prompt_parts.append(f"用語: {hws}")
    asr_prompt = " / ".join(asr_prompt_parts) if asr_prompt_parts else None

    model, processor = load_asr(lang, lora_path=lora_p, lora_scale=args.lora_scale)
    t_asr0 = time.perf_counter()
    lang_name = "Japanese" if lang == "JAP" else "Chinese"
    max_toks = 384 if lang == "JAP" else 256

    nbest_chunks = None
    if lang == "JAP" and args.llm_refine and not (args.hotwords.strip() or args.rolling_context):
        beams_use = max(args.num_beams, 4)
        nbest_chunks = _transcribe_qwen3_nbest_chunks(
            model,
            processor,
            audio,
            lang_name=lang_name,
            chunk_batch_size=2,
            max_new_tokens=max_toks,
            max_chunk_sec=args.max_chunk_sec,
            overlap_sec=args.overlap_sec,
            num_beams=beams_use,
        )
        text = ""
    else:
        text = _transcribe_qwen3_audio(
            model,
            processor,
            audio,
            lang_name=lang_name,
            chunk_batch_size=2 if args.num_beams > 1 else 4,
            max_new_tokens=max_toks,
            max_chunk_sec=args.max_chunk_sec,
            overlap_sec=args.overlap_sec,
            num_beams=args.num_beams,
            prompt=asr_prompt,
            rolling_context=args.rolling_context,
        )
    asr_s = time.perf_counter() - t_asr0
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    llm_s = 0.0
    if args.llm_refine:
        from ger_post_correct import DEFAULT_LLM_DIR
        from llm_phonetic_refine import PhoneticLLMRefiner

        refiner = PhoneticLLMRefiner(model_dir=DEFAULT_LLM_DIR, batch_size=4)
        try:
            t_l0 = time.perf_counter()
            if lang == "JAP" and nbest_chunks is not None:
                text, n_flip = refiner.rescore_nbest_chunks(
                    nbest_chunks, lang="JAP", topic=args.topic, lm_weight=args.lm_weight
                )
                print(f"[LLM-Rescore] JAP N-Best Log-Prob (lambda={args.lm_weight}) | chunks={len(nbest_chunks)} flipped={n_flip}")
                if args.phonetic_pass:
                    text, g_st = refiner.refine_text(
                        text, lang="JAP", topic=args.topic, mode="homophone_only", use_glossary=True
                    )
                    print(f"[LLM-PhonLock] JAP sub={g_st['acc_sub']} glossary={g_st.get('glossary', [])[:6]}")
            elif lang == "JAP":
                text, g_st = refiner.refine_text(
                    text, lang="JAP", topic=args.topic, mode="homophone_only", use_glossary=True
                )
                print(f"[LLM-PhonLock] JAP sub={g_st['acc_sub']} glossary={g_st.get('glossary', [])[:6]}")
            else:
                if args.ger_mode == "homophone_only":
                    mode_p, fillers = "homophone_only", set()
                elif args.ger_mode == "strict":
                    mode_p, fillers = "homophone_plus_filler", {"呃", "嗯", "哦", "哎"}
                else:
                    mode_p, fillers = "homophone_plus_filler", {"呃", "嗯", "哦", "哎", "啊", "呢"}
                text, g_st = refiner.refine_text(
                    text,
                    lang=lang,
                    topic=args.topic,
                    mode=mode_p,
                    use_glossary=True,
                    safe_fillers=fillers,
                    allow_itn=False,
                )
                print(
                    f"[LLM-Refine v2] CHN mode={args.ger_mode} | sub={g_st['acc_sub']} del={g_st['acc_del']} "
                    f"(blocked: sub={g_st['rej_sub']} del={g_st['rej_del']} ins={g_st['rej_ins']})"
                )
            llm_s = time.perf_counter() - t_l0
        finally:
            refiner.close()

    tot_s = asr_s + llm_s
    print(f"[{lang}] File: {audio_path.name} ({dur_s:.1f}s) | ASR={asr_s:.1f}s LLM={llm_s:.1f}s | RTF={tot_s/max(dur_s,0.01):.4f}")
    print("\n--- TRANSCRIPT ---")
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved transcript -> {args.out}")


if __name__ == "__main__":
    main()
