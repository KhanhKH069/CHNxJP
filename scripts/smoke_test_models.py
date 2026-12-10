"""
Quick GPU smoke test verifying the unified local Qwen/Qwen3-ASR-1.7B-hf model loads offline
in bf16 on RTX A4000 and transcribes sample CHN and JAP test WAVs accurately.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_sample_manifest(lang: str, sample_id: str) -> dict:
    p = ROOT_DIR / lang / "test_audio" / "manifest.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["id"] == sample_id:
                return rec
    raise KeyError(sample_id)


def main() -> None:
    print(
        f"PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()} "
        f"| GPU: {torch.cuda.get_device_name(0)} | BF16: {torch.cuda.is_bf16_supported()}"
    )
    model_dir = ROOT_DIR / "CHN" / "models" / "Qwen3-ASR-1.7B-hf"
    print(f"\n=== Loading unified {model_dir} (bf16, offline) ===")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    load_s = time.perf_counter() - t0
    vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"Loaded in {load_s:.2f}s | VRAM: {vram_gb:.2f} GiB")

    for lang, sid, lang_name in (("CHN", "chn_short_01", "Chinese"), ("JAP", "jap_short_01", "Japanese")):
        rec = load_sample_manifest(lang, sid)
        wav_path = ROOT_DIR / lang / "test_audio" / rec["audio_relpath"]
        audio, _ = sf.read(wav_path, dtype="float32")
        t1 = time.perf_counter()
        inputs = processor.apply_transcription_request(
            audio=audio, language=lang_name
        ).to("cuda", torch.bfloat16)
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=256)
        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        pred = processor.decode(generated_ids, return_format="transcription_only")[0]
        inf_s = time.perf_counter() - t1
        print(f"\n[{lang}] Infer ({rec['duration']}s audio): {inf_s:.2f}s (RTF={inf_s/rec['duration']:.3f})")
        print(f"  REF : {rec['text']}")
        print(f"  PRED: {pred}")

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
