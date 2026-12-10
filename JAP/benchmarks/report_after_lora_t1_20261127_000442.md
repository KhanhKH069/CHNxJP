# Benchmark Report — JAP (after_lora_t1)
- **Model:** `Qwen/Qwen3-ASR-1.7B-hf`
- **LoRA:** `C:\Users\Admin\Desktop\khanhkh069\JAPxCHN\JAP\checkpoints\qwen3_asr_jap_lora_20261126_103928\best_lora` (scale=`0.7`)
- **Decode:** VAD `max_chunk=28.0s`, overlap=`1.5s`, `num_beams=2`
- **Date:** 2026-11-27T00:04:42

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 4.66% | 4.99% | **4.08%** | **3.80%** | 0.2943 |
| `medium` | 80 | 32.79 | 3.71% | 3.97% | **3.19%** | **3.03%** | 0.3057 |
| `long` | 80 | 125.74 | 4.93% | 4.80% | **4.39%** | **3.71%** | 0.1113 |
| `super_long` | 80 | 754.30 | 10.74% | 9.90% | **10.51%** | **9.76%** | 0.0853 |
| **OVERALL** | **320** | **925.77** | **9.61%** | **8.84%** | **9.31%** | **8.53%** | **0.0995** |
