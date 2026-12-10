# Benchmark Report — JAP (after_lora)
- **Model:** `Qwen/Qwen3-ASR-1.7B-hf`
- **LoRA:** `C:\Users\Admin\Desktop\khanhkh069\JAPxCHN\JAP\checkpoints\qwen3_asr_jap_lora_20261126_103928\best_lora`
- **Date:** 2026-11-26T20:56:21

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 5.12% | 5.43% | **4.50%** | **4.24%** | 0.4935 |
| `medium` | 80 | 32.79 | 4.36% | 4.62% | **3.83%** | **3.68%** | 0.4015 |
| `long` | 80 | 125.74 | 5.88% | 5.96% | **5.33%** | **4.88%** | 0.2060 |
| `super_long` | 80 | 754.30 | 11.56% | 10.69% | **11.34%** | **10.57%** | 0.1365 |
| **OVERALL** | **320** | **925.77** | **10.43%** | **9.68%** | **10.15%** | **9.37%** | **0.1603** |
