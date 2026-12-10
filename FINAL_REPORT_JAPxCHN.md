# Báo cáo kỹ thuật — Hệ thống ASR song ngữ JAPxCHN

- **Môi trường:** Windows 10 Native, RTX A4000 (16GB VRAM), Python 3.12.10, PyTorch 2.11+cu128, Transformers 5.24.1, PEFT 0.22.0, BF16.
- **Bộ test:** 640 file (320 CHN = 15.20h, 320 JAP = 15.43h), chia đều 80 file mỗi nhóm: `short / medium / long` (đoạn chuyên ngành ~10s-2p, gồm sạch, nhiễu và đa người nói) và `super_long` (video YouTube thực tế dài 7-10 phút).

## 1. Kết quả benchmark chốt (% — MWER / CER)

Các cột theo nhóm dùng ITN; toàn bộ kết quả JAP trong bảng dưới chạy ở chế độ không prompt để so sánh công bằng.

| Ngôn ngữ | Giai đoạn / Cấu hình | Short | Medium | Long | Super Long | Overall Raw | Overall ITN | RTF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CHN** | Base `Qwen3-ASR-1.7B` (greedy, VAD 22s) | 1.05 / 0.45 | 1.15 / 0.65 | 1.29 / 0.64 | 8.20 / 5.89 | 8.32 / 6.31 | 7.10 / 5.00 | 0.0885 |
| **CHN** | Tier-1 (`VAD 28s / ov 1.5s / beam=2`) | 0.99 / 0.45 | 1.13 / 0.59 | 1.16 / 0.55 | 7.77 / 5.58 | 7.92 / 6.00 | 6.72 / 4.73 | 0.1431 |
| **CHN** | Naive GER v1 viết lại tự do *(loại)* | 0.92 / 0.49 | 1.49 / 0.86 | 1.14 / 0.64 | 8.46 / 6.24 | 8.22 / 6.17 | 7.31 / 5.30 | 0.2481 |
| **CHN** | **Phonetic-GER v2 Strict** *(nguyên văn)* | 0.99 / 0.45 | 1.06 / 0.57 | 1.12 / 0.54 | 7.52 / 5.42 | 7.70 / 5.87 | **6.51 / 4.59** | 0.2691 |
| **CHN** | **Phonetic-GER v2 Cabin** *(chốt)* | 0.99 / 0.45 | 1.06 / 0.57 | 1.12 / 0.54 | 7.39 / 5.35 | 7.59 / 5.81 | **6.40 / 4.53** | 0.2691 |
| **JAP** | Kotoba Whisper v2.0 *(baseline cũ)* | 5.83 / 4.52 | 6.96 / 5.24 | 9.06 / 6.98 | 14.42 / 13.39 | 13.55 / 12.26 | 13.30 / 12.01 | 0.0271 |
| **JAP** | Base `Qwen3-ASR-1.7B` | 3.67 / 2.88 | 4.27 / 3.17 | 5.20 / 3.98 | 12.58 / 11.55 | 11.79 / 10.57 | 11.14 / 9.99 | 0.0959 |
| **JAP** | Stage-1 LoRA 100h (`s=1.0`, greedy) | 4.50 / 4.24 | 3.83 / 3.68 | 5.33 / 4.88 | 11.34 / 10.57 | 10.43 / 9.68 | 10.15 / 9.37 | 0.1603 |
| **JAP** | Stage-1 LoRA (`s=0.70, VAD 28s, b=2`) | 4.08 / 3.80 | 3.19 / 3.03 | 4.39 / 3.71 | 10.51 / 9.76 | 9.61 / 8.84 | 9.31 / 8.53 | 0.0995 |
| **JAP** | Stage-1 + N-Best `b=4` + `Qwen3-4B` | 3.21 / 3.16 | 2.99 / 2.94 | 3.97 / 3.44 | 10.27 / 9.63 | 9.35 / 8.68 | 9.05 / 8.36 | 0.1754 |
| **JAP** | **Stage-2 LoRA `s=0.80` + Guard/Stitch** *(0 LLM)* | 3.44 / 3.36 | 2.95 / 2.80 | 4.06 / 3.44 | 10.16 / 9.48 | 9.27 / 8.57 | **8.97 / 8.25** | 0.1644 |
| **JAP** | **Stage-2 `s=0.80` + Guard/Stitch + 4B LM** *(chốt)* | 3.03 / 3.03 | 2.75 / 2.66 | 3.89 / 3.36 | 10.12 / 9.46 | 9.19 / 8.52 | **8.90 / 8.21** | 0.1734 |

## 2. Kiến trúc model & Thay đổi tham số

- **ASR dùng chung:** `Qwen/Qwen3-ASR-1.7B-hf` (3.80 GiB BF16, giữ nguyên trọng số gốc).
  - Tổng **2,038,052,480 params**: Audio Encoder 24 lớp (`314,328,704` params, `d_model=1024`, 16 heads, `ffn=4096`, 128 Mel, `output_dim=2048`) + Text Decoder 28 lớp (`1,723,723,776` params, `hidden=2048`, `ffn=6144`, GQA 16/8, `head_dim=128`, vocab `151,936`).
- **LLM hậu xử lý:** `Qwen/Qwen3-4B-Instruct-2507` (7.49 GiB BF16, **4,022,468,096 params**, 36 lớp, `hidden=2560`, `ffn=9728`, GQA 32/8). Chạy tuần tự: unload ASR xong mới load LLM để peak VRAM luôn <= 8.5 GiB.
- **CHN:** Không chèn LoRA (base đã đạt ~1% ở `short/med/long` và 4.5-5.5% trên giọng Đại lục).
- **JAP LoRA Adapter (`78.58 MB` standalone):**
  - Config: `r=16`, `lora_alpha=32` (`alpha/r=2.0`), `lora_dropout=0.05`, `bias="none"`, `use_dora=False`, `use_rslora=False`.
  - `target_modules`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`.
  - **Trainable params:** **20,578,304 (~1.00% model)** trên **292 lớp Linear (584 tensors A+B)**:
    - Audio Encoder: 96 lớp (`q/k/v/out_proj` x 24L) = `3,145,728` params (192 tensors).
    - Text Decoder: 196 lớp (`q/k/v/o/gate/up/down_proj` x 28L) = `17,432,576` params (392 tensors).
  - **Inference weight-blending:** Scale `mod.scaling[k] *= lora_scale` rồi `merge_and_unload()` trên RAM (`W = W_base + lora_scale * 2.0 * (B @ A)`), giữ tốc độ ngang base. Stage-1 tối ưu ở `lora_scale=0.70`, Stage-2 tối ưu ở **`lora_scale=0.80`**.

## 3. Huấn luyện JAP (Stage-1 -> Stage-2)

Đo giới hạn phần cứng khi đưa 1 file audio dài thẳng vào 1 backward trên 16GB VRAM: `30s` -> 5.21 GiB, `180s` -> 16.48 GiB, `450s` -> OOM. Do đó Stage-2 thu 300 bài thật dài 7-10 phút (0% trùng test, lọc sub tay + kiểm định khớp tiếng bằng GPU tại 25% & 70%) rồi cắt liên tục thành đoạn 15-28s trọn câu kèm `prev_context`, `topic`, `hotwords` MeCab + 12h replay Stage-1.

| Thông số | Stage-1 (Clip ngắn/vừa) | Stage-2 (Audio dài 7-10p + Rolling Context) |
| :--- | :--- | :--- |
| Khởi tạo | LoRA mới | Resume từ Stage-1 `best_lora` |
| Dữ liệu train | 100.00h (52,920 clip, TB 6.8s): ReazonSpeech 55h, YODAS2 35h, CV 10h | 51.21h (11,031 đoạn, TB 16.7s): 39.21h từ 300 bài 7-10p + 12h replay Stage-1 (3,716 hotwords) |
| Dữ liệu val | 40 clips cố định (lấy từ tập split val 3%) | 342 đoạn (2.06h) từ 15 bài 7-10p held-out (chấm 60 clips kép `EMPTY` + `CTX+HW`) |
| Optimizer / LR | AdamW, `lr=1.5e-4`, cosine, `warmup=0.05`, `wd=0.01`, `clip=1.0` | AdamW, `lr=6.0e-5`, cosine, `warmup=0.06`, `wd=0.01`, `clip=1.0` |
| Batch / Steps | `batch=2 x grad_accum=8` (eff 16), 1 ep = 3,245 steps | `batch=1 x grad_accum=16` (eff 16), 1 ep = 690 steps |
| VRAM / Thời gian | Peak `6.87 GiB` / `7.80h` (`gradient_checkpointing`, `use_cache=False`) | Peak `8.18 GiB` (reserved ~4.1 GiB sau flush) / `4.36h` |
| System prompt lúc train | Rỗng 100% | Long-form: `30%` rỗng / `35%` `前文` (50-100 ký tự) / `35%` `テーマ+用語+前文` (hotword dropout 30%, chèn 1-2 từ nhiễu); Replay: `70%` rỗng / `30%` hotwords |
| Best checkpoint (Val) | `step 3000`: ITN MWER `16.77% -> 9.27%` | `step 300`: `CTX+HW` `18.40% -> 7.18%` (CER `6.37%`), `EMPTY` `8.23%`, `COMB` `7.70%` |

## 4. Pipeline Decoding, Post-processing & Guard

- **VAD & Chunking:** Silero VAD ONNX (`threshold=0.35`, `min_speech=200ms`, `min_silence=250ms`, `pad=0.20s`, ghép khoảng lặng `<=2.5s`), `max_chunk_sec=28.0s`, chỉ thêm `overlap_sec=1.5s` tại điểm cắt cưỡng bức (thung lũng RMS vùng 65%-100% cửa sổ).
- **ASR Generate:** CHN `num_beams=2, max_new_tokens=256`; JAP `num_beams=4, max_new_tokens=384`.
- **Chống lặp & dừng sớm `<eos>` (0ms phụ trội ở đoạn thường):**
  - Bắt lặp: 1 ký tự lặp `>=8x` (trừ số/cảm thán), cụm `2..30` ký tự lặp `>=4x` (`>=10` ký tự), hoặc tỷ lệ `unique/total trigrams < 0.25` (0 ca báo nhầm trên 640 file).
  - Bắt dừng sớm: đoạn VAD `>=15s` nhưng output `<1.6` ký tự/s (JAP) hoặc `<1.2` (CHN).
  - Cơ chế cứu: retry với `repetition_penalty=1.12, no_repeat_ngram_size=4, beam>=4`; nếu vẫn cụt/lặp thì tách đôi tại thung lũng RMS (`35%-65%`, overlap `1.0s`) rồi ghép. Thực tế cứu `jap_long_23` từ `25.17% -> 5.37%`.
- **Nối mép Overlap 3 tầng (`max_window=36`):**
  1. Khớp hậu tố-tiền tố sát biên trực tiếp (tránh `difflib` bị từ lặp xa mép che mất).
  2. Khớp `difflib` gần biên (`size>=3`, lệch biên `<=7`).
  3. Khớp ngữ âm: Katakana (`MeCab`, `size>=4, rem<=6`) cho JAP và Pinyin nguyên âm tiết (`size>=3, rem<=4`) cho CHN. Tăng nối thành công trên 162 điểm cắt JAP từ `122 -> 133`, 6/7 file thay đổi giảm lỗi (`-0.15%` đến `-0.69%`).
- **Tier-2 CHN (`Phonetic-GER v2`):** (1) Trích Global Glossary từ tiêu đề + trích đoạn; (2) LLM sửa từng cửa sổ `300/400` ký tự (`do_sample=False`, +55 ký tự trước, chặn tỷ lệ độ dài ngoài `[0.65, 1.30]`); (3) Cherry-picker từng span bằng `pypinyin` — chỉ nhận sửa đồng âm/gần âm phương ngữ (`zh/z, ch/c, sh/s, in/ing, en/eng, n/l`) hoặc thuộc glossary, chặn 100% insertion/paraphrase. Xóa đệm `strict`: `{呃,嗯,哦,哎}`, `cabin_clean`: `{呃,嗯,哦,哎,啊,呢}`.
- **Tier-2 JAP (`N-Best Log-Prob Rescoring`):** Tính điểm 4 ứng viên beam bằng `asr_score + 0.12 * mean_log_prob_Qwen3_4B(topic + prev_160)` (không sinh chữ, 0% ảo giác). Khi chạy hội nghị thực tế có danh sách thuật ngữ, có thể bật thêm native prompt (`topic + hotwords + rolling context`) trực tiếp vào Stage-2 (thử nghiệm giảm thêm 3-4.5% trên bài tiêu đề sạch; chưa dùng ở bảng 1).
- **Metric:** Tách hình vị bằng `MeCab+UniDic` (JAP) và `jieba HMM=True` (CHN), ITN đối xứng 2 phía (NFKC, bỏ HTML/furigana, chuẩn hóa số/phần trăm/thập phân).

## 5. Giới hạn hiện tại (vì sao Morph-WER chững ở 6.40% / 8.90%)

- **Trọng số `super_long`:** 80 file dài chiếm 84.2% tokens / 97.3% lỗi ở CHN và 81.3% tokens / 92.0% lỗi ở JAP. Tính trung bình theo file (Macro MWER) thì **CHN = 2.63%** (med 0.50%), **JAP = 4.89%** (med 3.71%).
- **Độ chính xác phát âm thuần:** Bỏ đồng âm & Kanji/Kana thì **CHN Pinyin WER = 3.66%**, **JAP Kana CER = 5.51%**.
- **Nhiễu phụ đề YouTube & chính tả (~55-65% lỗi):**
  - CHN: lỗi thừa từ chiếm 39.7% tổng lỗi (sub cắt từ đệm/đoạn dẫn); video Đại lục (`zh-Hans` 4.50%, `zh-CN` 5.54%) thấp hơn rất nhiều so với Đài Loan (`zh-TW` 11.31%, `zh-Hant` 14.87% — 11/15 file tệ nhất do lệch từ vựng `奈米/纳米`, `回报/汇报`, sót 143 chữ `著` trong ref).
  - JAP: biến thể Kanji/Hiragana cùng âm (`とき/時`, `風/ふう`, `何/なん`...) chiếm 1.26% MWER; từ đệm chiếm 1.64% MWER; sub bỏ lời phóng viên/outro hoặc sub gốc lỗi chính tả (`jap_super_long_45, 65`).
  - Loại 5 file outlier nặng nhất thì CHN về `5.45%`, JAP về `7.80%`.
- **Trần thực của model 1.7B:** Kiểm tra 4-beam oracle trên JAP cho thấy trần trong top-4 beam chỉ còn dư địa `~0.50%` (`2.85%` vs oracle `2.35%`); lỗi nghe thật chủ yếu ở nói chồng nhiều người, phòng vang và xen tiếng Anh (`Claude`, `Tier 1-5`, `U-CAR`) khi không có hotwords.
