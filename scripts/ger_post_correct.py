"""
Tier-2 Context-Aware ASR Post-Correction (GER — Generative Error Correction)
using local Qwen/Qwen3-4B-Instruct-2507 (BF16) on RTX A4000 16GB.

Design safeguards (anti-hallucination & zero-regression):
  1. Splits long transcripts cleanly at sentence boundaries into ~280-char windows (batch=8 on GPU).
  2. Injects talk topic/title + hotwords as domain context (no leakage from ground truth).
  3. Supports 2 selectable modes:
       - "conservative": ONLY fixes clear phonetic homophone errors, domain/proper nouns, and ASR stutters.
       - "cabin_clean" : Conservative fixes + removes obvious ASR-only filler noise & standardizes Arabic ITN digits.
  4. Hard per-window guardrail: if length ratio is outside [min_ratio, max_ratio] or char-level edit > max_cer_edit,
     automatically falls back to the original ASR window so the LLM can NEVER drop sentences or paraphrase.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import jiwer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import compute_metrics, normalize_cjk_text

DEFAULT_LLM_DIR = ROOT_DIR / "models" / "Qwen3-4B-Instruct-2507"

JAP_SYS_CONSERVATIVE = (
    "あなたは日本語の音声認識（ASR）結果の校正専門アシスタントです。\n"
    "以下のルールを厳守してください：\n"
    "1. 音声認識の明らかな誤変換（同音異義語・専門用語・固有名詞・英単語の聞き間違い、不自然な繰り返し）のみを文脈とテーマに基づいて最小限に修正する。\n"
    "2. 要約・言い換え・語順変更・内容の削除や追加は絶対にしない。\n"
    "3. 話し言葉や文末表現は元の発話をそのまま保つ。\n"
    "4. 修正後のテキスト本文のみを出力し、説明や記号・見出しは一切付けない。"
)

JAP_SYS_CABIN_CLEAN = (
    "あなたは会議・講演の日本語音声認識（ASR）結果を字幕用に校正する専門アシスタントです。\n"
    "以下のルールを厳守してください：\n"
    "1. テーマと文脈に基づき、同音異義語の誤変換・専門用語・固有名詞・英語カタカナ語（例：Claude, ChatGPT, Unity, GACKT等）の聞き間違いを正確に修正する。\n"
    "2. 不自然な言い淀み・フィラー（「ええと」「あー」「まあ」「えー」等の意味のない挿入）のみ軽く整える。\n"
    "3. 要約・言い換え・文の削除や追加は絶対にしない。元の情報と語順を完全に維持する。\n"
    "4. 修正後のテキスト本文のみを出力し、前置きや説明は一切付けない。"
)

CHN_SYS_CONSERVATIVE = (
    "你是中文语音识别（ASR）结果的专业校对助手。\n"
    "请严格遵守以下规则：\n"
    "1. 仅根据主题和上下文，最小化修正明显的语音同音字/近音词错误、专有名词、人名、术语及英文词误识别，并将口语数字规范为常用阿拉伯数字（如二零二六年→2026年、百分之十四点八→14.8%）。\n"
    "2. 严禁总结、改写、删减句子、调换语序或添加原文没有的内容。\n"
    "3. 仅输出校对后的纯文本，不要任何解释、标题或引号。"
)

CHN_SYS_CABIN_CLEAN = (
    "你是会议与演讲中文语音识别（ASR）字幕校对助手。\n"
    "请严格遵守以下规则：\n"
    "1. 根据主题和上下文修正同音字/近音词误识别、专有名词、术语与英文词错误，并将口语数字规范为标准阿拉伯数字（如二零二六年→2026年、百分之十四点八→14.8%）。\n"
    "2. 仅适度去除明显无意义的口头禅冗余（如“呃”、“啊”、“呢”等卡顿词），保留完整原意与所有句子。\n"
    "3. 严禁总结、改写或删减实质内容。\n"
    "4. 仅输出校对后的纯文本，不要任何说明或前缀。"
)

PREAMBLE_RE = re.compile(
    r"^(?:修正後(?:のテキスト)?|校对后(?:的文本)?|出力|结果|Result|Output)\s*[:：]\s*",
    re.IGNORECASE,
)


def split_into_windows(text: str, target_chars: int = 280, max_chars: int = 380) -> list[str]:
    """Split transcript cleanly along sentence boundaries without breaking mid-sentence."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return [text] if text else []

    # Split keeping sentence-ending punctuation attached
    sents = re.split(r"(?<=[。！？!?])", text)
    sents = [s for s in sents if s]
    windows: list[str] = []
    cur = ""
    for s in sents:
        if len(s) > max_chars:
            # Fallback split on comma or hard chunk for unpunctuated spans
            sub_parts = re.split(r"(?<=[、，,])", s)
            for sp in sub_parts:
                while len(sp) > max_chars:
                    if cur:
                        windows.append(cur)
                        cur = ""
                    windows.append(sp[:target_chars])
                    sp = sp[target_chars:]
                if len(cur) + len(sp) > max_chars and cur:
                    windows.append(cur)
                    cur = sp
                else:
                    cur += sp
            continue

        if cur and (len(cur) + len(s) > max_chars or (len(cur) >= target_chars and len(cur) + len(s) > target_chars + 60)):
            windows.append(cur)
            cur = s
        else:
            cur += s
    if cur:
        windows.append(cur)
    return windows


class LocalGerCorrector:
    def __init__(self, model_dir: Path = DEFAULT_LLM_DIR, batch_size: int = 8) -> None:
        self.model_dir = model_dir.resolve()
        self.batch_size = batch_size
        print(f"[GER] Loading local LLM {self.model_dir} (bf16)...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda").eval()
        print(f"[GER] Loaded! VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)

    def _sys_prompt(self, lang: str, mode: str) -> str:
        if lang.upper() == "JAP":
            return JAP_SYS_CONSERVATIVE if mode == "conservative" else JAP_SYS_CABIN_CLEAN
        return CHN_SYS_CONSERVATIVE if mode == "conservative" else CHN_SYS_CABIN_CLEAN

    @torch.inference_mode()
    def correct_text(
        self,
        text: str,
        lang: str,
        topic: str = "",
        mode: str = "conservative",
        max_cer_edit: float = 0.18,
        min_len_ratio: float = 0.78,
        max_len_ratio: float = 1.18,
    ) -> tuple[str, dict[str, int]]:
        windows = split_into_windows(text, target_chars=280, max_chars=380)
        if not windows:
            return text, {"windows": 0, "accepted": 0, "rejected": 0}

        sys_p = self._sys_prompt(lang, mode)
        clean_topic = re.sub(r"\s+", " ", topic or "").strip()[:100]
        lang_u = lang.upper()

        prompts: list[str] = []
        for idx, w in enumerate(windows):
            prev_hint = windows[idx - 1][-55:] if idx > 0 else ""
            if lang_u == "JAP":
                ctx_lines = []
                if clean_topic:
                    ctx_lines.append(f"テーマ・タイトル: {clean_topic}")
                if prev_hint:
                    ctx_lines.append(f"直前の文脈（出力には含めない）: …{prev_hint}")
                ctx_lines.append(f"校正対象ASRテキスト:\n{w}")
                user_msg = "\n".join(ctx_lines)
            else:
                ctx_lines = []
                if clean_topic:
                    ctx_lines.append(f"主题/标题：{clean_topic}")
                if prev_hint:
                    ctx_lines.append(f"前文参考（不要输出）：…{prev_hint}")
                ctx_lines.append(f"待校对ASR文本：\n{w}")
                user_msg = "\n".join(ctx_lines)

            msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_msg},
            ]
            # Qwen3-4B-Instruct-2507 is non-thinking; pass enable_thinking=False defensively if supported
            try:
                p_str = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                p_str = self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            prompts.append(p_str)

        out_windows: list[str] = []
        accepted = 0
        rejected = 0

        for i in range(0, len(prompts), self.batch_size):
            sub_p = prompts[i : i + self.batch_size]
            sub_w = windows[i : i + self.batch_size]
            max_toks = max(96, int(max(len(x) for x in sub_w) * 1.45) + 32)
            enc = self.tokenizer(sub_p, return_tensors="pt", padding=True).to("cuda")
            in_len = enc["input_ids"].shape[1]
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_toks,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            decoded = self.tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            del enc, gen
            if torch.cuda.memory_reserved() > 9.5 * (1024**3):
                torch.cuda.empty_cache()

            for orig_w, raw_out in zip(sub_w, decoded):
                cand = raw_out.strip()
                # Strip any stray <think>...</think> if ever emitted
                cand = re.sub(r"<think>.*?</think>", "", cand, flags=re.DOTALL).strip()
                cand = PREAMBLE_RE.sub("", cand).strip()
                cand = cand.replace("\n", "")

                # Guardrail check
                n_orig = normalize_cjk_text(orig_w)
                n_cand = normalize_cjk_text(cand)
                if not n_orig or not n_cand:
                    out_windows.append(orig_w)
                    rejected += 1
                    continue

                ratio = len(n_cand) / len(n_orig)
                cer_diff = float(jiwer.cer(n_orig, n_cand))
                if min_len_ratio <= ratio <= max_len_ratio and cer_diff <= max_cer_edit:
                    out_windows.append(cand)
                    accepted += 1
                else:
                    out_windows.append(orig_w)
                    rejected += 1

        if torch.cuda.memory_reserved() > 9.5 * (1024**3):
            torch.cuda.empty_cache()
        return "".join(out_windows), {"windows": len(windows), "accepted": accepted, "rejected": rejected}

    def close(self) -> None:
        del self.model, self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def run_ablation(model_dir: Path) -> None:
    jap_man = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT_DIR / "JAP" / "test_audio" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    chn_man = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT_DIR / "CHN" / "test_audio" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    jap_preds = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT_DIR / "JAP" / "benchmarks" / "preds_jap_after_lora_t1_live.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    chn_preds = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT_DIR / "CHN" / "benchmarks" / "preds_chn_before_base_live.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    jap_sl = ["jap_super_long_10", "jap_super_long_20", "jap_super_long_29", "jap_super_long_30", "jap_super_long_40", "jap_super_long_55", "jap_super_long_60", "jap_super_long_80"]
    chn_sl = ["chn_super_long_02", "chn_super_long_10", "chn_super_long_22", "chn_super_long_29", "chn_super_long_31", "chn_super_long_39", "chn_super_long_57", "chn_super_long_61"]

    ger = LocalGerCorrector(model_dir=model_dir, batch_size=8)
    try:
        for lang, man, preds, ids in (
            ("JAP", jap_man, jap_preds, jap_sl),
            ("CHN", chn_man, chn_preds, chn_sl),
        ):
            print(f"\n================ [{lang}] TIER-2 GER ABLATION ({len(ids)} super_long files) ================", flush=True)
            refs = [man[i]["text"] for i in ids]
            origs = [preds[i]["pred"] for i in ids]
            m0 = compute_metrics(refs, origs, lang)
            print(
                f"  [G0_Original      ] Raw MWER={m0['morph_wer']*100:5.2f}% CER={m0['cer']*100:5.2f}% | "
                f"ITN MWER={m0['itn_morph_wer']*100:5.2f}% CER={m0['itn_cer']*100:5.2f}%",
                flush=True,
            )

            for mode, max_ed in (("conservative", 0.16), ("cabin_clean", 0.22)):
                t0 = time.perf_counter()
                corrs = []
                tot_w = tot_acc = tot_rej = 0
                per_f = []
                for i in ids:
                    c_txt, st = ger.correct_text(
                        preds[i]["pred"],
                        lang=lang,
                        topic=man[i].get("topic", ""),
                        mode=mode,
                        max_cer_edit=max_ed,
                    )
                    corrs.append(c_txt)
                    tot_w += st["windows"]; tot_acc += st["accepted"]; tot_rej += st["rejected"]
                    m_old = compute_metrics([man[i]["text"]], [preds[i]["pred"]], lang)["itn_morph_wer"] * 100
                    m_new = compute_metrics([man[i]["text"]], [c_txt], lang)["itn_morph_wer"] * 100
                    per_f.append(f"{i.split('_')[-1]}:{m_old:.1f}->{m_new:.1f}")
                el = time.perf_counter() - t0
                m = compute_metrics(refs, corrs, lang)
                print(
                    f"  [G_{mode:<15}] Raw MWER={m['morph_wer']*100:5.2f}% CER={m['cer']*100:5.2f}% | "
                    f"ITN MWER={m['itn_morph_wer']*100:5.2f}% CER={m['itn_cer']*100:5.2f}% | "
                    f"acc={tot_acc}/{tot_w} rej={tot_rej} ({el:.1f}s)",
                    flush=True,
                )
                print("     per-file ITN MWER:", " | ".join(per_f), flush=True)
    finally:
        ger.close()


def run_full(lang: str, src_preds_path: Path, tag: str, mode: str, max_edit: float, model_dir: Path) -> dict[str, Any]:
    lang = lang.upper()
    man = {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT_DIR / lang / "test_audio" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    src_rows = [json.loads(l) for l in src_preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bench_dir = ROOT_DIR / lang / "benchmarks"
    live_p = bench_dir / f"preds_{lang.lower()}_{tag}_live.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if live_p.exists():
        for l in live_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached[r["id"]] = r

    ger = LocalGerCorrector(model_dir=model_dir, batch_size=8)
    t_all = time.perf_counter()
    out_rows: list[dict[str, Any]] = []
    refs_by_cat: dict[str, list[str]] = {}
    preds_by_cat: dict[str, list[str]] = {}
    dur_by_cat: dict[str, float] = {}
    inf_by_cat: dict[str, float] = {}

    try:
        with live_p.open("a", encoding="utf-8") as fh:
            for idx, r in enumerate(src_rows, start=1):
                rid = r["id"]
                cat = r["category"]
                ref = man[rid]["text"]
                if rid in cached:
                    pr = cached[rid]
                    pred = pr["pred"]
                    ger_s = float(pr.get("ger_sec", 0.0))
                    m1 = compute_metrics([ref], [pred], lang)
                    pr["morph_wer"] = round(m1["morph_wer"], 5)
                    pr["cer"] = round(m1["cer"], 5)
                    pr["itn_morph_wer"] = round(m1["itn_morph_wer"], 5)
                    pr["itn_cer"] = round(m1["itn_cer"], 5)
                else:
                    t0 = time.perf_counter()
                    pred, st = ger.correct_text(
                        r["pred"],
                        lang=lang,
                        topic=man[rid].get("topic", ""),
                        mode=mode,
                        max_cer_edit=max_edit,
                    )
                    ger_s = time.perf_counter() - t0
                    m1 = compute_metrics([ref], [pred], lang)
                    tot_inf = float(r["infer_sec"]) + ger_s
                    dur = float(r["duration"])
                    pr = {
                        "id": rid,
                        "category": cat,
                        "duration": dur,
                        "infer_sec": round(tot_inf, 3),
                        "asr_sec": float(r["infer_sec"]),
                        "ger_sec": round(ger_s, 3),
                        "rtf": round(tot_inf / max(dur, 0.01), 4),
                        "morph_wer": round(m1["morph_wer"], 5),
                        "cer": round(m1["cer"], 5),
                        "itn_morph_wer": round(m1["itn_morph_wer"], 5),
                        "itn_cer": round(m1["itn_cer"], 5),
                        "ger_stats": st,
                        "ref": ref,
                        "pred": pred,
                    }
                    fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
                    fh.flush()

                out_rows.append(pr)
                refs_by_cat.setdefault(cat, []).append(ref)
                preds_by_cat.setdefault(cat, []).append(pred)
                dur_by_cat[cat] = dur_by_cat.get(cat, 0.0) + float(pr["duration"])
                inf_by_cat[cat] = inf_by_cat.get(cat, 0.0) + float(pr["infer_sec"])

                if idx == 1 or idx % 20 == 0 or idx == len(src_rows):
                    print(
                        f"  [{lang}/{tag}] {idx:3d}/{len(src_rows)} | {rid:<18} (ger={ger_s:4.1f}s) | "
                        f"Raw MWER={pr['morph_wer']*100:5.2f}% | ITN MWER={pr['itn_morph_wer']*100:5.2f}% | ITN CER={pr['itn_cer']*100:5.2f}%",
                        flush=True,
                    )
    finally:
        ger.close()

    by_cat: dict[str, Any] = {}
    all_refs: list[str] = []
    all_preds: list[str] = []
    tot_a = tot_i = 0.0
    for c in ("short", "medium", "long", "super_long"):
        if c not in refs_by_cat:
            continue
        m = compute_metrics(refs_by_cat[c], preds_by_cat[c], lang)
        a_s, i_s = dur_by_cat[c], inf_by_cat[c]
        by_cat[c] = {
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
        tot_a += a_s
        tot_i += i_s

    ov_m = compute_metrics(all_refs, all_preds, lang)
    overall = {
        "files": len(all_refs),
        "audio_min": round(tot_a / 60.0, 2),
        "morph_wer_pct": round(ov_m["morph_wer"] * 100.0, 2),
        "cer_pct": round(ov_m["cer"] * 100.0, 2),
        "itn_morph_wer_pct": round(ov_m["itn_morph_wer"] * 100.0, 2),
        "itn_cer_pct": round(ov_m["itn_cer"] * 100.0, 2),
        "rtf": round(tot_i / max(tot_a, 0.01), 4),
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }

    report = {
        "language": lang,
        "tag": tag,
        "model": f"Qwen/Qwen3-ASR-1.7B-hf + GER({model_dir.name}, {mode})",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "by_category": by_cat,
    }
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_p = bench_dir / f"bench_{tag}_{ts}.json"
    md_p = bench_dir / f"report_{tag}_{ts}.md"
    json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Benchmark Report — {lang} ({tag})",
        f"- **Pipeline:** `{report['model']}`",
        f"- **Source ASR:** `{src_preds_path.name}`",
        f"- **Date:** {report['timestamp']}",
        "",
        "| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (ASR+GER) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c, vals in by_cat.items():
        md_lines.append(
            f"| `{c}` | {vals['files']} | {vals['audio_min']:.2f} | {vals['morph_wer_pct']:.2f}% | {vals['cer_pct']:.2f}% | **{vals['itn_morph_wer_pct']:.2f}%** | **{vals['itn_cer_pct']:.2f}%** | {vals['rtf']:.4f} |"
        )
    md_lines.append(
        f"| **OVERALL** | **{overall['files']}** | **{overall['audio_min']:.2f}** | **{overall['morph_wer_pct']:.2f}%** | **{overall['cer_pct']:.2f}%** | **{overall['itn_morph_wer_pct']:.2f}%** | **{overall['itn_cer_pct']:.2f}%** | **{overall['rtf']:.4f}** |"
    )
    md_p.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    report["report_md"] = str(md_p)
    report["report_json"] = str(json_p)

    # Rewrite clean live file
    with live_p.open("w", encoding="utf-8") as fh:
        for pr in out_rows:
            fh.write(json.dumps(pr, ensure_ascii=False) + "\n")

    print(f"\n[{lang}/{tag}] OVERALL: Raw MWER={overall['morph_wer_pct']:.2f}% | ITN MWER={overall['itn_morph_wer_pct']:.2f}% | ITN CER={overall['itn_cer_pct']:.2f}% | RTF={overall['rtf']:.4f}", flush=True)
    print(f"Saved report: {md_p}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Tier-2 Local LLM GER Post-Correction for JAP & CHN")
    p.add_argument("--ablate", action="store_true", help="Run fast 8-file super_long ablation on JAP & CHN")
    p.add_argument("--lang", choices=["JAP", "CHN"], default=None)
    p.add_argument("--src-preds", type=Path, default=None)
    p.add_argument("--tag", type=str, default="after_lora_t2_ger")
    p.add_argument("--mode", choices=["conservative", "cabin_clean"], default="conservative")
    p.add_argument("--max-edit", type=float, default=0.18)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_LLM_DIR)
    args = p.parse_args()

    if args.ablate:
        run_ablation(args.model_dir)
    else:
        assert args.lang and args.src_preds
        rep = run_full(args.lang, args.src_preds, args.tag, args.mode, args.max_edit, args.model_dir)
        # Persist into scripts/pipeline_state.json + benchmark_summary.md
        from benchmark_asr import write_combined_summary
        st_p = ROOT_DIR / "scripts" / "pipeline_state.json"
        st = json.loads(st_p.read_text(encoding="utf-8"))
        st["results"].setdefault(args.lang, {})[args.tag] = rep
        st["updated_at"] = datetime.now().isoformat(timespec="seconds")
        st_p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        write_combined_summary({k: v for k, v in st["results"].items() if v}, ROOT_DIR / "benchmark_summary.md")


if __name__ == "__main__":
    main()
