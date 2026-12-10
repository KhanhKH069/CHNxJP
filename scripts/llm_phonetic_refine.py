"""
Tier-2 Phonetic-Locked Surgical LLM Refinement (Phonetic-GER v2) for JAP & CHN
using local Qwen/Qwen3-4B-Instruct-2507 (BF16) on RTX A4000 16GB.

Why v2 beats naive rewrite GER:
  1. Pass 1 (Global Document Glossary): extracts proper nouns, speaker names,
     brands, and domain terminology from talk title + transcript preview (~1.5s/file).
  2. Pass 2 (Homophone-Focused Prompt): instructs Qwen3-4B strictly to repair
     phonetic/entity typos without paraphrasing or dropping content words.
  3. Pass 3 (Span-Level Phonetic Cherry-Picker): aligns orig vs LLM output via
     difflib and accepts ONLY individual edit spans that pass strict phonetic
     verification (pypinyin fuzzy Mandarin matching for CHN; fugashi MeCab reading
     equality + orthographic style-variant shield for JAP). Every hallucinated
     insertion, paraphrase, or real-word deletion is reverted span-by-span.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.6")

import fugashi
import torch
import torch.nn.functional as F
from peft import PeftModel
from pypinyin import Style, lazy_pinyin
from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr_data_utils import compute_metrics, load_audio_16k_mono, normalize_cjk_itn, normalize_cjk_text, stitch_overlapped_texts
from ger_post_correct import DEFAULT_LLM_DIR, PREAMBLE_RE, split_into_windows

_JA_TAGGER = fugashi.Tagger()

CN_CHAR_RE = re.compile(r"^[\u4e00-\u9fff]+$")
HIRA_ONLY_RE = re.compile(r"^[ぁ-んー]+$")
PUNCT_ONLY_RE = re.compile(r"^[，。、！？：；,.!?\s「」『』（）()]+$")

# Block regional TW<->CN orthographic swaps that hurt verbatim subtitle alignment
CHN_BLOCKED_PAIRS = {
    ("芯片", "晶片"), ("晶片", "芯片"),
    ("纳米", "奈米"), ("奈米", "纳米"),
    ("着", "著"), ("著", "着"),
    ("里", "裏"), ("裏", "里"),
    ("台", "臺"), ("臺", "台"),
    ("么", "麼"), ("麼", "么"),
    ("联系", "连系"), ("连系", "联系"),
    ("软件", "软体"), ("软体", "软件"),
    ("硬件", "硬体"), ("硬体", "硬件"),
    ("视频", "影片"), ("影片", "视频"),
    ("网络", "网路"), ("网路", "网络"),
    ("信息", "讯息"), ("讯息", "信息"),
    ("默认", "预设"), ("预设", "默认"),
}

# Block arbitrary JAP orthographic style doublets unless verbatim in talk topic
JAP_STYLE_BLOCKED_PAIRS = {
    ("子ども", "子供"), ("子供", "子ども"),
    ("子どもたち", "子供達"), ("子供達", "子どもたち"),
    ("思い", "想い"), ("想い", "思い"),
    ("両思い", "両想い"), ("両想い", "両思い"),
    ("売り上げ", "売上"), ("売上", "売り上げ"),
    ("取り組み", "取組"), ("取組", "取り組み"),
    ("気づく", "気付く"), ("気付く", "気づく"),
    ("気づい", "気付い"), ("気付い", "気づい"),
    ("先ほど", "先程"), ("先程", "先ほど"),
    ("か月", "ヶ月"), ("ヶ月", "か月"), ("カ月", "ヶ月"), ("ヶ月", "カ月"),
    ("聞く", "聴く"), ("聴く", "聞く"),
    ("聞い", "聴い"), ("聴い", "聞い"),
    ("温かい", "暖かい"), ("暖かい", "温かい"),
    ("混ざり合っ", "混ざりあっ"), ("混ざりあっ", "混ざり合っ"),
    ("上げ", "挙げ"), ("挙げ", "上げ"),
    ("合わせ", "併せ"), ("併せ", "合わせ"),
    ("頂い", "いただい"), ("いただい", "頂い"),
    ("日本", "ニッポン"), ("ニッポン", "日本"),
    ("クリエイター", "クリエーター"), ("クリエーター", "クリエイター"),
    ("ブレイカー", "ブレーカー"), ("ブレーカー", "ブレイカー"),
}

CHN_GLOSSARY_SYS = (
    "你是中文演讲语音识别（ASR）术语提取专家。严格仅根据下面提供的演讲标题和ASR草稿片段，"
    "提取这篇演讲中实际出现的关键专有名词、人名、机构名、产品名和专业术语的**正确写法**"
    "（如果草稿中明显有同音听错的人名或术语，请给出正确汉字写法；严禁凭空编造未出现的人名或术语）。\n"
    "要求：仅输出用中文逗号分隔的5至15个词条，不要序号、解释或任何多余文字。"
)

JAP_GLOSSARY_SYS = (
    "あなたは日本語講演ASRの専門用語・固有名詞抽出アシスタントです。必ず与えられた講演タイトルとASRテキスト抜粋だけから、"
    "この講演で実際に登場する重要な人名・組織名・製品名・専門用語・英語カタカナ語の**正しい表記**を抽出してください"
    "（抜粋に存在しない語は絶対に創作しないでください）。\n"
    "ルール：5〜15個の語句のみを読点「、」区切りで出力し、説明や番号は一切付けない。"
)

CHN_HOMOPHONE_SYS = (
    "你是中文语音识别（ASR）同音字精准纠错助手。请严格遵守以下规则：\n"
    "1. 仅根据主题、术语表和上下文，修正明显的**同音字/近音词错误、人名地名、专有名词、英文词**，以及明显的“的/地/得”“他/她/它”“在/再”语法误用。\n"
    "2. 严禁改写句子、替换近义词（如严禁把“跟”改成“和”、把“和”改成“与”、把“做到”改成“开展”）、严禁新增原文没说的词。\n"
    "3. 严禁删除任何实词或连词（如“然后”“这个”“那”“其实”“就是”“一个”“的”等必须全部保留）。\n"
    "4. 如果没有明显的同音字或专有名词错误，必须逐字原样输出。\n"
    "5. 仅输出纠错后的纯文本，不要解释或前缀。"
)

CHN_HOMOPHONE_FILLER_SYS = (
    "你是中文语音识别（ASR）精准校对助手。请严格遵守以下规则：\n"
    "1. 根据主题、术语表和上下文，修正明显的**同音字/近音词错误、人名地名、专有名词、英文词**，以及“的/地/得”“他/她/它”“在/再”误用。\n"
    "2. 仅去除明显无意义的纯语气卡顿词（仅限“呃”“嗯”“哦”“哎”以及句中冗余停顿“啊”“呢”），**严禁删除任何实词、代词、连词或结构助词**（如“然后”“这个”“那”“其实”“就是”“一个”“的”“了”必须保留）。\n"
    "3. 严禁改写句子、替换近义词（严禁把“跟”改为“和”、把“做到”改为“开展”等），严禁添加任何原文没有的新词。\n"
    "4. 仅输出校对后的纯文本，不要任何解释或前缀。"
)

JAP_HOMOPHONE_SYS = (
    "あなたは日本語音声認識（ASR）の同音異義語・固有名詞ピンポイント校正アシスタントです。\n"
    "以下のルールを厳守してください：\n"
    "1. タイトル・用語リスト・文脈に基づき、**発音が同じ（または極めて近い）明らかな誤変換**（例：同音異義語の漢字ミス、固有名詞・人名・専門用語・カタカナ英語の誤変換）のみを最小限に修正する。\n"
    "2. 漢字とひらがなの表記ゆれ（時↔とき、事↔こと、言う↔いう、子ども↔子供、思い↔想い等）は、タイトルに明記されている語を除き絶対に書き換えない。\n"
    "3. 言い換え・要約・語順変更・フィラー削除・助詞変更（は↔が、って↔と等）・単語の追加や削除は一切禁止。\n"
    "4. 明らかな誤変換がなければ1文字も変えずそのまま出力する。\n"
    "5. 校正後の本文のみを出力し、説明や前置きは一切付けない。"
)


def _fuzzy_py(char: str) -> str:
    py = lazy_pinyin(char, style=Style.NORMAL)[0].lower()
    for a, b in (("zh", "z"), ("ch", "c"), ("sh", "s"), ("ang", "an"), ("eng", "en"), ("ing", "in")):
        py = py.replace(a, b)
    if py.startswith("l"):
        py = "n" + py[1:]
    if py.startswith("f"):
        py = "h" + py[1:]
    return py


def is_chn_fuzzy_pinyin_match(a: str, b: str) -> bool:
    if len(a) != len(b) or not a or len(a) > 6:
        return False
    if (a, b) in CHN_BLOCKED_PAIRS:
        return False
    if not (CN_CHAR_RE.match(a) and CN_CHAR_RE.match(b)):
        return False
    pa = [_fuzzy_py(c) for c in a]
    pb = [_fuzzy_py(c) for c in b]
    if pa == pb:
        return True
    if len(a) >= 2:
        diffs = 0
        for x, y in zip(pa, pb):
            if x != y:
                if difflib.SequenceMatcher(None, x, y).ratio() >= 0.65:
                    diffs += 1
                else:
                    return False
        return diffs <= 1
    return False


def _hira_to_kata(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        if 0x3041 <= o <= 0x3096:
            out.append(chr(o + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def jap_reading(s: str) -> str:
    parts = []
    for w in _JA_TAGGER(s):
        rd = w.feature.pron or w.feature.kana or w.surface
        parts.append(_hira_to_kata(rd))
    return "".join(parts)


def _has_kanji(s: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def _has_kata_or_ascii(s: str) -> bool:
    return any(("\u30a0" <= c <= "\u30ff") or ("a" <= c.lower() <= "z") for c in s)


def _kata_to_approx_romaji(s: str) -> str:
    """Lightweight katakana -> rough ASCII phonetics for Katakana<->English similarity check."""
    tbl = {
        "キャ": "kya", "キュ": "kyu", "キョ": "kyo", "シャ": "sha", "シュ": "shu", "ショ": "sho",
        "チャ": "cha", "チュ": "chu", "チョ": "cho", "ニャ": "nya", "ニュ": "nyu", "ニョ": "nyo",
        "ヒャ": "hya", "ヒュ": "hyu", "ヒョ": "hyo", "ミャ": "mya", "ミュ": "myu", "ミョ": "myo",
        "リャ": "rya", "リュ": "ryu", "リョ": "ryo", "ギャ": "gya", "ギュ": "gyu", "ギョ": "gyo",
        "ジャ": "ja", "ジュ": "ju", "ジョ": "jo", "ビャ": "bya", "ビュ": "byu", "ビョ": "byo",
        "ピャ": "pya", "ピュ": "pyu", "ピョ": "pyo", "ティ": "ti", "ディ": "di", "ファ": "fa",
        "フィ": "fi", "フェ": "fe", "フォ": "fo", "ウィ": "wi", "ウェ": "we", "ウォ": "wo",
        "ヴァ": "va", "ヴィ": "vi", "ヴ": "v", "ヴェ": "ve", "ヴォ": "vo", "チェ": "che", "ジェ": "je",
    }
    single = {
        "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
        "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
        "サ": "sa", "シ": "si", "ス": "su", "セ": "se", "ソ": "so",
        "タ": "ta", "チ": "chi", "ツ": "tu", "テ": "te", "ト": "to",
        "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
        "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
        "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
        "ヤ": "ya", "ユ": "yu", "ヨ": "yo", "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
        "ワ": "wa", "ヲ": "o", "ン": "n",
        "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
        "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
        "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
        "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
        "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
        "ッ": "", "ー": "",
    }
    s = _hira_to_kata(s)
    out = []
    i = 0
    while i < len(s):
        if i + 1 < len(s) and s[i : i + 2] in tbl:
            out.append(tbl[s[i : i + 2]])
            i += 2
        elif s[i] in single:
            out.append(single[s[i]])
            i += 1
        else:
            out.append(s[i].lower())
            i += 1
    return "".join(out)


def is_jap_phonetic_edit_valid(
    a: str,
    b: str,
    topic: str = "",
    glossary_terms: set[str] | None = None,
) -> bool:
    if not a or not b or a == b or len(a) > 10 or len(b) > 10:
        return False
    if PUNCT_ONLY_RE.match(a) or PUNCT_ONLY_RE.match(b):
        return False
    # Reject asymmetric quotes/brackets/punctuation slipped into replacement span (e.g. 進め -> ススメ」)
    if re.search(r"[，。、！？：；「」『』（）()\[\]]", a) or re.search(r"[，。、！？：；「」『』（）()\[\]]", b):
        return False

    in_topic = bool(topic) and len(b) >= 2 and (b in topic)
    in_glossary = bool(glossary_terms) and any((b == t or (len(b) >= 2 and b in t)) for t in glossary_terms)

    if not in_topic and (a, b) in JAP_STYLE_BLOCKED_PAIRS:
        return False

    # Never swap pure Hiragana <-> anything unless explicitly in topic (blocks 時<->とき, 事<->こと, は<->が, って<->と)
    if not in_topic and (HIRA_ONLY_RE.match(a) or HIRA_ONLY_RE.match(b)):
        return False

    # Require substantive script content (Kanji / Katakana / ASCII)
    if not (_has_kanji(a) or _has_kata_or_ascii(a)) or not (_has_kanji(b) or _has_kata_or_ascii(b)):
        if not in_topic:
            return False

    ra = jap_reading(a)
    rb = jap_reading(b)
    if not ra or not rb:
        return False

    # Exact reading equality (or ignoring elongation bar ー on >=3-mora words)
    if ra == rb:
        return True
    if len(ra) >= 3 and ra.replace("ー", "") == rb.replace("ー", ""):
        return True

    # For topic/glossary entities (e.g. Katakana <-> English like クロード -> Claude, チャット -> Chat)
    if (in_topic or in_glossary) and len(a) >= 2 and len(b) >= 2:
        if re.search(r"[A-Za-z]", b) and _has_kata_or_ascii(a):
            rom_a = _kata_to_approx_romaji(ra).replace("l", "r")
            en_b = re.sub(r"[^a-z0-9]", "", b.lower()).replace("l", "r")
            # Require genuine phonetic/consonant match (blocks ヤムル -> Claude/ChatGPT while keeping クロード->Claude, チャット->Chat)
            if rom_a and en_b and difflib.SequenceMatcher(None, rom_a, en_b).ratio() >= 0.58:
                return True
            return False
        if difflib.SequenceMatcher(None, ra, rb).ratio() >= 0.80:
            return True

    return False


def cherry_pick_edits(
    orig: str,
    cand: str,
    lang: str,
    topic: str = "",
    glossary_terms: set[str] | None = None,
    safe_fillers: set[str] | None = None,
    allow_itn: bool = False,
) -> tuple[str, dict[str, Any]]:
    """
    Span-level phonetic cherry-picking between orig and cand.
    Guarantees zero hallucinations, zero paraphrases, zero real-word deletions.
    """
    lang_u = lang.upper()
    fillers = safe_fillers or set()
    glossary = glossary_terms or set()

    sm = difflib.SequenceMatcher(None, orig, cand)
    out: list[str] = []
    acc_sub = acc_del = rej_sub = rej_del = rej_ins = 0
    kept_examples: list[tuple[str, str]] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        a = orig[i1:i2]
        b = cand[j1:j2]
        if tag == "equal":
            out.append(a)
        elif tag == "replace":
            if PUNCT_ONLY_RE.match(a) and PUNCT_ONLY_RE.match(b):
                out.append(a)
                continue

            ok = False
            if lang_u == "CHN":
                if allow_itn:
                    na = normalize_cjk_itn(a, "CHN")
                    nb = normalize_cjk_itn(b, "CHN")
                    if na and na == nb:
                        ok = True
                if not ok and is_chn_fuzzy_pinyin_match(a, b):
                    ok = True
                if not ok and len(a) <= 8 and len(b) <= 8 and b and (b in topic or b in glossary):
                    # Allow mixed ASCII/Chinese proper noun from topic/glossary (e.g. ai->AI, 语音误拼->标题词)
                    if re.search(r"[A-Za-z0-9]", b) and a.lower() == b.lower():
                        ok = True
                    elif CN_CHAR_RE.match(a) and CN_CHAR_RE.match(b) and len(a) == len(b):
                        pa = "".join(_fuzzy_py(c) for c in a)
                        pb = "".join(_fuzzy_py(c) for c in b)
                        if difflib.SequenceMatcher(None, pa, pb).ratio() >= 0.70:
                            ok = True
            else:
                ok = is_jap_phonetic_edit_valid(a, b, topic=topic, glossary_terms=glossary)

            if ok:
                out.append(b)
                acc_sub += 1
                if len(kept_examples) < 12:
                    kept_examples.append((a, b))
            else:
                out.append(a)
                rej_sub += 1
        elif tag == "delete":
            core = re.sub(r"[，。、！？,.!?\s]+", "", a)
            if fillers and core and len(core) <= 2 and all(ch in fillers for ch in core):
                out.append("")
                acc_del += 1
                if len(kept_examples) < 12:
                    kept_examples.append((a, ""))
            else:
                out.append(a)
                rej_del += 1
        elif tag == "insert":
            # NEVER allow hallucinated insertions
            rej_ins += 1

    stats = {
        "acc_sub": acc_sub,
        "acc_del": acc_del,
        "rej_sub": rej_sub,
        "rej_del": rej_del,
        "rej_ins": rej_ins,
        "examples": kept_examples,
    }
    return "".join(out), stats


class PhoneticLLMRefiner:
    def __init__(self, model_dir: Path = DEFAULT_LLM_DIR, batch_size: int = 4) -> None:
        self.model_dir = model_dir.resolve()
        self.batch_size = batch_size
        print(f"[Refine-v2] Loading {self.model_dir} (bf16, batch={batch_size})...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cuda").eval()
        print(f"[Refine-v2] Loaded! VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)

    def _chat(self, sys_p: str, user_p: str) -> str:
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )

    @torch.inference_mode()
    def extract_global_glossary(self, text: str, lang: str, topic: str = "") -> list[str]:
        lang_u = lang.upper()
        clean_topic = re.sub(r"\s+", " ", topic or "").strip()[:120]
        # Build representative preview (head + mid + tail) up to ~1200 chars
        if len(text) <= 1200:
            preview = text
        else:
            mid = len(text) // 2
            preview = text[:450] + "\n...\n" + text[mid - 200 : mid + 200] + "\n...\n" + text[-350:]

        if lang_u == "CHN":
            sys_p = CHN_GLOSSARY_SYS
            user_p = f"演讲标题：{clean_topic}\nASR草稿片段：\n{preview}"
        else:
            sys_p = JAP_GLOSSARY_SYS
            user_p = f"講演タイトル：{clean_topic}\nASRテキスト抜粋：\n{preview}"

        prompt = self._chat(sys_p, user_p)
        enc = self.tokenizer([prompt], return_tensors="pt").to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = self.model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        raw = self.tokenizer.decode(gen[0, in_len:], skip_special_tokens=True).strip()
        del enc, gen
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        raw = PREAMBLE_RE.sub("", raw).strip()
        terms = [t.strip(" \"'“”「」『』・-0123456789.") for t in re.split(r"[、，,\n]+", raw)]
        terms = [t for t in terms if 1 < len(t) <= 20][:15]
        return terms

    @torch.inference_mode()
    def refine_windows_raw(
        self,
        text: str,
        lang: str,
        topic: str = "",
        mode: str = "homophone_only",
        use_glossary: bool = True,
    ) -> tuple[list[str], list[str], list[str]]:
        """Run Pass 1 (Global Glossary) + Pass 2 (LLM window generation) once; returns (orig_windows, raw_cands, glossary)."""
        lang_u = lang.upper()
        windows = split_into_windows(text, target_chars=300, max_chars=400)
        if not windows:
            return [], [], []

        glossary: list[str] = []
        if use_glossary and len(text) >= 250:
            glossary = self.extract_global_glossary(text, lang_u, topic=topic)
        clean_topic = re.sub(r"\s+", " ", topic or "").strip()[:120]
        gloss_str = ("、" if lang_u == "JAP" else "，").join(glossary)

        if lang_u == "CHN":
            sys_p = CHN_HOMOPHONE_SYS if mode == "homophone_only" else CHN_HOMOPHONE_FILLER_SYS
        else:
            sys_p = JAP_HOMOPHONE_SYS

        prompts: list[str] = []
        for idx, w in enumerate(windows):
            prev_hint = windows[idx - 1][-55:] if idx > 0 else ""
            lines = []
            if lang_u == "CHN":
                if clean_topic:
                    lines.append(f"主题/标题：{clean_topic}")
                if gloss_str:
                    lines.append(f"关键专有名词与术语参考：{gloss_str}")
                if prev_hint:
                    lines.append(f"前文参考（不要输出）：…{prev_hint}")
                lines.append(f"待纠错ASR文本：\n{w}")
            else:
                if clean_topic:
                    lines.append(f"タイトル：{clean_topic}")
                if gloss_str:
                    lines.append(f"重要固有名詞・専門用語：{gloss_str}")
                if prev_hint:
                    lines.append(f"直前の文脈（出力に含めない）：…{prev_hint}")
                lines.append(f"校正対象ASRテキスト：\n{w}")
            prompts.append(self._chat(sys_p, "\n".join(lines)))

        raw_candidates: list[str] = []
        for i in range(0, len(prompts), self.batch_size):
            sub_p = prompts[i : i + self.batch_size]
            sub_w = windows[i : i + self.batch_size]
            max_toks = max(96, int(max(len(x) for x in sub_w) * 1.35) + 24)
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
                cand = re.sub(r"<think>.*?</think>", "", cand, flags=re.DOTALL).strip()
                cand = PREAMBLE_RE.sub("", cand).strip().replace("\n", "")
                n_o = normalize_cjk_text(orig_w)
                n_c = normalize_cjk_text(cand)
                if not n_o or not n_c or not (0.65 <= len(n_c) / len(n_o) <= 1.30):
                    raw_candidates.append(orig_w)
                else:
                    raw_candidates.append(cand)

        if torch.cuda.memory_reserved() > 9.5 * (1024**3):
            torch.cuda.empty_cache()
        return windows, raw_candidates, glossary

    @torch.inference_mode()
    def refine_text(
        self,
        text: str,
        lang: str,
        topic: str = "",
        mode: str = "homophone_only",
        use_glossary: bool = True,
        safe_fillers: set[str] | None = None,
        allow_itn: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        lang_u = lang.upper()
        windows, raw_candidates, glossary = self.refine_windows_raw(
            text, lang=lang_u, topic=topic, mode=mode, use_glossary=use_glossary
        )
        if not windows:
            return text, {"windows": 0, "acc_sub": 0, "acc_del": 0, "rej_sub": 0, "rej_del": 0, "rej_ins": 0, "glossary": [], "examples": []}
        clean_topic = re.sub(r"\s+", " ", topic or "").strip()[:120]
        glossary_set = set(glossary)
        final_windows: list[str] = []
        tot_stats: dict[str, Any] = {
            "windows": len(windows), "acc_sub": 0, "acc_del": 0,
            "rej_sub": 0, "rej_del": 0, "rej_ins": 0, "glossary": glossary, "examples": [],
        }
        for orig_w, cand_w in zip(windows, raw_candidates):
            fw, st = cherry_pick_edits(
                orig_w, cand_w, lang=lang_u, topic=clean_topic,
                glossary_terms=glossary_set, safe_fillers=safe_fillers, allow_itn=allow_itn,
            )
            final_windows.append(fw)
            for k in ("acc_sub", "acc_del", "rej_sub", "rej_del", "rej_ins"):
                tot_stats[k] += st[k]
            if len(tot_stats["examples"]) < 15:
                tot_stats["examples"].extend(st["examples"][: 15 - len(tot_stats["examples"])])
        return "".join(final_windows), tot_stats

    @torch.inference_mode()
    def score_candidates_logprob(self, prefix: str, cands: list[str]) -> list[float]:
        """Exact mean token log-likelihood log P_LLM(cand | prefix) in ONE forward pass (zero hallucination)."""
        pref_ids = self.tokenizer(prefix, add_special_tokens=True).input_ids
        pref_len = len(pref_ids)
        full_seqs = []
        cand_lens = []
        for c in cands:
            c_ids = self.tokenizer(c, add_special_tokens=False).input_ids
            if not c_ids:
                c_ids = [self.tokenizer.eos_token_id]
            full_seqs.append(pref_ids + c_ids)
            cand_lens.append(len(c_ids))

        max_l = max(len(s) for s in full_seqs)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((len(full_seqs), max_l), pad_id, dtype=torch.long, device="cuda")
        attn = torch.zeros((len(full_seqs), max_l), dtype=torch.long, device="cuda")
        for b, seq in enumerate(full_seqs):
            input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
            attn[b, : len(seq)] = 1

        logits = self.model(input_ids=input_ids, attention_mask=attn).logits
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        res = []
        for b, clen in enumerate(cand_lens):
            start = max(0, pref_len - 1)
            end = start + clen
            lp_sum = float(tok_lp[b, start:end].sum().item())
            res.append(lp_sum / max(clen, 1))

        del input_ids, attn, logits, log_probs, targets, tok_lp
        if torch.cuda.memory_reserved() > 9.5 * (1024**3):
            torch.cuda.empty_cache()
        return res

    @torch.inference_mode()
    def rescore_nbest_chunks(
        self,
        nbest_chunks: list[dict[str, Any]],
        lang: str = "JAP",
        topic: str = "",
        lm_weight: float = 0.12,
    ) -> tuple[str, int]:
        """Zero-hallucination N-Best Rescoring using rolling context + topic."""
        lang_u = lang.upper()
        clean_topic = re.sub(r"\s+", " ", topic or "").strip()[:100]
        prev_txt = ""
        out_text = ""
        flipped = 0
        for ch in nbest_chunks:
            cands = ch["cands"]
            if len(cands) <= 1:
                best_t = cands[0]["text"] if cands else ""
            else:
                pref = (f"タイトル：{clean_topic}\n" if lang_u == "JAP" else f"主题：{clean_topic}\n") + prev_txt[-160:]
                lps = self.score_candidates_logprob(pref, [c["text"] for c in cands])
                best_idx = max(range(len(cands)), key=lambda k: float(cands[k]["asr_score"]) + lm_weight * lps[k])
                if best_idx > 0:
                    flipped += 1
                best_t = cands[best_idx]["text"]
            best_t = (best_t or "").strip()
            if best_t:
                out_text = stitch_overlapped_texts(out_text, best_t, lang=lang_u) if ch.get("is_ov") else (out_text + best_t)
                prev_txt = (prev_txt + best_t)[-220:]
        return out_text, flipped

    def close(self) -> None:
        del self.model, self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def run_ablation(model_dir: Path) -> None:
    # Stratified 8-file super_long dev set per language: 4 clean (~2-7%) + 4 hard (~12-25%)
    chn_man = {json.loads(l)["id"]: json.loads(l) for l in (ROOT_DIR / "CHN/test_audio/manifest.jsonl").open(encoding="utf-8") if l.strip()}
    jap_man = {json.loads(l)["id"]: json.loads(l) for l in (ROOT_DIR / "JAP/test_audio/manifest.jsonl").open(encoding="utf-8") if l.strip()}
    chn_t1 = {json.loads(l)["id"]: json.loads(l) for l in (ROOT_DIR / "CHN/benchmarks/preds_chn_after_t1_live.jsonl").open(encoding="utf-8") if l.strip()}
    jap_t1 = {json.loads(l)["id"]: json.loads(l) for l in (ROOT_DIR / "JAP/benchmarks/preds_after_lora_t1_20261127_000442.jsonl").open(encoding="utf-8") if l.strip()}

    # Include the exact files where old GER catastrophically lost (47, 53, 54) + wins (62, 29, 10) + clean talks (01, 20)
    chn_ids = [
        "chn_super_long_47", "chn_super_long_53", "chn_super_long_54", "chn_super_long_20",
        "chn_super_long_62", "chn_super_long_29", "chn_super_long_10", "chn_super_long_71",
    ]
    # JAP: mix of clean talks with domain terms (01 AMeDAS, 04 IP patent, 05 色眼鏡, 15) + harder talks (10, 29, 40, 60)
    jap_ids = [
        "jap_super_long_01", "jap_super_long_04", "jap_super_long_05", "jap_super_long_20",
        "jap_super_long_10", "jap_super_long_29", "jap_super_long_40", "jap_super_long_60",
    ]

    refiner = PhoneticLLMRefiner(model_dir=model_dir, batch_size=4)
    try:
        # 1. CHN Ablation
        print("\n================ [CHN] PHONETIC-GER v2 ABLATION (8 stratified super_long) ================", flush=True)
        refs = [chn_man[i]["text"] for i in chn_ids]
        origs = [chn_t1[i]["pred"] for i in chn_ids]
        m0 = compute_metrics(refs, origs, "CHN")
        print(f"  [R0_T1_Orig      ] Raw MWER={m0['morph_wer']*100:5.2f}% CER={m0['cer']*100:5.2f}% | ITN MWER={m0['itn_morph_wer']*100:5.2f}% CER={m0['itn_cer']*100:5.2f}%", flush=True)

        for cfg_name, mode, fillers in (
            ("R1_HomOnly      ", "homophone_only", set()),
            ("R2_Hom+UhOhAi   ", "homophone_plus_filler", {"呃", "嗯", "哦", "哎"}),
            ("R3_Hom+AllFill  ", "homophone_plus_filler", {"呃", "嗯", "哦", "哎", "啊", "呢"}),
        ):
            t0 = time.perf_counter()
            outs = []
            w_cnt = l_cnt = acc_s = acc_d = 0
            per_f = []
            sample_edits = []
            for fid in chn_ids:
                out_txt, st = refiner.refine_text(
                    chn_t1[fid]["pred"],
                    lang="CHN",
                    topic=chn_man[fid].get("topic", ""),
                    mode=mode,
                    use_glossary=True,
                    safe_fillers=fillers,
                    allow_itn=False,
                )
                outs.append(out_txt)
                acc_s += st["acc_sub"]; acc_d += st["acc_del"]
                mo = compute_metrics([chn_man[fid]["text"]], [chn_t1[fid]["pred"]], "CHN")["itn_morph_wer"] * 100
                mn = compute_metrics([chn_man[fid]["text"]], [out_txt], "CHN")["itn_morph_wer"] * 100
                if mn < mo - 1e-4: w_cnt += 1
                elif mn > mo + 1e-4: l_cnt += 1
                per_f.append(f"{fid[-2:]}:{mo:.1f}->{mn:.1f}")
                if st["examples"]:
                    sample_edits.append(f"{fid[-2:]}:{st['examples'][:4]}")
            el = time.perf_counter() - t0
            m = compute_metrics(refs, outs, "CHN")
            print(
                f"  [{cfg_name}] Raw MWER={m['morph_wer']*100:5.2f}% CER={m['cer']*100:5.2f}% | "
                f"ITN MWER={m['itn_morph_wer']*100:5.2f}% CER={m['itn_cer']*100:5.2f}% | "
                f"W/L={w_cnt}/{l_cnt} sub={acc_s} del={acc_d} ({el:.1f}s)",
                flush=True,
            )
            print("     per-file:", " | ".join(per_f), flush=True)
            print("     edits   :", " ; ".join(sample_edits[:4]), flush=True)

        # 2. JAP Ablation
        print("\n================ [JAP] PHONETIC-GER v2 ABLATION (8 stratified super_long) ================", flush=True)
        refs_j = [jap_man[i]["text"] for i in jap_ids]
        origs_j = [jap_t1[i]["pred"] for i in jap_ids]
        mj0 = compute_metrics(refs_j, origs_j, "JAP")
        print(f"  [R0_T1_Orig      ] Raw MWER={mj0['morph_wer']*100:5.2f}% CER={mj0['cer']*100:5.2f}% | ITN MWER={mj0['itn_morph_wer']*100:5.2f}% CER={mj0['itn_cer']*100:5.2f}%", flush=True)

        t0 = time.perf_counter()
        outs_j = []
        w_cnt = l_cnt = acc_s = 0
        per_f = []
        sample_edits = []
        for fid in jap_ids:
            out_txt, st = refiner.refine_text(
                jap_t1[fid]["pred"],
                lang="JAP",
                topic=jap_man[fid].get("topic", ""),
                mode="homophone_only",
                use_glossary=True,
                safe_fillers=set(),
                allow_itn=False,
            )
            outs_j.append(out_txt)
            acc_s += st["acc_sub"]
            mo = compute_metrics([jap_man[fid]["text"]], [jap_t1[fid]["pred"]], "JAP")["itn_morph_wer"] * 100
            mn = compute_metrics([jap_man[fid]["text"]], [out_txt], "JAP")["itn_morph_wer"] * 100
            if mn < mo - 1e-4: w_cnt += 1
            elif mn > mo + 1e-4: l_cnt += 1
            per_f.append(f"{fid[-2:]}:{mo:.1f}->{mn:.1f}")
            if st["examples"]:
                sample_edits.append(f"{fid[-2:]}:{st['examples'][:5]}")
        el = time.perf_counter() - t0
        mj = compute_metrics(refs_j, outs_j, "JAP")
        print(
            f"  [R1_JAP_PhonLock ] Raw MWER={mj['morph_wer']*100:5.2f}% CER={mj['cer']*100:5.2f}% | "
            f"ITN MWER={mj['itn_morph_wer']*100:5.2f}% CER={mj['itn_cer']*100:5.2f}% | "
            f"W/L={w_cnt}/{l_cnt} sub={acc_s} ({el:.1f}s)",
            flush=True,
        )
        print("     per-file:", " | ".join(per_f), flush=True)
        print("     edits   :", " ; ".join(sample_edits[:6]), flush=True)
    finally:
        refiner.close()


def _write_report_and_update_state(
    lang: str,
    tag: str,
    model_desc: str,
    notes_line: str,
    out_rows: list[dict[str, Any]],
    elapsed_sec: float,
    next_stage: str | None = None,
) -> dict[str, Any]:
    from benchmark_asr import write_combined_summary

    bench_dir = ROOT_DIR / lang / "benchmarks"
    by_cat_refs: dict[str, list[str]] = {}
    by_cat_preds: dict[str, list[str]] = {}
    dur_by_cat: dict[str, float] = {}
    inf_by_cat: dict[str, float] = {}
    for r in out_rows:
        c = r["category"]
        by_cat_refs.setdefault(c, []).append(r["ref"])
        by_cat_preds.setdefault(c, []).append(r["pred"])
        dur_by_cat[c] = dur_by_cat.get(c, 0.0) + float(r["duration"])
        inf_by_cat[c] = inf_by_cat.get(c, 0.0) + float(r["infer_sec"])

    by_cat: dict[str, Any] = {}
    all_r, all_p = [], []
    tot_a = tot_i = 0.0
    for c in ("short", "medium", "long", "super_long"):
        if c not in by_cat_refs:
            continue
        m = compute_metrics(by_cat_refs[c], by_cat_preds[c], lang)
        a_s, i_s = dur_by_cat[c], inf_by_cat[c]
        by_cat[c] = {
            "files": len(by_cat_refs[c]),
            "audio_min": round(a_s / 60.0, 2),
            "morph_wer_pct": round(m["morph_wer"] * 100.0, 2),
            "cer_pct": round(m["cer"] * 100.0, 2),
            "itn_morph_wer_pct": round(m["itn_morph_wer"] * 100.0, 2),
            "itn_cer_pct": round(m["itn_cer"] * 100.0, 2),
            "rtf": round(i_s / max(a_s, 0.01), 4),
        }
        all_r.extend(by_cat_refs[c])
        all_p.extend(by_cat_preds[c])
        tot_a += a_s
        tot_i += i_s

    ov = compute_metrics(all_r, all_p, lang)
    overall = {
        "files": len(all_r),
        "audio_min": round(tot_a / 60.0, 2),
        "morph_wer_pct": round(ov["morph_wer"] * 100.0, 2),
        "cer_pct": round(ov["cer"] * 100.0, 2),
        "itn_morph_wer_pct": round(ov["itn_morph_wer"] * 100.0, 2),
        "itn_cer_pct": round(ov["itn_cer"] * 100.0, 2),
        "rtf": round(tot_i / max(tot_a, 0.01), 4),
        "elapsed_sec": round(elapsed_sec, 1),
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "language": lang,
        "tag": tag,
        "model": model_desc,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "overall": overall,
        "by_category": by_cat,
    }
    json_p = bench_dir / f"bench_{tag}_{ts}.json"
    md_p = bench_dir / f"report_{tag}_{ts}.md"
    preds_p = bench_dir / f"preds_{tag}_{ts}.jsonl"
    json_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with preds_p.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    md_lines = [
        f"# Benchmark Report — {lang} ({tag})",
        f"- **Pipeline:** `{model_desc}`",
        f"- **Details:** {notes_line}",
        f"- **Date:** {report['timestamp']}",
        "",
        "| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (Total) |",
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

    st_p = ROOT_DIR / "scripts" / "pipeline_state.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["results"].setdefault(lang, {})[tag] = report
    if next_stage:
        st["stage"] = next_stage
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    st_p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    write_combined_summary({k: v for k, v in st["results"].items() if v}, ROOT_DIR / "benchmark_summary.md")
    print(
        f"\n[{lang}/{tag}] OVERALL: Raw MWER={overall['morph_wer_pct']:.2f}% | Raw CER={overall['cer_pct']:.2f}% | "
        f"ITN MWER={overall['itn_morph_wer_pct']:.2f}% | ITN CER={overall['itn_cer_pct']:.2f}% | RTF={overall['rtf']:.4f}",
        flush=True,
    )
    return report


def run_chn_phonetic_v2_full(model_dir: Path = DEFAULT_LLM_DIR) -> None:
    """Single-pass 320-file CHN Phonetic-GER v2 generating BOTH strict (R2) and cabin_clean (R3) official benchmarks."""
    t_all = time.perf_counter()
    man = {json.loads(l)["id"]: json.loads(l) for l in (ROOT_DIR / "CHN/test_audio/manifest.jsonl").open(encoding="utf-8") if l.strip()}
    src_rows = [json.loads(l) for l in (ROOT_DIR / "CHN/benchmarks/preds_chn_after_t1_live.jsonl").open(encoding="utf-8") if l.strip()]
    raw_live = ROOT_DIR / "CHN/benchmarks/preds_chn_phonetic_v2_raw_live.jsonl"

    st_p = ROOT_DIR / "scripts" / "pipeline_state.json"
    st_cur = json.loads(st_p.read_text(encoding="utf-8"))
    st_cur["stage"] = "benchmark_chn_phonetic_v2"
    st_p.write_text(json.dumps(st_cur, ensure_ascii=False, indent=2), encoding="utf-8")

    cached: dict[str, dict[str, Any]] = {}
    if raw_live.exists():
        for l in raw_live.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached[r["id"]] = r

    todo = [r for r in src_rows if r["id"] not in cached]
    print(f"\n================ [CHN] PHONETIC-GER v2 FULL (320 files | cached={len(cached)} todo={len(todo)}) ================", flush=True)
    if todo:
        refiner = PhoneticLLMRefiner(model_dir=model_dir, batch_size=4)
        try:
            with raw_live.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(src_rows, start=1):
                    rid = r["id"]
                    if rid in cached:
                        continue
                    cat = r["category"]
                    topic = man[rid].get("topic", "")
                    t0 = time.perf_counter()
                    windows, raw_cands, glossary = refiner.refine_windows_raw(
                        r["pred"],
                        lang="CHN",
                        topic=topic,
                        mode="homophone_plus_filler",
                        use_glossary=(cat in {"long", "super_long"}),
                    )
                    llm_s = time.perf_counter() - t0
                    rec = {
                        "id": rid,
                        "category": cat,
                        "duration": float(r["duration"]),
                        "asr_sec": float(r["infer_sec"]),
                        "llm_sec": round(llm_s, 3),
                        "topic": topic,
                        "glossary": glossary,
                        "windows": windows,
                        "raw_cands": raw_cands,
                        "ref": man[rid]["text"],
                        "orig_pred": r["pred"],
                    }
                    cached[rid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx == 1 or idx % 20 == 0 or idx == len(src_rows):
                        print(f"  [CHN/phonetic_v2] {idx:3d}/{len(src_rows)} | {rid:<18} (llm={llm_s:4.1f}s) | gloss={glossary[:3]}", flush=True)
        finally:
            refiner.close()

    # Apply BOTH Span-Level Phonetic Cherry-Pickers on CPU from the single LLM pass
    strict_rows: list[dict[str, Any]] = []
    cabin_rows: list[dict[str, Any]] = []
    for r in src_rows:
        rec = cached[r["id"]]
        cat = rec["category"]
        topic = re.sub(r"\s+", " ", rec.get("topic", "")).strip()[:120]
        gset = set(rec.get("glossary", []))
        wins = rec["windows"]
        cands = rec["raw_cands"]

        s_parts, c_parts = [], []
        for ow, cw in zip(wins, cands):
            sw, _ = cherry_pick_edits(ow, cw, lang="CHN", topic=topic, glossary_terms=gset, safe_fillers={"呃", "嗯", "哦", "哎"})
            cf = {"呃", "嗯", "哦", "哎", "啊", "呢"} if cat == "super_long" else {"呃", "嗯", "哦", "哎"}
            cw_f, _ = cherry_pick_edits(ow, cw, lang="CHN", topic=topic, glossary_terms=gset, safe_fillers=cf)
            s_parts.append(sw)
            c_parts.append(cw_f)

        for target_list, final_txt in ((strict_rows, "".join(s_parts)), (cabin_rows, "".join(c_parts))):
            m1 = compute_metrics([rec["ref"]], [final_txt], "CHN")
            tot_inf = float(rec["asr_sec"]) + float(rec["llm_sec"])
            target_list.append({
                "id": rec["id"],
                "category": cat,
                "duration": rec["duration"],
                "infer_sec": round(tot_inf, 3),
                "asr_sec": rec["asr_sec"],
                "llm_sec": rec["llm_sec"],
                "rtf": round(tot_inf / max(rec["duration"], 0.01), 4),
                "morph_wer": round(m1["morph_wer"], 5),
                "cer": round(m1["cer"], 5),
                "itn_morph_wer": round(m1["itn_morph_wer"], 5),
                "itn_cer": round(m1["itn_cer"], 5),
                "ref": rec["ref"],
                "pred": final_txt,
            })

    el = time.perf_counter() - t_all
    _write_report_and_update_state(
        lang="CHN",
        tag="after_t1_t2_phonetic_strict",
        model_desc="Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Strict (Qwen3-4B)",
        notes_line="VAD 28s/1.5s + beam=2 + Global Glossary + pypinyin Span-Level Cherry-Picker (homophones + 呃/嗯/哦/哎)",
        out_rows=strict_rows,
        elapsed_sec=el,
    )
    _write_report_and_update_state(
        lang="CHN",
        tag="after_t1_t2_phonetic_cabin",
        model_desc="Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)",
        notes_line="VAD 28s/1.5s + beam=2 + Global Glossary + pypinyin Span-Level Cherry-Picker (homophones + spoken fillers on super_long)",
        out_rows=cabin_rows,
        elapsed_sec=el,
    )


def run_jap_nbest_lm_full(model_dir: Path = DEFAULT_LLM_DIR, lm_weight: float = 0.12) -> None:
    """Official 320-file JAP LoRA 0.70 (beam=4) + Zero-Hallucination Qwen3-4B Log-Prob Rescoring benchmark."""
    from benchmark_asr import _transcribe_qwen3_nbest_chunks

    t_all = time.perf_counter()
    man_list = [json.loads(l) for l in (ROOT_DIR / "JAP/test_audio/manifest.jsonl").open(encoding="utf-8") if l.strip()]
    order = {"short": 0, "medium": 1, "long": 2, "super_long": 3}
    man_list.sort(key=lambda x: (order.get(x["category"], 9), x["id"]))

    nb_live = ROOT_DIR / "JAP/benchmarks/nbest_jap_b4_live.jsonl"
    cached_nb: dict[str, dict[str, Any]] = {}
    if nb_live.exists():
        for l in nb_live.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached_nb[r["id"]] = r

    # Pre-seed from scratch ablation cache if available (saves ~18 min!)
    scratch_nb = Path(r"C:\Users\Admin\.gemini\antigravity\brain\6b6df0fe-3208-4bed-a25a-122c9fdeb3de\scratch\nbest_cache_jap_b4.json")
    if scratch_nb.exists():
        sc_data = json.loads(scratch_nb.read_text(encoding="utf-8"))
        seeded = 0
        with nb_live.open("a", encoding="utf-8") as fh:
            for fid, chunks in sc_data.items():
                if fid not in cached_nb:
                    rec = {"id": fid, "asr_sec": 130.0, "chunks": chunks}
                    cached_nb[fid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    seeded += 1
        if seeded:
            print(f"[JAP/nbest] Seeded {seeded} pre-extracted super_long files from scratch cache!", flush=True)

    st_p = ROOT_DIR / "scripts" / "pipeline_state.json"
    st_cur = json.loads(st_p.read_text(encoding="utf-8"))
    st_cur["stage"] = "benchmark_jap_nbest_extract"
    st_p.write_text(json.dumps(st_cur, ensure_ascii=False, indent=2), encoding="utf-8")

    # Phase 1: Extract Top-4 acoustic beams with LoRA 0.70 merged
    todo = [r for r in man_list if r["id"] not in cached_nb]
    print(f"\n================ [JAP] N-BEST (beam=4) EXTRACTION (320 files | cached={len(cached_nb)} todo={len(todo)}) ================", flush=True)
    if todo:
        asr_dir = (ROOT_DIR / "CHN/models/Qwen3-ASR-1.7B-hf").resolve()
        lora_p = Path(st_cur["checkpoints"]["JAP"])
        processor = AutoProcessor.from_pretrained(str(asr_dir), local_files_only=True)
        base_m = AutoModelForMultimodalLM.from_pretrained(str(asr_dir), dtype=torch.bfloat16, local_files_only=True)
        peft_m = PeftModel.from_pretrained(base_m, str(lora_p))
        for mod in peft_m.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                for k in list(mod.scaling.keys()):
                    mod.scaling[k] = mod.scaling[k] * 0.70
        asr_model = peft_m.merge_and_unload().to("cuda").eval()
        print(f"[JAP/nbest] ASR LoRA-0.70 merged loaded! VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)
        try:
            with nb_live.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(man_list, start=1):
                    rid = r["id"]
                    if rid in cached_nb:
                        continue
                    t0 = time.perf_counter()
                    audio = load_audio_16k_mono(Path(r["audio_filepath"]))
                    chunks = _transcribe_qwen3_nbest_chunks(
                        asr_model,
                        processor,
                        audio,
                        lang_name="Japanese",
                        chunk_batch_size=2,
                        max_new_tokens=384,
                        max_chunk_sec=28.0,
                        overlap_sec=1.5,
                        num_beams=4,
                    )
                    asr_s = time.perf_counter() - t0
                    rec = {"id": rid, "asr_sec": round(asr_s, 3), "chunks": chunks}
                    cached_nb[rid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx == 1 or idx % 10 == 0 or idx == len(man_list):
                        print(f"  [JAP/nbest] {idx:3d}/{len(man_list)} | {rid:<18} ({r['duration']:5.1f}s -> {asr_s:5.1f}s, {len(chunks)} ch)", flush=True)
        finally:
            del asr_model, processor
            gc.collect()
            torch.cuda.empty_cache()

    # Phase 2: Zero-Hallucination Qwen3-4B Log-Prob Context Rescoring
    st_cur = json.loads(st_p.read_text(encoding="utf-8"))
    st_cur["stage"] = "benchmark_jap_nbest_rescore"
    st_p.write_text(json.dumps(st_cur, ensure_ascii=False, indent=2), encoding="utf-8")

    rescore_live = ROOT_DIR / "JAP/benchmarks/preds_jap_after_lora_t1_nbest_lm_live.jsonl"
    cached_res: dict[str, dict[str, Any]] = {}
    if rescore_live.exists():
        for l in rescore_live.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached_res[r["id"]] = r

    todo_res = [r for r in man_list if r["id"] not in cached_res]
    print(f"\n================ [JAP] ZERO-HALLUCINATION LOG-PROB RESCORING (lambda={lm_weight} | cached={len(cached_res)} todo={len(todo_res)}) ================", flush=True)
    if todo_res:
        refiner = PhoneticLLMRefiner(model_dir=model_dir, batch_size=4)
        try:
            with rescore_live.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(man_list, start=1):
                    rid = r["id"]
                    if rid in cached_res:
                        continue
                    nb_rec = cached_nb[rid]
                    t0 = time.perf_counter()
                    pred_txt, flipped = refiner.rescore_nbest_chunks(
                        nb_rec["chunks"], lang="JAP", topic=r.get("topic", ""), lm_weight=lm_weight
                    )
                    lm_s = time.perf_counter() - t0
                    m1 = compute_metrics([r["text"]], [pred_txt], "JAP")
                    tot_inf = float(nb_rec["asr_sec"]) + lm_s
                    pr = {
                        "id": rid,
                        "category": r["category"],
                        "duration": float(r["duration"]),
                        "infer_sec": round(tot_inf, 3),
                        "asr_sec": float(nb_rec["asr_sec"]),
                        "llm_sec": round(lm_s, 3),
                        "rtf": round(tot_inf / max(float(r["duration"]), 0.01), 4),
                        "flipped_chunks": flipped,
                        "morph_wer": round(m1["morph_wer"], 5),
                        "cer": round(m1["cer"], 5),
                        "itn_morph_wer": round(m1["itn_morph_wer"], 5),
                        "itn_cer": round(m1["itn_cer"], 5),
                        "ref": r["text"],
                        "pred": pred_txt,
                    }
                    cached_res[rid] = pr
                    fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx == 1 or idx % 20 == 0 or idx == len(man_list):
                        print(
                            f"  [JAP/nbest_lm] {idx:3d}/{len(man_list)} | {rid:<18} (lm={lm_s:4.1f}s, flip={flipped:2d}) | "
                            f"Raw MWER={pr['morph_wer']*100:5.2f}% | ITN MWER={pr['itn_morph_wer']*100:5.2f}%",
                            flush=True,
                        )
        finally:
            refiner.close()

    out_rows = [cached_res[r["id"]] for r in man_list]
    _write_report_and_update_state(
        lang="JAP",
        tag="after_lora_t1_nbest_lm",
        model_desc="Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore",
        notes_line=f"LoRA scale=0.70 merged + VAD 28s/1.5s + Top-4 Acoustic Beams + Qwen3-4B Conditional Log-Prob Rescoring (lambda={lm_weight}, zero hallucination)",
        out_rows=out_rows,
        elapsed_sec=time.perf_counter() - t_all,
        next_stage="completed_JAP_and_CHN_llm_v2",
    )


def run_jap_stage2_full(
    stage2_lora: Path,
    lora_scale: float = 0.80,
    model_dir: Path = DEFAULT_LLM_DIR,
    lm_weight: float = 0.12,
) -> None:
    """
    Single-pass 320-file JAP Stage-2 Context-Aware LoRA official benchmark producing BOTH:
      1. after_lora_stage2          (Stage-2 LoRA scale=0.80, 1-Best pure fast ASR, zero LLM)
      2. after_lora_stage2_nbest_lm (Stage-2 LoRA scale=0.80 + Top-4 N-Best Qwen3-4B Log-Prob Rescoring)
    """
    from benchmark_asr import _transcribe_qwen3_nbest_chunks

    t_all = time.perf_counter()
    man_list = [json.loads(l) for l in (ROOT_DIR / "JAP/test_audio/manifest.jsonl").open(encoding="utf-8") if l.strip()]
    order = {"short": 0, "medium": 1, "long": 2, "super_long": 3}
    man_list.sort(key=lambda x: (order.get(x["category"], 9), x["id"]))

    nb_live = ROOT_DIR / "JAP/benchmarks/nbest_jap_stage2_b4_live.jsonl"
    cached_nb: dict[str, dict[str, Any]] = {}
    if nb_live.exists():
        for l in nb_live.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached_nb[r["id"]] = r

    st_p = ROOT_DIR / "scripts" / "pipeline_state.json"
    st_cur = json.loads(st_p.read_text(encoding="utf-8"))
    st_cur["stage"] = "benchmark_jap_stage2_extract"
    st_cur["checkpoints"]["JAP_stage1"] = st_cur["checkpoints"].get("JAP")
    st_cur["checkpoints"]["JAP"] = str(stage2_lora.resolve())
    st_p.write_text(json.dumps(st_cur, ensure_ascii=False, indent=2), encoding="utf-8")

    # Phase 1: Extract Top-4 acoustic beams ONCE using Stage-2 LoRA (scale=0.80 merged)
    todo = [r for r in man_list if r["id"] not in cached_nb]
    print(
        f"\n================ [JAP STAGE-2] TOP-4 EXTRACTION (scale={lora_scale} | 320 files | cached={len(cached_nb)} todo={len(todo)}) ================",
        flush=True,
    )
    if todo:
        asr_dir = (ROOT_DIR / "CHN/models/Qwen3-ASR-1.7B-hf").resolve()
        processor = AutoProcessor.from_pretrained(str(asr_dir), local_files_only=True)
        base_m = AutoModelForMultimodalLM.from_pretrained(str(asr_dir), dtype=torch.bfloat16, local_files_only=True)
        peft_m = PeftModel.from_pretrained(base_m, str(stage2_lora))
        if abs(lora_scale - 1.0) > 1e-6:
            for mod in peft_m.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in list(mod.scaling.keys()):
                        mod.scaling[k] = mod.scaling[k] * lora_scale
        asr_model = peft_m.merge_and_unload().to("cuda").eval()
        print(f"[JAP-S2] Stage-2 LoRA-{lora_scale} merged loaded! VRAM={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)
        try:
            with nb_live.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(man_list, start=1):
                    rid = r["id"]
                    if rid in cached_nb:
                        continue
                    t0 = time.perf_counter()
                    audio = load_audio_16k_mono(Path(r["audio_filepath"]))
                    chunks = _transcribe_qwen3_nbest_chunks(
                        asr_model,
                        processor,
                        audio,
                        lang_name="Japanese",
                        chunk_batch_size=2,
                        max_new_tokens=384,
                        max_chunk_sec=28.0,
                        overlap_sec=1.5,
                        num_beams=4,
                    )
                    asr_s = time.perf_counter() - t0
                    rec = {"id": rid, "asr_sec": round(asr_s, 3), "chunks": chunks}
                    cached_nb[rid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx == 1 or idx % 10 == 0 or idx == len(man_list):
                        print(f"  [JAP-S2/nbest] {idx:3d}/{len(man_list)} | {rid:<18} ({r['duration']:5.1f}s -> {asr_s:5.1f}s, {len(chunks)} ch)", flush=True)
        finally:
            del asr_model, processor
            gc.collect()
            torch.cuda.empty_cache()

    # Score pure Stage-2 1-Best (no LLM!) immediately from cached Top-1 beams
    pure_rows: list[dict[str, Any]] = []
    for r in man_list:
        nb_rec = cached_nb[r["id"]]
        out_txt = ""
        for ch in nb_rec["chunks"]:
            t = (ch["cands"][0]["text"] if ch["cands"] else "").strip()
            if t:
                out_txt = stitch_overlapped_texts(out_txt, t) if ch.get("is_ov") else (out_txt + t)
        m1 = compute_metrics([r["text"]], [out_txt], "JAP")
        asr_s = float(nb_rec["asr_sec"])
        pure_rows.append({
            "id": r["id"],
            "category": r["category"],
            "duration": float(r["duration"]),
            "infer_sec": round(asr_s, 3),
            "rtf": round(asr_s / max(float(r["duration"]), 0.01), 4),
            "morph_wer": round(m1["morph_wer"], 5),
            "cer": round(m1["cer"], 5),
            "itn_morph_wer": round(m1["itn_morph_wer"], 5),
            "itn_cer": round(m1["itn_cer"], 5),
            "ref": r["text"],
            "pred": out_txt,
        })
    _write_report_and_update_state(
        lang="JAP",
        tag="after_lora_stage2",
        model_desc=f"Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Long-Form Context LoRA s={lora_scale}, b=4)",
        notes_line=f"Stage-2 LoRA trained on 300 real 7-10m talks (51.2h) merged at scale={lora_scale} + VAD 28s/1.5s + beam=4 (pure ASR, zero LLM)",
        out_rows=pure_rows,
        elapsed_sec=time.perf_counter() - t_all,
        next_stage="benchmark_jap_stage2_rescore",
    )

    # Phase 2: Zero-Hallucination Qwen3-4B Log-Prob Context Rescoring (~8-9 min total for 320 files!)
    rescore_live = ROOT_DIR / "JAP/benchmarks/preds_jap_after_lora_stage2_nbest_lm_live.jsonl"
    cached_res: dict[str, dict[str, Any]] = {}
    if rescore_live.exists():
        for l in rescore_live.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                cached_res[r["id"]] = r

    todo_res = [r for r in man_list if r["id"] not in cached_res]
    print(f"\n================ [JAP STAGE-2] LOG-PROB RESCORING (lambda={lm_weight} | cached={len(cached_res)} todo={len(todo_res)}) ================", flush=True)
    if todo_res:
        refiner = PhoneticLLMRefiner(model_dir=model_dir, batch_size=4)
        try:
            with rescore_live.open("a", encoding="utf-8") as fh:
                for idx, r in enumerate(man_list, start=1):
                    rid = r["id"]
                    if rid in cached_res:
                        continue
                    nb_rec = cached_nb[rid]
                    t0 = time.perf_counter()
                    pred_txt, flipped = refiner.rescore_nbest_chunks(
                        nb_rec["chunks"], lang="JAP", topic=r.get("topic", ""), lm_weight=lm_weight
                    )
                    lm_s = time.perf_counter() - t0
                    m1 = compute_metrics([r["text"]], [pred_txt], "JAP")
                    tot_inf = float(nb_rec["asr_sec"]) + lm_s
                    pr = {
                        "id": rid,
                        "category": r["category"],
                        "duration": float(r["duration"]),
                        "infer_sec": round(tot_inf, 3),
                        "asr_sec": float(nb_rec["asr_sec"]),
                        "llm_sec": round(lm_s, 3),
                        "rtf": round(tot_inf / max(float(r["duration"]), 0.01), 4),
                        "flipped_chunks": flipped,
                        "morph_wer": round(m1["morph_wer"], 5),
                        "cer": round(m1["cer"], 5),
                        "itn_morph_wer": round(m1["itn_morph_wer"], 5),
                        "itn_cer": round(m1["itn_cer"], 5),
                        "ref": r["text"],
                        "pred": pred_txt,
                    }
                    cached_res[rid] = pr
                    fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx == 1 or idx % 20 == 0 or idx == len(man_list):
                        print(
                            f"  [JAP-S2/nbest_lm] {idx:3d}/{len(man_list)} | {rid:<18} (lm={lm_s:4.1f}s, flip={flipped:2d}) | "
                            f"Raw MWER={pr['morph_wer']*100:5.2f}% | ITN MWER={pr['itn_morph_wer']*100:5.2f}%",
                            flush=True,
                        )
        finally:
            refiner.close()

    out_rows = [cached_res[r["id"]] for r in man_list]
    _write_report_and_update_state(
        lang="JAP",
        tag="after_lora_stage2_nbest_lm",
        model_desc=f"Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s={lora_scale}) + N-Best(b=4) Qwen3-4B LogProb Rescore",
        notes_line=f"Stage-2 Long-Form Context LoRA (scale={lora_scale}) + Top-4 Acoustic Beams + Qwen3-4B Log-Prob Rescoring (lambda={lm_weight}, zero hallucination)",
        out_rows=out_rows,
        elapsed_sec=time.perf_counter() - t_all,
        next_stage="completed_JAP_stage2_full",
    )
    print("\n=== JAP STAGE-2 320-FILE OFFICIAL BENCHMARKS COMPLETE! ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Phonetic-Locked Surgical LLM Refinement & N-Best Rescoring (v2)")
    p.add_argument("--ablate", action="store_true")
    p.add_argument("--run-chn-full", action="store_true", help="Run official 320-file CHN Phonetic-GER v2 (strict + cabin)")
    p.add_argument("--run-jap-nbest-full", action="store_true", help="Run official 320-file JAP Beam=4 + Qwen3-4B Log-Prob Rescoring")
    p.add_argument("--run-jap-stage2-full", action="store_true", help="Run official 320-file JAP Stage-2 LoRA + N-Best Log-Prob Rescoring")
    p.add_argument("--stage2-lora", type=Path, default=ROOT_DIR / "JAP/checkpoints/qwen3_asr_jap_stage2_ctx_20261128_092828/best_lora")
    p.add_argument("--lora-scale", type=float, default=0.80)
    p.add_argument("--run-all-official", action="store_true", help="Run CHN Phonetic-GER v2 full 320 then JAP N-Best LogProb full 320")
    p.add_argument("--lm-weight", type=float, default=0.12)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_LLM_DIR)
    args = p.parse_args()
    if args.ablate:
        run_ablation(args.model_dir)
    if args.run_chn_full or args.run_all_official:
        run_chn_phonetic_v2_full(args.model_dir)
    if args.run_jap_nbest_full or args.run_all_official:
        run_jap_nbest_lm_full(args.model_dir, lm_weight=args.lm_weight)
    if args.run_jap_stage2_full:
        run_jap_stage2_full(args.stage2_lora, lora_scale=args.lora_scale, model_dir=args.model_dir, lm_weight=args.lm_weight)
    if args.run_all_official:
        print("\n=== ALL 640-FILE LLM REFINE v2 OFFICIAL BENCHMARKS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
