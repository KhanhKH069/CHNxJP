"""
Generate realistic Chinese (CHN) and Japanese (JAP) ASR test audio datasets
for simultaneous interpretation ("dịch cabin") evaluation.

- Outputs 16kHz, 16-bit PCM, mono WAV files into:
    CHN/test_audio/{short,medium,long}/
    JAP/test_audio/{short,medium,long}/
- Saves ground-truth manifests (manifest.jsonl + manifest.csv) in each folder.
- Uses Microsoft Edge Neural TTS (edge-tts) + PyAV (av) for pure-Python MP3->WAV decoding.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import av
import edge_tts
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from chn_dataset_240 import MORE_CHN_SAMPLES
from extra_samples import EXTRA_CHN_SAMPLES, EXTRA_JAP_SAMPLES
from jap_dataset_240 import MORE_JAP_SAMPLES

ROOT_DIR = SCRIPT_DIR.parent
TARGET_SR = 16000

# ---------------------------------------------------------------------------
# Voice preferences (resolved dynamically against edge_tts.list_voices())
# ---------------------------------------------------------------------------
CHN_PREFERRED_VOICES = {
    "female_std": ["zh-CN-XiaoxiaoNeural", "zh-CN-XiaoyiNeural"],
    "male_std": ["zh-CN-YunxiNeural", "zh-CN-YunyangNeural"],
    "male_news": ["zh-CN-YunyangNeural", "zh-CN-YunjianNeural", "zh-CN-YunxiNeural"],
    "female_clear": ["zh-CN-XiaoyiNeural", "zh-CN-XiaoxiaoNeural"],
    "male_firm": ["zh-CN-YunjianNeural", "zh-CN-YunyangNeural"],
    "tw_female": ["zh-TW-HsiaoChenNeural", "zh-CN-XiaoxiaoNeural"],
    "tw_male": ["zh-CN-YunxiNeural", "zh-CN-YunjianNeural"],
    "dialect_ne": ["zh-CN-liaoning-XiaobeiNeural", "zh-CN-XiaoxiaoNeural"],
    "dialect_nw": ["zh-CN-shaanxi-XiaoniNeural", "zh-CN-XiaoyiNeural"],
}

JAP_PREFERRED_VOICES = {
    "female_std": ["ja-JP-NanamiNeural"],
    "male_std": ["ja-JP-KeitaNeural"],
    "female_alt1": ["ja-JP-AoiNeural", "ja-JP-MayuNeural", "ja-JP-ShioriNeural", "ja-JP-NanamiNeural"],
    "male_alt1": ["ja-JP-DaichiNeural", "ja-JP-NaokiNeural", "ja-JP-KeitaNeural"],
    "female_alt2": ["ja-JP-ShioriNeural", "ja-JP-MayuNeural", "ja-JP-NanamiNeural"],
    "male_alt2": ["ja-JP-NaokiNeural", "ja-JP-DaichiNeural", "ja-JP-KeitaNeural"],
}

# Fallback pitch offsets if only 2 Japanese voices are exposed on Edge TTS
JAP_FALLBACK_PITCH = {
    "female_std": "+0Hz",
    "male_std": "+0Hz",
    "female_alt1": "+4Hz",
    "male_alt1": "-4Hz",
    "female_alt2": "-3Hz",
    "male_alt2": "+3Hz",
}


# ---------------------------------------------------------------------------
# 30 Chinese Test Samples (12 short, 10 medium, 8 long)
# ---------------------------------------------------------------------------
CHN_SAMPLES: list[dict[str, Any]] = [
    # --- SHORT (12 files: ~4–12s) ---
    {
        "id": "chn_short_01",
        "category": "short",
        "topic": "conference_opening",
        "turns": [("male_news", "+0%", "各位来宾，上午好，欢迎参加2026年中日人工智能与产业合作峰会。")],
    },
    {
        "id": "chn_short_02",
        "category": "short",
        "topic": "cabin_audio_check",
        "turns": [("female_std", "+0%", "请现场参会人员佩戴好同声传译耳机，中文频道请调至一号频道，日文请调至二号频道。")],
    },
    {
        "id": "chn_short_03",
        "category": "short",
        "topic": "numbers_finance",
        "turns": [("male_std", "+5%", "截至2026年第三季度末，公司实现营业收入38.65亿元，同比增长14.8%。")],
    },
    {
        "id": "chn_short_04",
        "category": "short",
        "topic": "homophones_policy",
        "turns": [("female_clear", "+0%", "我们必须在尊重事实的基础上制定实施细则，切实保障各方合法权利。")],
    },
    {
        "id": "chn_short_05",
        "category": "short",
        "topic": "schedule_change",
        "turns": [("male_firm", "+10%", "请注意，原定于下午两点半开始的半导体供应链圆桌会议将推迟十五分钟举行。")],
    },
    {
        "id": "chn_short_06",
        "category": "short",
        "topic": "taiwan_accent_business",
        "turns": [("tw_female", "+0%", "非常感谢贵公司团队的协助，这份合作备忘录的细节我们明天中午前会回传确认。")],
    },
    {
        "id": "chn_short_07",
        "category": "short",
        "topic": "taiwan_accent_tech",
        "turns": [("tw_male", "+5%", "目前这个语音辨识模型在低延迟串流环境下，已经可以稳定控制在五百毫秒以内。")],
    },
    {
        "id": "chn_short_08",
        "category": "short",
        "topic": "northeast_accent",
        "turns": [("dialect_ne", "+0%", "咱们这套设备昨天刚完成联调测试，现场噪音再大也能把人声抠得清清楚楚。")],
    },
    {
        "id": "chn_short_09",
        "category": "short",
        "topic": "northwest_accent",
        "turns": [("dialect_nw", "+0%", "如果客户对交货周期有更高要求，我们可以从西安和苏州两个仓库同步调货。")],
    },
    {
        "id": "chn_short_10",
        "category": "short",
        "topic": "fast_qa",
        "turns": [("male_std", "+20%", "不好意思打断一下，请问刚才提到的碳排放核算标准是否也适用于海外一级供应商？")],
    },
    {
        "id": "chn_short_11",
        "category": "short",
        "topic": "medical_pharma",
        "turns": [("female_std", "+0%", "第三期临床试验共纳入了1280名患者，结果显示主要疗效终点达到统计学显著差异。")],
    },
    {
        "id": "chn_short_12",
        "category": "short",
        "topic": "logistics_customs",
        "turns": [("male_news", "+5%", "这批精密光学组件预计于十一月二十八日清晨抵达大阪关西国际机场并办理快速清关。")],
    },

    # --- MEDIUM (10 files: ~16–35s) ---
    {
        "id": "chn_medium_01",
        "category": "medium",
        "topic": "ai_asr_architecture",
        "turns": [
            (
                "male_news",
                "+0%",
                "在同声传译系统里，语音识别模块不仅要追求极低的字错率，还要兼顾流式输出的稳定性。如果模型频繁修改已经吐出的前文，下游的翻译引擎就会反复重译，导致译文闪烁甚至逻辑混乱。因此，合理的端点检测和标点预测同样非常关键。",
            )
        ],
    },
    {
        "id": "chn_medium_02",
        "category": "medium",
        "topic": "ev_battery_supply",
        "turns": [
            (
                "female_std",
                "+5%",
                "针对新能源汽车动力电池领域，过去两年固态电池的研发进度明显加快。我们在长三角地区新建的中试线，计划在明年第二季度实现能量密度每公斤四百瓦时的样品下线。接下来，我们将重点与日本材料厂商在电解质稳定性方面展开联合攻关。",
            )
        ],
    },
    {
        "id": "chn_medium_03",
        "category": "medium",
        "topic": "financial_outlook",
        "turns": [
            (
                "male_firm",
                "+0%",
                "从宏观数据来看，尽管全球利率环境依然存在不确定性，但亚洲地区的跨境数字贸易和制造业自动化投资仍保持稳健增长。本财年我们预计资本开支将控制在十二亿到十五亿元之间，同时把研发费用占比提升至营收的百分之九点五。",
            )
        ],
    },
    {
        "id": "chn_medium_04",
        "category": "medium",
        "topic": "manufacturing_qa",
        "turns": [
            (
                "female_clear",
                "+10%",
                "为了满足汽车电子客户对零缺陷管理的严格标准，我们工厂全面导入了视觉检测与实时声学监测系统。一旦产线上某台注塑机的压力曲线偏离设定阈值超过百分之二，系统会在三秒内自动报警并锁定当批次产品，防止不良品流入下道工序。",
            )
        ],
    },
    {
        "id": "chn_medium_05",
        "category": "medium",
        "topic": "fast_tech_pitch",
        "turns": [
            (
                "male_std",
                "+18%",
                "很多客户会问，部署本地化大模型会不会导致硬件成本失控？其实不然。通过量化压缩和专家混合架构，现在一张十六吉显存的专业显卡就足以同时承载中日语语音识别和一个轻量级翻译模型，既保证了会议机密数据不出内网，又能把端到端延迟压在一秒半左右。",
            )
        ],
    },
    {
        "id": "chn_medium_06",
        "category": "medium",
        "topic": "legal_compliance",
        "turns": [
            (
                "female_std",
                "-5%",
                "根据双方签署的保密协议第七条第三款，任何涉及核心算法参数、客户名单以及未公开财务预测的资料，均属于严格受控信息。未经对方书面授权，接收方不得向任何第三方披露，也不得将其用于本次合资项目评估以外的其他商业用途。",
            )
        ],
    },
    {
        "id": "chn_medium_07",
        "category": "medium",
        "topic": "taiwan_semiconductor",
        "turns": [
            (
                "tw_female",
                "+5%",
                "在先进封装测试方面，随着人工智能伺服器对高频宽记忆体的需求不断攀升，产能吃紧的情况预计会持续到明年下半年。我们正在积极评估扩大日本九州厂区的封装产线，并同步加强与当地设备供应商的长期备料合作。",
            )
        ],
    },
    {
        "id": "chn_medium_08",
        "category": "medium",
        "topic": "homophone_stress",
        "turns": [
            (
                "male_news",
                "+5%",
                "本次期中审计发现，其中有三个子项目的预算执行进度明显滞后。项目组必须尽快核实具体情况，区分客观原因和人为疏忽，制定切实可行的整改方案，并在下周五前提交给风控委员会审定，确保年度目标按期达成。",
            )
        ],
    },
    {
        "id": "chn_medium_09",
        "category": "medium",
        "topic": "healthcare_aging",
        "turns": [
            (
                "female_clear",
                "+0%",
                "中日两国都面临人口老龄化加速的共同课题，这也为智慧养老和远程医疗带来了广阔的合作空间。通过将可穿戴生命体征监测终端与居家康复机器人相结合，不仅能显著减轻护理人员的工作负担，还能在老人发生跌倒或心律异常时第一时间通知家属和社区医院。",
            )
        ],
    },
    {
        "id": "chn_medium_10",
        "category": "medium",
        "topic": "northeast_conversational",
        "turns": [
            (
                "dialect_ne",
                "+10%",
                "说实话，前两天跟东京那边的采购负责人开视频会，对方语速特别快，还夹杂了不少行业简称。以前靠人工速记根本跟不上，经常漏掉关键的价格条款。要是咱们这套同传识别工具能把专业词表提前导进去，那开跨国例会可就省心太多了。",
            )
        ],
    },

    # --- LONG (8 files: ~55–120s, multi-paragraph & multi-speaker dialogues) ---
    {
        "id": "chn_long_01",
        "category": "long",
        "topic": "keynote_ai_manufacturing",
        "turns": [
            (
                "male_news",
                "+0%",
                "尊敬的各位嘉宾、女士们、先生们，大家好。今天非常荣幸能够代表我们的研发团队，在这里与各位分享人工智能在高端制造业中的最新落地实践。过去三年里，我们见证了大模型技术从单纯的文本对话，迅速演进到涵盖语音、视觉和工业传感器数据的多模态融合阶段。",
            ),
            (
                "male_news",
                "+5%",
                "具体到工厂车间的日常运营，大家最关心的往往不是模型参数有多庞大，而是系统能不能稳定运行、投资回报周期有多长。以我们在华东地区合作的一家精密齿轮工厂为例，过去每条产线需要六名资深质检员轮班抽检，不仅劳动强度大，而且夜间疲劳容易导致漏检。去年我们部署了端边云协同的智能质检平台后，外观微米级划痕的检出率提升到了百分之九十九点六，单条产线每年节约返工成本超过二百四十万元。",
            ),
            (
                "male_news",
                "+0%",
                "当然，技术落地绝非一帆风顺。在实际推进中，我们遇到最大的瓶颈其实是数据孤岛和跨语言协作问题。很多中日合资企业的设备手册是日文的，现场工程师习惯说中文，而软件报错日志又是英文。为了打通这最后一道沟通壁垒，我们正在构建面向工业现场的实时多语种语音助手，让一线技师直接用母语提问，系统在两秒内就能定位故障原因并给出标准操作指引。谢谢大家！",
            ),
        ],
    },
    {
        "id": "chn_long_02",
        "category": "long",
        "topic": "bilateral_negotiation_dialogue",
        "turns": [
            (
                "female_std",
                "+0%",
                "田中先生，感谢您今天抽出时间参加我们的季度供应链复盘会。首先我想同步一下十月份的交付情况，整体准时交付率达到了百分之九十八点二，但有两批高精度连接器因为台风影响推迟了两天。",
            ),
            (
                "male_std",
                "+5%",
                "明白，谢谢王经理的坦诚说明。其实我们东京总部这边对整体质量还是非常认可的，只是十二月是我们的生产高峰期，如果安全库存低于十天，组装线就会面临停产风险。请问贵司十一月下旬的产能排期还有没有余量？",
            ),
            (
                "female_std",
                "+5%",
                "我们上周已经提前评估过这个风险。目前苏州二厂新投产的两条自动化产线已经通过客户审核，从十一月二十号开始，每周可以额外增加三万五千套的产出。如果您这边能在周五之前确认预测订单，我们可以优先锁定原材料。",
            ),
            (
                "male_std",
                "+0%",
                "太好了，那价格方面呢？近期铜材和特种树脂的国际报价有所波动，贵司明年的年度报价单大概什么时候能提供给我们采购部做预算审批？",
            ),
            (
                "female_std",
                "+0%",
                "考虑到汇率波动和原材料成本，我们财务团队正在做最终测算。原则上，只要年度采购总量保持在八十万套以上，我们可以承诺基础单价维持不变，并在十二月五日之前把正式报价方案和成本明细发送给您。",
            ),
            (
                "male_std",
                "+5%",
                "非常清晰，我会把今天的沟通纪要整理给日本总部。如果没有其他问题，我们下周三上午十点再就技术变更通知单的细节做一次线上确认。",
            ),
        ],
    },
    {
        "id": "chn_long_03",
        "category": "long",
        "topic": "earnings_call_briefing",
        "turns": [
            (
                "male_firm",
                "+5%",
                "各位投资者、分析师朋友们，下午好。下面由我向大家汇报2026年第三季度未经审计的财务业绩。本季度公司实现总营收四十五点八亿元人民币，同比增长百分之十六点四，环比增长百分之七点二。其中，海外业务板块表现尤为亮眼，日本和东南亚市场的订单额合计贡献了总营收的百分之三十二。",
            ),
            (
                "male_firm",
                "+5%",
                "在盈利能力方面，得益于核心自研芯片量产带来的降本效应，本季度综合毛利率由去年同期的百分之三十八点五提升至百分之四十二点一。归属于母公司股东的净利润为六点九亿元，同比增长百分之二十三点八。经营性现金流净额达到八点四亿元，资产负债率进一步下降至百分之三十四，整体财务结构保持非常健康的状态。",
            ),
            (
                "male_firm",
                "+0%",
                "展望第四季度，我们将继续加大在多模态实时交互与低碳数据中心方向的投入。预计第四季度营收将落在四十八亿至五十点五亿元区间。同时，公司董事会已批准一项总额不超过五亿元的股份回购计划，以彰显管理层对长期发展的坚定信心。接下来进入问答环节，欢迎各位分析师提问。",
            ),
        ],
    },
    {
        "id": "chn_long_04",
        "category": "long",
        "topic": "panel_qa_green_energy",
        "turns": [
            (
                "female_clear",
                "+5%",
                "欢迎回到绿色能源转型分论坛。刚才两位专家分别从光伏储能和氢能储运的角度做了精彩演讲。现在我们收集到了现场观众的两个高频问题，第一个问题想请教林博士：在工业园区推广绿氢替代天然气的过程中，目前最核心的成本卡点在哪里？",
            ),
            (
                "tw_male",
                "+5%",
                "主持人好，这个问题非常切中要害。目前绿氢平准化成本大约在每公斤二十五到三十五元人民币之间，其中超过百分之六十来自上游的绿电电价和电解槽折旧。不过随着西北和沿海地区风光配储项目大规模并网，谷段弃电成本正在快速下降。我们测算，只要电价降到每度一毛五分钱以下，同时电解槽运行寿命突破八万小时，绿氢在钢铁和化工行业的经济性拐点将在2028年前后提前到来。",
            ),
            (
                "female_clear",
                "+5%",
                "非常专业的数据拆解。那么第二个问题跟中日合作直接相关：日本企业在高压储氢罐材料和燃料电池电堆方面积累深厚，而中国在规模化制造和应用场景上优势明显，双方在未来三年最有可能在哪些细分环节实现互补？",
            ),
            (
                "tw_male",
                "+0%",
                "我认为港口重卡物流和分布式热电联产是最具潜力的切入点。日本厂商的碳纤维缠绕工艺和催化剂耐久性处于全球领先水平，如果能与中国庞大的商用车市场及加氢站基建能力结合，不仅能把整车系统成本压低三成以上，还能共同制定东亚区域通用的安全检测与碳足迹互认标准。",
            ),
        ],
    },
    {
        "id": "chn_long_05",
        "category": "long",
        "topic": "cabin_tech_deep_dive_fast",
        "turns": [
            (
                "male_std",
                "+15%",
                "今天我们用两分钟把实时同传系统的核心工程难点一次讲透。很多团队一开始做同声传译，以为只要把开源的语音识别模型接上大语言模型就大功告成了，结果一到真实会议室就彻底翻车。原因主要有四个方面。",
            ),
            (
                "male_std",
                "+18%",
                "第一是断句与语序差异。日语是典型的宾语在前、动词和否定词在最后的语言结构，如果语音识别切分得太碎，翻译模型在没听到句子结尾的肯定还是否定之前，很容易直接翻反了意思。第二是热词和同音词陷阱。会议里经常出现人名、公司缩写、型号代码，哪怕字错率只有百分之三，只要把关键数字或专有名词听错一个字，整段译文的商业价值就大打折扣。",
            ),
            (
                "male_std",
                "+15%",
                "第三是长音频漂移和幻觉。超过一分钟的连续发言如果没有做好静音活动检测和上下文重置，部分序列到序列模型会出现重复输出同一句话的死循环。第四是声学环境干扰，包括麦克风回声、多人抢话、翻纸张和空调底噪。所以我们在工程架构上，必须把前端降噪、流式语音活动检测、专有词库增强以及双通道精修结合起来，才能真正达到商用级同声传译的可用标准。",
            ),
        ],
    },
    {
        "id": "chn_long_06",
        "category": "long",
        "topic": "medical_conference_speech",
        "turns": [
            (
                "female_std",
                "+0%",
                "各位医学界同仁，下午好。今天我报告的题目是“人工智能辅助早期消化道肿瘤内镜筛查的多中心临床研究”。众所周知，胃癌和结直肠癌在东亚地区发病率居高不下，但如果在黏膜层早期阶段就被准确发现，患者的五年生存率可以超过百分之九十。",
            ),
            (
                "female_std",
                "+0%",
                "本次研究联合了北京、上海、东京和大阪共计十六家三甲及大学附属医院，历时二十八个月，收集了超过十二万例高清白光及窄带成像内镜视频。我们训练的实时辅助诊断模型能够在每帧十五毫秒的延迟内，自动框选可疑病灶并提示浸润深度风险等级。",
            ),
            (
                "female_std",
                "+0%",
                "从双盲对照试验的统计结果来看，对于工作经验不足五年的年轻内镜医师，引入该辅助系统后，早期病灶的检出灵敏度从百分之七十六点四显著提升至百分之九十三点二，同时假阳性警报率控制在百分之四以下。下一阶段，我们将与中日两国的药监审批机构紧密沟通，推进跨境临床数据合规互认，力争让这项技术早日惠及基层医疗机构。",
            ),
        ],
    },
    {
        "id": "chn_long_07",
        "category": "long",
        "topic": "noisy_hall_factory_audit",
        "noise_snr_db": 22.0,
        "turns": [
            (
                "male_firm",
                "+5%",
                "各位审核老师，现在我们所在的位置是三号洁净车间的主控走廊，现场设备运行的背景声音稍微有点大，请大家把耳麦音量调高一点。左边这条是今年刚升级的全自动贴片产线，每小时理论产能可以达到八万五千个焊点。",
            ),
            (
                "female_clear",
                "+5%",
                "请问陈厂长，如果贴片机在高速运转过程中出现吸嘴真空度异常或者锡膏印刷偏移，你们的追溯系统能精确记录到哪一个层级？比如能不能反查到具体的料盘批号和操作班次？",
            ),
            (
                "male_firm",
                "+5%",
                "完全可以。每一块电路板在进入回流焊之前都会激光打标唯一的二维码，所有工艺参数、温区曲线、元器件供应商批次以及当班技术员的工号，都会实时写入制造执行系统并保存十年以上。待会儿去中控室，我可以直接调出昨天夜班的完整SPC统计过程控制报表给大家核验。",
            ),
            (
                "female_clear",
                "+0%",
                "好的，这方面做得很扎实。另外待会儿我们也想抽查一下恒温恒湿仓储区的温湿度校准记录，以及静电防护手环每日点检的异常闭环流程。",
            ),
        ],
    },
    {
        "id": "chn_long_08",
        "category": "long",
        "topic": "noisy_conference_closing_multi_accent",
        "noise_snr_db": 24.0,
        "turns": [
            (
                "tw_female",
                "+0%",
                "非常感谢今天一整天参与中日数字经济论坛的所有演讲嘉宾与线上线下的听众朋友。从上午的宏观政策解读，到下午四场围绕人工智能、半导体材料、绿色制造和跨境电商的深度圆桌，我们看到了非常多务实且极具前瞻性的合作提案。",
            ),
            (
                "dialect_ne",
                "+5%",
                "我补充一句啊，这次峰会最让我感触深的是，大家不再只是停留在概念探讨，现场已经有二十多家企业直接敲定了下个月的互访和技术对接日程。会后主办方会把所有公开演讲的速记稿和中日双语摘要打包发到各位注册邮箱里。",
            ),
            (
                "male_news",
                "+0%",
                "是的，最后提醒大家，晚上的交流晚宴将于六点半在三楼宴会厅正式开始，请各位携带胸牌入场。再次感谢同声传译团队以及全体工作人员的辛勤付出，祝各位嘉宾身体健康、合作顺利，我们明年东京再见！",
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# 30 Japanese Test Samples (12 short, 10 medium, 8 long)
# ---------------------------------------------------------------------------
JAP_SAMPLES: list[dict[str, Any]] = [
    # --- SHORT (12 files: ~4–12s) ---
    {
        "id": "jap_short_01",
        "category": "short",
        "topic": "conference_opening",
        "turns": [("female_std", "+0%", "皆様、おはようございます。2026年日中AI産業協力サミットへようこそお越しくださいました。")],
    },
    {
        "id": "jap_short_02",
        "category": "short",
        "topic": "cabin_audio_check",
        "turns": [("male_std", "+0%", "同時通訳レシーバーをご利用の方は、日本語を一番チャンネル、中国語を二番チャンネルに合わせてください。")],
    },
    {
        "id": "jap_short_03",
        "category": "short",
        "topic": "numbers_finance",
        "turns": [("male_std", "+5%", "2026年度第3四半期の売上高は385億円となり、前年同期比で14.6パーセント増加しました。")],
    },
    {
        "id": "jap_short_04",
        "category": "short",
        "topic": "homophones_kanji",
        "turns": [("female_std", "+0%", "科学技術と化学素材の融合により、対象企業の生産効率は対照群より大幅に改善しました。")],
    },
    {
        "id": "jap_short_05",
        "category": "short",
        "topic": "schedule_change",
        "turns": [("female_alt1", "+10%", "ご案内申し上げます。午後2時半からの半導体パネルディスカッションは、15分遅れて開始いたします。")],
    },
    {
        "id": "jap_short_06",
        "category": "short",
        "topic": "polite_keigo",
        "turns": [("male_alt1", "+0%", "本日はお忙しい中、貴重なお時間を頂戴いたしまして、誠にありがとうございます。")],
    },
    {
        "id": "jap_short_07",
        "category": "short",
        "topic": "spoken_fillers",
        "turns": [("female_std", "+5%", "えーと、そうですね、あの、先ほどご説明した納期については来週の火曜日までに最終回答いたします。")],
    },
    {
        "id": "jap_short_08",
        "category": "short",
        "topic": "katakana_tech",
        "turns": [("male_std", "+10%", "オンプレミス環境でリアルタイムストリーミング音声認識を動かすため、量子化とキャッシュ最適化を行いました。")],
    },
    {
        "id": "jap_short_09",
        "category": "short",
        "topic": "fast_interruption",
        "turns": [("male_alt2", "+20%", "すみません、一点だけ確認ですが、今の見積金額には輸送保険と通関手数料も含まれていますでしょうか。")],
    },
    {
        "id": "jap_short_10",
        "category": "short",
        "topic": "medical_clinical",
        "turns": [("female_alt2", "+0%", "第3相臨床試験では1280名の患者様を対象とし、主要評価項目において統計的有意差が確認されました。")],
    },
    {
        "id": "jap_short_11",
        "category": "short",
        "topic": "logistics_port",
        "turns": [("male_std", "+5%", "精密光学部品を搭載した貨物便は、11月28日の早朝に関西国際空港へ到着する予定です。")],
    },
    {
        "id": "jap_short_12",
        "category": "short",
        "topic": "homophones_business",
        "turns": [("female_std", "+5%", "現行システムからの段階的な移行については、関係部署の意向を踏まえた上で最終決定いたします。")],
    },

    # --- MEDIUM (10 files: ~16–35s) ---
    {
        "id": "jap_medium_01",
        "category": "medium",
        "topic": "ai_cabin_asr",
        "turns": [
            (
                "female_std",
                "+0%",
                "同時通訳向けの音声認識エンジンでは、単に文字誤り率を下げるだけでなく、句読点の自然な挿入と出力の安定性が極めて重要です。特に日本語は動詞や否定表現が文末に来るため、発話の区切りが不自然だと、後段の翻訳モデルが全く逆の意味に訳してしまうリスクがあります。",
            )
        ],
    },
    {
        "id": "jap_medium_02",
        "category": "medium",
        "topic": "automotive_ev_battery",
        "turns": [
            (
                "male_std",
                "+5%",
                "次世代電気自動車向け全固体電池の開発におきまして、この二年間で電解質材料の耐久性が飛躍的に向上いたしました。当社では来年後半のパイロットライン稼働を目指しており、中国のバッテリー製造装置メーカー様とも、量産時のコスト削減に向けた共同検証を進めております。",
            )
        ],
    },
    {
        "id": "jap_medium_03",
        "category": "medium",
        "topic": "financial_macro",
        "turns": [
            (
                "male_alt1",
                "+0%",
                "為替相場の変動や原材料価格の高止まりなど、外部環境には依然として不透明感が残っております。しかしながら、アジア圏における製造業の自動化投資およびクラウド需要は底堅く推移しており、通期の営業利益は前回予想を12億円上回る見通しです。",
            )
        ],
    },
    {
        "id": "jap_medium_04",
        "category": "medium",
        "topic": "factory_quality_control",
        "turns": [
            (
                "female_alt1",
                "+10%",
                "車載向け電子部品のゼロディフェクトを実現するため、熊本工場の全ラインに高精細カメラと音響異常検知システムを導入しました。成形機の圧力波形が基準値から2パーセント以上外れた場合、3秒以内に自動停止して該当ロットを隔離する仕組みとなっています。",
            )
        ],
    },
    {
        "id": "jap_medium_05",
        "category": "medium",
        "topic": "fast_startup_pitch",
        "turns": [
            (
                "male_std",
                "+18%",
                "よくお客様から、ローカル環境で高精度な音声認識と翻訳を同時に回すと高額なサーバーが必要になるのでは、というご質問をいただきます。ですが最近の蒸留モデルと量子化技術を組み合わせれば、16ギガバイトのGPU一枚で日中双方向の会議支援システムを十分に稼働させることができます。",
            )
        ],
    },
    {
        "id": "jap_medium_06",
        "category": "medium",
        "topic": "legal_nda",
        "turns": [
            (
                "female_std",
                "-5%",
                "秘密保持契約書第7条第3項に基づき、アルゴリズムの設計情報、顧客リスト、および未公表の財務計画はすべて機密情報に該当いたします。相手方の事前の書面による承諾なく第三者へ開示すること、または本件合弁事業の検討以外の目的で利用することは固く禁じられております。",
            )
        ],
    },
    {
        "id": "jap_medium_07",
        "category": "medium",
        "topic": "semiconductor_packaging",
        "turns": [
            (
                "male_alt2",
                "+5%",
                "生成AIサーバー向けの高帯域幅メモリおよび先端パッケージング工程では、今後一年以上にわたり需給の逼迫が続く見込みです。当社としても九州エリアのクリーンルーム増設を前倒しするとともに、基板材料の調達先を複数化してサプライチェーンの強靭化を図っております。",
            )
        ],
    },
    {
        "id": "jap_medium_08",
        "category": "medium",
        "topic": "conversational_meeting",
        "turns": [
            (
                "female_alt2",
                "+10%",
                "えー、昨日の上海拠点との定例ミーティングなんですけど、かなり専門用語とか略語が飛び交って、議事録を作るのが大変だったんですよね。事前に社内の製品名とか型番を辞書登録しておければ、リアルタイムの字幕精度もぐっと上がると思うので、来週の会議から試してみたいです。",
            )
        ],
    },
    {
        "id": "jap_medium_09",
        "category": "medium",
        "topic": "healthcare_aging_society",
        "turns": [
            (
                "female_std",
                "+0%",
                "少子高齢化が急速に進む日本と中国にとって、デジタルヘルスと介護支援ロボットの普及は共通の重要課題です。バイタルデータを常時計測するウェアラブル端末と遠隔診療プラットフォームを連携させることで、介護現場の負担を軽減しつつ、緊急時の初期対応を大幅に迅速化できます。",
            )
        ],
    },
    {
        "id": "jap_medium_10",
        "category": "medium",
        "topic": "homophones_dense",
        "turns": [
            (
                "male_std",
                "+5%",
                "市立病院と私立大学の共同研究チームは、既存の工業用センサーを応用した新しい検査手法を確立しました。今後は厚生労働省の基準に則って承認手続きを進め、来年度中には国内五十か所以上の医療機関への導入を目指す意向です。",
            )
        ],
    },

    # --- LONG (8 files: ~55–120s, multi-paragraph & multi-speaker dialogues) ---
    {
        "id": "jap_long_01",
        "category": "long",
        "topic": "keynote_smart_factory",
        "turns": [
            (
                "male_std",
                "+0%",
                "ご来場の皆様、改めましてこんにちは。本日はお招きいただき、誠にありがとうございます。私からは、製造現場におけるマルチモーダルAIの実装と、日中拠点間の技術連携について、具体的な事例を交えながらお話しさせていただきます。",
            ),
            (
                "male_std",
                "+5%",
                "ここ数年、生成AIや音声認識の精度は目覚ましい進化を遂げましたが、実際の工場の現場では、モデルの大きさよりも稼働の安定性と投資対効果が厳しく問われます。私たちが昨年、愛知県と蘇州市の協力工場に導入した外観検査システムでは、熟練検査員のノウハウを学習させることで、微細な傷の検出率を99.5パーセントまで引き上げました。その結果、夜間シフトの負担軽減だけでなく、年間およそ4800万円の不良削減効果が生まれています。",
            ),
            (
                "male_std",
                "+0%",
                "一方で、現場のデジタル化を進める中で最も大きな壁となっているのが、言語と暗黙知のギャップです。日本の設備仕様書は日本語で書かれ、現地の保守担当者は中国語で議論し、制御装置のエラーログは英語で出力されます。そこで現在私たちは、現場の雑音環境下でも正確に音声をテキスト化し、専門用語を踏まえて即座に日中双方向へ通訳できるオンプレミス型システムの構築を進めております。ご清聴ありがとうございました。",
            ),
        ],
    },
    {
        "id": "jap_long_02",
        "category": "long",
        "topic": "bilateral_meeting_dialogue",
        "turns": [
            (
                "male_std",
                "+0%",
                "王マネージャー、本日は四半期のサプライチェーンレビューにご参加いただきありがとうございます。まずは10月の納入実績から確認させていただきたいのですが、全体の納期遵守率は98.2パーセントと非常に優秀でした。ただ、台風の影響で2ロットほど二日間の遅延が発生しましたね。",
            ),
            (
                "female_std",
                "+5%",
                "はい、田中様、その節はご心配をおかけして申し訳ございませんでした。遅延が発生した高精度コネクタにつきましては、すでに代替の航空便ルートを確保しておりまして、今後の緊急時には24時間以内に切り替えられる体制を整えております。",
            ),
            (
                "male_std",
                "+5%",
                "承知しました。実は12月が当社の年間で最も生産が集中する繁忙期にあたりまして、安全在庫が10日分を切ると組み立てラインに影響が出てしまいます。11月下旬から12月中旬にかけて、蘇州第2工場の生産枠にまだ余裕はございますでしょうか。",
            ),
            (
                "female_std",
                "+0%",
                "ご安心ください。先週、自動化ライン2本の量産認定が完了いたしましたので、11月20日からは週あたり3万5千セットの増産が可能です。今週金曜日までに内示数量をいただければ、当社側で優先的に部材を手配いたします。",
            ),
            (
                "male_std",
                "+0%",
                "それは大変心強いですね。あわせて価格面についても伺いたいのですが、銅や特殊樹脂の市況が動いている中で、来年度の年間見積もりはいつ頃ご提示いただけそうでしょうか。",
            ),
            (
                "female_std",
                "+5%",
                "現在、為替前提と歩留まり改善分を織り込んで最終試算を行っております。年間発注量が80万セット以上であれば現行単価を据え置く方向で調整しており、12月5日までに正式な見積書とコスト明細をお送りいたします。",
            ),
        ],
    },
    {
        "id": "jap_long_03",
        "category": "long",
        "topic": "earnings_briefing",
        "turns": [
            (
                "female_std",
                "+0%",
                "投資家の皆様、アナリストの皆様、本日は2026年度第3四半期決算説明会にご参加いただき、厚く御礼申し上げます。まず全体の業績ハイライトをご説明いたします。当第3四半期の連結売上高は458億円となり、前年同期比で16.4パーセントの増収を達成いたしました。特に中国および東南アジア向けの産業用ロボットと制御ソフトウェアの販売が好調に推移しております。",
            ),
            (
                "female_std",
                "+5%",
                "利益面につきましては、内製化を進めてきた次世代エッジプロセッサの量産効果により、売上総利益率が前年同期の38.5パーセントから42.1パーセントへと3.6ポイント改善いたしました。これにより、営業利益は69億円、親会社株主に帰属する四半期純利益は51億円と、いずれも過去最高を更新しております。自己資本比率も66パーセントと、引き続き強固な財務基盤を維持しております。",
            ),
            (
                "female_std",
                "+0%",
                "通期の業績予想につきましては、第4四半期に想定される研究開発投資の増加を踏まえつつも、売上高1850億円、営業利益270億円へと上方修正いたしました。また、株主還元のさらなる充実を図るため、上限50億円の自己株式取得も本日決議しております。それでは、これより質疑応答に移らせていただきます。",
            ),
        ],
    },
    {
        "id": "jap_long_04",
        "category": "long",
        "topic": "panel_qa_green_energy",
        "turns": [
            (
                "female_alt1",
                "+5%",
                "グリーンエネルギー転換セッションの質疑応答に参ります。会場から多く寄せられたご質問を二点ピックアップいたしました。まず一点目、佐藤教授に伺います。工業団地で天然ガスからグリーン水素への切り替えを進めるにあたり、現時点で最も大きなコスト要因は何でしょうか。",
            ),
            (
                "male_alt1",
                "+5%",
                "はい、非常に本質的なご質問ありがとうございます。現在、グリーン水素の製造コストの6割以上を占めているのが、再生可能エネルギーの電力単価と水電解装置の設備償却費です。ただ、洋上風力や大型蓄電池の導入拡大に伴い、余剰電力の活用コストは着実に下がっています。電力単価が1キロワット時あたり3円台まで下がり、装置の稼働寿命が8万時間を超えれば、2028年前後には鉄鋼や化学分野でも十分な経済合理性が見えてくると試算しています。",
            ),
            (
                "female_alt1",
                "+5%",
                "明快なご解説ありがとうございます。二点目は日中連携に関するご質問です。日本の高圧水素タンク材料や燃料電池スタックの技術と、中国の量産力や大規模な商用車市場を組み合わせる上で、どの領域が最も早く成果を出せるでしょうか。",
            ),
            (
                "male_alt1",
                "+0%",
                "私は港湾エリアの大型トラック物流と、工場向けの分散型コージェネレーションシステムが最有力だと考えています。日本の炭素繊維複合材や触媒の耐久技術と、中国のインフラ整備スピードが噛み合えば、システム全体のコストを3割以上引き下げられるだけでなく、東アジア共通の安全規格やカーボンフットプリント認証の策定にもつながるはずです。",
            ),
        ],
    },
    {
        "id": "jap_long_05",
        "category": "long",
        "topic": "cabin_engineering_fast",
        "turns": [
            (
                "male_std",
                "+15%",
                "ここからは、実務で使える同時通訳システムを設計する際の技術的な落とし穴を四つに絞って解説します。多くのプロトタイプは、既存の音声認識モデルと大規模言語モデルを単純につないだだけで終わってしまい、実際の国際会議に持ち込むと使い物にならなくなります。",
            ),
            (
                "male_std",
                "+18%",
                "一つ目は語順とチャンク分割の問題です。日本語は文の最後に「しません」や「検討を見送ります」といった結論が来ます。認識側が早まって不自然な位置で文章を確定させてしまうと、翻訳側が誤訳を連発し、聞き手を大きく混乱させます。二つ目は同音異義語と固有名詞です。企業名や製品型番、億や万といった桁の聞き間違いは、たとえ文字誤り率が数パーセントであっても、商談では致命的なトラブルになります。",
            ),
            (
                "male_std",
                "+15%",
                "三つ目は長尺音声におけるハルシネーションです。数分以上の連続発話をそのまま処理すると、一部のエンコーダ・デコーダ型モデルでは同じフレーズを延々と繰り返す現象が起きます。これを防ぐには、高精度な音声区間検出と適切なコンテキスト制御が不可欠です。四つ目は会議室特有の音響ノイズ、つまり残響や複数話者の割り込みです。だからこそ、前処理、ストリーミング制御、専門用語のファインチューニングを一体で設計する必要があります。",
            ),
        ],
    },
    {
        "id": "jap_long_06",
        "category": "long",
        "topic": "medical_symposium",
        "turns": [
            (
                "female_std",
                "+0%",
                "皆様、こんにちは。本日は「AIによる早期消化管腫瘍の内視鏡診断支援に関する国際多施設共同研究」の成果をご報告いたします。胃がんおよび大腸がんは東アジア地域において罹患率が非常に高い疾患ですが、粘膜層の早期段階で発見できれば、5年生存率は90パーセントを超えます。",
            ),
            (
                "female_std",
                "+0%",
                "本研究では、東京、大阪、北京、上海の計16の大学病院および基幹病院が連携し、28か月間にわたり12万症例以上の高精細内視鏡映像を収集いたしました。開発したリアルタイム支援モデルは、1フレームあたり15ミリ秒以内の低遅延で疑わしい病変を検出し、浸潤度のリスク評価を画面上に提示します。",
            ),
            (
                "female_std",
                "+0%",
                "二重盲検比較試験の結果、経験年数5年未満の若手内視鏡医においては、本システムを併用することで早期病変の検出感度が76.4パーセントから93.2パーセントへと大幅に向上し、偽陽性率も4パーセント未満に抑えられました。今後は日中双方の規制当局と協議を重ね、臨床データの適正な国際連携と早期の社会実装を目指してまいります。",
            ),
        ],
    },
    {
        "id": "jap_long_07",
        "category": "long",
        "topic": "noisy_factory_walkthrough",
        "noise_snr_db": 22.0,
        "turns": [
            (
                "male_alt2",
                "+5%",
                "監査チームの皆様、ただいまご案内しているのが第3クリーンルームのメイン通路になります。製造装置の稼働音が少し大きくなっておりますので、インカムの音量を少し上げてお聞きください。左手に見えるのが今年刷新した全自動表面実装ラインで、1時間あたり最大8万5千点の実装能力がございます。",
            ),
            (
                "female_std",
                "+5%",
                "鈴木工場長、一点伺います。高速実装中に吸着ノズルの真空圧異常やはんだ印刷の位置ずれが発生した場合、トレーサビリティシステムではどこまでの粒度で履歴を追跡できますでしょうか。部品リールのロット番号や作業シフトまで即座に特定可能ですか。",
            ),
            (
                "male_alt2",
                "+5%",
                "はい、すべて完全に紐づいております。基板一枚ごとにリフロー炉へ入る直前でレーザー刻印の二次元コードを付与しており、温度プロファイル、部品のサプライヤーロット、さらには担当オペレーターの社員番号まで製造実行システムへリアルタイムに記録し、10年以上保管しております。この後、中央管理室にて昨晩の夜間シフトの統計的工程管理データをご覧に入れます。",
            ),
            (
                "female_std",
                "+0%",
                "大変しっかり管理されていますね。あわせて後ほど、恒温恒湿倉庫のセンサー校正記録と、静電気対策リストストラップの日常点検における異常時対応フローも確認させてください。",
            ),
        ],
    },
    {
        "id": "jap_long_08",
        "category": "long",
        "topic": "noisy_conference_closing",
        "noise_snr_db": 24.0,
        "turns": [
            (
                "female_alt2",
                "+0%",
                "本日の日中デジタル経済フォーラムに朝から最後までご参加いただきましたすべての登壇者の皆様、そして会場ならびにオンラインでご視聴の皆様に、心より御礼申し上げます。午前の政策基調講演から、午後のAI、半導体、グリーン製造、越境ECにわたる四つの分科会まで、極めて実践的で未来志向の議論が交わされました。",
            ),
            (
                "male_std",
                "+5%",
                "えー、私からも一言付け加えさせていただきますと、今回のサミットでは単なる意見交換にとどまらず、すでに20社以上の企業様の間で来月の相互訪問や技術検証の日程が決まっております。なお、公開セッションの書き起こしデータと日中バイリンガル要約につきましては、明日中にご登録のメールアドレスへお送りいたします。",
            ),
            (
                "female_std",
                "+0%",
                "それでは最後に事務連絡です。この後のネットワーキング懇親会は、午後6時半より3階大宴会場にて開催いたしますので、入館証をご着用の上お越しください。長時間にわたり支えてくださった同時通訳チームと運営スタッフの皆様にも改めて感謝申し上げます。また来年、東京でお会いしましょう。",
            ),
        ],
    },
]


def decode_mp3_bytes_to_16k_mono(mp3_bytes: bytes) -> np.ndarray:
    """Decode MP3 bytes to 16kHz mono float32 numpy array using PyAV."""
    container = av.open(io.BytesIO(mp3_bytes), format="mp3")
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=TARGET_SR
    )
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1).astype(np.float32))
    # Flush resampler
    for resampled in resampler.resample(None):
        arr = resampled.to_ndarray()
        chunks.append(arr.reshape(-1).astype(np.float32))
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)


def add_room_noise(audio: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """Add realistic low-frequency-tilted (pink-ish/HVAC) conference room noise."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(audio)).astype(np.float32)
    # Simple 1/f spectral shaping for realistic room/HVAC background hum
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(len(white), d=1.0 / TARGET_SR)
    scale = 1.0 / np.maximum(freqs, 40.0) ** 0.65
    pink = np.fft.irfft(fft * scale, n=len(white)).astype(np.float32)

    sig_power = float(np.mean(audio**2)) + 1e-12
    noise_power = float(np.mean(pink**2)) + 1e-12
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    pink *= math.sqrt(target_noise_power / noise_power)
    mixed = audio + pink
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return mixed


def apply_telephony_bandpass(audio: np.ndarray) -> np.ndarray:
    """Simulate Zoom/Teams/SIP remote cabin audio bandwidth (~250Hz–3800Hz)."""
    if len(audio) < 64:
        return audio
    sos = butter(4, [250.0, 3800.0], btype="bandpass", fs=TARGET_SR, output="sos")
    filtered = sosfiltfilt(sos, audio).astype(np.float32)
    peak = float(np.max(np.abs(filtered)))
    if peak > 1e-6:
        filtered = filtered * (0.88 / peak)
    return filtered


async def _stream_edge_tts(text: str, voice: str, rate: str, pitch: str) -> bytes:
    communicate = edge_tts.Communicate(
        text=text, voice=voice, rate=rate, pitch=pitch
    )
    buf = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.extend(chunk["data"])
    return bytes(buf)


async def synthesize_turn(
    text: str, voice: str, rate: str, pitch: str = "+0Hz", retries: int = 5
) -> np.ndarray:
    """Synthesize a single utterance via edge-tts with strict timeout and fallback."""
    last_err: Exception | None = None
    fallback_voice = "ja-JP-NanamiNeural" if voice.startswith("ja-") else "zh-CN-XiaoxiaoNeural"
    for attempt in range(retries):
        cur_voice = voice if attempt < 2 else fallback_voice
        cur_pitch = pitch if attempt == 0 else "+0Hz"
        try:
            raw = await asyncio.wait_for(
                _stream_edge_tts(text=text, voice=cur_voice, rate=rate, pitch=cur_pitch),
                timeout=45.0,
            )
            if not raw:
                raise RuntimeError(f"Empty audio returned for voice={cur_voice}")
            return decode_mp3_bytes_to_16k_mono(raw)
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed TTS after {retries} tries ({voice}): {last_err}")


def resolve_voices(
    available_names: set[str],
    pref_map: dict[str, list[str]],
    fallback_pitch_map: dict[str, str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Pick the best available Edge TTS voice and optional pitch shift per role."""
    resolved: dict[str, tuple[str, str]] = {}
    for role, candidates in pref_map.items():
        chosen = None
        for idx, cand in enumerate(candidates):
            if cand in available_names:
                chosen = cand
                # Only apply subtle pitch offset if we fell back to a repeated voice
                pitch = "+0Hz"
                if fallback_pitch_map and idx > 0:
                    pitch = fallback_pitch_map.get(role, "+0Hz")
                resolved[role] = (chosen, pitch)
                break
        if chosen is None:
            raise RuntimeError(f"No available Edge TTS voice found for role {role}: {candidates}")
    return resolved


async def generate_sample(
    sem: asyncio.Semaphore,
    lang: str,
    sample: dict[str, Any],
    voice_map: dict[str, tuple[str, str]],
    base_dir: Path,
    idx: int,
) -> dict[str, Any]:
    async with sem:
        category = sample["category"]
        sample_id = sample["id"]
        base_dir.mkdir(parents=True, exist_ok=True)
        out_path = base_dir / f"{sample_id}.wav"

        # Migrate from previous nested layout (short/medium/long) if present
        legacy_path = base_dir / category / f"{sample_id}.wav"
        if not out_path.exists() and legacy_path.exists() and legacy_path.stat().st_size > 1000:
            shutil.move(str(legacy_path), str(out_path))

        used_voices: list[str] = []
        used_rates: list[str] = []
        full_texts: list[str] = []
        for role, rate, text in sample["turns"]:
            voice, pitch = voice_map[role]
            used_voices.append(voice if pitch == "+0Hz" else f"{voice}({pitch})")
            used_rates.append(rate)
            full_texts.append(text)

        snr_db = sample.get("noise_snr_db")
        bandpass = bool(sample.get("bandpass", False))
        sep = "\n" if len(full_texts) > 1 else ""
        ref_text = sep.join(full_texts)

        cond_tags: list[str] = []
        if bandpass:
            cond_tags.append("zoom_bandpass")
        if snr_db is not None:
            cond_tags.append(f"noisy_{snr_db:g}db")
        if any(r.startswith("+1") or r.startswith("+2") for r in used_rates):
            cond_tags.append("fast")
        if len(set(used_voices)) > 1:
            cond_tags.append("multi_speaker")
        if not cond_tags:
            cond_tags.append("clean")
        acoustic_condition = "+".join(cond_tags)

        if out_path.exists() and out_path.stat().st_size > 1000:
            info = sf.info(out_path)
            duration = round(info.duration, 2)
        else:
            rng = random.Random(hash(sample_id) & 0xFFFFFFFF)
            segments: list[np.ndarray] = [np.zeros(int(0.25 * TARGET_SR), dtype=np.float32)]

            for t_idx, (role, rate, text) in enumerate(sample["turns"]):
                voice, pitch = voice_map[role]
                audio = await synthesize_turn(text=text, voice=voice, rate=rate, pitch=pitch)
                segments.append(audio)
                if t_idx < len(sample["turns"]) - 1:
                    pause_sec = rng.uniform(0.45, 0.85)
                    segments.append(np.zeros(int(pause_sec * TARGET_SR), dtype=np.float32))

            segments.append(np.zeros(int(0.25 * TARGET_SR), dtype=np.float32))
            merged = np.concatenate(segments)

            # Normalize peak cleanly to ~0.90 before optional acoustic transforms
            peak = float(np.max(np.abs(merged)))
            if peak > 1e-6:
                merged = merged * (0.90 / peak)

            if bandpass:
                merged = apply_telephony_bandpass(merged)

            if snr_db is not None:
                merged = add_room_noise(merged, snr_db=float(snr_db), seed=1000 + idx)

            sf.write(out_path, merged, TARGET_SR, subtype="PCM_16")
            duration = round(len(merged) / TARGET_SR, 2)
            print(f"  [{lang}] {sample_id:<14} | {category:<6} | {duration:6.2f}s | {acoustic_condition:<22} | {sample['topic']}", flush=True)

        return {
            "id": sample_id,
            "language": lang,
            "category": category,
            "topic": sample["topic"],
            "acoustic_condition": acoustic_condition,
            "audio_relpath": str(out_path.relative_to(base_dir)).replace("\\", "/"),
            "audio_filepath": str(out_path).replace("\\", "/"),
            "sample_rate": TARGET_SR,
            "channels": 1,
            "duration": duration,
            "num_turns": len(sample["turns"]),
            "voices": ", ".join(dict.fromkeys(used_voices)),
            "rates": ", ".join(dict.fromkeys(used_rates)),
            "noise_snr_db": snr_db if snr_db is not None else "",
            "bandpass": bandpass,
            "text": ref_text,
        }


def save_manifests(base_dir: Path, records: list[dict[str, Any]]) -> None:
    records_sorted = sorted(records, key=lambda r: r["id"])
    jsonl_path = base_dir / "manifest.jsonl"
    csv_path = base_dir / "manifest.csv"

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
        "text",
        "audio_filepath",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records_sorted)


async def main() -> None:
    print("Querying available Microsoft Edge Neural voices...")
    voices = await edge_tts.list_voices()
    available_names = {v["ShortName"] for v in voices}

    chn_avail = sorted(n for n in available_names if n.startswith("zh-"))
    jap_avail = sorted(n for n in available_names if n.startswith("ja-"))
    print(f"Available zh-* voices ({len(chn_avail)}): {chn_avail[:12]}")
    print(f"Available ja-* voices ({len(jap_avail)}): {jap_avail}")

    chn_voice_map = resolve_voices(available_names, CHN_PREFERRED_VOICES)
    jap_voice_map = resolve_voices(
        available_names, JAP_PREFERRED_VOICES, fallback_pitch_map=JAP_FALLBACK_PITCH
    )

    all_chn = CHN_SAMPLES + EXTRA_CHN_SAMPLES + MORE_CHN_SAMPLES
    all_jap = JAP_SAMPLES + EXTRA_JAP_SAMPLES + MORE_JAP_SAMPLES

    # Validate exact 80/80/80 balance and uniqueness before synthesizing
    for name, items in (("CHN", all_chn), ("JAP", all_jap)):
        ids = [x["id"] for x in items]
        texts = ["\n".join(t[2] for t in x["turns"]) for x in items]
        assert len(ids) == len(set(ids)) == 240, f"{name} duplicate/wrong id count: {len(ids)}"
        assert len(set(texts)) == 240, f"{name} duplicate text detected: {len(set(texts))}/240"
        for cat in ("short", "medium", "long"):
            c = sum(1 for x in items if x["category"] == cat)
            assert c == 80, f"{name} {cat} count={c} != 80"
    print("Dataset validation passed: CHN=240 (80/80/80 unique), JAP=240 (80/80/80 unique).", flush=True)

    # Ensure clean directory layout: test_audio/ (flat), train_audio/, models/
    for lang_folder in ("CHN", "JAP"):
        (ROOT_DIR / lang_folder / "test_audio").mkdir(parents=True, exist_ok=True)
        (ROOT_DIR / lang_folder / "train_audio").mkdir(parents=True, exist_ok=True)
        (ROOT_DIR / lang_folder / "models").mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(6)

    print(f"\n=== Generating CHN test audio ({len(all_chn)} files -> CHN/test_audio/) ===")
    chn_dir = ROOT_DIR / "CHN" / "test_audio"
    chn_tasks = [
        generate_sample(sem, "zh", s, chn_voice_map, chn_dir, i)
        for i, s in enumerate(all_chn)
    ]
    chn_records = await asyncio.gather(*chn_tasks)
    save_manifests(chn_dir, chn_records)
    for sub in ("short", "medium", "long"):
        p = chn_dir / sub
        if p.exists() and p.is_dir() and not any(p.iterdir()):
            p.rmdir()

    print(f"\n=== Generating JAP test audio ({len(all_jap)} files -> JAP/test_audio/) ===")
    jap_dir = ROOT_DIR / "JAP" / "test_audio"
    jap_tasks = [
        generate_sample(sem, "ja", s, jap_voice_map, jap_dir, i)
        for i, s in enumerate(all_jap)
    ]
    jap_records = await asyncio.gather(*jap_tasks)
    save_manifests(jap_dir, jap_records)
    for sub in ("short", "medium", "long"):
        p = jap_dir / sub
        if p.exists() and p.is_dir() and not any(p.iterdir()):
            p.rmdir()

    for label, recs in [("CHN", chn_records), ("JAP", jap_records)]:
        total_sec = sum(r["duration"] for r in recs)
        by_cat: dict[str, list[float]] = {}
        for r in recs:
            by_cat.setdefault(r["category"], []).append(r["duration"])
        print(f"\n[{label}] Total: {len(recs)} files, {total_sec/60:.2f} min ({total_sec:.1f}s)")
        for cat in ["short", "medium", "long"]:
            durs = by_cat.get(cat, [])
            if durs:
                print(
                    f"  - {cat:<6}: {len(durs):2d} files | min={min(durs):5.1f}s | max={max(durs):5.1f}s | avg={sum(durs)/len(durs):5.1f}s"
                )


if __name__ == "__main__":
    asyncio.run(main())
