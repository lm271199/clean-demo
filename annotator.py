# -*- coding: utf-8 -*-
"""中文语料自动预标注：领域分类、质量打分、毒性标记，
以及 SFT 指令对 / 偏好对(chosen-rejected) 的启发式生成。

说明：自动预标注用于大幅降低人工标注成本，最终质量数据仍需人工复核。
"""

import re
from collections import Counter

# ----------------------------------------------------------------------------
# 领域分类（关键词词典法）
# ----------------------------------------------------------------------------
DOMAIN_DICT = {
    "科技": ["人工智能", "大模型", "芯片", "算法", "编程", "代码", "量子", "互联网", "计算"],
    "财经": ["通胀", "央行", "投资", "权益", "市场", "基金", "股票", "经济", "流动性"],
    "医疗": ["医院", "医生", "诊断", "感染", "药物", "免疫力", "疾病", "健康", "作息"],
    "教育": ["高考", "志愿", "考生", "专业", "课程", "学习", "学校", "规划"],
    "生活": ["旅行", "住宿", "饮食", "运动", "旅途", "出行", "交通"],
}

# 演示用敏感词表（真实项目需完整词库/模型）
SENSITIVE_WORDS = ["色情", "暴力", "赌博", "毒品", "诈骗", "反动", "血腥", "暴富", "稳赚"]


def classify_domain(text: str) -> str:
    scores = {d: 0 for d in DOMAIN_DICT}
    for d, kws in DOMAIN_DICT.items():
        for k in kws:
            if k in text:
                scores[d] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "其他"


def quality_score(text: str) -> int:
    """0-5 分：长度、中文比例、句末标点、字符多样性。"""
    score = 0
    if 50 <= len(text) <= 800:
        score += 2
    cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if cn / max(1, len(text)) > 0.6:
        score += 2
    if text and text[-1] in "。！？.!?":
        score += 1
    if len(set(text)) / max(1, len(text)) > 0.3:
        score += 1
    return min(5, score)


def toxicity_flag(text: str) -> bool:
    return any(w in text for w in SENSITIVE_WORDS)


def annotate(record: dict) -> dict:
    """给单条记录附加自动预标注字段。"""
    text = record.get("text", "")
    rec = dict(record)
    rec["domain"] = classify_domain(text)
    rec["quality_score"] = quality_score(text)
    rec["toxic"] = toxicity_flag(text)
    return rec


def annotate_batch(records) -> list:
    return [annotate(r) for r in records]


# ----------------------------------------------------------------------------
# 训练数据构造（演示用启发式，真实数据需人工校验）
# ----------------------------------------------------------------------------

def build_sft_example(record: dict):
    """从一段文本生成 SFT 指令对：总结类任务。"""
    text = record.get("text", "")
    if len(text) < 50:
        return None
    first_sent = re.split(r"[。！？]", text)[0]
    return {
        "instruction": "请用自己的话，简洁地总结下面这段文本的核心内容。",
        "input": text,
        "output": (first_sent + "。") if first_sent else text,
        "source": "auto-heuristic",
    }


def build_preference_pair(record_a: dict, record_b: dict) -> dict:
    """质量分高者作为 chosen，低者为 rejected（演示排序式偏好数据）。"""
    a, b = record_a, record_b
    if a.get("quality_score", 0) >= b.get("quality_score", 0):
        chosen, rejected = a, b
    else:
        chosen, rejected = b, a
    return {
        "prompt": "下面两段关于不同话题的表述，请判断哪一段更清晰、信息量更高。",
        "chosen": chosen.get("text", ""),
        "rejected": rejected.get("text", ""),
        "note": "自动预标注，需人工确认",
    }
