# -*- coding: utf-8 -*-
"""中文文本清洗工具：去噪、去重、过滤、脱敏。

设计目标：核心功能全部基于标准库实现，开箱即跑。
可选增强（需手动安装，未安装时自动降级）：
    - opencc-py : 繁体 -> 简体 高质量转换
"""

import hashlib
import re
from collections import Counter

# ----------------------------------------------------------------------------
# 1. 基础清洗
# ----------------------------------------------------------------------------

def remove_html_tags(text: str) -> str:
    """去掉 HTML/XML 标签，保留纯文本。"""
    return re.sub(r"<[^>]+>", "", text)


def remove_control_chars(text: str) -> str:
    """去掉除换行、制表符外的控制字符（乱码/不可见字符）。"""
    # 保留 \t(09) 和 \n(0a)，删除其它 0x00-0x1f 以及 0x7f
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)


def normalize_whitespace(text: str) -> str:
    """合并多余空白与连续换行，去除首尾空白。"""
    text = text.replace("\t", " ").replace("\r", "\n")
    text = re.sub(r"[ \u00a0]+", " ", text)        # 普通/不间断空格合并
    text = re.sub(r"\n{3,}", "\n\n", text)         # 超过 2 个换行压成 2 个
    return text.strip()


def normalize_punctuation(text: str) -> str:
    """合并连续的重复标点（中文 + 英文）。"""
    text = re.sub(r"([，。！？；、：])\1+", r"\1", text)
    text = re.sub(r"([.!?;:,])\1+", r"\1", text)
    return text


def full_to_half(text: str) -> str:
    """全角字符 -> 半角（数字、字母、标点、空格）。"""
    out = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:                       # 全角空格
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:           # 全角 ! 到 ~
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def traditional_to_simplified(text: str) -> str:
    """繁体 -> 简体。优先用 opencc，未安装则原样返回（流程不受影响）。"""
    try:
        from opencc import OpenCC
        return OpenCC("t2s").convert(text)
    except Exception:
        return text


# ----------------------------------------------------------------------------
# 2. 噪声 / 敏感信息（URL、邮箱、手机、身份证）
# ----------------------------------------------------------------------------

URL_RE = re.compile(r"(https?://[^\s]+)|(www\.[^\s]+)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
ID_RE = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")


def remove_or_mask(text: str, mode: str = "mask") -> str:
    """mode='mask' 脱敏（默认），mode='remove' 直接删除。"""
    if mode == "remove":
        text = URL_RE.sub("", text)
        text = EMAIL_RE.sub("", text)
        text = PHONE_RE.sub("", text)
        text = ID_RE.sub("", text)
    else:
        text = URL_RE.sub("[URL]", text)
        text = EMAIL_RE.sub("[EMAIL]", text)
        text = PHONE_RE.sub("[PHONE]", text)
        text = ID_RE.sub("[ID]", text)
    return text


# ----------------------------------------------------------------------------
# 3. 广告 / 垃圾文本检测
# ----------------------------------------------------------------------------

AD_KEYWORDS = [
    "加微信", "扫码领", "免费领取", "代开发票", "刷单", "点击链接",
    "内部优惠", "一夜暴富", "稳赚不赔", "优惠促销", "秘籍",
]


def is_ad(text: str) -> bool:
    return any(k in text for k in AD_KEYWORDS)


# ----------------------------------------------------------------------------
# 4. 质量过滤
# ----------------------------------------------------------------------------

def chinese_ratio(text: str) -> float:
    if not text:
        return 0.0
    cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cn / max(1, len(text))


def quality_pass(text: str, min_len: int = 20, max_len: int = 2000,
                 min_cn_ratio: float = 0.3) -> bool:
    if not (min_len <= len(text) <= max_len):
        return False
    if chinese_ratio(text) < min_cn_ratio:
        return False
    if is_ad(text):
        return False
    return True


# ----------------------------------------------------------------------------
# 5. 去重：精确(MD5) + 模糊(SimHash)
# ----------------------------------------------------------------------------

def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def simhash(text: str, bits: int = 64) -> str:
    """基于字符二元组的简易 SimHash，用于近似去重。"""
    tokens = [text[i:i + 2] for i in range(len(text) - 1)]
    vec = [0] * bits
    for t in tokens:
        h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
        for i in range(bits):
            vec[i] += 1 if (h & (1 << i)) else -1
    return "".join("1" if x >= 0 else "0" for x in vec)


def hamming_distance(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


# ----------------------------------------------------------------------------
# 6. 主流程
# ----------------------------------------------------------------------------

def clean_text(text: str, mask_mode: str = "mask") -> str:
    """单条文本的标准清洗顺序。"""
    text = remove_html_tags(text)
    text = traditional_to_simplified(text)
    text = full_to_half(text)
    text = remove_control_chars(text)
    text = remove_or_mask(text, mask_mode)
    text = normalize_punctuation(text)
    text = normalize_whitespace(text)
    return text


def clean_and_filter(records, mask_mode: str = "mask"):
    """清洗 + 去重 + 过滤。

    records: list[dict]，每条需含 'text' 字段（可含其它 meta）。
    返回 (clean_records, stats)。
    """
    seen_hash = set()
    seen_sim = []
    out = []
    stats = Counter()

    for rec in records:
        text = rec.get("text", "")
        cleaned = clean_text(text, mask_mode)
        stats["raw"] += 1

        if not cleaned:
            stats["dropped_empty"] += 1
            continue

        h = text_hash(cleaned)
        if h in seen_hash:
            stats["dropped_exact_dup"] += 1
            continue

        sh = simhash(cleaned)
        if any(hamming_distance(sh, old) <= 3 for old in seen_sim):
            stats["dropped_fuzzy_dup"] += 1
            continue

        if not quality_pass(cleaned):
            stats["dropped_low_quality"] += 1
            continue

        seen_hash.add(h)
        seen_sim.append(sh)
        new_rec = dict(rec)
        new_rec["text"] = cleaned
        new_rec["clean"] = True
        out.append(new_rec)
        stats["kept"] += 1

    return out, stats
