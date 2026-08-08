# -*- coding: utf-8 -*-
"""完整 demo 流水线：
    读取原始脏语料 -> 清洗去重过滤 -> 自动预标注
    -> 导出 clean / labeled / sft / preference 四类数据文件。
"""

import json
import os
from collections import Counter

from src.cleaner import clean_and_filter
from src.annotator import annotate_batch, build_sft_example, build_preference_pair

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")


def load_jsonl(path: str) -> list:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def save_jsonl(path: str, records: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    raw_path = os.path.join(DATA_DIR, "raw_corpus.jsonl")
    raw = load_jsonl(raw_path)
    print(f"加载原始语料：{len(raw)} 条")

    # 1) 清洗 + 去重 + 过滤
    clean_records, stats = clean_and_filter(raw, mask_mode="mask")
    print("\n=== 清洗统计 ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  最终保留：{len(clean_records)} 条")
    save_jsonl(os.path.join(DATA_DIR, "clean_corpus.jsonl"), clean_records)

    # 2) 自动预标注
    labeled = annotate_batch(clean_records)
    save_jsonl(os.path.join(DATA_DIR, "labeled_corpus.jsonl"), labeled)

    # 3) 构造 SFT 指令数据
    sft = [ex for ex in (build_sft_example(r) for r in labeled) if ex]
    save_jsonl(os.path.join(DATA_DIR, "sft_data.jsonl"), sft)

    # 4) 构造偏好对（相邻两条两两比较）
    pref = []
    for i in range(0, len(labeled) - 1, 2):
        pref.append(build_preference_pair(labeled[i], labeled[i + 1]))
    save_jsonl(os.path.join(DATA_DIR, "preference_data.jsonl"), pref)

    # 5) 报告
    dist = Counter(r["domain"] for r in labeled)
    avg_q = sum(r["quality_score"] for r in labeled) / max(1, len(labeled))
    print("\n=== 标注结果 ===")
    print("领域分布：", dict(dist))
    print(f"平均质量分：{avg_q:.2f}")
    print(f"SFT 样本：{len(sft)} 条 | 偏好对：{len(pref)} 条")
    print("\n输出文件（位于 data/ 目录）：")
    for fn in ["clean_corpus.jsonl", "labeled_corpus.jsonl",
               "sft_data.jsonl", "preference_data.jsonl"]:
        print("  data/" + fn)


if __name__ == "__main__":
    main()
