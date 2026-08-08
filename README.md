# 中文文本清洗 + 数据标注 Demo

一个面向**大模型数据预处理/标注实习生**岗位的练手小项目。
用一份含有"脏数据"的模拟中文语料，完整走一遍真实工作流：

> 原始脏语料 → 文本清洗 → 去重 → 质量过滤 → 自动预标注 → 生成训练数据

**核心功能基于 Python 标准库实现，无需安装任何第三方包即可运行。**

---

## 项目结构

```
cn-text-clean-annotate-demo/
├── data/
│   ├── raw_corpus.jsonl          # 模拟原始语料（含 HTML/乱码/PII/广告/繁体/重复等）
│   ├── clean_corpus.jsonl        # 清洗+去重+过滤后的语料（运行后生成）
│   ├── labeled_corpus.jsonl      # 自动预标注结果（领域/质量分/毒性，运行后生成）
│   ├── sft_data.jsonl            # SFT 指令对数据（运行后生成）
│   └── preference_data.jsonl     # 偏好对 chosen/rejected 数据（运行后生成）
├── src/
│   ├── cleaner.py                # 文本清洗：HTML、控制字符、全半角、繁简、PII脱敏、去重、质量过滤
│   └── annotator.py              # 数据标注：领域分类、质量打分、毒性标记、SFT/偏好对生成
├── run_demo.py                   # 流水线主入口
└── README.md
```

---

## 快速开始

在项目根目录下执行：

```bash
python run_demo.py
```

> 使用的是本机隔离 Python 解释器即可（Python 3.8+）。
> 如使用本机默认 `python` 也行：`python3 run_demo.py`。

运行后会打印清洗统计、标注分布，并在 `data/` 下生成 4 个结果文件。

---

## 一、文本清洗做了什么（`src/cleaner.py`）

| 步骤 | 函数 | 作用 |
|------|------|------|
| 去 HTML 标签 | `remove_html_tags` | 提取 `<p>` 等标签内纯文本 |
| 繁→简 | `traditional_to_simplified` | 优先 opencc，未装则降级 |
| 全→半角 | `full_to_half` | 统一数字/字母/标点宽度 |
| 去控制字符 | `remove_control_chars` | 去掉乱码/不可见字符 |
| PII 脱敏 | `remove_or_mask` | 手机/身份证/邮箱/URL → `[PHONE]` 等 |
| 标点归一 | `normalize_punctuation` | 合并连续重复标点 |
| 空白归一 | `normalize_whitespace` | 合并多余空格/换行 |
| 精确去重 | `text_hash` (MD5) | 完全相同文本删一份 |
| 模糊去重 | `simhash` + 海明距离≤3 | 近似重复文本删一份 |
| 质量过滤 | `quality_pass` | 长度/中文比例/广告命中 |

---

## 二、数据标注做了什么（`src/annotator.py`）

自动**预标注**（降低人工成本，最终仍需人工复核）：

- **领域分类** `classify_domain`：关键词词典法（科技/财经/医疗/教育/生活）
- **质量打分** `quality_score`：长度、中文比例、句末标点、字符多样性（0–5 分）
- **毒性标记** `toxicity_flag`：敏感词命中
- **SFT 指令对** `build_sft_example`：从文本生成 `{instruction, input, output}` 总结任务
- **偏好对** `build_preference_pair`：质量分高者为 `chosen`，低者为 `rejected`

---

## 三、模拟语料覆盖了哪些"脏数据"场景

| id | 场景 | 处理结果 |
|----|------|----------|
| 1 | 正常科技文本 | 保留 |
| 2 | HTML 标签 | 清洗后保留 |
| 3 | 含手机/身份证 | 脱敏后保留 |
| 4 | 繁体中文 | 转简体后保留（需 opencc） |
| 5 | 过短 | 质量过滤丢弃 |
| 6 | 英文为主 | 中文比例过低丢弃 |
| 7 | 广告话术 | 广告命中丢弃 |
| 8 | 与 id=1 完全相同 | 精确去重丢弃 |
| 9 | 含控制字符噪声 | 清洗后保留 |
| 10 | 医疗/健康 | 保留 |
| 11 | 教育 | 保留 |
| 12 | 生活/旅行（尾部多余空格） | 清洗后保留 |

运行后可在 `data/clean_corpus.jsonl` 看到被保留的条目。

---

## 四、扩展建议（面试加分项）

1. **去重升级**：用 `datasketch` 的 MinHashLSH 替代自写 SimHash，支持亿级语料。
2. **质量过滤升级**：用困惑度(perplexity)或轻量分类模型替代规则。
3. **标注平台**：接入 Label Studio / Doccano 做人工复核闭环。
4. **数据格式**：导出为 HuggingFace `datasets` 或直接转 `parquet`。
5. **隐私合规**：PII 脱敏后保留替换映射台账，满足审计要求。

---

## 五、可选依赖

```bash
pip install opencc-py jieba
```

不装也能跑，只是繁简转换和分词相关增强不可用。
