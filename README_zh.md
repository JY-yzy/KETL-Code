# KETL 与 zhwiki-geocode（中文说明）

面向中文社交媒体文本的知识增强地名标注（KETL），以及首个带坐标金标准的中文地名地理编码基准（zhwiki-geocode）。

## 仓库内容

1. **KETL**：基于 RoBERTa 的地名识别器，空间感知词典适配器注入四维地理知识（词汇身份、行政层级、实体类型、坐标），单标量全局门控控制注入。
2. **KETL-Cond**：条件注入变体，经可学习熵门控仅向高不确定词元注入词典信息。
3. **zhwiki-geocode**：从中文维基自动构建的中文地名地理编码基准（189 万句、299 万条带坐标提及），含最频（MP）基线、歧义分层评测样本（4,000 提及）与评估脚本。
4. **可复现多种子实验**：干净数据三种子 NER 评估（配对显著性检验）、长尾分析、GeoEAG 辅助评估、识别→坐标端到端评估。

## 核心结论

| 任务 | 基线 | KETL | KETL-Cond |
|---|---|---|---|
| NER 平均实体 F1（3 种子×4 数据集） | 0.8664 | 0.8646（不显著，t=−0.724） | 0.8615（种子 42） |
| 地名消歧 Acc@1（zhwiki-geocode） | MP：0.9310 | 0.6628（纯上下文） | 0.6715（纯上下文） |
| 混合评分（上下文+频次，λ=1.0） | — | 0.9315 | **0.9317** |

- 通用中文 NER 上，地理词典相对强基线平均无显著增益；价值集中于低频地理实体与下游地理编码。
- 频次基线解决 93.1% 的提及；纯上下文评分器能独立救回 MP 失败案例的 27.5-30.8%；混合评分微弱超越 MP。

## 环境

- Python 3.13、PyTorch 2.11+、transformers 5.x
- `chinese-roberta-wwm-ext`（Hugging Face，路径在 config.py 配置）
- 词典数据：GeoNames 中国（CN.txt）、行政区划、ownthink 知识图谱（见 data/README）

## 快速开始

```bash
# 1. 数据预处理（生成干净统一 BIO jsonl）
python data_preprocess.py

# 2. 训练 KETL（种子 42）并在四数据集评估
python e2_multiseed.py --seeds 42 --models KETL

# 3. zhwiki-geocode 地名消歧评估
python eval_zhwiki_geocode.py \
  --data data/zhwiki_geocode/zhwiki_eval_sample.jsonl \
  --ckpt output_ner/e2_runs/seed42/models/ner_model_Ours-StaticLex.pt
```

## 基准下载

全量语料（664MB）与检查点（各 640MB）经 Hugging Face/releases 分发；评测样本已包含在 data/zhwiki_geocode/。

## 引用

```
Yang, Z., Liang, Q., Shang, Y., & Liu, X. (2026).
Toponym Recognition and Geocoding from Social Media Text:
A Knowledge-Enhanced End-to-End Framework and a Chinese Toponym Geocoding Benchmark.
```

## 许可证

代码：MIT。基准：CC BY 4.0。
