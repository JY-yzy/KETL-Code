# -*- coding: utf-8 -*-
"""流式计算 zhwiki 全语料 MP 频次（低内存）：逐行读 jsonl，只统计提及，
输出 surface -> {candidate_key: count} 到 mp_counts.json，供评估脚本直接用。
"""
import json
import os
from collections import defaultdict, Counter

SRC = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\zhwiki_geocode.jsonl"
OUT = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\mp_counts.json"

freq = defaultdict(Counter)
n = 0
with open(SRC, encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        for m in row["mentions"]:
            key = json.dumps([m["gold_title"], round(m["lat"], 5), round(m["lon"], 5)],
                             ensure_ascii=False)
            freq[m["surface"]][key] += 1
            n += 1
        if n % 500000 == 0:
            print(f"counted {n} mentions...", flush=True)

# 转成可 JSON 的结构（候选列表带 freq）
out = {surf: [[json.loads(k), v] for k, v in c.items()]
       for surf, c in freq.items()}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print(f"DONE mentions={n} surfaces={len(out)} -> {OUT}", flush=True)
