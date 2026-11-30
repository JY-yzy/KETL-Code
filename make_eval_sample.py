# -*- coding: utf-8 -*-
"""从 zhwiki_geocode.jsonl 抽取固定评估样本（可复现）：
4,000 提及，歧义/无歧义 50:50 分层，句级去重，seed 42。
输出 zhwiki_eval_sample.jsonl（行=句子，mentions 只含入选提及）。
"""
import json
import os
import random

SRC = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\zhwiki_geocode.jsonl"
CANDS = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\zhwiki_surface_candidates.json"
OUT = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\zhwiki_eval_sample.jsonl"

random.seed(42)
cands = json.load(open(CANDS, encoding="utf-8"))

amb_rows, unamb_rows = [], []
n_amb = n_unamb = 0
with open(SRC, encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        amb_m, unamb_m = [], []
        for m in row["mentions"]:
            if len(cands.get(m["surface"]) or []) >= 2:
                amb_m.append(m)
            else:
                unamb_m.append(m)
        if amb_m:
            amb_rows.append({"text": row["text"], "mentions": amb_m})
            n_amb += len(amb_m)
        if unamb_m:
            unamb_rows.append({"text": row["text"], "mentions": unamb_m})
            n_unamb += len(unamb_m)

print(f"pool: amb {n_amb} / unamb {n_unamb}", flush=True)

target_amb = target_unamb = 2000
random.shuffle(amb_rows)
random.shuffle(unamb_rows)
picked_amb, picked_unamb, used_amb_sent, used_unamb_sent = [], [], set(), set()
a = u = 0
for r in amb_rows:
    if a >= target_amb:
        break
    if r["text"] in used_amb_sent:
        continue
    picked_amb.append(r)
    used_amb_sent.add(r["text"])
    a += len(r["mentions"])
for r in unamb_rows:
    if u >= target_unamb:
        break
    if r["text"] in used_unamb_sent or r["text"] in used_amb_sent:
        continue
    picked_unamb.append(r)
    used_unamb_sent.add(r["text"])
    u += len(r["mentions"])

with open(OUT, "w", encoding="utf-8") as fh:
    for r in picked_amb + picked_unamb:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"sample: amb {a} / unamb {u} mentions, {len(picked_amb) + len(picked_unamb)} sentences", flush=True)
print("=== SAMPLE DONE ===", flush=True)
