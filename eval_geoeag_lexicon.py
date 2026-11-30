# -*- coding: utf-8 -*-
"""GeoEAG 词典级辅助评估：KETL 词典（最长匹配）→ 最具体实体坐标 → 双句最近距离判 SAME/DIFF。
label 二值化：exact_match/partial_match → SAME；not_match → DIFF。
预测：两侧均有带坐标实体 → 最近 haversine 距离 ≤5km 判 SAME（≤1km 判 exact），否则 DIFF。
输出：coverage、accuracy、confusion、按 label 细分的准确率。
"""
import json
import math
import sys
import time

sys.path.insert(0, r"G:\研究\网络文本地名实体识别\实验3")
from data_utils import LexiconMatcher  # noqa: E402

GEOEAG = r"G:\研究\网络文本地名实体识别\实验3\data\GeoGLUE\GeoEAG\dev.json"
OUT = r"G:\研究\网络文本地名实体识别\实验3\output_ner\geoeag_lexicon_aux.json"
CN_TXT = r"G:\研究\网络文本地名实体识别\实验3\data\CN.txt"
ZH_COORD_CACHE = r"G:\研究\网络文本地名实体识别\实验3\data\processed\zh_coord_map.json"
SAME_KM = 5.0
EXACT_KM = 1.0


def build_zh_coord_map(cn_path, cache_path):
    """与 geocoding_eval.build_zh_coord_map 同逻辑（论文地理编码坐标源，GeoNames 中国 CN.txt）。
    中文名 → [lat, lng]，按要素重要度+人口排序去重。"""
    import os as _os
    import json as _json
    if _os.path.exists(cache_path):
        data = _json.load(open(cache_path, encoding="utf-8"))
        print(f"  [Geocoder] 中文坐标字典缓存命中: {len(data)} 条", flush=True)
        return data
    FCODE_RANK = {"PPLC": 0, "PPLG": 0, "ADM1": 0, "ADM1H": 0, "ADM2": 1,
                  "ADM2H": 1, "PPLA": 1, "ADM3": 2, "ADM3H": 2, "PPLA2": 2,
                  "ADM4": 3, "ADM4H": 3, "PPLA3": 3, "PPLA4": 5, "PPLA5": 5,
                  "PPL": 6, "PPLX": 6, "PPLS": 6, "PPLF": 7, "PPLL": 7,
                  "PPLQ": 7, "PPLR": 7, "PPLW": 7}
    zh_map, rank_of = {}, {}
    with open(cn_path, encoding="utf-8-sig") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            try:
                flat, flon = float(parts[4]), float(parts[5])
            except ValueError:
                continue
            if not (-90 <= flat <= 90 and -180 <= flon <= 180):
                continue
            fclass = parts[6] if len(parts) > 6 else ""
            fcode = parts[7] if len(parts) > 7 else ""
            try:
                pop = int(parts[14]) if len(parts) > 14 and parts[14] else 0
            except ValueError:
                pop = 0
            rank = 4 if fclass == "S" else FCODE_RANK.get(fcode, 8)
            key = (rank, -pop)
            for name in parts[3].split(","):
                name = name.strip()
                if (name and len(name) <= 20 and any("\u4e00" <= c <= "\u9fff" for c in name)
                        and not any(c in name for c in "<>/\\|@#$%^&*()=+[]{};")):
                    if name not in rank_of or key < rank_of[name]:
                        zh_map[name] = [flat, flon]
                        rank_of[name] = key
    _json.dump(zh_map, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"  [Geocoder] 中文坐标字典构建完成: {len(zh_map)} 条（已缓存）", flush=True)
    return zh_map


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def best_entity(matcher, zh_map, text):
    """返回 (word, standard, (lat, lon)) 中最具体者（文本最长优先）。坐标源=CN.txt 中文坐标。"""
    cands = []
    for _, _, word, _ in matcher.match(text):
        std = matcher.alias_map.get(word, word)
        c = zh_map.get(std) or zh_map.get(word)
        if c:
            cands.append((len(word), word, std, c))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    _, word, std, c = cands[0]
    return {"word": word, "standard": std, "coord": c}


def main():
    t0 = time.time()
    zh_map = build_zh_coord_map(CN_TXT, ZH_COORD_CACHE)
    print("loading LexiconMatcher (ownthink=True, 与 KETL 同源)...", flush=True)
    matcher = LexiconMatcher(use_geo_knowledge=True, load_ownthink=True)
    print(f"matcher ready in {time.time()-t0:.0f}s, lexicon={len(matcher.lexicon)}, "
          f"zh_coords={len(zh_map)}", flush=True)

    pairs = [json.loads(l) for l in open(GEOEAG, encoding="utf-8")]
    n = len(pairs)
    total, covered, both_covered = 0, 0, 0
    correct_same, correct_diff = 0, 0
    n_same, n_diff = 0, 0
    exact_correct, exact_n = 0, 0
    partial_correct, partial_n = 0, 0
    notmatch_correct, notmatch_n = 0, 0
    conf = {"same_as_same": 0, "same_as_diff": 0, "diff_as_same": 0, "diff_as_diff": 0}
    uncovered_examples = []

    t1 = time.time()
    for i, p in enumerate(pairs):
        total += 1
        e1 = best_entity(matcher, zh_map, p["sentence1"])
        e2 = best_entity(matcher, zh_map, p["sentence2"])
        gold = p["label"]
        gold_same = gold in ("exact_match", "partial_match")
        if gold_same:
            n_same += 1
        else:
            n_diff += 1
        if gold == "exact_match":
            exact_n += 1
        elif gold == "partial_match":
            partial_n += 1
        else:
            notmatch_n += 1
        if e1 is None or e2 is None:
            pred_same = False
            if len(uncovered_examples) < 5:
                uncovered_examples.append((p["sentence1"], p["sentence2"], gold))
        else:
            covered += 1
            if e1 and e2:
                both_covered += 1
            d = haversine(e1["coord"][0], e1["coord"][1], e2["coord"][0], e2["coord"][1])
            pred_same = d <= SAME_KM
            if gold == "exact_match" and d <= EXACT_KM:
                exact_correct += 1
            elif gold == "partial_match" and pred_same:
                partial_correct += 1
            elif gold == "not_match" and not pred_same:
                notmatch_correct += 1
        if pred_same and gold_same:
            conf["same_as_same"] += 1
        elif pred_same and not gold_same:
            conf["diff_as_same"] += 1
        elif (not pred_same) and gold_same:
            conf["same_as_diff"] += 1
        else:
            conf["diff_as_diff"] += 1
        if (pred_same == gold_same) and (e1 and e2):
            if gold_same:
                correct_same += 1
            else:
                correct_diff += 1
        if i and i % 5000 == 0:
            print(f"{i}/{n}  ({time.time()-t1:.0f}s)", flush=True)

    acc = (conf["same_as_same"] + conf["diff_as_diff"]) / total
    result = {
        "pairs": total,
        "both_covered": both_covered,
        "coverage": both_covered / total,
        "binarized_accuracy": acc,
        "confusion": conf,
        "same_precision": conf["same_as_same"] / max(1, conf["same_as_same"] + conf["diff_as_same"]),
        "same_recall": conf["same_as_same"] / max(1, n_same),
        "diff_precision": conf["diff_as_diff"] / max(1, conf["diff_as_diff"] + conf["same_as_diff"]),
        "diff_recall": conf["diff_as_diff"] / max(1, n_diff),
        "exact_acc_1km": exact_correct / max(1, exact_n),
        "partial_acc_5km": partial_correct / max(1, partial_n),
        "notmatch_acc_5km": notmatch_correct / max(1, notmatch_n),
        "label_counts": {"exact": exact_n, "partial": partial_n, "not": notmatch_n},
        "uncovered_examples": uncovered_examples,
        "elapsed_s": round(time.time() - t0),
    }
    json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "uncovered_examples"},
                     ensure_ascii=False, indent=1), flush=True)
    print("=== GEOEAG AUX DONE ===", flush=True)


if __name__ == "__main__":
    main()
