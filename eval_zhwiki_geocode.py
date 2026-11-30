# -*- coding: utf-8 -*-
"""中文维基地理编码评测集评估脚本。
两种解析器：①MP 基线（每表面形式取语料最频坐标，经典 Most-Popular 基线）；
②KETL 模型解析器（--ckpt 给干净检查点，span 隐藏态与候选标题嵌入余弦打分）。
金标准 span 直接取自评测集（消歧任务评估；span 检测已在 NER 实验覆盖）。
指标：指称 Acc@1、坐标 Acc@{1,5,10,50,100}km、平均/中位误差、按歧义度分组。
"""
import json
import math
import os
import sys

sys.path.insert(0, r"G:\研究\网络文本地名实体识别\实验3")

from collections import Counter, defaultdict

DATA = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\zhwiki_geocode.jsonl"
CANDS = r"G:\研究\网络文本地名实体识别\实验3\data\zhwiki_geocode\zhwiki_surface_candidates.json"
OUT = r"G:\研究\网络文本地名实体识别\实验3\output_ner\zhwiki_geocode_results.json"

THRESHOLDS = [1.0, 5.0, 10.0, 50.0, 100.0]


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_data(limit=None):
    rows = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


MP_CACHE = os.path.join(os.path.dirname(DATA), "mp_counts.json")


def build_mp():
    """表面形式 → 最频 (title, lat, lon)。优先读流式预计算缓存。"""
    freq = build_mp_counts()
    mp = {}
    for surf, items in freq.items():
        if not items:
            continue
        title, lat, lon = max(items, key=lambda kv: kv[1])[0]
        mp[surf] = {"title": title, "lat": lat, "lon": lon}
    return mp


def build_mp_counts():
    """surface -> [( (title,lat,lon), count )] 列表。优先读缓存，缺失时从 DATA 统计。"""
    if os.path.exists(MP_CACHE):
        raw = json.load(open(MP_CACHE, encoding="utf-8"))
        return {s: [(tuple(k), c) for k, c in raw[s]] for s in raw}
    freq = defaultdict(Counter)
    for row in load_data():
        for m in row["mentions"]:
            freq[m["surface"]][(m["gold_title"], round(m["lat"], 5), round(m["lon"], 5))] += 1
    return {s: [(k, c) for k, c in cc.items()] for s, cc in freq.items()}


def eval_predictions(rows, predict_fn, name):
    """predict_fn(mention) → {"title", "lat", "lon"} 或 None。"""
    # 每提及的候选集：来自 surface→候选映射（歧义与否以此判定）
    _cands = json.load(open(CANDS, encoding="utf-8")) if os.path.exists(CANDS) else {}
    for row in rows:
        for m in row["mentions"]:
            m.setdefault("candidates", _cands.get(m["surface"]) or [])
    res = {"name": name, "n_mentions": 0, "refer_acc": 0.0,
           "coord_acc": {t: 0.0 for t in THRESHOLDS},
           "mean_err_km": 0.0, "median_err_km": 0.0,
           "by_ambiguity": {}}
    errs, correct_ref = [], 0
    amb_buckets = defaultdict(lambda: {"n": 0, "ref": 0, "errs": []})
    for row in rows:
        for m in row["mentions"]:
            m["_text"] = row["text"]  # 供模型解析器计算 span 表示
            pred = predict_fn(m)
            res["n_mentions"] += 1
            if pred is None:
                amb_buckets["none"]["n"] += 1
                continue
            d = haversine(m["lat"], m["lon"], pred["lat"], pred["lon"])
            errs.append(d)
            if pred["title"] == m["gold_title"]:
                correct_ref += 1
            for t in THRESHOLDS:
                if d <= t:
                    res["coord_acc"][t] += 1
            ncand = len(m.get("candidates") or [])
            b = "amb" if ncand >= 2 else "unamb"
            amb_buckets[b]["n"] += 1
            amb_buckets[b]["errs"].append(d)
            if pred["title"] == m["gold_title"]:
                amb_buckets[b]["ref"] += 1
    n = res["n_mentions"]
    if n:
        res["refer_acc"] = correct_ref / n
        for t in THRESHOLDS:
            res["coord_acc"][t] = res["coord_acc"][t] / n
        res["mean_err_km"] = sum(errs) / max(1, len(errs))
        res["median_err_km"] = sorted(errs)[len(errs) // 2] if errs else None
    for b, v in amb_buckets.items():
        if v["n"]:
            res["by_ambiguity"][b] = {
                "n": v["n"], "refer_acc": v["ref"] / v["n"],
                "mean_err_km": sum(v["errs"]) / len(v["errs"])}
    return res


def run_mp():
    mp = build_mp()
    rows = load_data()

    def predict(m):
        return mp.get(m["surface"])

    return eval_predictions(rows, predict, "MP-baseline")


def run_model(ckpt, limit=None):
    """KETL 检查点解析器：span 隐藏态 × 候选标题嵌入 余弦。"""
    import torch
    from models import NERModel, DEFAULT_ABLATION_CONFIG
    from config_ner import cfg_ner as cfg
    from data_utils import create_lexicon_matcher
    from config import set_random_seed
    from transformers import AutoTokenizer

    set_random_seed(42)
    print("loading matcher (ownthink=True)...", flush=True)
    matcher = create_lexicon_matcher(cfg, load_ownthink=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.roberta_model_name, local_files_only=True)

    if "Ours-Cond" in ckpt or "--cond" in sys.argv:
        variant = "Ours-Cond"
        abl = dict(DEFAULT_ABLATION_CONFIG)
        abl["gate_type"] = "entropy"
    else:
        variant = "Ours-StaticLex"
        abl = dict(DEFAULT_ABLATION_CONFIG)
    model = NERModel(
        model_name=cfg.roberta_model_name,
        num_labels=len(cfg.ner_label2id),
        model_variant=variant,
        use_crf=True,
        use_lexicon=True,
        lexicon_size=cfg.lexicon_size,
        lexicon_type="static",
        use_reshaping=False,
        ablation_config=abl,
        lexicon_config={"word_emb_dim": getattr(cfg, "lexicon_word_emb_dim", 64),
                        "fusion_type": cfg.lexicon_fusion_type,
                        "use_fusion_gate": cfg.use_lexicon_fusion_gate,
                        "dropout": cfg.lexicon_dropout,
                        "num_levels": cfg.num_geo_levels})
    state = torch.load(ckpt, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {os.path.basename(ckpt)} missing={len(missing)} unexpected={len(unexpected)}",
          flush=True)
    model.eval()

    captured = {}

    def hook(module, args, output):
        # 首层（BiLSTM）输入 = 适配器增强后的表示（与投影空间同源）
        x = args[0] if isinstance(args[0], torch.Tensor) else args[0][0]
        captured["adapter_out"] = x.detach()

    def hook2(module, args, output):
        captured["bert_in"] = args[0].detach()

    h = model.layers[0].register_forward_hook(hook) if len(model.layers) else None
    h2 = model.lexicon_adapter.register_forward_hook(hook2) if model.lexicon_adapter else None

    def span_repr(text, start, end):
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True,
                        return_tensors="pt")
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"][0].tolist()
        # 定位 span 内的 wordpiece
        idx = [i for i, (a, b) in enumerate(offsets) if a >= start and b <= end]
        if not idx:
            return None, None
        n = input_ids.shape[1]
        lexicon_indices = torch.zeros((1, n), dtype=torch.long)
        levels = torch.zeros((1, n), dtype=torch.long)
        types = torch.zeros((1, n), dtype=torch.long)
        coords = torch.zeros((1, n, 2), dtype=torch.float)
        for ms, me, word, wid, lv, tp, cd in matcher.match_with_attributes(text):
            for i, (a, b) in enumerate(offsets):
                if a >= ms and b <= me + 1:  # 字符区间 → wordpiece 下标
                    lexicon_indices[0, i] = wid
                    levels[0, i] = lv
                    types[0, i] = tp
                    if cd is not None:
                        coords[0, i, 0] = cd[0] / 90.0
                        coords[0, i, 1] = cd[1] / 180.0
        mask = input_ids.ne(tokenizer.pad_token_id)
        with torch.no_grad():
            _, _, _, _ = model(
                input_ids=input_ids, attention_mask=mask,
                lexicon_indices=lexicon_indices, lexicon_levels=levels,
                lexicon_types=types, lexicon_coords=coords,
                ner_tags=None, return_hidden=True)
        adapted = captured["adapter_out"][0]  # (T, H) 适配器输出空间
        bert_in = captured["bert_in"][0]      # (T, H) 适配器输入（原始 BERT）
        return adapted[idx].mean(dim=0), bert_in[idx].mean(dim=0)

    cands = json.load(open(CANDS, encoding="utf-8"))
    cache = {}

    def cand_repr(title, bert_ctx):
        key = (title, id(bert_ctx))  # 上下文相关，不跨句缓存
        if key in cache:
            return cache[key]
        wid = matcher.word2id.get(title)
        if wid is not None and bert_ctx is not None:
            with torch.no_grad():
                e64 = model.lexicon_adapter.word_embed(
                    torch.tensor([wid])).unsqueeze(0)  # (1,1,64)
                ctx = bert_ctx.unsqueeze(0).unsqueeze(0)  # (1,1,H)
                v = model.lexicon_adapter.projection(
                    torch.cat([ctx, e64], dim=-1))[0, 0]  # (H,)
            cache[key] = v
            return v
        if wid is not None:
            with torch.no_grad():
                e64 = model.lexicon_adapter.word_embed(
                    torch.tensor([wid])).unsqueeze(0)
                z = torch.zeros(1, 1, model.hidden_size)
                v = model.lexicon_adapter.projection(
                    torch.cat([z, e64], dim=-1))[0, 0]
            cache[key] = v
            return v
        ids = tokenizer(title, add_special_tokens=False)["input_ids"]
        if not ids:
            return None
        with torch.no_grad():
            emb = model.encoder.embeddings.word_embeddings(torch.tensor([ids]))
        v = emb[0].mean(dim=0)
        cache[key] = v
        return v

    rows = load_data(limit=200 if "--quick" in sys.argv else None)
    mp = build_mp()
    mp_counts = build_mp_counts()

    def predict(m):
        s, ctx = span_repr(m["_text"], m["start"], m["end"]) if m.get("_text") else (None, None)
        cl = m.get("candidates") or cands.get(m["surface"]) or []
        if s is None or not cl:
            return None
        best, best_score = None, -1e9
        for c in cl:
            v = cand_repr(c["title"], ctx)
            if v is None:
                continue
            score = torch.cosine_similarity(s.unsqueeze(0), v.unsqueeze(0)).item()
            if score > best_score:
                best, best_score = c, score
        return best

    def predict_hybrid(m, lam):
        s, ctx = span_repr(m["_text"], m["start"], m["end"]) if m.get("_text") else (None, None)
        cl = m.get("candidates") or cands.get(m["surface"]) or []
        if s is None or not cl:
            return None
        cnt = dict(mp_counts.get(m["surface"], []))
        best, best_score = None, -1e9
        for c in cl:
            v = cand_repr(c["title"], ctx)
            if v is None:
                continue
            cos = torch.cosine_similarity(s.unsqueeze(0), v.unsqueeze(0)).item()
            key = (c["title"], round(c.get("lat", 0), 5), round(c.get("lon", 0), 5))
            score = cos + lam * math.log(cnt.get(key, 0) + 1)
            if score > best_score:
                best, best_score = c, score
        return best

    lams = [0.05, 0.1, 0.2, 0.5] if "--quick" in sys.argv else [0.05, 0.1, 0.2, 0.5, 1.0]
    grid = {}
    n_tot = max(1, sum(len(r["mentions"]) for r in rows))
    for row in rows:
        for m in row["mentions"]:
            m["_text"] = row["text"]
    for lam in lams:
        acc = sum(1 for row in rows for m in row["mentions"]
                  if (p := predict_hybrid(m, lam)) and p["title"] == m["gold_title"])
        grid[str(lam)] = acc / n_tot
    print("HYBRID_GRID " + json.dumps(grid), flush=True)
    best_lam = max(grid, key=lambda k: grid[k])
    print(f"BEST_LAM {best_lam} acc={grid[best_lam]:.4f}", flush=True)
    out = eval_predictions(rows, predict, f"KETL-resolver({os.path.basename(ckpt)})")
    both = m_right = mp_right = both_wrong = mp_fail_total = 0
    for row in rows:
        for m in row["mentions"]:
            mp_p = mp.get(m["surface"])
            md_p = predict(m)
            mok = bool(md_p and md_p["title"] == m["gold_title"])
            pok = bool(mp_p and mp_p["title"] == m["gold_title"])
            if not pok:
                mp_fail_total += 1
            if mok and pok:
                both += 1
            elif mok:
                m_right += 1
            elif pok:
                mp_right += 1
            else:
                both_wrong += 1
    out["vs_mp"] = {"n": len(rows) and sum(len(r["mentions"]) for r in rows),
                    "mp_fail_total": mp_fail_total,
                    "model_right_when_mp_wrong": m_right,
                    "mp_right_when_model_wrong": mp_right,
                    "both_right": both, "both_wrong": both_wrong}
    print(json.dumps(out["vs_mp"], ensure_ascii=False), flush=True)
    return out


def _data_path():
    for i, a in enumerate(sys.argv):
        if a == "--data" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return DATA


def main():
    global DATA
    DATA = _data_path()
    results = {"mp": run_mp()}
    ckpt = None
    for i, a in enumerate(sys.argv):
        if a == "--ckpt" and i + 1 < len(sys.argv):
            ckpt = sys.argv[i + 1]
    if ckpt and os.path.exists(ckpt):
        results["model"] = run_model(ckpt, limit=200 if "--quick" in sys.argv else None)
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(results, ensure_ascii=False)[:2000], flush=True)
    print("=== ZHWIKI GEOCODE EVAL DONE ===", flush=True)


if __name__ == "__main__":
    main()
