# -*- coding: utf-8 -*-
"""
E3 长尾实体三频档 P/R/F1 补全。
协议对齐旧版 longtail（geoglue_evaluator.evaluate_long_tail_entities）：
  - 频档按训练集实体出现频率划分：>50 / 10-50 / <10
  - 每个被评估实体来自词典，放入两条合成上下文模板
  - 但旧版只数"是否出现任何 B- 标签"→ 只能得到 Precision；
    本脚本改为实体级严格 span 匹配，计算每档 P / R / F1（gold=模板中该实体 span）。
用法:
  python e3_longtail.py --ckpt output_ner\\models\\ner_model_Ours-StaticLex.pt [--lex] [--per-bin 300]
"""
import os, sys, re, json, argparse, math, random
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import numpy as np
from collections import defaultdict
from transformers import AutoTokenizer
from config_ner import cfg_ner
from models import NERModel
from data_utils import create_lexicon_matcher, load_ner_datasets
from ner_eval_utils import strict_entity_prf

BASE = os.path.dirname(os.path.abspath(__file__))
FULL_ABLATION = {'use_level': True, 'use_type': True, 'use_coord': True,
                 'use_mask': True, 'use_global_gate': True, 'gate_type': 'global'}
TEMPLATES = ["我去过{name}，那里风景很美",
             "{name}是著名的旅游胜地"]
GEO_LABELS = {'GEO', 'LOC', 'ADMIN', 'LANDMARK'}


def train_entity_freq2(train_data):
    """更稳健的字符级 BIO 解码统计。"""
    freq = defaultdict(int)
    for item in train_data:
        text = item.get('text', '')
        tags = item.get('ner_tags', [])
        i = 0
        while i < len(tags):
            if tags[i].startswith('B-') and tags[i][2:] in GEO_LABELS:
                etype = tags[i][2:]
                j = i + 1
                while j < len(tags) and tags[j] == f'I-{etype}':
                    j += 1
                if j <= len(text):
                    freq[text[i:j]] += 1
                i = j
            else:
                i += 1
    return freq


def load_ckpt_model(path, use_lexicon, device):
    ckpt = torch.load(path, map_location='cpu')
    lex_size = None
    for k in ckpt.keys():
        if k.endswith('word_embed.weight'):
            lex_size = ckpt[k].shape[0] - 1
    model = NERModel(
        model_name=cfg_ner.roberta_model_name,
        num_labels=len(cfg_ner.ner_label2id),
        model_variant='RoBERTaBiLSTMAttentionCRF',
        use_crf=True, use_lexicon=use_lexicon,
        lexicon_size=lex_size if use_lexicon else 10,
        lexicon_type='static',
        use_reshaping=False,
        ablation_config=FULL_ABLATION,
        lexicon_config={
            'word_emb_dim': getattr(cfg_ner, 'lexicon_word_emb_dim', 64),
            'fusion_type': cfg_ner.lexicon_fusion_type,
            'use_fusion_gate': cfg_ner.use_lexicon_fusion_gate,
            'dropout': cfg_ner.lexicon_dropout,
            'num_levels': cfg_ner.num_geo_levels,
        },
    )
    model.load_state_dict(ckpt, strict=True)
    model.eval().to(device)
    if hasattr(model, 'lexicon_adapter') and model.lexicon_adapter is not None:
        fg = model.lexicon_adapter.fusion_gate.item()
        print(f'  fusion_gate={fg:.4f} alpha={1/(1+math.exp(-fg)):.4f}')
    return model


def predict_one(model, tokenizer, matcher, text, device, use_lexicon, max_len):
    enc = tokenizer(text, max_length=max_len, padding='max_length',
                    truncation=True, return_offsets_mapping=True, return_tensors='pt')
    kw = dict(input_ids=enc['input_ids'].to(device),
              attention_mask=enc['attention_mask'].to(device))
    offsets = enc['offset_mapping'].squeeze(0).cpu().numpy()
    if use_lexicon and matcher is not None:
        li = torch.zeros((max_len,), dtype=torch.long)
        ll = torch.zeros((max_len,), dtype=torch.long)
        lt = torch.zeros((max_len,), dtype=torch.long)
        lc = torch.zeros((max_len, 2), dtype=torch.float)
        matches = matcher.match_with_attributes(text)
        for i, (s, e) in enumerate(offsets):
            if s == 0 and e == 0:
                continue
            for ms, me, word, wid, level_id, type_id, coords in matches:
                if s >= ms and e <= me + 1:
                    li[i] = wid; ll[i] = level_id; lt[i] = type_id
                    if coords is not None:
                        lc[i][0] = coords[0] / 90.0; lc[i][1] = coords[1] / 180.0
                    break
        kw['lexicon_indices'] = li.unsqueeze(0).to(device)
        kw['lexicon_levels'] = ll.unsqueeze(0).to(device)
        kw['lexicon_types'] = lt.unsqueeze(0).to(device)
        kw['lexicon_coords'] = lc.unsqueeze(0).to(device)
    with torch.no_grad():
        preds, _, _, _ = model(**kw)
    if isinstance(preds, list):
        p = preds[0]
    else:
        p = preds[0]
    if isinstance(p, torch.Tensor):
        p = p.cpu().numpy()
    p = np.asarray(p).tolist()
    ents = []
    cur = None
    for i, tid in enumerate(p):
        tag = cfg_ner.ner_id2label.get(int(tid), 'O')
        if tag.startswith('B-'):
            if cur: ents.append(cur)
            cur = [tag[2:], int(offsets[i][0]), int(offsets[i][1])]
        elif tag.startswith('I-') and cur and cur[0] == tag[2:]:
            cur[2] = int(offsets[i][1])
        else:
            if cur: ents.append(cur); cur = None
    if cur: ents.append(cur)
    return [(e[1], e[2], e[0]) for e in ents if e[2] > e[1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--lex', action='store_true', help='推理时给词典模型喂词典特征')
    ap.add_argument('--per-bin', type=int, default=300)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    args = ap.parse_args()
    rng = random.Random(args.seed)

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg_ner.roberta_model_name, local_files_only=True)
    print('building lexicon matcher ...')
    matcher = create_lexicon_matcher(cfg_ner, load_ownthink=cfg_ner.load_ownthink)
    print(f'matcher ready, lexicon_size={cfg_ner.lexicon_size}')
    lexicon = matcher.lexicon  # dict name->attrs 或 list，按实现取 names

    names = list(lexicon.keys()) if isinstance(lexicon, dict) else list(lexicon)
    names = [n for n in names if isinstance(n, str) and 2 <= len(n) <= 12]
    print(f'lexicon candidates: {len(names)}')

    print('loading train data for frequency ...')
    train_data, _, _ = load_ner_datasets(sample_size=None, use_dev_as_test=False)
    freq = train_entity_freq2(train_data)
    print(f'freq map: {len(freq)} entities')

    bins = {'high_gt50': [], 'med_10_50': [], 'low_lt10': []}
    for n in names:
        f = freq.get(n, 0)
        if f > 50:
            bins['high_gt50'].append(n)
        elif f >= 10:
            bins['med_10_50'].append(n)
        else:
            bins['low_lt10'].append(n)
    print('bin sizes:', {k: len(v) for k, v in bins.items()})

    ckpt = torch.load(args.ckpt, map_location='cpu')
    use_lexicon = args.lex and any(k.endswith('word_embed.weight') for k in ckpt)
    del ckpt
    model = load_ckpt_model(args.ckpt, use_lexicon, device)

    out_lines = []
    results = {}
    for bin_name, pool in bins.items():
        sample = rng.sample(pool, min(args.per_bin, len(pool)))
        golds, preds = [], []
        tp_examples, fp_examples, fn_examples = [], [], []
        for name in sample:
            for tmpl in TEMPLATES:
                text = tmpl.format(name=name)
                pos = text.find(name)
                if pos < 0:
                    continue
                gold = (pos, pos + len(name), 'GEO')
                pred = predict_one(model, tokenizer, matcher if use_lexicon else None,
                                   text, device, use_lexicon, cfg_ner.max_seq_length)
                golds.append([gold])
                preds.append(pred)
                if gold in [p[:2] for p in pred]:
                    pass
                else:
                    fn_examples.append((text, name, pred))
                # 记录预测了 gold 范围之外的实体（fp 示例）
                for (s, e, t) in pred:
                    if (s, e) != (gold[0], gold[1]):
                        fp_examples.append((text, name, (s, e, t)))
        def span_prf(gold_spans, pred_spans):
            # 逐句精确 span 匹配：gold_spans/pred_spans 为 per-text 的 span 列表
            tp = fp = fn = 0
            for gs, ps in zip(gold_spans, pred_spans):
                gset = set((s, e) for s, e, t in gs)
                pset = set((s, e) for s, e, t in ps)
                tp += len(gset & pset)
                fp += len(pset - gset)
                fn += len(gset - pset)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            return {'precision': prec, 'recall': rec, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn}

        # 逐句对齐计算（golds/preds 均已按文本对齐；模板内含实体保证 len 一致）
        prf = span_prf(golds, preds)
        results[bin_name] = {'n_sampled': len(sample), 'n_texts': len(golds), **prf}
        line = (f'{bin_name:12s} n={len(sample):4d} texts={len(golds):4d} '
                f'P={prf["precision"]:.4f} R={prf["recall"]:.4f} F1={prf["f1"]:.4f} '
                f'tp={prf["tp"]} fp={prf["fp"]} fn={prf["fn"]}')
        print(line)
        out_lines.append(line)
        for t, n, p in fn_examples[:3]:
            print(f'    fn-ex: gold={n!r} pred={p}')
        for t, n, p in fp_examples[:3]:
            print(f'    fp-ex: gold={n!r} pred={p}')

    out_path = args.out or os.path.join(BASE, 'output_ner', 'e3_longtail',
                                        os.path.basename(args.ckpt).replace('.pt', '') +
                                        ('_lex' if use_lexicon else '') + '.txt')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f'ckpt={args.ckpt} use_lexicon={use_lexicon} per_bin={args.per_bin} seed={args.seed}\n')
        f.write('\n'.join(out_lines))
        f.write('\n')
        f.write(json.dumps(results, ensure_ascii=False, indent=2))
    print(f'saved -> {out_path}')


if __name__ == '__main__':
    main()
