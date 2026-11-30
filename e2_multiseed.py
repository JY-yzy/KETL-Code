# -*- coding: utf-8 -*-
"""
E2 多种子重跑驱动：KETL(Ours-StaticLex) 与 RoBERTaBiLSTMAttentionCRF
种子 42/2024/2025 各训一遍，训练后按原协议评估 4 个测试集
（token 级 micro/macro F1）+ 实体级 P/R/F1，结果逐行追加 CSV，支持断点续跑。

用法:
  python e2_multiseed.py                       # 完整 6 次训练
  python e2_multiseed.py --smoke               # 冒烟: 400 样本 1 epoch, 仅 seed42
  python e2_multiseed.py --seeds "42 2024" --models KETL
"""
import os, sys, time, csv, gc, argparse, json
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_ner import cfg_ner as _cfg_early
os.environ.setdefault('OWNTHINK_MAX_ORG', str(getattr(_cfg_early, 'ownthink_max_org', 200000)))
os.environ.setdefault('OWNTHINK_MAX_PER', str(getattr(_cfg_early, 'ownthink_max_per', 200000)))
os.environ.setdefault('OWNTHINK_MIN_LEN', str(getattr(_cfg_early, 'ownthink_min_entity_len', 2)))
os.environ.setdefault('OWNTHINK_MAX_LEN', str(getattr(_cfg_early, 'ownthink_max_entity_len', 15)))

import torch
import numpy as np
from config import set_random_seed
from config_ner import cfg_ner
from data_utils import (load_ner_datasets, MultiTaskDataset, create_dataloader,
                        create_lexicon_matcher)
from ner_experiment import train_single_ner_model, evaluate_ner_model
from ner_eval_utils import entity_report
from geo_knowledge import GeoKnowledgeGraph
from transformers import AutoTokenizer

BASE = os.path.dirname(os.path.abspath(__file__))
FULL_ABLATION = {'use_level': True, 'use_type': True, 'use_coord': True,
                 'use_mask': True, 'use_global_gate': True, 'gate_type': 'global'}
DATASETS = ['cluener', 'msra', 'weibo_ner', 'cmner']

MODELS = {
    'RoBERTaBiLSTMAttentionCRF': {
        'name': 'RoBERTaBiLSTMAttentionCRF',
        'model_name': None,  # 填 cfg_ner.roberta_model_name
        'use_crf': True, 'use_lexicon': False, 'lexicon_type': 'static',
        'use_reshaping': False, 'middle_layer_type': 'bilstm_attention',
    },
    'KETL': {
        'name': 'Ours-StaticLex',
        'model_name': None,
        'use_crf': True, 'use_lexicon': True, 'lexicon_type': 'static',
        'use_reshaping': False, 'middle_layer_type': 'bilstm_attention',
        'ablation_config': FULL_ABLATION,
        'adapter_only_finetune': False,
        'num_epochs_override': None,
    },
    'KETL-Cond': {
        'name': 'Ours-Cond',
        'model_name': None,
        'use_crf': True, 'use_lexicon': True, 'lexicon_type': 'static',
        'use_reshaping': False, 'middle_layer_type': 'bilstm_attention',
        'ablation_config': {'use_level': True, 'use_type': True, 'use_coord': True,
                            'use_mask': True, 'use_global_gate': True, 'gate_type': 'entropy'},
        'adapter_only_finetune': False,
        'num_epochs_override': None,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--seeds', default='42 2024 2025')
    ap.add_argument('--models', default='KETL,RoBERTaBiLSTMAttentionCRF')
    ap.add_argument('--sample-size', type=int, default=None)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split()]
    want = [m.strip() for m in args.models.split(',') if m.strip()]

    out_root = os.path.join(BASE, 'output_ner', 'e2_smoke' if args.smoke else 'e2_runs')
    os.makedirs(out_root, exist_ok=True)
    res_csv = os.path.join(out_root, 'e2_results.csv')

    cfg_ner.model_save_dir = os.path.join(out_root, '_shared', 'models')
    cfg_ner.log_dir = os.path.join(out_root, '_shared', 'logs')
    os.makedirs(cfg_ner.model_save_dir, exist_ok=True)
    os.makedirs(cfg_ner.log_dir, exist_ok=True)

    print(f"[E2] out_root={out_root} seeds={seeds} models={want} smoke={args.smoke}")

    # 断点续跑
    done = set()
    if os.path.exists(res_csv):
        with open(res_csv, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                done.add((row['seed'], row['model']))
    print(f"[E2] already done: {sorted(done)}")

    print("[E2] Loading GeoKnowledgeGraph ...")
    t0 = time.time()
    kg = GeoKnowledgeGraph(cfg_ner.data_dir, load_ownthink=cfg_ner.load_ownthink, skip_cache=False)
    print(f"[E2] kg loaded in {time.time()-t0:.0f}s, lexicon={len(kg.lexicon)}")
    print("[E2] Creating global LexiconMatcher ...")
    t0 = time.time()
    matcher = create_lexicon_matcher(cfg_ner, load_ownthink=cfg_ner.load_ownthink, kg_instance=kg)
    print(f"[E2] matcher ready in {time.time()-t0:.0f}s, cfg.lexicon_size={cfg_ner.lexicon_size}")

    sample_size = args.sample_size
    if args.smoke and sample_size is None:
        sample_size = 400
    train_data, dev_data, test_datasets = load_ner_datasets(sample_size=sample_size, use_dev_as_test=False)
    print(f"[E2] train={len(train_data)} dev={len(dev_data)} tests={ {k: len(v) for k, v in test_datasets.items()} }")

    tokenizer = AutoTokenizer.from_pretrained(cfg_ner.roberta_model_name, local_files_only=True)
    device = cfg_ner.device

    fieldnames = ['seed', 'model', 'best_dev_f1', 'train_hours', 'started_at']
    for ds in DATASETS:
        fieldnames += [f'{ds}_micro_f1', f'{ds}_macro_f1', f'{ds}_ent_f1']
    fieldnames += ['avg_micro_f1', 'avg_ent_f1']

    write_header = not os.path.exists(res_csv)
    f_out = open(res_csv, 'a', encoding='utf-8', newline='')
    writer = csv.DictWriter(f_out, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    for seed in seeds:
        seed_root = os.path.join(out_root, f'seed{seed}')
        cfg_ner.model_save_dir = os.path.join(seed_root, 'models')
        cfg_ner.log_dir = os.path.join(seed_root, 'logs')
        os.makedirs(cfg_ner.model_save_dir, exist_ok=True)
        os.makedirs(cfg_ner.log_dir, exist_ok=True)

        for key in want:
            if key not in MODELS:
                print(f"[E2] unknown model {key}, skip")
                continue
            if (str(seed), MODELS[key]['name']) in done:
                print(f"[E2] skip done: seed={seed} {key}")
                continue
            model_config = dict(MODELS[key])
            model_config['model_name'] = cfg_ner.roberta_model_name
            if args.smoke:
                model_config['num_epochs_override'] = 1
            model_name = model_config['name']
            use_lexicon = model_config['use_lexicon']
            lm = matcher if use_lexicon else None

            print(f"\n{'#'*70}\n[E2] seed={seed} model={model_name} use_lexicon={use_lexicon}\n{'#'*70}")
            set_random_seed(seed)
            t0 = time.time()
            try:
                train_ds = MultiTaskDataset(train_data, tokenizer, max_seq_length=cfg_ner.max_seq_length,
                                            lexicon_matcher=lm)
                dev_ds = MultiTaskDataset(dev_data, tokenizer, max_seq_length=cfg_ner.max_seq_length,
                                          lexicon_matcher=lm)
                history_path = os.path.join(cfg_ner.log_dir, f'history_{model_name}_seed{seed}.csv')
                trained_model, best_dev_f1, _ = train_single_ner_model(
                    model_config, train_ds, dev_ds, tokenizer, cfg_ner, history_path)
                hours = (time.time() - t0) / 3600.0

                row = {'seed': seed, 'model': model_name, 'best_dev_f1': best_dev_f1,
                       'train_hours': round(hours, 3), 'started_at': time.strftime('%Y-%m-%d %H:%M:%S')}
                micros, ents = [], []
                for ds in DATASETS:
                    tds = MultiTaskDataset(test_datasets[ds], tokenizer,
                                           max_seq_length=cfg_ner.max_seq_length, lexicon_matcher=lm)
                    loader = create_dataloader(tds, batch_size=cfg_ner.ner_eval_batch_size, shuffle=False)
                    er = evaluate_ner_model(trained_model, loader, cfg_ner.ner_id2label, device,
                                            use_crf=model_config['use_crf'])
                    row[f'{ds}_micro_f1'] = er['micro_f1']
                    row[f'{ds}_macro_f1'] = er['macro_f1']
                    micros.append(er['micro_f1'])
                    ent = entity_report(trained_model, tds, cfg_ner.ner_eval_batch_size, device,
                                        cfg_ner.ner_id2label)
                    row[f'{ds}_ent_f1'] = ent['f1']
                    ents.append(ent['f1'])
                    print(f"[E2] {ds}: micro={er['micro_f1']:.4f} macro={er['macro_f1']:.4f} "
                          f"ent_f1={ent['f1']:.4f}")
                    del tds, loader
                row['avg_micro_f1'] = float(np.mean(micros))
                row['avg_ent_f1'] = float(np.mean(ents))
                writer.writerow(row)
                f_out.flush()
                done.add((str(seed), model_name))
                print(f"[E2] DONE seed={seed} {model_name} dev={best_dev_f1:.4f} hours={hours:.2f}")
            except Exception as e:
                import traceback
                print(f"[E2] FAILED seed={seed} {model_name}: {e}")
                traceback.print_exc()
            finally:
                try:
                    del train_ds, dev_ds
                except Exception:
                    pass
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    f_out.close()
    print(f"[E2] all done. results -> {res_csv}")


if __name__ == '__main__':
    main()
