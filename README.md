# KETL & zhwiki-geocode

Knowledge-Enhanced Toponym Labeling for Chinese social-media text, and the first large Chinese toponym geocoding benchmark with gold coordinates.

## What this repository contains

1. **KETL** — a RoBERTa-based toponym recognizer with a spatial-aware lexicon adapter that injects four dimensions of geographic knowledge (lexical identity, administrative hierarchy, entity type, coordinates) through a single-scalar global gate.
2. **KETL-Cond** — a conditional variant that routes lexicon information only to high-uncertainty tokens via a learnable entropy gate.
3. **zhwiki-geocode** — a Chinese toponym geocoding benchmark built fully automatically from Chinese Wikipedia (1.89M sentences, 2.99M mentions with gold coordinates), with a most-popular (MP) baseline, an ambiguity-stratified evaluation sample (4,000 mentions), and evaluation scripts.
4. **Reproducible multi-seed experiments** — clean-data three-seed NER evaluation with paired significance tests, long-tail analysis, GeoEAG auxiliary evaluation, and end-to-end recognition-to-coordinate evaluation.

## Key results

| Task | Baseline | KETL | KETL-Cond |
|---|---|---|---|
| NER avg entity F1 (3 seeds, 4 datasets) | 0.8664 | 0.8646 (n.s., t=-0.724) | 0.8615 (seed 42) |
| Toponym resolution Acc@1 (zhwiki-geocode) | MP: 0.9310 | 0.6628 (pure context) | 0.6715 (pure context) |
| Hybrid (context + frequency, lambda=1.0) | — | 0.9315 | **0.9317** |

- On general Chinese NER, the geographic lexicon yields no significant average gain over a strong RoBERTa-BiLSTM-Attention-CRF baseline; its value concentrates in low-frequency geographic entities and in downstream geocoding.
- The MP frequency baseline resolves 93.1% of mentions; pure context scorers recover 27.5-30.8% of the cases MP misses; the hybrid slightly surpasses MP.

## Repository structure

```
├── cli.py / train.py / ner_experiment.py / evaluation.py    # training & NER evaluation
├── models.py                                                # NERModel, LexiconAdapter, KETL-Cond entropy router
├── data_utils.py / geo_knowledge.py                         # gazetteer matcher & geographic knowledge graph
├── geocoding_eval.py                                        # coordinate gazetteer (522,179) & Geocoder
├── e2_multiseed.py / e3_longtail.py                         # multi-seed + long-tail experiments
├── build_zhwiki_geocode.py                                  # benchmark construction (two-pass)
├── make_eval_sample.py / make_mp_counts.py / eval_zhwiki_geocode.py
├── eval_geoeag_lexicon.py                                   # GeoEAG auxiliary baseline
├── data/zhwiki_geocode/                                     # benchmark sample + candidate lists
├── external_baselines/                                      # LEBERT / SoftLexicon / FLAT / NFLAT4CNER
└── scripts/                                                 # run scripts for all baselines
```

## Requirements

- Python 3.13, PyTorch 2.11+ (CUDA optional), transformers 5.x
- `chinese-roberta-wwm-ext` from Hugging Face (configurable in `config.py`)
- Gazetteer data: GeoNames China (`CN.txt`), administrative divisions, ownthink KG (see `data/README`)

## Quick start

```bash
# 1. Data preparation (generates clean unified BIO jsonl)
python data_preprocess.py

# 2. Train KETL (seed 42) and evaluate on CLUENER/MSRA/Weibo/CMNER
python e2_multiseed.py --seeds 42 --models KETL

# 3. Toponym resolution on zhwiki-geocode
python eval_zhwiki_geocode.py \
  --data data/zhwiki_geocode/zhwiki_eval_sample.jsonl \
  --ckpt output_ner/e2_runs/seed42/models/ner_model_Ours-StaticLex.pt
```

## Benchmark download

The full corpus (664 MB) and checkpoints (640 MB each) are distributed via Hugging Face / releases; the evaluation sample is included in `data/zhwiki_geocode/`.

## Citation

If you use the benchmark or the code, please cite:

```
Yang, Z., Liang, Q., Shang, Y., & Liu, X. (2026).
Toponym Recognition and Geocoding from Social Media Text:
A Knowledge-Enhanced End-to-End Framework and a Chinese Toponym Geocoding Benchmark.
```

## License

Code: MIT. Benchmark: CC BY 4.0.
