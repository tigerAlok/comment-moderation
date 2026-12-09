# Hybrid AI Comment Moderation System

A 4-layer moderation pipeline for a creator/community platform handling **~10,000 comments/day**.
It classifies comments as **Safe / Toxic / Insult / Threat / Identity Attack / Severe Toxic**, sends
**only ambiguous comments to an LLM**, and routes anything ban-worthy to a **human review queue** —
never auto-banning from a model alone.

Trained and evaluated on the **real Jigsaw Toxic Comment dataset** (159,571 comments).

[![Live Demo](https://img.shields.io/badge/%F0%9F%9A%80_Live_Demo-Streamlit-ff4b4b?style=flat-square)](https://comment-moderation-arh2lta65dylxbx4q9vhpt.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.13-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-f7931e?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

**🔗 Live demo:** https://comment-moderation-arh2lta65dylxbx4q9vhpt.streamlit.app — type any comment and watch it
route through the layers. Or run locally with `streamlit run app.py`.

![Demo: a threat comment routed to human review](docs/demo.jpg)

---

## Try the live demo

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

Opens a browser app where you can type any comment and see the full decision (label, action,
which layer decided, confidence, path taken, whether it hit the human queue, LLM cost). It also
shows the 3-system comparison table and the EDA plots. Runs in **mock LLM mode** — no API key,
no cost.

---

## TL;DR — headline results

- **~90%** of comments are handled **without any LLM call** (rules + confident ML).
- The hybrid sends only **~21%** of comments to the LLM → **~79% cheaper** than LLM-only
  (**~$0.17 vs ~$0.82 per 10,000 comments**) and **~4.7× lower latency**.
- **Fewest false positives** and **fewest identity-term false positives** of the three systems tested
  (identity FP: hybrid **35** vs ML-only **121** vs LLM-only 74).
- Ships with **28 unit tests**, a one-command end-to-end runner, and a live single-comment CLI.

| system (31,915 test comments) | macro-F1 | toxic-F1 | false pos | false neg | LLM calls/10k | cost/10k | latency* | identity FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A) ML-only | **0.469** | **0.730** | 1,534 | 473 | 0 | $0 | **0.2 ms** | 121 |
| B) LLM-only | 0.367 | 0.621 | 462 | 1,541 | 10,000 | $0.82 | 1,200 ms | 74 |
| **C) Hybrid** | 0.384 | 0.650 | **284** | 1,515 | **2,133** | **$0.17** | 256 ms | **35** |

\* modeled avg per comment (assumes 1,200 ms per real LLM call; the open-source demo runs the LLM
layer in **mock mode**, so LLM-quality rows are illustrative — see [Limitations](#limitations--honest-caveats)).

---

## Architecture

```
                    comment
                       |
                       v
 [Layer 1] Rules  (regex threats, slur list, benign short replies)   --> allow / flag -------+
   cheap, high-precision                                                                     |
                       | unresolved                                                          |
                       v                                                                    |
 [Layer 2] TF-IDF + Logistic Regression                              --> confident? --------+
   cheap, fast, interpretable                                                                |
                       | ambiguous (top prob < 0.60)                                        |
                       v                                                                    |
 [Layer 3] LLM  (DeepSeek deepseek-flash, JSON label + reason)                              |
   expensive, only for the ambiguous middle                                                 |
                       |                                                                    |
                       v                                                                    v
 [Layer 4] Human review queue  (threat / severe_toxic / identity_attack)  <---- high-risk ----+
   final decision; never auto-ban
```

**Why hybrid (the core idea).** Sending every comment to an LLM is slow and costly; a keyword filter
blocks harmless comments and misses subtle toxicity. So we let each layer do what it is cheapest at:
rules catch the obvious ~1%, a linear model handles the bulk with calibrated confidence, and the LLM
is reserved for the genuinely ambiguous minority. Measured savings vs LLM-only: **~79% fewer calls and
~4.7× lower latency**, with **fewer false positives** than either single model.

---

## Dataset

**Source:** [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
(Kaggle). See [`DATA_SETUP.md`](DATA_SETUP.md) for download steps. Alternative: Civil Comments.

`train.csv`: **159,571 comments**, 8 columns, **no missing values**.

Raw labels are **multi-label** (a comment can be toxic *and* insulting). We collapse to one label by
**priority (worst wins):** `threat > severe_toxic > identity_attack > insult > toxic > safe`.
(`obscene` is intentionally not mapped — it overlaps heavily with `toxic`.)

| raw label | count | % | → collapsed class |
|---|---:|---:|---|
| safe (no label) | 143,663 | 90.03% | safe |
| toxic | 15,294 | 9.58% | toxic |
| insult | 7,877 | 4.94% | insult |
| obscene | 8,449 | 5.29% | (not mapped) |
| identity_hate | 1,405 | 0.88% | identity_attack |
| severe_toxic | 1,595 | 1.00% | severe_toxic |
| threat | 478 | 0.30% | threat |

The **~90% safe** imbalance is the central difficulty: accuracy is meaningless, so we optimize **F1**
and track **false positives/negatives** separately. Split: stratified **80/20** → 127,656 train /
31,915 test (frozen to `data/processed/test_split.csv`).

---

## Project structure

```
comment-moderation/
├── app.py                 # Streamlit demo (live try-a-comment app)
├── .streamlit/config.toml # Streamlit theme
├── src/
│   ├── config.py          # paths, label taxonomy, thresholds, DeepSeek pricing
│   ├── data_loader.py     # load Jigsaw + multi-label -> single-label collapse + split
│   ├── lexicons.py        # threat patterns, slur list, benign allowlist
│   ├── rules.py           # Layer 1: apply_rules()
│   ├── ml_model.py        # Layer 2: TF-IDF + LogisticRegression pipeline
│   ├── llm_review.py      # Layer 3: DeepSeek reviewer + MOCK mode + cost estimator
│   ├── human_queue.py     # Layer 4: CSV review queue (enqueue / dedupe / summary)
│   └── pipeline.py        # moderate(text): runs all layers in order
├── scripts/
│   ├── run_all.py         # end-to-end runner
│   ├── run_eda.py         # EDA (plots + CSVs)
│   ├── run_rules.py       # Layer-1 evaluation
│   ├── train_ml.py        # Layer-2 training + evaluation + threshold study
│   ├── run_llm_layer.py   # Layer-3/4 on ambiguous comments + cost estimate
│   ├── compare_systems.py # 3-system comparison + identity-FP log
│   ├── moderate_cli.py    # try one comment live
│   └── demo_pipeline.py   # example comments through the pipeline
├── tests/                 # 28 unit tests (rules, LLM mock, queue, pipeline)
├── docs/demo.jpg          # screenshot used in this README
├── data/{raw,processed}/  # dataset (gitignored)
├── models/                # saved pipeline (ml_pipeline.joblib is committed for the demo)
├── outputs/               # metrics, tables, plots, logs
├── review_queue/          # human review CSV
├── DATA_SETUP.md
├── requirements.txt       # runtime deps (web app + pipeline)
├── requirements-dev.txt   # + EDA / training / data download
└── .env.example
```

---

## Setup

```powershell
pip install -r requirements.txt       # just the web app / pipeline
pip install -r requirements-dev.txt   # + EDA, training, data download (full project)
```

**Data:** download the Jigsaw dataset into `data/raw/train.csv` (full steps in [`DATA_SETUP.md`](DATA_SETUP.md)).

**LLM key (optional):** the pipeline runs fully in **mock mode** with no key. To use the real API,
copy `.env.example` → `.env` and set `DEEPSEEK_API_KEY`. Model: **`deepseek-flash`**
(`deepseek-chat` was retired on 2026-07-24).

---

## How to run

```powershell
# Everything end-to-end (mock LLM, free)
python scripts/run_all.py

# Individual steps
python scripts/run_eda.py            # EDA plots + summary
python scripts/run_rules.py          # Layer-1 coverage/precision
python scripts/train_ml.py           # train + evaluate Layer 2
python scripts/run_llm_layer.py      # LLM on ambiguous + human queue (add --api for real)
python scripts/compare_systems.py    # 3-system comparison table

# Try one comment through the full pipeline
python scripts/moderate_cli.py "you are an idiot"
python scripts/moderate_cli.py --interactive

# Tests
python -m unittest discover -s tests
```

### Deploy the demo (free) — Streamlit Community Cloud
1. Push this repo to GitHub (see below).
2. Go to <https://share.streamlit.io> → **New app** → pick your repo.
3. **Main file path:** `app.py` · **Python version:** **3.13** (⚠️ do *not* use 3.14 —
   `scikit-learn 1.7.0` has no wheel for it and the build fails compiling scipy).
4. Deploy. You get a public URL like `https://your-app.streamlit.app` — put it in the README under
   "Live demo" and on your resume.

> The trained model (`models/ml_pipeline.joblib`, ~5 MB) is committed on purpose so the cloud demo
> works without you uploading anything. The 18 MB raw data and generated predictions stay gitignored.
> `requirements.txt` is kept to the app's runtime deps; EDA/training extras live in
> `requirements-dev.txt`.

---

## Results

### EDA (Step 2)
- Median comment length **205 chars**; **11.2%** are ≤ 50 chars (cheap for rules).
- Highest-support toxic words per class (document-frequency log-odds):
  - toxic: bullshit, sucks, crap, pathetic, moron
  - insult: idiot, asshole, retard, bitch, moron
  - threat: **kill, die, burn, rape** (clear, but only 478 positives)
  - identity_attack: slurs + gay, jew, homosexual
  - severe_toxic: profanity
- **Identity terms are often benign:** `religion` 93.5%, `christian` 92.5%, `black` 85.1%, but
  `gay` only **40.8%** benign → words alone are not enough (motivates the LLM/human layers).

### Layer 1 — rules (all 159,571 comments)
| outcome | count | % | precision |
|---|---:|---:|---:|
| allow (benign) | 54 | 0.03% | **1.00** |
| flag → human | 1,427 | 0.89% | 86.8% toxic (46.6% high-risk) |
| unresolved → ML | 158,090 | 99.07% | — |

Rules catch **38.9%** of real threats. They are a **high-precision, low-coverage safety net** by design.

### Layer 2 — TF-IDF + Logistic Regression (rule-unresolved test, 31,621)
| metric | value |
|---|---:|
| accuracy | 0.903 |
| macro-F1 | 0.456 |
| weighted-F1 | 0.913 |
| binary-toxic F1 | 0.719 (P 0.622 / R 0.851) |
| false positives / negatives | 1,519 / 440 |

Per-class F1: safe 0.965, insult 0.470, toxic 0.386, severe_toxic 0.318, identity_attack 0.325,
threat 0.275. Confidence threshold **0.60** → **21.5%** of comments escalate to the LLM; confident
78.5% are **~99% accurate**.

### Layers 3–4 — LLM + human queue
The ambiguous 6,809 comments go to the LLM; high-risk results (threat / severe_toxic /
identity_attack) from **either** ML or LLM are queued for humans. This run enqueued **462**
(severe_toxic 224, identity_attack 196, threat 42) — nothing auto-banned.

### 3-system comparison (Step 7)
See the headline table above. Key findings:
- **Cost/latency:** hybrid uses **21%** of the LLM calls → **~79% cheaper** and **~4.7× faster**
  than LLM-only.
- **False positives:** hybrid has the fewest FP overall and **~3.5× fewer identity-term FP** than ML-only.
- **Recall under mock:** the mock LLM is precision-biased, so hybrid/LLM-only show higher false
  negatives — a real LLM should recover much of this; the framework makes it measurable.
- **Identity-term false positives** are logged per system to
  `outputs/identity_false_positives.csv` (230 cases total). These are benign comments that merely
  mention a group — or quote an organization/slur name — exactly the failure mode worth auditing.

---

## What failed / lessons learned

- **Raw log-odds surfaced junk.** First "top toxic words" run returned typos like `buttsecks`
  because rare one-class words score huge. Fixed with **document frequency + minimum support +
  repeated-character filtering**.
- **Over-eager threat rules.** Early patterns flagged "you are dead" and verbs like *beat/burn*
  (gaming/idioms) at only **35–48% precision**. Tightening (require threat idioms; drop ambiguous
  verbs) raised precision to 61–95%.
- **`liblinear` multiclass is deprecated** → wrapped in `OneVsRestClassifier`. This changed
  probability calibration (less peaked), so the confidence threshold was **retuned from 0.75 → 0.60**
  (21.5% ambiguous vs 36%).
- **Mock LLM has a recall gap.** It slashed false positives (1,466→183 on the ambiguous set) but
  defaulted to "safe" too often, raising false negatives. Honest takeaway: mock validates *plumbing
  and cost*, not LLM quality.
- **Profanity ≠ toxicity.** "fuck yeah, this is great" is not flagged; only directed insults/threats are.
- **Single-label collapse loses information.** Priority ordering discards secondary labels; a future
  version should predict multi-label and derive severity separately.

---

## Testing

```powershell
python -m unittest discover -s tests   # 28 tests, all passing
```

Covers: rule precision/word boundaries (e.g., "spic" ≠ "spicy"), profanity-not-toxic, the LLM mock,
cost estimation, human-queue dedupe, and the end-to-end pipeline paths (rules / ML / LLM).

---

## Cost notes

Pricing used (deepseek-flash, **peak**, USD per 1M tokens, Dec 2026):
**$0.30 input / $0.006 cached input / $1.20 output** (off-peak is half).
Cost = calls × (input_tokens·input_price + output_tokens·output_price), with tokens measured from
the run. Estimated per 10,000 incoming comments:

| | LLM calls | cost |
|---|---:|---:|
| Hybrid (ambiguous only) | ~2,133 | **~$0.17** |
| LLM-only (everything) | 10,000 | ~$0.82 |

Prices change — re-check the DeepSeek pricing page before production.

---

## Limitations & honest caveats

- **Mock LLM.** Without an API key, Layer 3 is a deterministic heuristic stand-in. All LLM-dependent
  numbers (B/C quality) are **illustrative**, not real model performance.
- **Dataset bias.** Jigsaw has known annotation bias and domain skew (Wikipedia-era comments); results
  won't transfer directly to a live creator platform.
- **Single-label simplification** and a **static lexicon** (maintained moderation lexicons are better).
- **Not production-ready**: no persistence/DB, no reviewer UI, no rate-limit/cost guardrails, no
  fairness audit, and thresholds need tuning on real traffic.
- **Human review is a CSV**, fine for a demo, not for a real moderation team.

---

## What I'd improve next

1. **Run the real DeepSeek layer** and calibrate per-class thresholds; measure actual recall/precision
   and cost on real traffic.
2. **Multi-label head** instead of single-label collapse; separate "is it toxic?" from "how severe?".
3. **Active learning**: feed human-queue decisions back into Layer 2 to improve the ambiguous region.
4. **Better text features** (char n-grams, word embeddings) and per-class decision thresholds.
5. **Fairness audit** on identity mentions across groups; track identity-term FP as a first-class metric.
6. **Production plumbing**: DB-backed queue, reviewer UI, audit logs, cost/rate guardrails, caching,
   batch inference, and monitoring/alerting.
7. **Evaluate on Civil Comments** (has identity-group breakdowns) for a stronger fairness story.

---

## Acknowledgements

Dataset: Jigsaw / Kaggle Toxic Comment Classification Challenge. LLM: DeepSeek (`deepseek-flash`,
OpenAI-compatible API). Built with Python, pandas, scikit-learn, matplotlib.
