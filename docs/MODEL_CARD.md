# Model Card — SameSame AI Duplicate Detector

*Status: template — fill the measured numbers as experiments complete (notebook 03).*

## Overview

| | |
|---|---|
| System | Multimodal duplicate-listing detector (retrieval + pair decision + clustering) |
| Components | TF-IDF (word/char n-gram), OpenCLIP `ViT-B-32 laion2b_s34b_b79k`, FAISS flat IP, logistic-regression pair classifier, union-find clustering with variant-conflict veto |
| Training data | Shopee Product Matching (Kaggle), subset ≤30k listings, split by `label_group` |
| Intended use | Portfolio/POC: candidate generation and duplicate-cluster review support with a human in the loop |

## Intended use

- Surfacing *candidate* duplicate listings for human catalog review.
- Benchmarking multimodal retrieval/fusion approaches on marketplace data.

## Out of scope

- Fully automated merging of listings without human review.
- Fraud/abuse enforcement decisions taken directly from model output.
- Catalogs whose duplicate semantics depend on fields this model never sees
  (price tiers, seller identity, bundle contents).

## Metrics

| Layer | Metric | Value | Test set |
|-------|--------|-------|----------|
| Retrieval | Recall@50 / candidate coverage | *(TBD)* | held-out label_groups |
| Pair | Precision / Recall / F1 / PR-AUC | *(TBD)* | candidate pairs on test split |
| Cluster | B-cubed P / R / F1 | *(TBD)* | test-split groups |
| Efficiency | embedding throughput, p95 search latency, index size | *(TBD)* | 10k–30k subset |

## Known failure modes

1. **Variant conflation** — visually identical products differing only in
   capacity/size/color. Mitigated (not solved) by the numeric-unit conflict veto;
   color/edition words are not vetoed yet.
2. **Transitive over-merge** — A≈B, B≈C chains merging A with C. Conflict vetoes
   plus cluster-size warnings reduce this; a max-diameter rule is future work.
3. **Language imbalance** — CLIP text encoding is weakest for Thai/Indonesian
   mixed-script titles; TF-IDF char n-grams partially compensate.
4. **Zero-vector images** — corrupt images embed as zeros and can never match;
   they are logged and should be routed to manual review.

## Ethical & operational considerations

- Merging distinct sellers' listings can shift traffic/revenue between them —
  false merges have a real business cost; keep a human review queue for
  low-margin scores and outsized clusters.
- Dataset is used under Kaggle competition rules; no listing data, images, or
  personally identifying seller information may be redistributed with this repo.
- Score thresholds encode a precision/recall trade-off that must be re-tuned per
  deployment; document the chosen operating point and its cost rationale.
