# SameSame AI — Multimodal Marketplace Duplicate Detector

Find duplicate product listings across a marketplace using **text + image**
signals: TF-IDF baseline → OpenCLIP embeddings → FAISS candidate retrieval →
pair scoring with variant-conflict features → graph clustering.

**Why it matters:** marketplaces carry the same product listed by many sellers
under different spellings, languages, and photos. Duplicates degrade search
quality, price comparison, catalog operations, and fraud detection. The hard
part is doing *both* high-recall candidate retrieval **and** high-precision
pair decisions — without merging a 128GB phone into its 256GB sibling.

> 📸 *Demo GIF / screenshots land here after Day 5 (see `notebooks/04_demo.ipynb`).*

## Architecture

```mermaid
flowchart LR
    A[Listing<br/>image + title] --> B[Clean /<br/>normalize]
    B --> C1[TF-IDF<br/>word+char n-gram]
    B --> C2[OpenCLIP<br/>image embedding]
    B --> C3[OpenCLIP<br/>text embedding]
    C1 --> D[Candidate union<br/>FAISS top-k per modality]
    C2 --> D
    C3 --> D
    D --> E[Pair scorer<br/>fusion / classifier<br/>+ variant conflicts]
    E --> F[Graph clustering<br/>+ conflict veto]
    F --> G[Search UI /<br/>cluster review]
```

Design principles: **baseline-first**, **artifact-first** (every stage saves and
reloads — no hidden notebook state), **evaluation by layer** (retrieval, pair,
cluster metrics measured separately), **free-compute aware** (cached float16
embeddings, CPU fallbacks everywhere).

## Quick start

```bash
# CPU-only setup — full pipeline + tests work without GPU or FAISS
make setup           # python3.11 -m venv .venv && pip install -e ".[dev]"
make test            # 71 tests, <1s, no data download needed
make lint

# Real data (requires Kaggle credentials — see .env.example)
.venv/bin/pip install kaggle
.venv/bin/python scripts/download_data.py --out data/shopee

# E0 text baseline on the real test split -> artifacts/metrics/
.venv/bin/python scripts/run_baseline.py --config configs/base.yaml

# Demo UI (text search works CPU-only; image search needs cached embeddings)
make app
```

**Colab GPU path:** open the repo in VS Code with the
[Colab extension](https://marketplace.visualstudio.com/items?itemName=GoogleColab.colab-vscode),
connect a GPU runtime, then run `notebooks/02_model_experiments.ipynb` to
compute OpenCLIP embeddings. Caches land in `artifacts/embeddings/` (float16,
keyed by model + id order) and every later stage — including the app — runs
CPU-only from those caches.

## Repository layout

```
configs/          base.yaml + experiment overrides (merged recursively)
notebooks/        00 data -> 01 EDA/baseline -> 02 experiments -> 03 eval -> 04 demo
src/samesame/     data, text_baseline, embeddings, retrieval, pairs,
                  clustering, evaluate, pipeline, config, utils
tests/            CPU-only suite incl. end-to-end smoke on a synthetic marketplace
scripts/          download_data.py, run_baseline.py
app/              Gradio demo (input-validated, localhost by default)
artifacts/        metrics/ figures/ samples/ (small, reviewable) — heavy caches gitignored
```

## Experiment ladder

| ID | Approach | Question it answers |
|----|----------|---------------------|
| E0 | TF-IDF (word+char) + cosine | how far classical text goes on names/codes |
| E1 | OpenCLIP image embeddings | catching same product photographed differently |
| E2 | OpenCLIP/multilingual text embeddings | semantics across languages, variant risk |
| E3 | Late fusion (weighted image+text) | explainable multimodal baseline |
| E4 | Pair classifier on similarity+conflict features | learned threshold, calibration |
| E5 | Graph clustering + variant-conflict veto | stopping transitive over-merge |

Evaluation is layered: **Recall@K / candidate coverage** (retrieval), **P/R/F1 +
PR-AUC** (pair), **B-cubed** (cluster), plus latency/index-size notes. The
regression suite pins hand-computed metric values and proves the numeric-unit
veto measurably reduces variant over-merge (`tests/test_smoke.py`).

## Results

| Experiment | Recall@50 | Pair F1 | B-cubed F1 | Notes |
|------------|-----------|---------|------------|-------|
| E0 text baseline | *(run Day 1)* | | | reference bar |
| E3 late fusion | *(run Day 3)* | | | |
| E4 pair classifier | *(run Day 3–4)* | | | |

*(Numbers land here from `artifacts/metrics/` as the 3–5 day plan executes;
the table is generated in `notebooks/03_evaluation.ipynb`.)*

## Data, licenses, limitations

- **Dataset:** [Shopee Product Matching](https://www.kaggle.com/c/shopee-product-matching)
  (Kaggle) — governed by competition rules; not redistributed in this repo.
  `scripts/download_data.py` fetches it with your own Kaggle credentials.
- **Models:** OpenCLIP weights (e.g. `ViT-B-32 / laion2b_s34b_b79k`) under their
  respective licenses.
- **Limitations:** research/portfolio prototype. Embeddings can conflate product
  variants; the numeric-unit veto is a heuristic, not a guarantee. Thresholds are
  tuned on one dataset subset and need recalibration per catalog. See
  [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Security & governance

- No secrets in code or notebooks — credentials via env vars / `.env`
  (gitignored, template in `.env.example`).
- Demo app validates inputs (query length, image size/type/integrity), binds to
  localhost, and never writes user uploads to persistent storage.
- Embedding caches are versioned by model + id-order hash and rejected on
  mismatch — no silently stale vectors.
- Full provenance in every metrics artifact: config files, split, timestamps.

## Roadmap to production (talking points, not shipped)

POC (this repo) → MVP: separate inference service, config registry, batch eval,
container + CI → Production: managed vector index (IVF/HNSW), incremental
indexing with id↔vector mapping, drift monitoring on similarity distributions,
human review queue for low-margin matches, rollback + cost/SLA governance.

## License

MIT for the code (see [LICENSE](LICENSE)). Dataset and model weights keep their
own licenses/terms — verify before commercial use.
