# PROJECT_LOG — บันทึกการขึ้นโปรเจกต์ SameSame AI

> บันทึกว่าทำอะไรไปบ้าง ตัดสินใจอะไร เพราะอะไร และเหลืออะไรต้องทำต่อ
> อ้างอิงแผนหลักจาก `04_SameSame_AI_Multimodal_Matching_Plan.docx`

---

## 2026-07-18 — Bootstrap โครงการทั้งหมด (Day 0 ตามแผน)

### สรุปผลลัพธ์

ขึ้นโครง repository ครบตาม Section 9 ของแผน พร้อมโค้ด production-grade ใน
`src/samesame/` ที่ **ผ่านเทสต์ 71 ตัว (CPU-only, <1 วินาที)** และ **ruff lint
สะอาดทั้งหมด** โดยยังไม่ต้องดาวน์โหลดข้อมูลจริงหรือใช้ GPU

### สิ่งที่สร้าง

#### 1. โครงสร้าง repo + engineering hygiene

| ไฟล์/โฟลเดอร์ | หน้าที่ |
|---|---|
| `pyproject.toml` | package `samesame` + optional extras (`faiss`, `gpu`, `app`, `dev`), ruff + pytest config |
| `requirements.txt` / `requirements-gpu.txt` | แยก CPU core กับ GPU (torch, open_clip) ตามแผน Section 4 |
| `configs/base.yaml` + `configs/experiment.yaml` | config แบบ declarative, merge ซ้อนกันได้, มี validation (fusion weights ต้องรวม ~1.0, threshold ต้องอยู่ใน [0,1]) |
| `Makefile` | `make setup / test / lint / smoke / app` |
| `.github/workflows/ci.yml` | CI รัน lint + tests บน Python 3.9 และ 3.11 ทุก push/PR |
| `.gitignore` | กันข้อมูล/model/cache ขนาดใหญ่ + secret ออกจาก Git แต่เก็บ metrics JSON / figures ขนาดเล็กไว้ review ได้ |
| `.env.example` | template Kaggle credentials (ห้าม commit `.env` จริง) |
| `LICENSE` | MIT + NOTICE เรื่อง dataset/model license |

#### 2. โมดูลหลัก `src/samesame/` (map กับ experiment ladder E0–E5)

| โมดูล | ครอบคลุม | จุดออกแบบสำคัญ |
|---|---|---|
| `data.py` | Data Prep | normalize title แบบไม่ทำลายเลขรุ่น/หน่วย (NFKC + แยก "128gb"→"128 gb"), **group split ตาม `label_group` พร้อม assert กัน leakage**, subsample แบบเก็บทั้ง group, `numeric_conflict()` ตรวจ variant ขัดแย้ง |
| `text_baseline.py` | E0 | TF-IDF word(1,2) + char_wb(2,4) ต่อกัน, cosine top-k แบบ batch (memory-bounded), `pairwise_cosine` สำหรับ pair features, fuzzy ratio จาก rapidfuzz |
| `embeddings.py` | E1/E2 | OpenCLIP wrapper — lazy import (CPU/CI ไม่ต้องมี torch), **cache float16 มี integrity check** (model + pretrained + ลำดับ id ผ่าน sha256 — cache เก่า/สลับลำดับถูกปฏิเสธ), รูปเสียได้ zero vector ไม่ทำให้ run ล่ม |
| `retrieval.py` | FAISS candidates | `VectorIndex` abstraction: FAISS `IndexFlatIP` หรือ sklearn fallback (ranking เหมือนกันเพราะ vector ถูก L2-normalize), `union_candidates` รวม top-k หลาย modality เพื่อ recall สูง, `coverage_report` วัดเพดาน recall |
| `pairs.py` | E3/E4 | 7 pair features (image/text/tfidf cosine, fuzzy, jaccard, numeric_conflict, length_ratio), late fusion แบบ weighted, `PairClassifier` (logistic regression + scaler, save/load, อ่าน coefficients ได้) |
| `clustering.py` | E5 | union-find + **numeric-conflict veto ตัด edge ที่หน่วยขัดแย้งก่อน merge** (กัน transitive over-merge ตาม Risk Section 13), cluster summary + เตือน cluster โตผิดปกติ |
| `evaluate.py` | Evaluation Section 7 | Recall@K, pair P/R/F1 + PR-AUC + false merge/miss counts, **B-cubed** สำหรับ cluster, PR curve points, hard-negative mining |
| `pipeline.py` | end-to-end | orchestrator เดียวที่ notebook/app/test ใช้ร่วมกัน — ไม่มี hidden state, รับ modality เท่าที่มี (text-only ก็รันได้ = E0 path) |
| `config.py`, `utils.py` | — | YAML merge + validation, seeding, logging, JSON artifacts, hashing, Timer |

#### 3. Tests (`tests/` — 71 ตัว, CPU-only, ไม่ต้องมีข้อมูลจริง)

- Synthetic marketplace 16 listings 4 กลุ่ม โดย **g1 (iPhone 128GB) กับ g2 (256GB)
  จงใจใช้ embedding centroid เดียวกัน** = hard negative ตามแผน
- `test_smoke.py` รัน pipeline ทั้งเส้นแล้ว assert แยกชั้น: candidate recall ≥ 0.95,
  pair F1, B-cubed F1 และ **พิสูจน์ว่า veto เพิ่ม cluster precision จริง**
  (เทียบ run ที่ปิด veto)
- Metric ทุกตัวมี hand-computed test case (B-cubed, pair metrics, Recall@K)
- ครอบคลุม: normalization ไทย, กัน split leakage, FAISS/sklearn save-load
  roundtrip, cache integrity (ปฏิเสธเมื่อ id สลับ/เปลี่ยน model), config validation

#### 4. App + Scripts + Notebooks

- `app/app.py` — Gradio demo: ค้นด้วยชื่อ (ทำงาน CPU-only) / ค้นด้วยรูป (ใช้
  embedding cache), **input validation ครบ** (จำกัดความยาว query 300 ตัวอักษร,
  รูป ≤5MB เฉพาะ JPG/PNG/WebP + `PIL.verify()`), bind localhost เท่านั้น
- `scripts/download_data.py` — ดาวน์โหลด Shopee dataset ผ่าน Kaggle API,
  ไม่แตะ/ไม่พิมพ์ credentials, ตรวจไฟล์ครบหลัง extract, เตือนเรื่อง license
- `scripts/run_baseline.py` — รัน E0 บนข้อมูลจริง เขียน metrics JSON พร้อม
  provenance (config, split, timestamp) ลง `artifacts/metrics/`
- `notebooks/00–04` — skeleton ตรงตามหน้าที่ใน Section 9 พร้อม runtime-check
  cell, exit criteria ของแต่ละวัน และ TODO ชี้ไปยังฟังก์ชันใน `src/`

#### 5. เอกสาร

- `README.md` — problem/impact, mermaid architecture, quick start (CPU + Colab
  GPU path), experiment ladder, ตารางผลลัพธ์ (รอเติมจาก run จริง), license/
  limitation, security & governance, production roadmap
- `docs/MODEL_CARD.md` — intended use / out-of-scope / failure modes / ethical
  considerations (template รอเติม metrics)
- `PROJECT_LOG.md` — ไฟล์นี้

### การตัดสินใจสำคัญ (และเหตุผล)

1. **แยก package เป็น 9 โมดูลแทน 4 ไฟล์ตามแผน** — แผนระบุ `data/model/evaluate/utils`
   แต่แยกตามขั้นของ pipeline ทำให้ test/debug แยกชั้นได้ตรงกับหลัก
   "Evaluation by layer" ของแผนเอง
2. **ทุก heavy dependency เป็น lazy/optional** — torch, open_clip, faiss, gradio
   ไม่ถูก import ตอนโหลด package → CI และ smoke test เร็วและเบา ตามหลัก
   "Free-compute aware"
3. **Embedding cache มี integrity check** — hash ลำดับ posting_id + ชื่อ model;
   ป้องกัน bug คลาสสิก "embedding ไม่ตรงกับ listing หลัง batching/cache"
   (Test Matrix ใน Section 7 ของแผนระบุ case นี้ไว้)
4. **Veto ที่ชั้น clustering ไม่ใช่ชั้น scoring** — numeric conflict ไม่ถูกถ่วงลบใน
   fusion score แต่ตัด edge ตรง ๆ ก่อน union → อธิบายง่าย, วัดผลได้แยกชั้น,
   ปิด/เปิดได้จาก config
5. **sklearn fallback ให้ FAISS** — vector ถูก normalize แล้ว inner product =
   cosine ทั้งสอง backend → ranking เหมือนกัน สลับได้โดยผลไม่เปลี่ยน

### Bug ที่เจอระหว่างทำและวิธีแก้

1. **สระไทยหายตอน normalize** — combining marks (Mn เช่น ื ั) ไม่ใช่ `\w`
   ทำให้ regex ตัดทิ้ง ("เคสมือถือ" → "เคสม อถ อ") → แก้เป็น filter ที่เก็บ
   `isalnum() / isspace() / Unicode category M*` (มี test กันถอยหลัง)
2. **"20W" ถูก normalize เป็น "2"** — โค้ด strip เลขศูนย์ท้ายเพื่อ normalize
   ทศนิยม (1.50→1.5) แต่ไปโดนจำนวนเต็ม → แก้ให้ strip เฉพาะเมื่อมีจุดทศนิยม

### ผลการ verify

```
pytest:  71 passed in 0.75s   (รวม FAISS backend จริงหลังติดตั้ง faiss-cpu 1.14.3)
ruff:    All checks passed!
E2E:     scripts/run_baseline.py บน toy data 144 rows →
         candidate_recall=1.000, veto ตัด 5/31 edges, metrics JSON เขียนครบ
```

### สิ่งที่ยังไม่ได้ทำ (ตามแผน Day 0–5)

- [ ] **Day 0:** ดาวน์โหลด Shopee dataset จริง (ต้องใช้ Kaggle credentials ของผู้ใช้ +
      ยอมรับ competition rules) แล้วรัน `notebooks/00` บันทึก data manifest
- [ ] **Day 1:** EDA จริง + รัน E0 baseline บนข้อมูลจริง → เติมตาราง Results ใน README
- [ ] **Day 2:** คำนวณ OpenCLIP embeddings บน Colab GPU → cache ลง
      `artifacts/embeddings/`
- [ ] **Day 3:** E3 fusion + E4 pair classifier + เลือก threshold จาก PR curve
- [ ] **Day 4:** error analysis + conflict gallery + เติม MODEL_CARD
- [ ] **Day 5:** demo GIF/screenshots, ปรับ README ให้มีผลจริง, interview storyline

### วิธีใช้งานต่อ (สำหรับคนใหม่)

```bash
make setup && make test        # ตรวจว่า environment พร้อม (ไม่ต้องมีข้อมูล)
cp .env.example .env           # เติม Kaggle credentials
.venv/bin/pip install kaggle
.venv/bin/python scripts/download_data.py
# แล้วเปิด notebooks/00_setup_and_data.ipynb ทำตาม Day 0–1
```
