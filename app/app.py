"""SameSame AI demo — search duplicates by text or image, inspect clusters.

Run:  python app/app.py  (after preparing data + artifacts; see README)

Security posture for a public-facing demo:
- inputs are validated (query length, image size/type) before any processing
- the app binds to localhost by default; no share links unless opted in
- artifacts are loaded read-only at startup; requests never write to disk
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from samesame.config import load_config  # noqa: E402
from samesame.data import load_listings, normalize_title  # noqa: E402
from samesame.retrieval import VectorIndex  # noqa: E402
from samesame.text_baseline import TfidfMatcher  # noqa: E402
from samesame.utils import get_logger  # noqa: E402

logger = get_logger("samesame.app")

MAX_QUERY_CHARS = 300
MAX_IMAGE_MB = 5
MAX_RESULTS = 10


class SearchEngine:
    """Read-only search facade over prepared artifacts.

    Text search always works (TF-IDF is fit at startup from the listings CSV).
    Image search additionally needs cached OpenCLIP embeddings + torch, and is
    disabled gracefully when either is missing.
    """

    def __init__(self, config_path: Path):
        self.config = load_config(config_path)
        paths = self.config["paths"]
        self.df = load_listings(
            REPO_ROOT / paths["listings_csv"],
            image_dir=REPO_ROOT / paths["image_dir"],
            max_listings=self.config["data"].get("max_listings"),
            seed=self.config["seed"],
        )
        titles = self.df["title"].tolist()
        self.matcher = TfidfMatcher(min_df=1).fit(titles)

        self.image_index: VectorIndex | None = None
        self.image_embeddings: np.ndarray | None = None
        self._clip_bundle = None
        self._try_load_image_index()

    def _try_load_image_index(self) -> None:
        from samesame.embeddings import load_cached_embeddings

        emb_cfg = self.config.get("embeddings", {})
        cache_dir = REPO_ROOT / self.config["paths"]["artifact_dir"] / "embeddings"
        vectors = load_cached_embeddings(
            cache_dir,
            "image_embeddings",
            self.df["posting_id"].tolist(),
            emb_cfg.get("model_name", "ViT-B-32"),
            emb_cfg.get("pretrained", "laion2b_s34b_b79k"),
        )
        if vectors is None:
            logger.warning("No image embedding cache found — image search disabled")
            return
        self.image_embeddings = vectors
        self.image_index = VectorIndex(
            backend=self.config["retrieval"].get("backend", "auto")
        ).build(vectors)

    # ---------- queries ----------

    def search_text(self, query: str, top_k: int) -> pd.DataFrame:
        scores, indices = self.matcher.search([query], top_k=top_k)
        return self._result_frame(indices[0], scores[0], score_name="text_score")

    def search_image(self, image_path: str, top_k: int) -> pd.DataFrame:
        if self.image_index is None:
            raise RuntimeError("Image search unavailable: no cached image embeddings")
        query_vec = self._encode_query_image(image_path)
        scores, indices = self.image_index.search(query_vec[None, :], top_k=top_k)
        return self._result_frame(indices[0], scores[0], score_name="image_score")

    def _encode_query_image(self, image_path: str) -> np.ndarray:
        if self._clip_bundle is None:
            import open_clip
            import torch

            emb_cfg = self.config.get("embeddings", {})
            model, _, preprocess = open_clip.create_model_and_transforms(
                emb_cfg.get("model_name", "ViT-B-32"),
                pretrained=emb_cfg.get("pretrained", "laion2b_s34b_b79k"),
            )
            self._clip_bundle = (model.eval(), preprocess, torch)
        model, preprocess, torch = self._clip_bundle

        from PIL import Image

        with Image.open(image_path) as img, torch.no_grad():
            tensor = preprocess(img.convert("RGB")).unsqueeze(0)
            features = model.encode_image(tensor).float().numpy()[0]
        return features / max(np.linalg.norm(features), 1e-12)

    def _result_frame(self, indices: np.ndarray, scores: np.ndarray, score_name: str
                      ) -> pd.DataFrame:
        rows = self.df.iloc[indices][["posting_id", "title", "label_group"]].copy()
        rows[score_name] = np.round(scores, 4)
        if "image_path" in self.df.columns:
            rows["image_path"] = self.df.iloc[indices]["image_path"].values
        return rows.reset_index(drop=True)


# ---------- input validation ----------

def validate_text_query(query: str) -> str:
    if not query or not query.strip():
        raise ValueError("กรุณาพิมพ์คำค้นหา")
    query = " ".join(query.split())  # strip control chars / excess whitespace
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"คำค้นหายาวเกิน {MAX_QUERY_CHARS} ตัวอักษร")
    return normalize_title(query)


def validate_image_upload(image_path: str | None) -> str:
    if not image_path:
        raise ValueError("กรุณาอัปโหลดรูปภาพ")
    path = Path(image_path)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("รองรับเฉพาะไฟล์ JPG / PNG / WebP")
    if path.stat().st_size > MAX_IMAGE_MB * 1024 * 1024:
        raise ValueError(f"ไฟล์ใหญ่เกิน {MAX_IMAGE_MB} MB")
    from PIL import Image

    try:
        with Image.open(path) as img:
            img.verify()  # reject truncated/malformed files before real decode
    except Exception as exc:
        raise ValueError("ไฟล์รูปไม่ถูกต้องหรือเสียหาย") from exc
    return str(path)


def build_ui(engine: SearchEngine):
    import gradio as gr

    def on_text_search(query: str, top_k: int) -> tuple[pd.DataFrame, str]:
        try:
            clean = validate_text_query(query)
            results = engine.search_text(clean, int(top_k))
            return results.drop(columns=["image_path"], errors="ignore"), ""
        except ValueError as exc:
            return pd.DataFrame(), str(exc)

    def on_image_search(image_path: str | None, top_k: int) -> tuple[pd.DataFrame, str]:
        try:
            clean_path = validate_image_upload(image_path)
            results = engine.search_image(clean_path, int(top_k))
            return results.drop(columns=["image_path"], errors="ignore"), ""
        except (ValueError, RuntimeError) as exc:
            return pd.DataFrame(), str(exc)

    with gr.Blocks(title="SameSame AI — Duplicate Product Search") as demo:
        gr.Markdown(
            "# SameSame AI\n"
            "ค้นหา listing สินค้าซ้ำจากชื่อสินค้าหรือรูปภาพ "
            "(TF-IDF + OpenCLIP + vector search)"
        )
        top_k = gr.Slider(1, MAX_RESULTS, value=5, step=1, label="Top-K results")

        with gr.Tab("ค้นด้วยชื่อสินค้า"):
            text_input = gr.Textbox(label="ชื่อสินค้า", max_lines=2)
            text_button = gr.Button("ค้นหา", variant="primary")
            text_error = gr.Markdown()
            text_results = gr.Dataframe(label="ผลลัพธ์", interactive=False)
            text_button.click(on_text_search, [text_input, top_k], [text_results, text_error])

        with gr.Tab("ค้นด้วยรูปภาพ"):
            if engine.image_index is None:
                gr.Markdown(
                    "⚠️ Image search ยังไม่พร้อม — ต้องมี cached image embeddings "
                    "(รัน notebook 02 บน Colab GPU ก่อน)"
                )
            image_input = gr.Image(type="filepath", label="รูปสินค้า")
            image_button = gr.Button("ค้นหา", variant="primary")
            image_error = gr.Markdown()
            image_results = gr.Dataframe(label="ผลลัพธ์", interactive=False)
            image_button.click(on_image_search, [image_input, top_k], [image_results, image_error])

    return demo


def main() -> None:
    engine = SearchEngine(REPO_ROOT / "configs" / "base.yaml")
    demo = build_ui(engine)
    # localhost only; pass share=True yourself if you accept the exposure
    demo.launch(server_name="127.0.0.1", show_error=False)


if __name__ == "__main__":
    main()
