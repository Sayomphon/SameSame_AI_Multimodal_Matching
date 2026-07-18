"""E1/E2 — OpenCLIP image/text embeddings with a validated float16 cache.

torch/open_clip are imported lazily so the CPU-only pipeline, tests, and CI
never need them. The cache is keyed by (model, pretrained, ordered ids) so a
stale or reordered cache is rejected instead of silently corrupting retrieval.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Union

import numpy as np

from .utils import ensure_dir, get_logger, l2_normalize, load_json, save_json, sha256_of_strings

logger = get_logger(__name__)

PathLike = Union[str, Path]

_CACHE_META_SUFFIX = ".meta.json"


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _load_open_clip(model_name: str, pretrained: str, device: str):
    try:
        import open_clip
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without GPU deps
        raise ImportError(
            "open_clip_torch and torch are required for embedding computation. "
            "Install with: pip install -r requirements-gpu.txt "
            "(or run this stage on Colab GPU and reuse the cached .npy artifacts)."
        ) from exc

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()
    return model, preprocess, tokenizer


def cache_paths(cache_dir: PathLike, name: str) -> tuple[Path, Path]:
    cache_dir = Path(cache_dir)
    return cache_dir / f"{name}.npy", cache_dir / f"{name}{_CACHE_META_SUFFIX}"


def load_cached_embeddings(
    cache_dir: PathLike,
    name: str,
    ids: Sequence[str],
    model_name: str,
    pretrained: str,
) -> np.ndarray | None:
    """Return cached embeddings only if model + id order match exactly."""
    vec_path, meta_path = cache_paths(cache_dir, name)
    if not (vec_path.exists() and meta_path.exists()):
        return None
    meta = load_json(meta_path)
    expected = {
        "model_name": model_name,
        "pretrained": pretrained,
        "count": len(ids),
        "ids_sha256": sha256_of_strings(ids),
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            logger.warning("Embedding cache '%s' invalid (%s mismatch) — recomputing", name, key)
            return None
    vectors = np.load(vec_path)
    logger.info("Loaded cached embeddings '%s': %s", name, vectors.shape)
    return l2_normalize(vectors.astype(np.float32))


def save_embeddings_cache(
    vectors: np.ndarray,
    cache_dir: PathLike,
    name: str,
    ids: Sequence[str],
    model_name: str,
    pretrained: str,
    dtype: str = "float16",
) -> Path:
    vec_path, meta_path = cache_paths(ensure_dir(cache_dir), name)
    np.save(vec_path, vectors.astype(dtype))
    save_json(
        {
            "model_name": model_name,
            "pretrained": pretrained,
            "count": len(ids),
            "dim": int(vectors.shape[1]),
            "dtype": dtype,
            "ids_sha256": sha256_of_strings(ids),
        },
        meta_path,
    )
    logger.info("Saved embeddings cache '%s': %s (%s)", name, vectors.shape, dtype)
    return vec_path


def compute_image_embeddings(
    image_paths: Sequence[str],
    ids: Sequence[str],
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    batch_size: int = 256,
    device: str = "auto",
    cache_dir: PathLike | None = None,
    cache_name: str = "image_embeddings",
) -> np.ndarray:
    """L2-normalized OpenCLIP image embeddings, cache-first.

    Unreadable/corrupt images get a zero vector (cosine 0 to everything) and a
    warning, so one bad file cannot abort a long Colab run.
    """
    assert len(image_paths) == len(ids), "image_paths and ids must align"
    if cache_dir is not None:
        cached = load_cached_embeddings(cache_dir, cache_name, ids, model_name, pretrained)
        if cached is not None:
            return cached

    import torch
    from PIL import Image

    device = _resolve_device(device)
    model, preprocess, _ = _load_open_clip(model_name, pretrained, device)

    chunks: list[np.ndarray] = []
    n_failed = 0
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors, valid_mask = [], []
            for path in batch_paths:
                try:
                    with Image.open(path) as img:
                        tensors.append(preprocess(img.convert("RGB")))
                    valid_mask.append(True)
                except (OSError, ValueError):
                    n_failed += 1
                    valid_mask.append(False)

            dim = model.visual.output_dim
            batch_out = np.zeros((len(batch_paths), dim), dtype=np.float32)
            if tensors:
                stacked = torch.stack(tensors).to(device)
                features = model.encode_image(stacked).float().cpu().numpy()
                batch_out[np.asarray(valid_mask)] = features
            chunks.append(batch_out)
            logger.info("Image embeddings: %d / %d", min(start + batch_size, len(ids)), len(ids))

    if n_failed:
        logger.warning("%d images unreadable — zero vectors used", n_failed)
    vectors = l2_normalize(np.vstack(chunks))
    if cache_dir is not None:
        save_embeddings_cache(vectors, cache_dir, cache_name, ids, model_name, pretrained)
    return vectors


def compute_text_embeddings(
    titles: Sequence[str],
    ids: Sequence[str],
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    batch_size: int = 512,
    device: str = "auto",
    cache_dir: PathLike | None = None,
    cache_name: str = "text_embeddings",
) -> np.ndarray:
    """L2-normalized OpenCLIP text embeddings for product titles, cache-first."""
    assert len(titles) == len(ids), "titles and ids must align"
    if cache_dir is not None:
        cached = load_cached_embeddings(cache_dir, cache_name, ids, model_name, pretrained)
        if cached is not None:
            return cached

    import torch

    device = _resolve_device(device)
    model, _, tokenizer = _load_open_clip(model_name, pretrained, device)

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(titles), batch_size):
            batch = [str(t) for t in titles[start : start + batch_size]]
            tokens = tokenizer(batch).to(device)
            features = model.encode_text(tokens).float().cpu().numpy()
            chunks.append(features)

    vectors = l2_normalize(np.vstack(chunks))
    if cache_dir is not None:
        save_embeddings_cache(vectors, cache_dir, cache_name, ids, model_name, pretrained)
    return vectors
