"""Retrieve-and-rerank baseline: nearest training embeddings -> GPS neighbours.

GeoRanker-style retrieval stays very strong at fine scales on Flickr benchmarks, and DIG
reports that combining retrieval with a diffusion decoder helped further. Two cautions that
are encoded here: (1) fine-tuning can *degrade* the retrieval space, so always state which
encoder built the index; (2) retrieval inherits the train-set leakage of Flickr benchmarks,
which is why the OSV-5M split has a location buffer.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .geo import haversine_km, summarise


def index_embeddings(emb: np.ndarray, latlon: np.ndarray) -> Dict[str, np.ndarray]:
    norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    return {"emb": norm.astype(np.float32), "latlon": latlon.astype(np.float32)}


def knn_geolocate(index: Dict[str, np.ndarray], query_emb: np.ndarray, k: int = 5,
                  country_mask: np.ndarray | None = None) -> np.ndarray:
    """Similarity-weighted mean of the top-k neighbour coordinates (great-circle safe)."""
    q = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-8)
    sims = q @ index["emb"].T                                  # (Q, N)
    if country_mask is not None:
        sims = np.where(country_mask, sims, -np.inf)
    k = min(k, sims.shape[1])
    top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    out = np.zeros((q.shape[0], 2), dtype=np.float64)
    for i in range(q.shape[0]):
        idx = top[i]
        w = sims[i, idx]
        w = np.exp((w - w.max()) * 10.0)                        # sharpen, keep positive
        w = w / (w.sum() + 1e-12)
        latlon = index["latlon"][idx].astype(np.float64)
        # weighted mean in 3-D avoids the +-180 meridian disaster
        lat_r, lon_r = np.radians(latlon[:, 0]), np.radians(latlon[:, 1])
        xyz = np.stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)], 1)
        v = (w[:, None] * xyz).sum(0)
        v /= np.linalg.norm(v) + 1e-12
        out[i, 0] = np.degrees(np.arcsin(v[2]))
        out[i, 1] = np.degrees(np.arctan2(v[1], v[0]))
    return out


def retrieval_report(index: Dict[str, np.ndarray], query_emb: np.ndarray, query_latlon: np.ndarray,
                     k: int = 5) -> dict:
    pred = knn_geolocate(index, query_emb, k=k)
    err = haversine_km(pred[:, 0], pred[:, 1], query_latlon[:, 0], query_latlon[:, 1])
    report = summarise(err)
    report["k"] = k
    report["kind"] = "retrieval (kNN over train embeddings)"
    return report
