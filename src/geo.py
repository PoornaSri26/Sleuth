"""Geographic helpers: haversine distance, the Geoscore, and a coarse cell grid.

Geoscore is the OSV-5M metric: 5000 * exp(-d_km / 1492.7). It is a smooth stand-in for
"how close, in human terms" and is comparable across papers that use it.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

EARTH_RADIUS_KM = 6371.0088
GEOSCORE_SCALE_KM = 1492.7


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geoscore(err_km):
    return 5000.0 * np.exp(-np.asarray(err_km, dtype=np.float64) / GEOSCORE_SCALE_KM)


def haversine_loss_torch(pred, target, scale: float = 1000.0):
    """Smooth-L1 on haversine distance in units of `scale` km (well-scaled for Adam)."""
    import torch

    d = _haversine_torch(pred, target)
    return torch.nn.functional.smooth_l1_loss(d / scale, torch.zeros_like(d))


def _haversine_torch(pred, target):
    import torch

    lat1 = torch.deg2rad(pred[:, 0])
    lon1 = torch.deg2rad(pred[:, 1])
    lat2 = torch.deg2rad(target[:, 0])
    lon2 = torch.deg2rad(target[:, 1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(torch.clamp(a, 0.0, 1.0)))


def accuracy_at(err_km, thresholds=(25.0, 200.0, 750.0, 2500.0)) -> dict:
    """Street / city / region / country-ish accuracy at fixed km thresholds."""
    err = np.asarray(err_km, dtype=np.float64)
    return {f"acc@{int(t)}km": float((err <= t).mean()) for t in thresholds}


def summarise(err_km) -> dict:
    err = np.asarray(err_km, dtype=np.float64)
    return {
        "n": int(err.size),
        "median_km": float(np.median(err)),
        "mean_km": float(err.mean()),
        "geoscore": float(geoscore(err).mean()),
        **accuracy_at(err),
    }
