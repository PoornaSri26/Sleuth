"""A synthetic street-level world with OSV-5M's hierarchy: continent > country > region > city.

Why a generator at all: OSV-5M is 5.1M images of Mapillary street scenes (CC-BY-SA), which
you should download from the dataset release, not from here. The generator exists so the
pipeline, the split machinery and the metrics can be exercised offline. It reproduces the
*structure* of the real task (hierarchy, user/sequence grouping, per-country class imbalance,
a global latitude cue and a local longitude cue) and nothing else.

Real data contract
------------------
`index.csv` columns: image_id, lat, lon, country, continent, region, city, user, path.
`world.json` holds the class lists so the model's heads and the city coordinate table are
rebuilt identically at eval time. For OSV-5M, `user` is the Mapillary contributor and `city`
is the finest official label you have (~1/3 of images lack area labels -- keep the missing
values as -1, never guess them).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

COUNTRIES = [
    dict(code="BRA", name="Brazil", continent="South America", lat=-15.8, lon=-47.9, spread=6.0, palette=(0.32, 0.52, 0.28)),
    dict(code="USA", name="United States", continent="North America", lat=39.8, lon=-98.6, spread=9.0, palette=(0.55, 0.50, 0.42)),
    dict(code="DEU", name="Germany", continent="Europe", lat=51.2, lon=10.4, spread=3.0, palette=(0.42, 0.60, 0.40)),
    dict(code="KEN", name="Kenya", continent="Africa", lat=-0.02, lon=37.9, spread=3.5, palette=(0.62, 0.50, 0.28)),
    dict(code="JPN", name="Japan", continent="Asia", lat=36.2, lon=138.3, spread=3.0, palette=(0.60, 0.62, 0.66)),
    dict(code="IND", name="India", continent="Asia", lat=22.9, lon=79.6, spread=6.0, palette=(0.70, 0.55, 0.32)),
    dict(code="AUS", name="Australia", continent="Oceania", lat=-25.3, lon=133.8, spread=8.0, palette=(0.72, 0.50, 0.34)),
    dict(code="EGY", name="Egypt", continent="Africa", lat=26.8, lon=30.8, spread=3.5, palette=(0.75, 0.66, 0.44)),
    dict(code="CAN", name="Canada", continent="North America", lat=56.1, lon=-106.3, spread=9.0, palette=(0.40, 0.52, 0.58)),
    dict(code="IDN", name="Indonesia", continent="Asia", lat=-2.5, lon=118.0, spread=5.0, palette=(0.28, 0.48, 0.34)),
]

REGIONS_PER_COUNTRY = 2
CITIES_PER_REGION = 2


def build_world(seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    countries, regions, cities = [], [], []
    for ci, c in enumerate(COUNTRIES):
        countries.append({k: c[k] for k in ("code", "name", "continent", "lat", "lon", "palette")})
        for r in range(REGIONS_PER_COUNTRY):
            clat = c["lat"] + float(rng.uniform(-0.6, 0.6) * c["spread"])
            clon = c["lon"] + float(rng.uniform(-0.6, 0.6) * c["spread"])
            rid = len(regions)
            regions.append(dict(id=rid, country=ci, name=f"{c['code']}-R{r}", lat=clat, lon=clon))
            for k in range(CITIES_PER_REGION):
                cities.append(
                    dict(
                        id=len(cities),
                        region=rid,
                        country=ci,
                        continent=c["continent"],
                        name=f"{c['code']}-R{r}-C{k}",
                        lat=clat + float(rng.uniform(-0.35, 0.35)),
                        lon=clon + float(rng.uniform(-0.35, 0.35)),
                    )
                )
    return {"countries": countries, "regions": regions, "cities": cities, "seed": seed}


def save_world(world: Dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(world, indent=2), encoding="utf-8")


def load_world(path: str | Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_point(world: Dict, rng: np.random.Generator):
    """Uniform over cities, then a jitter inside the city basin (keeps labels consistent)."""
    city = world["cities"][int(rng.integers(len(world["cities"])))]
    lat = city["lat"] + float(rng.normal(0.0, 0.12))
    lon = city["lon"] + float(rng.normal(0.0, 0.12))
    return city, lat, lon


def _stripes(width: int, code: int, period: float) -> np.ndarray:
    phase = (code * 37 % 11) / 11.0
    x = np.arange(width)
    return 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * (x / period + phase)))


def render_scene(size: int, world: Dict, city: Dict, rng: np.random.Generator, style: Dict) -> np.ndarray:
    """(3, size, size) float32 scene. Cues: sky brightness=latitude, sign x=longitude,
    ground palette=country, sign stripe period=city, user style+noise=nuisance."""
    country = world["countries"][city["country"]]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(1, size - 1)
    horizon = 0.40 + float(rng.normal(0.0, 0.02))

    lat_norm = city["lat"] / 90.0                       # global latitude cue
    sky = np.array([0.50 + 0.28 * lat_norm, 0.68 + 0.18 * lat_norm, 0.95], dtype=np.float32)
    ground = np.array(country["palette"], dtype=np.float32)

    tex = 0.05 * np.sin(xx * 47.0 + yy * 3.0) + 0.04 * np.sin(xx * 11.0 - yy * 19.0)
    is_sky = yy < horizon
    img = np.empty((3, size, size), dtype=np.float32)
    for c in range(3):
        img[c] = np.where(is_sky, sky[c], ground[c] + tex * (1.0 - is_sky))

    # longitude sign: left-right position encodes absolute longitude
    sign_w = max(3, size // 8)
    sign_h = max(3, size // 10)
    sx = int(((city["lon"] + 180.0) % 360.0) / 360.0 * (size - sign_w - 4)) + 2
    sy = int((horizon - 0.02) * size) - sign_h
    period = 3.0 + (city["id"] % 6)                    # city fingerprint
    stripe = _stripes(sign_w, city["id"], period)
    patch = np.broadcast_to(
        (np.array([[0.92], [0.92], [0.88]], dtype=np.float32) * stripe[None, :])[:, None, :],
        (3, sign_h, sign_w),
    )
    y0, y1 = int(np.clip(sy, 0, size - 1)), int(np.clip(sy + sign_h, 0, size))
    x0, x1 = int(np.clip(sx, 0, size - 1)), int(np.clip(sx + sign_w, 0, size))
    img[:, y0:y1, x0:x1] = np.clip(patch[:, : y1 - y0, : x1 - x0], 0.05, 1.0)

    # a distractor sign so the model cannot just take the brightest rectangle
    if rng.random() < 0.7:
        dx = int(rng.integers(2, max(3, size - sign_w - 2)))
        dy = int(rng.integers(2, max(3, size - sign_h - 2)))
        colour = rng.uniform(0.2, 0.95, size=3).astype(np.float32)
        img[:, dy : dy + sign_h, dx : dx + sign_w] = colour[:, None, None] * 0.8

    img = img * style["brightness"]
    img = np.clip(img, 0.0, 1.0) ** style["gamma"]
    img += rng.normal(0.0, style["noise"], img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def make_style(rng: np.random.Generator) -> Dict[str, float]:
    return {
        "brightness": float(rng.uniform(0.82, 1.15)),
        "gamma": float(rng.uniform(0.85, 1.20)),
        "noise": float(rng.uniform(0.015, 0.045)),
    }
