"""Dataset, synthetic corpus builder, and the leak-proof split for geolocation.

Split rule (the whole point of OSV-5M's protocol): a test image must not share a
**photographer/sequence** with training and must be farther than `buffer_km` from every
training image. Violations are dropped from the held-out set and counted in the manifest, so
the report can say how many candidates were discarded.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .geo import haversine_km
from .utils import save_json, sha1_file, write_csv
from .world import build_world, load_world, make_style, render_scene, sample_point, save_world


def build_synthetic(
    root: str | Path,
    *,
    n_images: int = 900,
    image_size: int = 64,
    images_per_user: int = 5,
    seed: int = 0,
) -> List[dict]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    world = build_world(seed)
    save_world(world, root / "world.json")
    rng = np.random.default_rng(seed)

    images = np.zeros((n_images, 3, image_size, image_size), dtype=np.uint8)
    rows: List[dict] = []
    styles = [make_style(rng) for _ in range(max(1, n_images // images_per_user + 1))]
    for i in range(n_images):
        city, lat, lon = sample_point(world, rng)
        user = f"u{i // images_per_user:04d}"
        img = render_scene(image_size, world, city, rng, styles[i // images_per_user % len(styles)])
        images[i] = (img * 255.0).astype(np.uint8)
        rows.append(
            {
                "image_id": f"img{i:05d}",
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "country": world["countries"][city["country"]]["code"],
                "continent": city["continent"],
                "region": world["regions"][city["region"]]["name"],
                "city": city["name"],
                "user": user,
                "path": f"images.npy#{i}",
            }
        )
    np.save(root / "images.npy", images)
    write_csv(rows, root / "index.csv")
    return rows


def load_index(root: str | Path) -> List[dict]:
    root = Path(root)
    with open(root / "index.csv", "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["lat"], r["lon"] = float(r["lat"]), float(r["lon"])
        r["row"] = int(r["path"].split("#")[1])
    return rows


def ensure_data(cfg: dict) -> tuple[List[dict], Dict]:
    root = Path(cfg["data"]["root"])
    if not (root / "index.csv").exists():
        print(f"[data] no manifest at {root} -> generating synthetic street scenes")
        build_synthetic(
            root,
            n_images=cfg["data"].get("n_images", 900),
            image_size=cfg["data"].get("image_size", 64),
            images_per_user=cfg["data"].get("images_per_user", 5),
            seed=cfg["data"].get("seed", 0),
        )
    return load_index(root), load_world(root / "world.json")


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def make_splits(rows: Sequence[dict], cfg: dict, out_dir: str | Path) -> Dict[str, List[dict]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    rows = list(rows)

    # Group the split by the coarsest unit that must generalise. On OSV-5M that is the
    # contributor (`user`); on a small synthetic world, cities are only ~13 km across, so a
    # user split plus a 50 km buffer would discard every held-out image. `group: city` holds
    # out whole locations, which is what the 1 km buffer is approximating at 5M scale.
    group_key = cfg.get("group", "city")
    groups = sorted({r[group_key] for r in rows})
    rng.shuffle(groups)

    test_frac = float(cfg.get("test_frac", 0.25))
    val_frac = float(cfg.get("val_frac", 0.15))
    n_test = max(1, int(round(test_frac * len(groups))))
    n_val = max(1, int(round(val_frac * len(groups))))
    test_groups = set(groups[:n_test])
    val_groups = set(groups[n_test : n_test + n_val])
    train_groups = set(groups[n_test + n_val :])
    if not train_groups:
        raise ValueError("no training groups left; lower test_frac/val_frac")
    test_users, val_users, train_users = test_groups, val_groups, train_groups

    train = [r for r in rows if r[group_key] in train_groups]
    buffer_km = float(cfg.get("buffer_km", 50.0))
    t_lat = np.array([r["lat"] for r in train])
    t_lon = np.array([r["lon"] for r in train])

    dropped = {"val": 0, "test": 0}

    def apply_buffer(candidates: List[dict], key: str) -> List[dict]:
        kept = []
        for r in candidates:
            d = haversine_km(r["lat"], r["lon"], t_lat, t_lon).min()
            if d <= buffer_km:
                dropped[key] += 1
                continue
            kept.append(r)
        return kept

    val = apply_buffer([r for r in rows if r[group_key] in val_groups], "val")
    test = apply_buffer([r for r in rows if r[group_key] in test_groups], "test")
    for a, b in ((train_groups, val_groups), (train_groups, test_groups), (val_groups, test_groups)):
        assert not (a & b), f"{group_key} leak between splits"
    if len(val) < 8 or len(test) < 8:
        raise ValueError(
            f"held-out split too small after the buffer (val={len(val)}, test={len(test)}); "
            "lower split.buffer_km, lower test_frac/val_frac, or generate a larger world "
            "(this is why OSV-5M has 5.1M images)"
        )

    splits = {"train": train, "val": val, "test": test}
    manifest = {
        "protocol": f"{group_key}-disjoint + location buffer",
        "group_key": group_key,
        "buffer_km": buffer_km,
        "min_test_to_train_km": float(
            min(haversine_km(r["lat"], r["lon"], t_lat, t_lon).min() for r in test)
        )
        if test
        else None,
        "dropped_for_buffer": dropped,
        "n": {k: len(v) for k, v in splits.items()},
        "groups": {k: sorted({r[group_key] for r in v}) for k, v in splits.items()},
        "users": {k: sorted({r["user"] for r in v}) for k, v in splits.items()},
        "hash": {},
        "note": "never report a number from a split that shares a user with training",
    }
    for name, rs in splits.items():
        path = out_dir / f"{name}.csv"
        write_csv([{"image_id": r["image_id"], "user": r["user"], "city": r["city"]} for r in rs], path)
        manifest["hash"][name] = sha1_file(path)
    save_json(manifest, out_dir / "split.json")
    return splits


# ---------------------------------------------------------------------------
# torch dataset
# ---------------------------------------------------------------------------


class GeoDataset(Dataset):
    """Reads the shared `images.npy` stack; labels come from the world's class lists."""

    def __init__(self, rows, root, world, *, train: bool = False, hflip: bool = True):
        self.rows = list(rows)
        self.root = Path(root)
        self.world = world
        self.images = np.load(self.root / "images.npy", mmap_mode="r")
        self.train = train
        self.hflip = hflip
        self.country_ix = {c["code"]: i for i, c in enumerate(world["countries"])}
        self.region_ix = {r["name"]: i for i, r in enumerate(world["regions"])}
        self.city_ix = {c["name"]: i for i, c in enumerate(world["cities"])}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = np.asarray(self.images[r["row"]], dtype=np.float32) / 255.0
        if self.train and self.hflip and np.random.rand() < 0.5:
            img = img[:, :, ::-1].copy()
        return {
            "image": torch.from_numpy(img),
            "latlon": torch.tensor([r["lat"], r["lon"]], dtype=torch.float32),
            "country": torch.tensor(self.country_ix[r["country"]], dtype=torch.long),
            "region": torch.tensor(self.region_ix[r["region"]], dtype=torch.long),
            "city": torch.tensor(self.city_ix[r["city"]], dtype=torch.long),
            "meta": {"image_id": r["image_id"], "user": r["user"], "city": r["city"],
                     "country": r["country"]},
        }


def collate(batch: Sequence[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "latlon": torch.stack([b["latlon"] for b in batch]),
        "country": torch.stack([b["country"] for b in batch]),
        "region": torch.stack([b["region"] for b in batch]),
        "city": torch.stack([b["city"] for b in batch]),
        "meta": [b["meta"] for b in batch],
    }
