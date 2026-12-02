"""Train a geolocation run: `python -m src.train --config configs/osv5m_hierarchical.yaml`.

Loss = CE(country) + CE(region) + CE(city) + lambda * haversine-smooth-L1(km / 1000)
       [+ contrastive(image embedding, location embedding) on region positives]

Checkpoint selection is by **validation haversine**, and the test split is scored once.
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import GeoDataset, collate, ensure_data, make_splits
from .geo import haversine_km, summarise
from .model import build_model, region_contrastive_loss
from .utils import git_commit, load_config, save_json, set_seed, sha1_file, torch_device, write_csv
from .eval import evaluate_model


def build_loaders(cfg, splits, world):
    root = cfg["data"]["root"]
    bs = int(cfg["train"].get("batch_size", 32))
    workers = int(cfg["train"].get("num_workers", 0))
    return {
        "train": DataLoader(GeoDataset(splits["train"], root, world, train=True), batch_size=bs,
                            shuffle=True, collate_fn=collate, num_workers=workers),
        "val": DataLoader(GeoDataset(splits["val"], root, world), batch_size=bs, shuffle=False,
                          collate_fn=collate, num_workers=workers),
        "test": DataLoader(GeoDataset(splits["test"], root, world), batch_size=bs, shuffle=False,
                           collate_fn=collate, num_workers=workers),
    }


def compute_loss(model, batch, cfg, device, geo_scale: float = 1.0):
    image = batch["image"].to(device)
    latlon = batch["latlon"].to(device)
    country = batch["country"].to(device)
    region = batch["region"].to(device)
    city = batch["city"].to(device)
    out = model(image)
    pred = model.expected_latlon(out)
    err_km = torch.as_tensor(
        haversine_km(
            pred.detach().cpu().numpy()[:, 0], pred.detach().cpu().numpy()[:, 1],
            latlon.detach().cpu().numpy()[:, 0], latlon.detach().cpu().numpy()[:, 1],
        ),
        dtype=torch.float32,
    )
    geo = F.smooth_l1_loss(err_km / 1000.0, torch.zeros_like(err_km))
    loss = (
        F.cross_entropy(out["country_logits"], country)
        + F.cross_entropy(out["region_logits"], region)
        + F.cross_entropy(out["city_logits"], city)
        + geo_scale * geo
    )
    con_cfg = cfg.get("model", {}).get("contrastive", {})
    if con_cfg.get("enabled", False):
        loc = out["loc_embedding_fn"](latlon)          # location encoder on true coordinates
        con = region_contrastive_loss(
            out["embedding"], loc, region, temperature=float(con_cfg.get("temperature", 0.07))
        )
        loss = loss + float(con_cfg.get("weight", 0.5)) * con
    return loss, {"geo_km": float(err_km.mean())}


def train_one(cfg: dict, seed: int, run_name: str | None = None) -> Path:
    set_seed(seed)
    device = torch_device()
    rows, world = ensure_data(cfg)
    splits = make_splits(rows, cfg.get("split", {}), Path("splits"))
    hashes = {k: sha1_file(Path("splits") / f"{k}.csv") for k in ("train", "val", "test")}
    loaders = build_loaders(cfg, splits, world)

    model = build_model(cfg, world).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg["train"].get("lr", 1e-3)),
                            weight_decay=float(cfg["train"].get("weight_decay", 1e-2)))
    epochs = int(cfg["train"].get("epochs", 10))
    steps = max(1, len(loaders["train"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=float(cfg["train"].get("lr", 1e-3)), total_steps=epochs * steps, pct_start=0.3
    )

    run_id = run_name or f"{Path(cfg['_config_path']).stem}_seed{seed}"
    run_dir = Path("reports") / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cfg["_config_path"], run_dir / "config.yaml")
    ckpt = Path("checkpoints") / run_id / "best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    t_cfg = cfg["train"]
    best = {"km": math.inf, "epoch": -1}
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        # The mixture-point loss has a global attractor (the mean of all city centres), so
        # switching it on at full weight from step 1 holds the classification heads near
        # chance. Ramp it in: there is no paper for this, it is a [suggested] stabiliser.
        warmup = int(t_cfg.get("geo_warmup_epochs", 2))
        geo_scale = float(t_cfg.get("geo_weight", 1.0)) * min(1.0, epoch / max(1, warmup))
        total, n, km = 0.0, 0, 0.0
        for batch in loaders["train"]:
            loss, info = compute_loss(model, batch, cfg, device, geo_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, float(cfg["train"].get("grad_clip", 5.0)))
            opt.step()
            sched.step()
            total += float(loss.detach())
            km += info["geo_km"]
            n += 1
        val = evaluate_model(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_loss": total / max(1, n),
                        "train_geo_km": km / max(1, n), "val_mean_km": val["mean_km"],
                        "val_geoscore": val["geoscore"]})
        print(f"[{run_id}] epoch {epoch:3d} loss {total / max(1, n):.3f} "
              f"train geo {km / max(1, n):7.0f} km  val {val['mean_km']:7.0f} km  "
              f"Geoscore {val['geoscore']:.0f}")
        if val["mean_km"] < best["km"]:
            best = {"km": val["mean_km"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "world": world, "cfg": cfg}, ckpt)

    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test = evaluate_model(model, loaders["test"], device, with_predictions=True)

    report = {
        "run_id": run_id,
        "seed": seed,
        "config": cfg["_config_path"],
        "git_commit": git_commit(),
        "split_hashes": hashes,
        "n": {k: len(v) for k, v in splits.items()},
        "split_manifest": "splits/split.json",
        "best_val_mean_km": best["km"],
        "best_epoch": best["epoch"],
        "test": {k: v for k, v in test.items() if k not in ("predictions", "errors_km")},
        "flags": {
            "frozen_encoder": bool(cfg.get("model", {}).get("frozen_encoder", False)),
            "contrastive": bool(cfg.get("model", {}).get("contrastive", {}).get("enabled", False)),
        },
        "n_params": sum(p.numel() for p in model.parameters()),
        "wall_seconds": round(time.time() - started, 1),
        "caveat": "synthetic sanity data unless data.root points at OSV-5M",
        "history": history,
    }
    save_json(report, run_dir / "metrics.json")
    write_csv(test["predictions"], run_dir / "test_predictions.csv")
    print(f"[{run_id}] test mean {test['mean_km']:.0f} km | Geoscore {test['geoscore']:.0f} | "
          f"country {test['country_acc']:.2f} | acc@750km {test['acc@750km']:.2f}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    train_one(cfg, args.seed, args.run_name)


if __name__ == "__main__":
    main()
