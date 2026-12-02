"""Evaluation for geolocation: distance metrics, hierarchy accuracy, per-country table,
conformal region coverage, and the retrieval baseline on the same embeddings.

`python -m src.eval --run reports/runs/osv5m_hierarchical_seed0`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .conformal import evaluate as conformal_evaluate
from .data import GeoDataset, collate, ensure_data, make_splits
from .geo import haversine_km, summarise
from .model import build_model
from .retrieval import index_embeddings, retrieval_report
from .utils import load_config, save_json, torch_device, write_csv


@torch.no_grad()
def collect(model, loader, device: str) -> dict:
    model.eval()
    latlon, pred, country_logits, region_logits, city_logits = [], [], [], [], []
    country, region, city, meta = [], [], [], []
    emb = []
    for batch in loader:
        out = model(batch["image"].to(device))
        p = model.expected_latlon(out)
        latlon.append(batch["latlon"].numpy())
        pred.append(p.cpu().numpy())
        country_logits.append(out["country_logits"].cpu().numpy())
        region_logits.append(out["region_logits"].cpu().numpy())
        city_logits.append(out["city_logits"].cpu().numpy())
        emb.append(out["embedding"].cpu().numpy())
        country.append(batch["country"].numpy())
        region.append(batch["region"].numpy())
        city.append(batch["city"].numpy())
        meta.extend(batch["meta"])
    return {
        "latlon": np.concatenate(latlon),
        "pred": np.concatenate(pred),
        "country_logits": np.concatenate(country_logits),
        "region_logits": np.concatenate(region_logits),
        "city_logits": np.concatenate(city_logits),
        "emb": np.concatenate(emb),
        "country": np.concatenate(country),
        "region": np.concatenate(region),
        "city": np.concatenate(city),
        "meta": meta,
    }


def evaluate_model(model, loader, device: str, with_predictions: bool = False) -> dict:
    got = collect(model, loader, device)
    err = haversine_km(got["pred"][:, 0], got["pred"][:, 1], got["latlon"][:, 0], got["latlon"][:, 1])
    report = summarise(err)
    report["country_acc"] = float((got["country_logits"].argmax(1) == got["country"]).mean())
    report["region_acc"] = float((got["region_logits"].argmax(1) == got["region"]).mean())
    report["city_acc"] = float((got["city_logits"].argmax(1) == got["city"]).mean())
    report["errors_km"] = err
    if with_predictions:
        preds = []
        for i, m in enumerate(got["meta"]):
            preds.append({
                "image_id": m["image_id"],
                "true_lat": float(got["latlon"][i, 0]),
                "true_lon": float(got["latlon"][i, 1]),
                "pred_lat": float(got["pred"][i, 0]),
                "pred_lon": float(got["pred"][i, 1]),
                "error_km": float(err[i]),
                "country": m["country"],
                "city": m["city"],
            })
        report["predictions"] = preds
    return report


def detailed_report(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    state = torch.load(run_dir.parent.parent.parent / "checkpoints" / run_dir.name / "best.pt",
                       map_location="cpu", weights_only=False)
    cfg = state["cfg"]
    world = state["world"]
    device = torch_device()

    rows, _ = ensure_data(cfg)
    splits = make_splits(rows, cfg.get("split", {}), Path("splits"))
    loaders = {
        name: torch.utils.data.DataLoader(
            GeoDataset(splits[name], cfg["data"]["root"], world),
            batch_size=int(cfg["train"].get("batch_size", 32)), collate_fn=collate,
        )
        for name in ("train", "val", "test")
    }
    model = build_model(cfg, world)
    model.load_state_dict(state["model"])
    model.to(device)

    val, test, train = (collect(model, loaders[k], device) for k in ("val", "test", "train"))
    err = haversine_km(test["pred"][:, 0], test["pred"][:, 1], test["latlon"][:, 0], test["latlon"][:, 1])
    summary = summarise(err)
    summary["country_acc"] = float((test["country_logits"].argmax(1) == test["country"]).mean())
    summary["region_acc"] = float((test["region_logits"].argmax(1) == test["region"]).mean())
    summary["city_acc"] = float((test["city_logits"].argmax(1) == test["city"]).mean())

    conf = conformal_evaluate(val["city_logits"], val["city"], test["city_logits"], test["city"],
                              alpha=float(cfg.get("eval", {}).get("conformal_alpha", 0.1)))

    idx = index_embeddings(train["emb"], train["latlon"])
    retrieval = retrieval_report(idx, test["emb"], test["latlon"],
                                 k=int(cfg.get("eval", {}).get("retrieval_k", 5)))

    by_country = defaultdict(list)
    for i, m in enumerate(test["meta"]):
        by_country[m["country"]].append(float(err[i]))
    country_rows = [
        {"country": c, "n": len(v), "mean_km": float(np.mean(v)), "median_km": float(np.median(v)),
         "geoscore": float(np.mean(5000 * np.exp(-np.array(v) / 1492.7)))}
        for c, v in sorted(by_country.items())
    ]

    report = {
        "run_id": run_dir.name,
        "n_test": len(err),
        "distance": summary,
        "conformal": conf,
        "retrieval": retrieval,
        "by_country": country_rows,
        "encoder_for_retrieval": "same encoder as the model (fine-tuning may hurt it -- "
                                 "check against a frozen-encoder index before claiming a gain)",
        "caveat": "synthetic sanity data unless data.root points at OSV-5M",
    }
    save_json(report, run_dir / "test_report.json")
    write_csv(country_rows, run_dir / "by_country.csv")

    md = [
        f"# {run_dir.name} — geolocation test report",
        "",
        f"- test images: {len(err)}",
        f"- mean error: **{summary['mean_km']:.0f} km**, median {summary['median_km']:.0f} km",
        f"- Geoscore: **{summary['geoscore']:.0f}**",
        f"- acc@25km {summary['acc@25km']:.3f} | acc@200km {summary['acc@200km']:.3f} | "
        f"acc@750km {summary['acc@750km']:.3f} | acc@2500km {summary['acc@2500km']:.3f}",
        f"- country {summary['country_acc']:.3f} | region {summary['region_acc']:.3f} | "
        f"city {summary['city_acc']:.3f}",
        "",
        "## Calibration (conformal city sets)",
        "",
        f"- target coverage {conf['target_coverage']:.2f} -> empirical **{conf['coverage']:.2f}**, "
        f"mean set size {conf['mean_set_size']:.1f} (median {conf['median_set_size']:.0f})",
        "",
        "## Retrieval baseline",
        "",
        f"- kNN(k={retrieval['k']}) mean {retrieval['mean_km']:.0f} km, Geoscore "
        f"{retrieval['geoscore']:.0f}",
        "",
        "## Per-country",
        "",
        "| country | n | mean km | median km | Geoscore |",
        "|---|---|---|---|---|",
    ]
    for row in country_rows:
        md.append(f"| {row['country']} | {row['n']} | {row['mean_km']:.0f} | "
                  f"{row['median_km']:.0f} | {row['geoscore']:.0f} |")
    md += [
        "",
        "## What to compare against",
        "",
        "OSV-5M baselines: human annotators ~6407 km mean error; best baseline model ~1814 km,",
        "68% country accuracy, Geoscore 3361. DIG (diffusion over location embeddings) reports",
        "4095 Geoscore / 851 km / 83.4-60.1-24.6% country-region-city. Quote the per-country",
        "table with any headline: sparse regions are systematically worse and density explains",
        "only part of the gap.",
    ]
    (run_dir / "test_report.md").write_text("\n".join(md), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    rep = detailed_report(args.run)
    d = rep["distance"]
    print(f"mean {d['mean_km']:.0f} km | Geoscore {d['geoscore']:.0f} | "
          f"conformal coverage {rep['conformal']['coverage']:.2f} @ "
          f"{rep['conformal']['mean_set_size']:.1f} cities")


if __name__ == "__main__":
    main()
