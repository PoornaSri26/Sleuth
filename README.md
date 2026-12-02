# Project 2 — Find where a photo was taken

Global image geolocation with OSV-5M's protocol: user-disjoint splits plus a 1 km location
buffer, hierarchical classification + local regression, conformal "within this area" output.

```
python -m src.train --config configs/osv5m_hierarchical.yaml
python -m src.train --config configs/osv5m_contrastive.yaml
python -m src.eval  --run reports/runs/osv5m_hierarchical_seed0
```

First run generates a synthetic street-scene corpus in `data/synthetic/` (~11 MB) and
`splits/{train,val,test}.csv` + `splits/split.json` (buffer drops are counted there).

## Layout

```
src/world.py      synthetic scene generator (lat cue = sky, lon cue = sign x, city = stripes)
src/data.py       manifest/loader, user+buffer splits with assertions
src/geo.py        haversine, Geoscore, km-threshold accuracies
src/model.py      conv encoder, country/region/city heads, offset head, location encoder,
                  region-level multi-positive InfoNCE
src/conformal.py  split-conformal city sets ("within this area, 90% coverage")
src/retrieval.py  kNN over train embeddings (retrieve-and-rerank baseline)
src/train.py      training; checkpoint chosen on val haversine
src/eval.py       distance/accuracy tables, per-country breakdown, coverage, retrieval
```

## Real data

**OpenStreetView-5M** (arXiv 2404.18873): 5.1M Mapillary street images, 225 countries,
4.89M train / 210k test, CC-BY-SA. The release already enforces no train image within 1 km of
a test image and no shared user/sequence. Download it, convert to an `index.csv` with the
columns documented in `src/data.py`, and point `data.root` there. `world.json` becomes
`classes.json` built from the official country/region/city label vocabulary.

Optional secondary benchmarks: Im2GPS3k, YFCC4k. Report them **with the overlap caveat** —
the DIG paper notes large train/test overlap on Flickr sets, much less on OSV-5M.

## Metrics

Haversine mean/median km, **Geoscore = 5000·exp(−d/1492.7)**, accuracy at 25/200/750/2500 km,
country/region/city accuracy. For reference: humans ≈ 6407 km; best OSV-5M baseline ≈ 1814 km,
68% country, Geoscore 3361; DIG ≈ 851 km, Geoscore 4095, 83.4/60.1/24.6% country/region/city.

## Workflow (in order)

1. **Frozen encoder + hierarchical head.** Cache features to disk, iterate on heads in
   minutes. This is `configs/osv5m_hierarchical.yaml`. Do not skip it: it is the row every
   later claim is measured against.
2. **Fine-tune with region-level contrastive loss** (`configs/osv5m_contrastive.yaml`).
   Keep the frozen encoder's index for retrieval; fine-tuning can hurt retrieval.
3. **Multi-hypothesis output.** A single point is wrong for ambiguous scenes: the mixture
   point estimate is already implemented; the next step is top-k cells or DIG-style diffusion
   over location embeddings with a few refinement steps for sub-km accuracy.
4. **Retrieve-and-rerank.** kNN over train embeddings, optionally restricted to the predicted
   country, then reranked by a learned scorer or a small VLM.
5. **Calibrate.** `src/conformal.py` gives a city set with target coverage; report set size
   next to coverage. On the shipped toy world the empirical coverage comes out below target
   (0.77 vs 0.90) because calibration and test cities are entirely disjoint and the sets are
   huge (35 of 40 cities) — exactly the failure mode that makes "90% coverage" claims worth
   checking on the real split rather than assuming.
6. **Evaluate the ladder.** OSV-5M test → per-continent and per-country tables → stress
   (night, rain, blur) → Flickr benchmarks as secondary with the overlap caveat.
7. **Ablation table**: encoder, head type, frozen vs fine-tuned, retrieval on/off,
   multi-hypothesis on/off. One row per config, mean ± std over ≥3 seeds.

## Optional evidence layer (advanced, not implemented here)

REVERSE (agentic geolocation) trains a 4B VLM with SFT → cold-start → GRPO to use zoom, image
search and text search, reaching 48.3% @25 km / 22.5% @1 km on Im2GPS3k. Its central finding
is that **tool use must be trained, not merely enabled**, and GeoRC shows fluent
justifications can be wrong (best VLM F1 ≈ 43.7 vs ≈ 56.7 for experts). If you add a clue
layer, score its explanations and never trust free-form reasoning as the decision.

## Responsible use

Research datasets only; do not run this on private photos. A geolocation model is a
surveillance tool: publish a privacy-risk note, and consider a red-team test (can it locate a
home from a social-media-style photo?) alongside any accuracy claim. GeoCloak/GeoEdit-style
defences are the natural extension if you take this further.
