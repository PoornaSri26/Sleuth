# osv5m_hier_warm_seed0 — geolocation test report

- test images: 159
- mean error: **5671 km**, median 5215 km
- Geoscore: **413**
- acc@25km 0.000 | acc@200km 0.000 | acc@750km 0.019 | acc@2500km 0.107
- country 0.648 | region 0.063 | city 0.000

## Calibration (conformal city sets)

- target coverage 0.90 -> empirical **0.77**, mean set size 35.5 (median 38)

## Retrieval baseline

- kNN(k=5) mean 2296 km, Geoscore 2523

## Per-country

| country | n | mean km | median km | Geoscore |
|---|---|---|---|---|
| AUS | 62 | 6499 | 6335 | 126 |
| BRA | 18 | 4022 | 4028 | 398 |
| CAN | 12 | 4879 | 4871 | 198 |
| EGY | 20 | 1955 | 1348 | 1904 |
| IDN | 21 | 9824 | 9903 | 15 |
| IND | 24 | 5010 | 5166 | 211 |
| KEN | 2 | 1075 | 1075 | 2467 |

## What to compare against

OSV-5M baselines: human annotators ~6407 km mean error; best baseline model ~1814 km,
68% country accuracy, Geoscore 3361. DIG (diffusion over location embeddings) reports
4095 Geoscore / 851 km / 83.4-60.1-24.6% country-region-city. Quote the per-country
table with any headline: sparse regions are systematically worse and density explains
only part of the gap.