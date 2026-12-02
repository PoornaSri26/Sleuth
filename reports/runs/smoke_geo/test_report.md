# smoke_geo — geolocation test report

- test images: 61
- mean error: **8533 km**, median 9718 km
- Geoscore: **248**
- acc@25km 0.000 | acc@200km 0.000 | acc@750km 0.000 | acc@2500km 0.098
- country 0.066 | region 0.000 | city 0.000

## Calibration (conformal city sets)

- target coverage 0.90 -> empirical **0.84**, mean set size 39.1 (median 39)

## Retrieval baseline

- kNN(k=5) mean 4144 km, Geoscore 1632

## Per-country

| country | n | mean km | median km | Geoscore |
|---|---|---|---|---|
| AUS | 18 | 12044 | 11944 | 2 |
| BRA | 7 | 9709 | 9708 | 7 |
| CAN | 10 | 10301 | 10301 | 5 |
| EGY | 4 | 1016 | 1018 | 2532 |
| IDN | 5 | 9622 | 9626 | 8 |
| IND | 15 | 5078 | 5333 | 170 |
| KEN | 2 | 2189 | 2189 | 1154 |

## What to compare against

OSV-5M baselines: human annotators ~6407 km mean error; best baseline model ~1814 km,
68% country accuracy, Geoscore 3361. DIG (diffusion over location embeddings) reports
4095 Geoscore / 851 km / 83.4-60.1-24.6% country-region-city. Quote the per-country
table with any headline: sparse regions are systematically worse and density explains
only part of the gap.