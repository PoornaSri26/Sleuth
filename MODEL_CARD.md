# Model card — global image geolocation (project 2)

## Intended use
Research system that estimates where a photograph was taken: a point estimate, a ranked list
of candidate cities, and a **conformal region with a stated coverage level**. Intended for
benchmark work on OpenStreetView-5M and for studying calibration under geographic
distribution shift.

## Not intended for
- Locating private individuals, homes, or vehicles from user-uploaded imagery.
- Any law-enforcement or intelligence use without legal review. Output is a lead, not a fact.
- Regions absent from training: the model cannot be "uncertain" about a country it has never
  seen in a way that is calibrated for that country.

## Training data
Shipped default: procedurally generated street scenes (`src/world.py`) — a harness only.
Real use: OpenStreetView-5M (CC-BY-SA, Mapillary), with the release's 1 km buffer and user
split preserved. Optional secondary evaluation on Im2GPS3k / YFCC4k, always with the
train/test geographic-overlap caveat.

## Architecture
Conv encoder → 128-d embedding → hierarchical heads (country, region, city) plus a bounded
local-offset head; the point estimate is the probability-weighted mixture over cities.
Optional GeoCLIP-style Fourier location encoder trained with region-level multi-positive
InfoNCE.

## Metrics
Mean/median haversine km, Geoscore (5000·exp(−d/1492.7)), accuracy at 25/200/750/2500 km,
country/region/city accuracy, per-country table, conformal coverage and mean set size, and a
kNN retrieval baseline on the same embeddings.

## Known limitations
1. **Sparse-region bias.** Error concentrates in under-sampled countries; class density
   explains only part of it (r ≈ −0.25 in the OSV-5M analysis). Always publish the per-country
   table, not just the global mean.
2. **Flickr benchmarks flatter.** Im2GPS3k/YFCC4k overlap the pretraining distribution far
   more than OSV-5M does.
3. **Sub-km accuracy is poor** without refinement: embedding decoders are coarse below 1 km.
4. **Fine-tuning can hurt retrieval.** The index must record which encoder built it.
5. **A point estimate cannot express ambiguity**; use the conformal set for "within this
   area" claims and say what a non-singleton set means. Coverage is not automatic: on the
   shipped toy world a 90%-target city set covers 77% of test images at a mean of ~35 of 40
   cities, because calibration and test cities are disjoint and only a handful of city units
   are available to fit the quantile. Treat the target as a claim to verify on the real split,
   not as a property of the method.
6. **Missing labels.** Around a third of OSV-5M images lack area labels; missing stays
   missing, never inferred.
7. **Privacy.** High-accuracy geolocation is a surveillance capability. Restrict to public
   research data; publish a privacy-risk note.

## Confidence
`expected_latlon` is a mixture mean, not a confidence. The calibrated artefact is the
conformal city set (`src/conformal.py`): report empirical coverage and mean set size together,
because coverage alone is trivially inflated by large sets.

## Ethical notes
Do not deploy on private photographs. Consider a geo-privacy red-team check (home location
from a social-media-style image) as part of the release, and state clearly that the system was
evaluated only on public street-level imagery.
