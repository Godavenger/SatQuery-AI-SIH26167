# Project review — 25 October 2026

This review covers the runnable application, setup, inference assets, test coverage,
evidence handling and repository delivery. It distinguishes verified engineering
fixes from scientific work that still requires new data or evaluation.

## Implemented improvements

| Area | Problem found | Delivered improvement |
|---|---|---|
| Setup | Upload/test dependencies were missing; NumPy conflicted with Numba | Separate core/full/dev requirements, compatible NumPy pin, clean CPU installation verified |
| Portability | Eager Torch import prevented the spectral-only path; Windows manifest paths failed elsewhere | Lazy model imports, portable paths, Windows/Linux CI |
| Runtime assets | GitHub had no trained weights or mission images | Versioned runtime ZIP with 60 files, per-file/archive hashes, safe installer and offline MiniLM |
| Model startup | Local checkpoint initialization tried to download pretrained weights | Build the matching architecture locally, validate checkpoint coverage and prefer bundled text weights |
| Ingest | Source nodata was lost, grids were compared by shape, map boxes used projected coordinates | Preserve nodata, reproject raster grids, transform output coordinates to WGS84 |
| Comparison | Optical/SAR correlation could create false shifts; cloudy areas distorted changes | Restrict pixel alignment to comparable temporal pairs and use common observed area |
| Detection/fusion | Sparse changes could disappear; cloud/SAR masks were inconsistent | Preserve sparse changes, exclude invalid radar and use supported SAR evidence through cloud |
| Trust | Explicit specialist abstention could be overwritten; unsupported questions could get answers | Preserve abstention and reject missing evidence/unsupported object targets |
| API | Arbitrary local paths, unbounded inputs, blocking inference and inconsistent errors | Restrict paths to data, validate requests, bound uploads, serialize inference in a worker thread |
| Reports | NumPy values could fail JSON; conflicts/evidence disappeared after restart | Normalize serialization, retain conflicts and persist evidence files |
| Console | Failed live calls silently displayed demo answers; repeated replies reused one element | Visible retryable errors, independent replies, correct model labels and explicit simulation |
| Upload/accessibility | Upload wasn't connected to inference; modal and focus behavior needed fixes | Live upload metadata, keyboard/focus improvements, responsive verification |
| Startup | Preview server served the wrong folder; launcher used a fixed delay | Correct static root and a virtual-environment-aware launcher that opens the served UI |
| Evaluation | Routing agreement was labeled pipeline accuracy; an empty run exited successfully | Explicit intent metric, actionable failures and outputs separate from historical metrics |
| Repository | No CI and a local assistant settings file was tracked | Automated checks, runtime/output ignores, local settings removed from Git |
| Pre-release audit | Cross-intent UI `explanation_method` 422s, HTTP 500 on bad sensor profiles, missing-band RGB grounding/VQA fallbacks, missing fusion visual PNG, full-frame `changed_pct` denominator, `run_eval` v1/v2 alias, missing 10th site and stale model names in console | Typed top-level `explanation_method`, HTTP 422 error mapping, honest missing-band abstentions, fusion overlay PNG rendering, `common_valid` change percentage, distinct `RuleRouter` baseline in `run_eval.py`, Kaziranga site entry, VQA telemetry fix and honest capability labels |

## Validation

- A fresh Python 3.12 environment installed `requirements-dev.txt` without Torch;
  `pip check` reported no broken requirements.
- Unit and integration regressions cover API validation, geospatial processing,
  abstention, PDF/JSON output, archive integrity and evaluation failure behavior.
- Playwright checked repeated answers, literal markup, trace visibility, model
  labels, API errors, uploaded-image metadata, keyboard behavior and layouts at
  1440, 768 and 390 pixels. External map imagery was blocked in these deterministic
  tests, so they do not validate third-party service availability or real hardware.
- The ZIP was installed into an empty directory; all 60 file hashes verified.
- From that installed bundle, all six API intents ran on prepared Assam imagery
  with external socket connections disabled. PDFs and available PNG evidence
  returned HTTP 200. Grounding abstention was preserved.
- GitHub Actions checks Python 3.12 on Windows and Linux without private data or
  learned models. The workflow is in `.github/workflows/tests.yml`.

The test suite verifies engineering behavior. It does not establish new scientific
accuracy, coverage or calibration. See the repository's Actions page for results
on each pushed commit.

## Work still requiring data or research

| Priority | Remaining work | What completion needs |
|---|---|---|
| High | Re-run benchmarks and calibration after the imagery/mask fixes | Full benchmark datasets, chosen training/evaluation protocol and sufficient compute; publish newly dated metrics |
| High | SAR coverage for Gangotri, Rondonia, Creek Fire and Nile | Suitable Sentinel-1 scenes; the existing ASF fetch path needs Earthdata credentials |
| Medium | RSVQA-HR `test_phili` and SECOND multiclass evaluation | Download the missing datasets and run the evaluation protocol |
| Medium | Discrete-object detection (ships, aircraft, vehicles) | Licensed labeled data, detector adaptation, grounding evaluation and calibrated abstention |
| Medium | Independent specialist cross-checking | Multi-head execution, conflict-resolution design and validation; current reconciliation is within one selected task |
| Medium | Full-scene analysis | Tile mosaicking, overlap reconciliation, whole-scene evidence and area validation; current queries analyze the first 512px tile |
| Deployment dependent | Authenticated multiuser service | Identity/access control, user data isolation, retention, monitoring and deployment load/security testing |
| Deployment dependent | Fully offline globe/map | An appropriately licensed, bounded imagery cache; online imagery services remain required for uncached views |

These are not represented as completed. This release improves the working demo and
distributes its runtime, while retaining honest limitations. The tracked benchmark
JSONs and PDFs describe earlier measurements; `CHECKPOINT.md` is historical and
contains superseded continuation notes. No benchmark numbers were fabricated or
silently updated during this review.
