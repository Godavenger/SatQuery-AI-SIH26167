# SatQuery AI — Ask the Satellite

**Smart India Hackathon 2026 · SIH26167 (ISRO / Space Technology)**

An evidence-first assistant for satellite imagery: ask a question, describe a scene,
ground a supported land-cover class, compare two dates, or combine optical and SAR
observations. Results include confidence, an execution trace, visual evidence and a
PDF report. The interface includes a 3-D globe and a satellite map.

[![Tests](https://github.com/Godavenger/SatQuery-AI-SIH26167/actions/workflows/tests.yml/badge.svg)](https://github.com/Godavenger/SatQuery-AI-SIH26167/actions/workflows/tests.yml)

## Quick start

Use **Python 3.12**. The core installation runs spectral analysis on CPU and does
not require PyTorch. Download the runtime bundle for the ten prepared mission
sites. Without imagery, use the image-upload control or the clearly labeled
simulated interface demo.

Windows, from the repository folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.venv\Scripts\python.exe scripts/runtime_assets.py install
.\START_DEMO.bat
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python scripts/runtime_assets.py install
python scripts/serve.py
```

The launcher opens **http://127.0.0.1:7860/ui/** after the server is ready. It uses
the same origin for the interface and API. Use `python scripts/serve.py --no-browser`
for a terminal-only launch or `--port 7861` to choose a different port.
API documentation: `/docs`; model/data readiness: `/health`.

## Trained inference and offline runtime

For the learned heads, install PyTorch first and then the full dependencies in the
same virtual environment:

```bash
# Explicit CPU build; on Windows use .venv\Scripts\python.exe in place of python.
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python scripts/runtime_assets.py verify
```

For CUDA 12.1, replace the PyTorch index with
`https://download.pytorch.org/whl/cu121`. The trained runtime prefers bundled local
MiniLM and encoder weights; no model download is required after installing the
bundle. `/health` reports whether learned or spectral inference is available.

[Release v1.1.0](https://github.com/Godavenger/SatQuery-AI-SIH26167/releases/tag/v1.1.0)
contains the **395.8 MiB runtime archive**: inference checkpoints, router, MiniLM,
four quantized ONNX graphs, and Sentinel imagery for ten mission sites. The
installer checks the archive and all 60 files against `runtime-assets.json`.
It preserves different existing files unless `--overwrite` is explicitly supplied.

For an offline transfer, download the ZIP once, copy it with the repository, then run:

```bash
python scripts/runtime_assets.py install --archive /path/to/satquery-runtime-v1.1.0.zip
```

Python packages must also be installed before going offline. The globe/map imagery
and uncached location searches still need internet. ONNX land-cover inference is
available separately in `satquery/stage2/onnx_infer.py`; it is not a replacement for
all six pipeline tasks. See [asset provenance](docs/ASSETS.md).

## Using the console

1. Select a mission site and open its analysis workspace.
2. Ask a question or use a task preset. For a personal image, choose **Upload image**.
3. Inspect the answer, confidence and actual model name, then open **Trace JSON**,
   visual evidence, or the PDF report.

GeoTIFF inputs retain sensor and geographic metadata. PNG/JPEG uploads use the
explicit RGB benchmark path and cannot provide geographic coordinates or missing
spectral bands. Unsupported evidence causes abstention. A single uploaded image
cannot support a two-date comparison or optical–SAR fusion.

The backend evaluates the **first tile, at most 512 × 512 pixels, per input**.
Evidence previews use that footprint; this release is not full-scene mosaicking.
Live request failures remain visible and preserve the question for retry. They do
not generate a simulated answer. The static preview can be opened independently:

```bash
python demo/server.py
# http://127.0.0.1:8000 — simulated unless a live backend is detected
```

## Verification and evaluation

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q

# Browser checks: repeated queries, errors, upload, output escaping and layouts
python -m pip install playwright
python -m playwright install chromium
python scripts/verify_frontend.py

# Real mission pipeline; writes a new result under ignored data/runs/
python scripts/run_eval.py --quick
```

GitHub Actions runs tests on Windows and Linux with no private data, weights or
PyTorch dependency. The quick scorecard checks **routing/intent agreement and
abstention**, not semantic answer accuracy. It exits with failure when no imagery
was evaluated or a pipeline error occurred.

Research evaluations require the full dependencies and separately fetched datasets:

```bash
python scripts/eval_benchmarks.py --bench all --mode both
python scripts/run_ablations.py
python scripts/fit_calibration.py
```

The tracked `data/*.json` metrics and benchmark/report PDFs are **historical
measurements of the earlier implementation**. They have not been regenerated after
the v1.1.0 nodata, alignment and change-mask fixes. See
[the review and remaining work](docs/PROJECT_REVIEW.md) for current validation.

## Scope and remaining research

- Grounding uses spectral indices and connected components; change detection uses
  change-vector analysis; fusion combines optical/SAR land-cover signals. There is
  **no trained discrete-object detector** for ships, aircraft or vehicles.
- Signals are reconciled within the selected specialist. Independent specialist
  cross-examination is not implemented.
- Gangotri, Rondonia, Creek Fire and Nile lack prepared SAR imagery. Fusion queries
  abstain when only optical scenes are available (if two optical scenes are supplied,
  fusion degrades to single-modality description). Backfill needs suitable imagery;
  the ASF script requires Earthdata credentials.
- RSVQA-HR `test_phili` and SECOND multiclass change evaluation remain unrun.
  Zero-shot transfer is weak; supervised/adapted benchmark numbers do not establish
  accuracy on arbitrary locations. EuroSAT 97.78% is a historical result.
- The server is for **localhost/demo use**. It has request bounds, safe data paths
  and local CORS, but has no authentication, multiuser isolation or production
  deployment guarantees. Extra permitted browser origins can be configured with
  `SATQUERY_CORS_ORIGINS` (comma separated).

## Repository layout

| Path | Purpose |
|---|---|
| `satquery/` | Typed contracts, ingest, routing, specialist heads, integration, API and report rendering |
| `scripts/` | Startup, asset installation, data acquisition, training and evaluations |
| `tests/` | API, pipeline, integrity and evaluation regressions |
| `docs/` | Web console, vendored assets, reports and project review |
| `runtime-assets.json` | Versioned SHA-256 inventory of downloadable inference assets |
| `data/` | Tracked historical metrics and ignored local imagery/run outputs |
| `models/` | Downloaded inference artifacts; excluded from Git history |
| `CHECKPOINT.md` | Historical build log; current status is in `docs/PROJECT_REVIEW.md` |

## License

Project code is MIT licensed; see [LICENSE](LICENSE). Third-party fonts, JavaScript,
models and satellite data retain their upstream terms. See
[vendored assets](docs/vendor/LICENSES.md) and [runtime assets](docs/ASSETS.md).
