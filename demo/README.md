# SatQuery AI demo

From the repository root, install Python dependencies and runtime assets as
explained in [README.md](../README.md), then run:

```bash
python scripts/serve.py
```

On Windows, `START_DEMO.bat` uses `.venv` automatically. The live console is served
at http://127.0.0.1:7860/ui/ and API documentation is at `/docs`.

For an interface preview without installing the analysis dependencies:

```bash
python demo/server.py
```

Open http://127.0.0.1:8000. Preview results are labeled simulated. When a local
backend is detected, the console uses live analysis; a failed live request displays
an error and preserves the question for retry.

Choose a mission site, open the analysis workspace and submit a task preset or
question. Results include the actual specialist, confidence, trace, visual evidence
and a downloadable PDF. The image-upload control supports GeoTIFF and RGB PNG/JPEG;
RGB uploads do not gain geographic metadata or missing spectral bands.

The prepared runtime includes ten optical mission sites and SAR for six. Remote
map tiles and uncached location searches require internet. Learned inference uses
the optional full dependencies and bundled local model files; core-only installs
use supported spectral evidence and abstain when it is insufficient.

RemoteCLIP, LLaVA-RS, ChangeFormer and other roadmap architectures are not the
shipped models. See [current limitations and validation](../docs/PROJECT_REVIEW.md).
