"""FastAPI backend for SatQuery AI (Stage 5 serving layer).

Endpoints match the contract in section 8 of the pipeline design:

    POST /upload           GeoTIFF or benchmark image -> tiles + manifest
    POST /query            natural-language query + tile refs -> answer
    GET  /report/{run_id}  downloadable PDF report
    GET  /health           readiness: lists loaded models with versions

CORS permits local browser origins and file:// for the desktop demo. Additional
origins can be explicitly listed in SATQUERY_CORS_ORIGINS (comma separated).
This unauthenticated service is intended for localhost use.

Run:
    cd C:\\Users\\Sharanya\\Documents\\Hackathon\\SatQuery_AI_SIH26167
    uvicorn satquery.api:app --port 7860 --reload
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool
import rasterio
from satquery import __version__

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = DATA / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 400_000_000
MAX_QUERY_BYTES = 64 * 1024
MAX_CACHED_RUNS = 32


class _RequestTooLarge(Exception):
    pass


class RequestSizeLimit:
    """Bound multipart bodies before Starlette spools them to disk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        limit = (MAX_UPLOAD_BYTES + 1_048_576
                 if scope.get("path") == "/upload" else MAX_QUERY_BYTES)
        headers = dict(scope.get("headers", []))
        try:
            length = int(headers.get(b"content-length", b"0"))
            if length < 0:
                raise ValueError
        except ValueError:
            return await JSONResponse({"detail": "Invalid Content-Length"}, 400)(
                scope, receive, send)
        if length > limit:
            return await JSONResponse({"detail": "Request body exceeds size limit"}, 413)(
                scope, receive, send)
        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise _RequestTooLarge
            return message

        try:
            await self.app(scope, bounded_receive, send)
        except _RequestTooLarge:
            await JSONResponse({"detail": "Request body exceeds size limit"}, 413)(
                scope, receive, send)

# in-memory run store (survives the session; lost on restart — acceptable for demo)
_RUN_STORE: dict[str, dict] = {}

# Run ids come from new_run_id() = "run_<ms>_<hex>". Validate any client-supplied
# run_id before using it to build a filesystem path, so a crafted value cannot
# escape the runs directory.
_RUN_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,80}")


def _valid_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return run_id

app = FastAPI(
    title="SatQuery AI",
    description="Interactive Vision-Language Assistant for Multimodal Remote Sensing — SIH26167",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"] + [origin.strip() for origin in
                              os.getenv("SATQUERY_CORS_ORIGINS", "").split(",")
                              if origin.strip()],
    allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.add_middleware(RequestSizeLimit)

# serve the docs directory as static root (index.html lives there)
DOCS = ROOT / "docs"
if DOCS.exists():
    app.mount("/ui", StaticFiles(directory=str(DOCS), html=True), name="ui")


@app.get("/", include_in_schema=False)
def homepage():
    return RedirectResponse("/ui/")


# --------------------------------------------------------------------------
# /health
# --------------------------------------------------------------------------


@app.get("/health")
def health():
    from satquery.stage1.registry import registry_snapshot

    # Report the trained artifacts and whether they actually loaded, so a
    # reviewer can tell a live checkpoint from a silent fallback to the
    # closed-form spectral path.
    models: dict[str, Any] = {}
    try:
        from satquery.stage2.neural import get_neural
        models = get_neural().describe()
    except Exception as e:                                 # noqa: BLE001
        models = {"error": f"{type(e).__name__}: {e}"}
    try:
        from satquery.stage1.router import load_router
        r = load_router()
        models["router"] = {
            "name": r.name, "version": r.version,
            "loaded": getattr(r, "loaded", False),
            "metrics": getattr(r, "metrics", {}),
        }
    except Exception as e:                                 # noqa: BLE001
        models["router"] = {"loaded": False, "error": str(e)}

    return {
        "status": "ok",
        "time": time.time(),
        "version": __version__,
        "tools": registry_snapshot(),
        "models": models,
        "inference_mode": "trained" if models.get("vqa_scorer", {}).get("loaded")
                          else "spectral",
        "data_available": (DATA / "raw" / "manifest.json").is_file(),
        "data_manifest": "data/raw/manifest.json"
            if (DATA / "raw" / "manifest.json").exists() else None,
    }


# --------------------------------------------------------------------------
# /upload
# --------------------------------------------------------------------------


class UploadResponse(BaseModel):
    tile_id: str
    sensor_id: str
    gsd_m: float
    bands: list[str]
    shape: list[int]
    modality: str
    ts: Optional[str]
    clear_fraction: float
    cached_path: str
    warnings: list[str]
    log: list[dict]


@app.post("/upload", response_model=UploadResponse)
def upload(
    file: UploadFile = File(...),
    profile_id: Optional[str] = Query(None, description="Sensor profile override"),
    ts: Optional[str] = Query(None, description="Acquisition timestamp ISO-8601"),
    benchmark_path: bool = Query(False, description="Set true for benchmark PNG/JPEG"),
):
    """Stage 0 ingest over HTTP. Accepts GeoTIFF (default) or PNG/JPEG (benchmark_path=true).

    Security:
    - file-size cap (400 MB)
    - band-count cap (16)
    - pixel-dimension cap (20 000 px)
    - decompression-bomb guard
    All caps enforced inside ``satquery.stage0.ingest.IngestLimits``.
    """
    from satquery.stage0.profiles import BENCHMARK_FORMATS, GEO_FORMATS
    suffix = Path(file.filename or "upload.tif").suffix.lower()
    allowed = set(GEO_FORMATS) | (set(BENCHMARK_FORMATS) if benchmark_path else set())
    if suffix not in allowed:
        file.file.close()
        raise HTTPException(422, "Upload a GeoTIFF, or enable benchmark_path for PNG/JPEG")
    tmp_path = None
    try:
        from satquery.stage0.ingest import ingest
        if ts:
            _validate_timestamp(ts)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            digest = hashlib.sha256()
            size = 0
            while chunk := file.file.read(1_048_576):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Upload exceeds the 400 MB size limit")
                digest.update(chunk)
                tmp.write(chunk)
        if not size:
            raise HTTPException(422, "The uploaded file is empty")
        result = ingest(tmp_path, profile_id=profile_id, ts=ts,
                        benchmark_path=benchmark_path)
        tile = result.tiles[0]

        # cache the file under a content-addressed path
        h = digest.hexdigest()
        cached = DATA / "uploads" / f"{h}{suffix}"
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_path, cached)

        return UploadResponse(
            tile_id=tile.id,
            sensor_id=tile.sensor_id,
            gsd_m=round(tile.gsd, 4),
            bands=sorted(tile.bands),
            shape=list(tile.shape),
            modality=tile.modality,
            ts=tile.ts,
            clear_fraction=round(tile.clear_fraction, 4),
            cached_path=cached.relative_to(ROOT).as_posix(),
            warnings=result.warnings,
            log=result.log,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    finally:
        file.file.close()
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


# --------------------------------------------------------------------------
# /query
# --------------------------------------------------------------------------


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)

    query: str = Field(min_length=1, max_length=4000)
    tile_paths: list[str] = Field(default_factory=list, max_length=2)
    timestamps: Optional[list[Optional[str]]] = Field(default=None, max_length=2)
    profile_ids: Optional[list[Optional[str]]] = Field(default=None, max_length=2)
    params: Optional[dict[str, Any]] = None
    explanation_method: Optional[Literal["box", "shap", "lime"]] = None
    use_cache: bool = True
    benchmark_path: bool = False
    # convenience fields used by the demo site picker
    site_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,80}$")
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lon: Optional[float] = Field(default=None, ge=-180, le=180)
    layer: Optional[str] = Field(default=None, max_length=80)
    date: Optional[str] = Field(default=None, max_length=40)

    @field_validator("timestamps")
    @classmethod
    def valid_timestamps(cls, values):
        for value in values or []:
            if value is not None:
                _validate_timestamp(value)
        return values

    @field_validator("date")
    @classmethod
    def valid_date(cls, value):
        if value is not None:
            _validate_timestamp(value)
        return value

    @model_validator(mode="after")
    def validate_inputs(self):
        if (self.lat is None) != (self.lon is None):
            raise ValueError("lat and lon must be provided together")
        if self.tile_paths:
            for values, name in ((self.timestamps, "timestamps"),
                                 (self.profile_ids, "profile_ids")):
                if values is not None and len(values) != len(self.tile_paths):
                    raise ValueError(f"{name} must match tile_paths length")
        if self.site_id is None and self.lat is not None:
            key = f"{self.lat:.6f},{self.lon:.6f}"
            self.site_id = "pin_" + hashlib.sha256(key.encode()).hexdigest()[:16]
        return self


def _validate_timestamp(value: str) -> str:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamps must use ISO-8601 dates or datetimes") from exc
    return value


class QueryResponse(BaseModel):
    run_id: str
    task: str
    model: str
    answer: str
    confidence: float
    abstained: bool
    output_kind: str
    visual: dict
    visual_url: Optional[str]
    comparison_url: Optional[str]
    raw: dict
    trace: dict
    report_url: str


# --------------------------------------------------------------------------
# on-demand imagery for ad-hoc pinned locations (shift-clicked points)
# --------------------------------------------------------------------------

PIN_FETCH_SEMAPHORE = asyncio.Semaphore(1)   # one STAC fetch at a time

HISTORICAL_QUERY = re.compile(
    r"\b(over (?:a |one |the )?year|year(?:s)? or so|last year|past year|"
    r"oldest|earliest|latest|histor(?:y|ical)|since \d{4}|"
    r"from \d{4} to \d{4})\b", re.IGNORECASE)


def _historical_change_query(query: str) -> bool:
    return bool(HISTORICAL_QUERY.search(query or ""))


def _manifest_s2_paths(entry: dict[str, Any]) -> list[tuple[str, str]]:
    records = []
    for record in entry.get("s2", []):
        path = _manifest_path(record)
        if path and record.get("date"):
            records.append((str(record["date"]), str(path)))
    return sorted(records)


def _pair_spans_year(paths: list[str]) -> bool:
    if len(paths) < 2:
        return False
    dates = []
    for path in paths[:2]:
        try:
            with rasterio.open(path) as src:
                dates.append(str(src.tags().get("ACQUISITION_DATE", "")))
        except Exception:
            return False
    if not all(dates):
        return False
    try:
        first = date.fromisoformat(dates[0][:10])
        second = date.fromisoformat(dates[1][:10])
    except ValueError:
        return False
    return abs((second - first).days) >= 365


def _fetch_historical_pair(req: "QueryRequest") -> list[str]:
    """Fetch and register a verified oldest/latest Sentinel-2 pair."""
    from scripts import fetch_data as fd

    site = req.site_id or "pin"
    manifest = _load_manifest()
    entry = manifest.get(site) or {
        "site": site, "lat": req.lat, "lon": req.lon,
        "mode": "change", "s2": [], "s1": [], "pinned": True,
    }
    lat, lon = entry.get("lat", req.lat), entry.get("lon", req.lon)
    if lat is None or lon is None:
        return []
    lat, lon = float(lat), float(lon)
    existing = {r.get("path") for r in entry.get("s2", [])}

    oldest_windows = [
        ("2015-06-23", "2017-12-31"),
        ("2018-01-01", "2020-12-31"),
    ]
    latest_windows = [
        ("2025-09-01", date.today().isoformat()),
        ("2024-01-01", date.today().isoformat()),
    ]
    for tag, windows, order in (
            ("oldest", oldest_windows, "oldest"),
            ("latest", latest_windows, "latest")):
        for window in windows:
            try:
                record = fd.fetch_s2(
                    site, lat, lon, window, tag, order=order)
            except Exception as e:                             # noqa: BLE001
                print(f"[history {site}/{tag}] FAILED: {type(e).__name__}: {e}")
                record = None
            if record and record["path"] not in existing:
                entry.setdefault("s2", []).append(record)
                existing.add(record["path"])
                break

    entry["mode"] = "change"
    manifest[site] = entry
    try:
        _save_manifest(manifest)
    except Exception as e:
        print(f"[history {site}] manifest update failed: {e}")

    paths = _manifest_s2_paths(entry)
    if len(paths) < 2:
        return []
    return [paths[0][1], paths[-1][1]]


def _classify_intent(query: str) -> str:
    """Offline intent guess so the fetcher knows which tiles to pull."""
    try:
        from satquery.stage1.router import load_router
        return load_router().route(query)[0]
    except Exception:
        return "describe"


def _fetch_pin_tiles(req: "QueryRequest") -> list[str]:
    """Fetch real Sentinel-2 (+SAR when needed) for an arbitrary lat/lon.

    Reuses the scripts/fetch_data.py STAC machinery and registers the
    result in the manifest under the pin id so follow-up questions on
    the same workspace window hit the cache instead of re-fetching.
    Returns absolute tile paths, [] when nothing could be fetched.
    """
    from scripts import fetch_data as fd

    intent = _classify_intent(req.query or "describe")
    need_pair = intent in ("change", "change-qa")
    need_sar = intent == "fuse"

    site = req.site_id or "pin"
    manifest = _load_manifest()
    entry = manifest.get(site) or {
        "site": site, "lat": req.lat, "lon": req.lon, "mode": "single",
        "bbox": fd.bbox_for(req.lat, req.lon), "s2": [], "s1": [], "pinned": True,
    }
    end = datetime.fromisoformat(req.date.replace("Z", "+00:00")).date() if req.date else date.today()
    recent = ((end - timedelta(days=180)).isoformat(), end.isoformat())
    early = ((end - timedelta(days=365)).isoformat(),
             (end - timedelta(days=181)).isoformat())
    windows = [early, recent] if need_pair else [recent]

    def has_scene(kind, window):
        return any(window[0] <= str(record.get("date", ""))[:10] <= window[1]
                   and _manifest_path(record) for record in entry.get(kind, []))

    def append_scene(kind, record):
        if record and record["path"] not in {r.get("path") for r in entry.get(kind, [])}:
            entry.setdefault(kind, []).append(record)

    try:
        for tag, win in zip(("t1", "t2"), windows):
            if not has_scene("s2", win):
                append_scene("s2", fd.fetch_s2(site, req.lat, req.lon, win, tag))
        if need_sar and not has_scene("s1", recent):
            append_scene("s1", fd.fetch_s1(site, req.lat, req.lon, recent, "t1"))
    except Exception as e:                                 # noqa: BLE001
        print(f"[pin-fetch {site}] FAILED: {type(e).__name__}: {e}")
        return []

    if not any(_manifest_path(r) for r in entry.get("s2", []) + entry.get("s1", [])):
        return []

    # register in the manifest so subsequent queries on this pin resolve
    # like any mission site
    try:
        manifest = _load_manifest()
        if need_pair:
            entry["mode"] = "change"
        manifest[site] = entry
        _save_manifest(manifest)
    except Exception as e:                                 # noqa: BLE001
        print(f"[pin-fetch {site}] manifest update failed: {e}")
    return _resolve_tile_paths(req)


async def _resolve_tiles_async(req: QueryRequest) -> list[str]:
    """Manifest/cache resolution first; on-demand fetch for new pins.

    The on-demand path is guarded by a semaphore (single-flight): the
    frontend can retry while a fetch is in flight and will wait for it
    rather than firing a duplicate STAC crawl.
    """
    cached = await run_in_threadpool(_resolve_tile_paths, req)
    if req.tile_paths:
        return cached
    intent = await run_in_threadpool(_classify_intent, req.query)
    if (cached and _historical_change_query(req.query)
            and intent in ("change", "change-qa")):
        if _pair_spans_year(cached):
            return cached
        loop = asyncio.get_running_loop()
        async with PIN_FETCH_SEMAPHORE:
            historical = await loop.run_in_executor(
                None, _fetch_historical_pair, req)
            if historical:
                return historical
    entry = _load_manifest().get(req.site_id, {})
    incomplete_pin = (entry.get("pinned") and len(cached) < 2
                      and intent in ("change", "change-qa", "fuse"))
    if cached and not incomplete_pin:
        return cached
    if req.lat is None or req.lon is None:
        return []

    loop = asyncio.get_running_loop()
    async with PIN_FETCH_SEMAPHORE:
        # re-check inside the lock: an earlier holder may have just
        # registered this pin
        cached = await run_in_threadpool(_resolve_tile_paths, req)
        if cached and (len(cached) >= 2 or not incomplete_pin):
            return cached
        fetched = await loop.run_in_executor(None, _fetch_pin_tiles, req)
        return fetched or cached


# --------------------------------------------------------------------------
# rendered visual evidence
# --------------------------------------------------------------------------

_RUN_MEDIA: dict[str, dict[str, bytes]] = {}
INFERENCE_SEMAPHORE = asyncio.Semaphore(1)


def _normalise_rgb(arrays: list[Any]) -> Any:
    import numpy as np
    rgb = np.stack(arrays, axis=-1).astype(np.float32)
    finite = np.isfinite(rgb)
    if not finite.any():
        raise ValueError("tile contains no finite pixels")
    lo, hi = np.percentile(rgb[finite], [2.0, 98.0])
    if hi - lo < 1e-6:
        lo, hi = float(rgb[finite].min()), float(rgb[finite].max()) + 1.0
    rgb[~finite] = lo
    return np.clip(((rgb - lo) / (hi - lo)) * 255.0, 0, 255).astype("uint8")


def _tile_rgb(tile: Any, valid_mask: Any = None) -> Any:
    """Render the exact canonical pixels passed to a specialist.

    Reopening source files here would discard sensor overrides, reprojection,
    residual alignment and nodata handling already applied by the pipeline.
    """
    import numpy as np

    valid = tile.valid_mask if valid_mask is None else valid_mask
    if not valid.any():
        return np.zeros((*tile.shape, 3), dtype=np.uint8)
    fallback = next(iter(tile.bands.values()))
    arrays = [np.where(valid, tile.bands.get(slot, fallback), np.nan)
              for slot in ("red", "green", "blue")]
    rgb = _normalise_rgb(arrays)
    rgb[~valid] = 0
    return rgb


def _overlay_evidence(rgb: Any, visual: dict[str, Any]) -> Any:
    import numpy as np
    from PIL import Image

    out = Image.fromarray(rgb, "RGB").convert("RGBA")
    overlay = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)
    mask = visual.get("mask")
    if mask is not None:
        active = np.asarray(mask) > 0
        overlay[active] = (239, 68, 68, 115)
    attribution = visual.get("attribution")
    if attribution is not None:
        values = np.asarray(attribution, dtype=np.float32)
        if values.max() > 1.0:
            values = values / max(float(values.max()), 1e-6)
        hot = values > 0.45
        overlay[hot] = (245, 158, 11, 145)
    if overlay[..., 3].any():
        out = Image.alpha_composite(out, Image.fromarray(overlay, "RGBA"))
    return out.convert("RGB")


def _png_bytes(image: Any) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    pil_image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    pil_image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _render_ground_visual(tiles: list[Any],
                          visual: Any) -> bytes | None:
    if not tiles or visual is None:
        return None
    rgb = _tile_rgb(tiles[0])
    vis = {
        "mask": getattr(visual, "mask", None),
        "attribution": getattr(visual, "attribution", None),
    }
    return _png_bytes(_overlay_evidence(rgb, vis))


def _render_fuse_visual(tiles: list[Any], visual: Any) -> bytes | None:
    if not tiles or visual is None or getattr(visual, "mask", None) is None:
        return None
    from PIL import Image
    from satquery.stage4.report import render_png_mask

    base_tile = next((t for t in tiles if t.has_optical), tiles[0])
    rgb = _tile_rgb(base_tile)
    base_img = Image.fromarray(rgb, "RGB").convert("RGBA")
    mask_png = render_png_mask(visual.mask, alpha=0.50)
    overlay = Image.open(io.BytesIO(mask_png)).convert("RGBA")
    if overlay.size != base_img.size:
        overlay = overlay.resize(base_img.size, Image.Resampling.NEAREST)
    composite = Image.alpha_composite(base_img, overlay)
    return _png_bytes(composite.convert("RGB"))


def _render_comparison(tiles: list[Any], visual: Any) -> bytes | None:
    if len(tiles) < 2 or visual is None or getattr(visual, "mask", None) is None:
        return None
    import numpy as np
    from PIL import Image, ImageDraw

    size = 480
    images = []
    first, second = tiles[:2]
    if (first.shape != second.shape or first.crs != second.crs
            or first.transform != second.transform):
        raise ValueError("Comparison evidence must use the same canonical grid")
    common_valid = first.valid_mask & second.valid_mask
    for tile in tiles[:2]:
        rgb = _tile_rgb(tile, valid_mask=common_valid)
        vis = {
            "mask": getattr(visual, "mask", None),
            "attribution": getattr(visual, "attribution", None),
        }
        image = _overlay_evidence(rgb, vis).resize(
            (size, size), Image.Resampling.LANCZOS)
        images.append(image)

    canvas = Image.new("RGB", (size * 2 + 24, size + 76), (4, 7, 17))
    draw = ImageDraw.Draw(canvas)
    canvas.paste(images[0], (8, 44))
    canvas.paste(images[1], (size + 16, 44))
    draw.rectangle((size + 11, 44, size + 12, size + 44), fill=(38, 42, 57))

    dates = [str(tile.ts or "unknown date") for tile in tiles[:2]]
    draw.text((12, 12), f"FIRST INPUT — {dates[0]}", fill=(94, 234, 212))
    draw.text((size + 20, 12), f"SECOND INPUT — {dates[1]}", fill=(94, 234, 212))
    draw.rectangle((8, size + 52, 24, size + 68), fill=(239, 68, 68))
    draw.text((32, size + 51), "marked spectral change", fill=(226, 232, 240))
    draw.text((235, size + 51),
              "analysis grid · dark pixels are outside the common valid area",
              fill=(148, 163, 184))
    return _png_bytes(np.asarray(canvas))


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """Run the full pipeline and return a QueryResponse.

    Tiles resolve in three steps: explicit tile_paths, the data manifest
    (mission sites and previously-fetched pins), and finally an on-demand
    Sentinel-2 fetch for ad-hoc pinned locations (shift-clicked points) so
    any point on Earth can be queried without a pre-planned fetch.
    """
    tile_paths = await _resolve_tiles_async(req)
    if not tile_paths:
        raise HTTPException(status_code=422,
                            detail="No tile paths supplied or resolvable "
                                   "from site_id, and on-demand fetch for "
                                   "lat/lon found no imagery")

    for values, name in ((req.timestamps, "timestamps"),
                         (req.profile_ids, "profile_ids")):
        if values is not None and len(values) != len(tile_paths):
            raise HTTPException(422, f"{name} must match the resolved tile count")
    # Heavy raster/model work must not block health checks or other clients.
    # Serialise inference because model initialization and tile caches are shared.
    async with INFERENCE_SEMAPHORE:
        return await run_in_threadpool(_run_and_persist, req, tile_paths)


def _run_and_persist(req: QueryRequest, tile_paths: list[str]) -> QueryResponse:
    from satquery.contracts import MissingBandError
    from satquery.pipeline import run_query
    from satquery.stage0.ingest import IngestError
    from satquery.stage0.profiles import UnknownSensorError
    from satquery.stage1.registry import NoToolError

    try:
        trace = run_query(
            query=req.query,
            tile_paths=tile_paths,
            timestamps=req.timestamps,
            profile_ids=req.profile_ids,
            requested_params=req.params,
            explanation_method=req.explanation_method,
            use_cache=req.use_cache,
            benchmark_path=req.benchmark_path,
        )
    except (IngestError, UnknownSensorError, MissingBandError,
            NoToolError, ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.exception("Pipeline execution failed")
        raise HTTPException(status_code=500,
                            detail="Analysis failed; see the backend log for details") from e

    # persist for /report
    td = trace.to_dict()
    _RUN_STORE[trace.run_id] = td
    run_file = RUNS / f"{trace.run_id}.json"
    run_file.write_text(json.dumps(td, indent=2, ensure_ascii=False), encoding="utf-8")

    ans = trace.answer
    media: dict[str, bytes] = {}
    if ans and ans.intent == "ground":
        try:
            rendered = _render_ground_visual(trace.evidence_tiles, ans.visual)
            if rendered:
                media["visual"] = rendered
        except Exception as e:                                 # noqa: BLE001
            print(f"[visual {trace.run_id}] render failed: {e}")
    if ans and ans.intent == "fuse":
        try:
            rendered = _render_fuse_visual(trace.evidence_tiles, ans.visual)
            if rendered:
                media["visual"] = rendered
        except Exception as e:                                 # noqa: BLE001
            print(f"[fuse-visual {trace.run_id}] render failed: {e}")
    if ans and ans.intent in ("change", "change-qa") and len(tile_paths) >= 2:
        try:
            rendered = _render_comparison(trace.evidence_tiles, ans.visual)
            if rendered:
                media["comparison"] = rendered
        except Exception as e:                                 # noqa: BLE001
            print(f"[comparison {trace.run_id}] render failed: {e}")
    if media:
        _RUN_MEDIA[trace.run_id] = media
        for kind, content in media.items():
            (RUNS / f"{trace.run_id}_{kind}.png").write_bytes(content)
    while len(_RUN_STORE) > MAX_CACHED_RUNS:
        oldest = next(iter(_RUN_STORE))
        _RUN_STORE.pop(oldest, None)
        _RUN_MEDIA.pop(oldest, None)

    return QueryResponse(
        run_id=trace.run_id,
        task=ans.intent if ans else "",
        model=ans.contributing[0] if ans and ans.contributing else "",
        answer=ans.text if ans else "",
        confidence=round(float(ans.confidence), 4) if ans else 0.0,
        abstained=ans.abstained if ans else True,
        output_kind=ans.output_kind if ans else "text",
        visual=td["answer"]["visual"] if ans else {},
        visual_url=f"/runs/{trace.run_id}/visual" if "visual" in media else None,
        comparison_url=f"/runs/{trace.run_id}/comparison" if "comparison" in media else None,
        raw=td["answer"]["raw"] if ans else {},
        trace=td,
        report_url=f"/report/{trace.run_id}",
    )


@app.get("/runs/{run_id}/visual")
def get_run_visual(run_id: str):
    _valid_run_id(run_id)
    png = _RUN_MEDIA.get(run_id, {}).get("visual")
    if png is None:
        path = RUNS / f"{run_id}_visual.png"
        if path.is_file():
            return FileResponse(path, media_type="image/png")
        raise HTTPException(status_code=404, detail="Visual evidence not found")
    return Response(png, media_type="image/png")


@app.get("/runs/{run_id}/comparison")
def get_run_comparison(run_id: str):
    _valid_run_id(run_id)
    png = _RUN_MEDIA.get(run_id, {}).get("comparison")
    if png is None:
        path = RUNS / f"{run_id}_comparison.png"
        if path.is_file():
            return FileResponse(path, media_type="image/png")
        raise HTTPException(status_code=404, detail="Comparison image not found")
    return Response(png, media_type="image/png")


@app.get("/report/{run_id}")
def get_report(run_id: str):
    """Render the PDF report for a completed run."""
    _valid_run_id(run_id)
    from satquery.stage4.report import build_pdf

    # try memory first, then disk
    td = _RUN_STORE.get(run_id)
    if td is None:
        path = RUNS / f"{run_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        try:
            td = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise HTTPException(500, "The saved run could not be read") from e

    # reconstruct a minimal TraceRecord from the dict for the PDF renderer
    from satquery.contracts import TraceRecord, TraceStep, Answer, Conflict, Visual
    tr = TraceRecord(run_id=run_id, query=td.get("query", ""),
                     started_at=td.get("started_at", 0),
                     finished_at=td.get("finished_at"),
                     tiles=td.get("tiles", []),
                     software=td.get("software", {}))
    for sd in td.get("steps", []):
        step = TraceStep(seq=sd.get("seq", 0), stage=sd.get("stage", 0),
                         name=sd.get("name", ""))
        for k, v in sd.items():
            if hasattr(step, k):
                try:
                    setattr(step, k, v)
                except Exception:
                    pass
        tr.steps.append(step)

    if td.get("answer"):
        ad = td["answer"]
        vd = ad.get("visual") or {}
        vis = Visual(kind=vd.get("kind", "none"), boxes=vd.get("boxes", []),
                     mask_classes=vd.get("mask_classes", {}),
                     legend=vd.get("legend", []),
                     attribution_method=vd.get("attribution_method"))
        tr.answer = Answer(
            text=ad.get("text", ""),
            confidence=float(ad.get("confidence", 0)),
            intent=ad.get("intent", ""),
            output_kind=ad.get("output_kind", "text"),
            abstained=bool(ad.get("abstained", False)),
            abstain_reason=ad.get("abstain_reason", ""),
            visual=vis,
            raw=ad.get("raw", {}),
            calibration=ad.get("calibration", {}),
            contributing=ad.get("contributing", []),
            conflicts=[Conflict(between=tuple(c["between"]), detail=c["detail"],
                                penalty=float(c["penalty"]))
                       for c in ad.get("conflicts", [])],
        )

    try:
        pdf = build_pdf(tr)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF render failed: {e}")

    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="satquery_{run_id}.pdf"'},
    )


@app.get("/sites")
def list_sites():
    """Manifest of available demo sites with data."""
    return _load_manifest()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _resolve_tile_paths(req: QueryRequest) -> list[str]:
    """Resolve tile_paths from the request, falling back to manifest lookup."""
    if req.tile_paths:
        return [str(_allowed_tile_path(p)) for p in req.tile_paths]

    if not req.site_id:
        return []

    manifest = _load_manifest()
    entry = manifest.get(req.site_id)
    if not entry:
        return []

    intent = _classify_intent(req.query or "describe")
    if entry.get("pinned") and req.date and not _historical_change_query(req.query):
        end = datetime.fromisoformat(req.date.replace("Z", "+00:00")).date()
        start = end - timedelta(days=365 if intent in ("change", "change-qa") else 180)
        entry = {**entry, **{kind: [record for record in entry.get(kind, [])
                                  if start.isoformat() <= str(record.get("date", ""))[:10]
                                  <= end.isoformat()]
                             for kind in ("s2", "s1")}}
    if intent in ("change", "change-qa"):
        s2_paths = _manifest_s2_paths(entry)
        if len(s2_paths) >= 2:
            # Earliest and latest cached scenes give the widest temporal span.
            return [s2_paths[0][1], s2_paths[-1][1]]

    paths = []
    for s2 in entry.get("s2", []):
        p = _manifest_path(s2)
        if p:
            paths.append(str(p))
            break

    if intent == "fuse":
        for s1 in entry.get("s1", []):
            p = _manifest_path(s1)
            if p:
                paths.append(str(p))
                break

    return paths


def _allowed_tile_path(value: str) -> Path:
    """Only uploaded/cached data can be read through the HTTP API."""
    if not value or len(value) > 4096 or "\x00" in value:
        raise HTTPException(422, "Invalid tile path")
    # Resolve symlinks and Windows drive-relative paths before checking ancestry.
    try:
        path = (ROOT / value).resolve()
        path.relative_to(DATA.resolve())
    except (OSError, ValueError) as e:
        raise HTTPException(422, "Tile paths must stay inside the project data directory") from e
    if not path.is_file():
        raise HTTPException(422, "Tile file was not found; upload it or fetch the dataset first")
    from satquery.stage0.profiles import BENCHMARK_FORMATS, GEO_FORMATS
    if path.suffix.lower() not in set(BENCHMARK_FORMATS) | set(GEO_FORMATS):
        raise HTTPException(422, "Unsupported tile format")
    return path


def _manifest_path(record: dict) -> Path | None:
    try:
        # Older manifests were written on Windows. Relative paths must
        # also resolve after extracting the runtime bundle on Linux/macOS.
        value = record.get("path", "")
        return _allowed_tile_path(value.replace("\\", "/"))
    except HTTPException:
        return None


def _load_manifest() -> dict:
    path = DATA / "raw" / "manifest.json"
    if not path.is_file():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be an object")
        return manifest
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "The imagery manifest could not be read") from exc


def _save_manifest(manifest: dict) -> None:
    path = DATA / "raw" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as temporary:
            tmp_path = Path(temporary.name)
            temporary.write(json.dumps(manifest, indent=2))
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
