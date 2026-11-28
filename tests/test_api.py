"""HTTP regression tests; no trained weights, downloads or live services needed."""

import asyncio
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from satquery import api
from satquery.contracts import Answer, Conflict, TraceRecord, Visual


@pytest.fixture
def client(tmp_path, monkeypatch):
    data = tmp_path / "data"
    runs = data / "runs"
    runs.mkdir(parents=True)
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "DATA", data)
    monkeypatch.setattr(api, "RUNS", runs)
    monkeypatch.setattr(api, "_RUN_STORE", {})
    monkeypatch.setattr(api, "_RUN_MEDIA", {})
    with TestClient(api.app) as test_client:
        yield test_client


def _image_bytes(size=(20, 20)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (220, 70, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _tile(name="input.png"):
    path = api.DATA / name
    path.write_bytes(_image_bytes())
    return path


@pytest.mark.parametrize("payload", [
    {"query": "  "},
    {"query": "x" * 4001},
    {"query": "describe", "lat": 91, "lon": 0},
    {"query": "describe", "lat": 0},
    {"query": "describe", "site_id": "../../escape"},
    {"query": "describe", "tile_paths": ["a", "b", "c"]},
    {"query": "describe", "tile_paths": ["a"], "timestamps": []},
    {"query": "describe", "timestamps": ["not a date"]},
    {"query": "describe", "date": "not a date"},
])
def test_invalid_query_is_rejected(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_missing_data_and_homepage(client):
    assert client.get("/sites").json() == {}
    response = client.post("/query", json={"query": "describe", "site_id": "assam"})
    assert response.status_code == 422
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui/"


def test_corrupt_manifest_returns_service_error(client):
    (api.DATA / "raw").mkdir()
    (api.DATA / "raw" / "manifest.json").write_text("broken", encoding="utf-8")
    assert client.get("/sites").status_code == 503


@pytest.mark.parametrize("value", ["../outside.tif", "docs/index.html", "data/missing.tif"])
def test_tile_paths_cannot_read_arbitrary_files(client, value):
    response = client.post("/query", json={"query": "describe", "tile_paths": [value]})
    assert response.status_code == 422


def test_absolute_path_outside_data_is_rejected(client):
    external = api.ROOT / "private.tif"
    external.write_bytes(b"private")
    response = client.post("/query", json={"query": "describe", "tile_paths": [str(external)]})
    assert response.status_code == 422


def test_pin_ids_are_coordinate_specific():
    first = api.QueryRequest(query="describe", lat=20, lon=70)
    second = api.QueryRequest(query="describe", lat=21, lon=70)
    assert first.site_id != second.site_id
    assert first.site_id == api.QueryRequest(query="describe", lat=20, lon=70).site_id


def test_browser_access_only_for_local_origins(client):
    headers = {"Origin": "http://localhost:8000", "Access-Control-Request-Method": "POST"}
    response = client.options("/query", headers=headers)
    assert response.headers["access-control-allow-origin"] == headers["Origin"]
    headers["Origin"] = "https://untrusted.example"
    response = client.options("/query", headers=headers)
    assert "access-control-allow-origin" not in response.headers


def test_request_body_limit_precedes_json_parsing(client):
    response = client.post("/query", content=b"x" * (api.MAX_QUERY_BYTES + 1),
                           headers={"content-type": "application/json"})
    assert response.status_code == 413


def test_upload_requires_opt_in_for_benchmark_images(client):
    response = client.post("/upload", files={"file": ("input.png", _image_bytes(), "image/png")})
    assert response.status_code == 422
    response = client.post("/upload?benchmark_path=true&ts=2024-06-01",
                           files={"file": ("input.png", _image_bytes(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["ts"] == "2024-06-01"
    assert result["cached_path"].startswith("data/uploads/")
    assert (api.ROOT / result["cached_path"]).read_bytes() == _image_bytes()


def test_upload_rejects_empty_or_oversized_files(client, monkeypatch):
    response = client.post("/upload", files={"file": ("empty.tif", b"", "image/tiff")})
    assert response.status_code == 422
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 8)
    response = client.post("/upload", files={"file": ("large.tif", b"x" * 9, "image/tiff")})
    assert response.status_code == 413


def test_manifest_resolves_only_the_modalities_needed(client, monkeypatch):
    optical, radar = _tile(), _tile("radar.tif")
    api._save_manifest({"assam": {"s2": [{"path": str(optical), "date": "2024-01-01"}],
                                 "s1": [{"path": str(radar)}]}})
    monkeypatch.setattr(api, "_classify_intent", lambda _: "vqa")
    req = api.QueryRequest(query="is there water", site_id="assam")
    assert api._resolve_tile_paths(req) == [str(optical)]
    monkeypatch.setattr(api, "_classify_intent", lambda _: "fuse")
    assert api._resolve_tile_paths(req) == [str(optical), str(radar)]


def test_legacy_windows_manifest_paths_are_portable(client):
    path = _tile()
    assert api._manifest_path({"path": "data\\input.png"}) == path


def test_cached_single_pin_can_fetch_a_change_pair(client, monkeypatch):
    first = _tile()
    api._save_manifest({"pin_one": {
        "pinned": True, "s2": [{"path": str(first), "date": "2024-01-01"}], "s1": [],
    }})
    monkeypatch.setattr(api, "_classify_intent", lambda _: "change")
    called = []

    def complete(req):
        called.append(req.site_id)
        return [str(first), str(_tile("second.png"))]

    monkeypatch.setattr(api, "_fetch_pin_tiles", complete)
    req = api.QueryRequest(query="what changed", site_id="pin_one", lat=20, lon=70)
    assert len(asyncio.run(api._resolve_tiles_async(req))) == 2
    assert called == ["pin_one"]


def test_pin_fetch_uses_selected_date_and_preserves_existing_scenes(client, monkeypatch):
    import scripts

    original = _tile()
    api._save_manifest({"pin_one": {
        "pinned": True, "s2": [{"path": str(original), "date": "2022-01-01"}], "s1": [],
    }})
    monkeypatch.setattr(api, "_classify_intent", lambda _: "describe")
    windows = []

    def fetch_s2(site, lat, lon, window, tag):
        windows.append(window)
        return {"path": str(_tile("recent.png")), "date": "2025-06-01"}

    fake = SimpleNamespace(fetch_s2=fetch_s2, bbox_for=lambda *args: [])
    monkeypatch.setattr(scripts, "fetch_data", fake, raising=False)
    req = api.QueryRequest(query="describe", site_id="pin_one", lat=20, lon=70,
                           date="2025-06-30")
    assert api._fetch_pin_tiles(req) == [str(api.DATA / "recent.png")]
    assert windows == [("2025-01-01", "2025-06-30")]
    assert len(api._load_manifest()["pin_one"]["s2"]) == 2


def test_explicit_historical_inputs_never_trigger_network_fetch(client, monkeypatch):
    path = _tile()

    def unexpected(req):
        raise AssertionError("explicit tile paths must be used as provided")

    monkeypatch.setattr(api, "_fetch_historical_pair", unexpected)
    req = api.QueryRequest(query="what changed over a year", tile_paths=[str(path)])
    assert asyncio.run(api._resolve_tiles_async(req)) == [str(path)]


def test_query_serialization_and_benchmark_option(client, monkeypatch):
    path = _tile()
    called = {}

    def run_query(**kwargs):
        called.update(kwargs)
        return TraceRecord(run_id="run_test", query=kwargs["query"],
                           answer=Answer(text="Measured water", confidence=0.8, intent="vqa",
                                         raw={"fraction": np.float32(0.25),
                                              "samples": np.array([1, 2]), "missing": np.nan}))

    monkeypatch.setitem(sys.modules, "satquery.pipeline", SimpleNamespace(run_query=run_query))
    response = client.post("/query", json={"query": "is there water", "tile_paths": [str(path)],
                                           "benchmark_path": True})
    assert response.status_code == 200, response.text
    assert called["benchmark_path"] is True
    body = response.json()
    assert body["raw"] == {"fraction": 0.25, "samples": [1, 2], "missing": None}
    saved = json.loads((api.RUNS / "run_test.json").read_text(encoding="utf-8"))
    assert saved == body["trace"]


def test_ingest_failure_is_client_error(client, monkeypatch):
    path = _tile()
    from satquery.stage0.ingest import IngestError

    def fail(**kwargs):
        raise IngestError("GeoTIFF required")

    monkeypatch.setitem(sys.modules, "satquery.pipeline", SimpleNamespace(run_query=fail))
    response = client.post("/query", json={"query": "describe", "tile_paths": [str(path)]})
    assert response.status_code == 422
    assert response.json()["detail"] == "GeoTIFF required"


def test_report_restores_conflicts_after_restart(client, monkeypatch):
    trace = TraceRecord(run_id="run_saved", query="water?", answer=Answer(
        text="Conflicting signals", confidence=0.4, intent="vqa",
        conflicts=[Conflict(("optical", "sar"), "Measurements disagree", 0.2)],
        visual=Visual(kind="box", boxes=[{"x": 1, "y": 2}]),
    ))
    (api.RUNS / "run_saved.json").write_text(trace.to_json(), encoding="utf-8")
    captured = {}

    def build_pdf(restored):
        captured["trace"] = restored
        return b"%PDF-1.4\n"

    monkeypatch.setitem(sys.modules, "satquery.stage4.report", SimpleNamespace(build_pdf=build_pdf))
    response = client.get("/report/run_saved")
    assert response.status_code == 200
    assert captured["trace"].answer.conflicts[0].detail == "Measurements disagree"
    assert captured["trace"].answer.visual.boxes == [{"x": 1, "y": 2}]


def test_media_survives_process_restart(client):
    content = _image_bytes()
    (api.RUNS / "run_saved_visual.png").write_bytes(content)
    assert client.get("/runs/run_saved/visual").content == content
    assert client.get("/runs/not_found/comparison").status_code == 404
    assert client.get("/report/not_found").status_code == 404


def test_rgb_evidence_preserves_rgb_channel_order(client):
    from satquery.stage0.ingest import ingest
    tile = ingest(_tile(), benchmark_path=True).tiles[0]
    rgb = api._tile_rgb(tile)
    assert rgb[0, 0, 0] > rgb[0, 0, 1] > rgb[0, 0, 2]


def test_comparison_uses_the_pipeline_reprojected_and_aligned_pixels(client, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from satquery import pipeline
    from satquery.stage0.ingest import ingest
    from satquery.stage1.controller import Controller
    from satquery.stage1.router import RuleRouter

    rng = np.random.default_rng(17)
    first = rng.integers(900, 1800, size=(12, 64, 64), dtype=np.uint16)
    # Source 2 is displaced geographically by two columns and also has a
    # four-row image-registration error. Both repairs must reach the preview.
    second = np.roll(first, shift=(4, -2), axis=(1, 2))
    paths = []
    for i, pixels in enumerate((first, second)):
        path = api.DATA / f"scene_{i}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=64, width=64,
                           count=12, dtype="uint16", crs="EPSG:32643",
                           transform=from_origin(500000 + 20 * i, 2800000, 10, 10)) as ds:
            ds.write(pixels)
        paths.append(path)
    monkeypatch.setattr(pipeline, "_controller", Controller(RuleRouter()))
    trace = pipeline.run_query("What changed between these dates?", paths,
                               timestamps=["2024-01-01", "2025-01-01"], use_cache=False)
    assert any(step.name == "align_repair" for step in trace.steps)
    assert trace.evidence_tiles[0].transform == trace.evidence_tiles[1].transform
    assert trace.evidence_tiles[1].id.endswith("_rs_aligned")
    common = trace.evidence_tiles[0].valid_mask & trace.evidence_tiles[1].valid_mask
    observed = []
    overlay = api._overlay_evidence

    def capture(rgb, visual):
        observed.append(rgb.copy())
        return overlay(rgb, visual)

    monkeypatch.setattr(api, "_overlay_evidence", capture)
    result = api._render_comparison(trace.evidence_tiles, trace.answer.visual)
    assert result.startswith(b"\x89PNG")
    assert np.array_equal(observed[0][common], observed[1][common])
    original_second = api._tile_rgb(ingest(paths[1]).tiles[0])
    assert not np.array_equal(observed[1][common], original_second[common])
    assert "evidence_tiles" not in trace.to_dict()
    assert len(trace.to_json()) < 50_000


def test_health_reports_spectral_fallback(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "satquery.stage2.neural", SimpleNamespace(
        get_neural=lambda: SimpleNamespace(describe=lambda: {"vqa_scorer": {"loaded": False}})))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["inference_mode"] == "spectral"
    assert response.json()["data_available"] is False


def test_explanation_method_field_and_strict_params(client, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from satquery import pipeline
    from satquery.stage1.controller import Controller
    from satquery.stage1.router import RuleRouter

    optical = api.DATA / "scene.tif"
    pixels = np.full((12, 32, 32), 1200, dtype=np.uint16)
    pixels[7] = 3500
    with rasterio.open(optical, "w", driver="GTiff", height=32, width=32,
                       count=12, dtype="uint16", crs="EPSG:32643",
                       transform=from_origin(500000, 2800000, 10, 10)) as ds:
        ds.write(pixels)
    monkeypatch.setattr(pipeline, "_controller", Controller(RuleRouter()))

    ok = client.post("/query", json={
        "query": "Describe this image",
        "tile_paths": [str(optical)],
        "explanation_method": "shap",
    })
    assert ok.status_code == 200, ok.text
    assert ok.json()["task"] == "describe"

    ground = client.post("/query", json={
        "query": "Highlight the vegetation in this image",
        "tile_paths": [str(optical)],
        "explanation_method": "shap",
    })
    assert ground.status_code == 200, ground.text
    assert ground.json()["task"] == "ground"
    assert ground.json()["raw"]["explanation_method"] == "shap"

    bad = client.post("/query", json={
        "query": "Describe this image",
        "tile_paths": [str(optical)],
        "params": {"explanation_method": "shap"},
    })
    assert bad.status_code == 422


def test_unknown_profile_id_returns_client_error(client):
    path = _tile()
    response = client.post("/query", json={
        "query": "Describe this scene",
        "tile_paths": [str(path)],
        "profile_ids": ["nonexistent_sensor"],
        "benchmark_path": True,
    })
    assert response.status_code == 422
    assert "nonexistent_sensor" in response.json()["detail"]


def test_fuse_query_persists_visual_png(client, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from satquery import pipeline
    from satquery.stage1.controller import Controller
    from satquery.stage1.router import RuleRouter
    from satquery.stage2 import heads

    opt = api.DATA / "opt.tif"
    sar = api.DATA / "sar.tif"
    opt_px = np.full((12, 32, 32), 1000, dtype=np.uint16)
    opt_px[2] = 4000
    opt_px[7] = 1000
    sar_px = np.full((2, 32, 32), 0.01, dtype=np.float32)
    with rasterio.open(opt, "w", driver="GTiff", height=32, width=32,
                       count=12, dtype="uint16", crs="EPSG:32643",
                       transform=from_origin(500000, 2800000, 10, 10)) as ds:
        ds.write(opt_px)
    with rasterio.open(sar, "w", driver="GTiff", height=32, width=32,
                       count=2, dtype="float32", crs="EPSG:32643",
                       transform=from_origin(500000, 2800000, 10, 10)) as ds:
        ds.write(sar_px)

    monkeypatch.setattr(pipeline, "_controller", Controller(RuleRouter()))
    for name in ("_neural_lulc", "_neural_sar_lulc"):
        monkeypatch.setattr(heads, name, lambda *args, **kwargs: None)

    response = client.post("/query", json={
        "query": "Use optical and SAR together to map water",
        "tile_paths": [str(opt), str(sar)],
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "fuse"
    assert body["visual_url"] == f"/runs/{body['run_id']}/visual"
    png = client.get(body["visual_url"])
    assert png.status_code == 200
    assert png.content.startswith(b"\x89PNG")
