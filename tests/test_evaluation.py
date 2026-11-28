"""The quick scorecard must fail clearly when no evaluation actually ran."""
import sys

from scripts import run_eval


def test_no_imagery_returns_actionable_failure(monkeypatch):
    monkeypatch.setattr(run_eval, "_get_tiles", lambda *args: ([], []))
    result = run_eval.run_eval(run_eval.PS_QUERIES, verbose=False)
    assert result["n_queries"] == 0
    assert "runtime bundle" in result["error"]


def test_cli_does_not_write_empty_scorecard(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "run_eval", lambda *args, **kwargs: {"error": "No imagery"})
    output = tmp_path / "empty.json"
    monkeypatch.setattr(sys, "argv", ["run_eval", "--quick", "--out", str(output)])
    assert run_eval.main() == 1
    assert not output.exists()


def test_run_eval_uses_rule_router_for_v1(monkeypatch):
    from types import SimpleNamespace
    from satquery import pipeline
    from satquery.contracts import Answer, TraceRecord
    from satquery.stage1 import router

    load_calls = []

    class FakeV2:
        def route(self, query):
            return "describe", 0.77, []

    def fake_load_router(path=None):
        load_calls.append(path)
        return FakeV2()

    monkeypatch.setattr(router, "load_router", fake_load_router)
    monkeypatch.setattr(run_eval, "_get_tiles", lambda *args: (["tile.tif"], ["2024-01-01"]))
    monkeypatch.setattr(pipeline, "run_query", lambda q, paths, **kwargs: TraceRecord(
        run_id="run_eval_test", query=q,
        answer=Answer(text="ok", confidence=0.8, intent="vqa"),
    ))
    result = run_eval.run_eval([("Is there water?", "vqa", "single")], verbose=False)
    assert len(load_calls) == 1 and load_calls[0] is not None
    assert result["rows"][0]["v1_pred"] == "vqa"
    assert result["rows"][0]["v2_pred"] == "describe"
