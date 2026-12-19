"""Tests for demo/app.py using the real results/ files (no model download)."""
from __future__ import annotations

import base64
import csv
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "demo"))

import app  # noqa: E402  (demo/app.py)

RESULTS = REPO_ROOT / "results"


@pytest.fixture(scope="module")
def data():
    return app.DemoData(RESULTS, REPO_ROOT / "paper" / "figures")


def _csv_row(path, **match):
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if all(row[k] == str(v) for k, v in match.items()):
                return row
    raise KeyError(match)


# ------------------------------------------------------------------ data layer
def test_loads_all_result_files(data):
    assert len(data.summary) == 2 * 3 * 3 * 6  # models x datasets x shots x methods
    assert len(data.significance) == 2 * 3 * 3 * 5
    assert len(data.wilcoxon) == 5
    assert len(data.lambda_rows) > 0
    assert len(data.error_analysis["entries"]) == 6


def test_meta(data):
    meta = data.meta()
    assert meta["n_configs"] == 18
    assert meta["n_seeds"] == [5]
    assert set(meta["methods"]) == set(app.METHODS)
    assert "fig_prolip_lambda.png" in meta["figures"]


@pytest.mark.parametrize("model,dataset,shot", [
    ("clip_vit_b16", "eurosat", 16), ("siglip_vit_b16", "flowers102", 4), ("clip_vit_b16", "dtd", 1)])
def test_config_summary_matches_csv(data, model, dataset, shot):
    s = data.config_summary(model, dataset, str(shot))
    assert s["shot"] == shot
    assert [m["method"] for m in s["methods"]] == list(app.METHODS)
    for m in s["methods"]:
        row = _csv_row(RESULTS / "main_summary.csv", model=model, dataset=dataset,
                       shot=shot, method=m["method"])
        assert m["acc_mean"] == pytest.approx(float(row["top1_acc_mean"]))
        assert m["acc_std"] == pytest.approx(float(row["top1_acc_std"]))
        assert m["f1_mean"] == pytest.approx(float(row["macro_f1_mean"]))
        assert m["trainable_params"] == int(float(row["trainable_params_mean"]))
    ranks = sorted(m["rank"] for m in s["methods"])
    assert ranks == list(range(1, 7))
    best = max(s["methods"], key=lambda m: m["acc_mean"])
    assert s["best_method"] == best["method"]


def test_known_values_and_badges(data):
    # CLIP EuroSAT 16-shot: ProLIP 87.41 % and ranked first.
    s = data.config_summary("clip_vit_b16", "eurosat", 16)
    pro = next(m for m in s["methods"] if m["method"] == "prolip")
    assert round(pro["acc_mean"] * 100, 2) == 87.41
    assert s["prolip_rank"] == 1
    assert pro["significance"]["kind"] == "ref"
    zs = next(m for m in s["methods"] if m["method"] == "zero_shot")
    assert zs["significance"]["kind"] == "prolip_better"
    # SigLIP EuroSAT 4-shot: linear probe is significantly better on all 5 seeds.
    s = data.config_summary("siglip_vit_b16", "eurosat", 4)
    lp = next(m for m in s["methods"] if m["method"] == "linear_probe")
    assert lp["significance"]["kind"] == "prolip_worse"
    assert lp["significance"]["n_baseline_better"] == 5


def test_significance_badge_mixed():
    row = {"n_seeds": 5, "n_seeds_sig": 4, "n_seeds_sig_prolip_better": 3,
           "mean_acc_diff": 0.01, "max_p_holm": 0.2}
    b = app.significance_badge(row)
    assert b["kind"] == "mixed" and b["n_baseline_better"] == 1


def test_ranking_grid_and_backbone_means(data):
    grid = data.ranking_grid()
    assert len(grid) == 18
    clip_first = sum(g["prolip_rank"] == 1 for g in grid if g["model"] == "clip_vit_b16")
    siglip_first = sum(g["prolip_rank"] == 1 for g in grid if g["model"] == "siglip_vit_b16")
    assert clip_first == 7 and siglip_first == 1
    means = data.backbone_means()
    assert round(means["clip_vit_b16"]["prolip"] * 100, 2) == 76.99
    assert round(means["siglip_vit_b16"]["clip_adapter"] * 100, 2) == 82.09


def test_global_tests(data):
    tests = {t["method_b"]: t for t in data.global_tests()}
    assert set(tests) == {"clip_adapter", "linear_probe", "tip_adapter", "tip_adapter_f", "zero_shot"}
    assert tests["zero_shot"]["n_wins"] == 18
    assert tests["clip_adapter"]["n_wins"] == 9 and tests["clip_adapter"]["n_losses"] == 9


def test_lambda_curve(data):
    c = data.lambda_curve("siglip_vit_b16", "eurosat", 16)
    lams = [p["lam"] for p in c["points"]]
    assert lams == [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    assert all(p["n_seeds"] == 5 for p in c["points"])
    assert round(c["points"][0]["test_acc_mean"] * 100, 2) == 84.41
    # stronger penalty -> smaller weight shift
    wf = [p["weight_shift_fro_mean"] for p in c["points"]]
    assert wf == sorted(wf, reverse=True)
    assert round(c["main_prolip_acc"] * 100, 2) == 82.95


def test_error_entry(data):
    e = data.error_entry("clip_vit_b16", "eurosat")
    assert e["shot"] == 16
    assert e["summary"]["improved"] == 10
    top = e["pair_changes"][0]
    assert top["true_class"] == "lake or sea" and top["pred_class"] == "highway or road"
    assert len(e["per_seed"]) == 5


@pytest.mark.parametrize("call", [
    lambda d: d.config_summary("resnet", "eurosat", 16),
    lambda d: d.config_summary("clip_vit_b16", "imagenet", 16),
    lambda d: d.config_summary("clip_vit_b16", "eurosat", 8),
    lambda d: d.config_summary("clip_vit_b16", "eurosat", "abc"),
    lambda d: d.lambda_curve("clip_vit_b16", "eurosat", 2),
    lambda d: d.error_entry("clip_vit_b16", "cifar"),
])
def test_invalid_inputs_raise(data, call):
    with pytest.raises(ValueError):
        call(data)


def test_figure_whitelist(data):
    assert data.figure_path("fig_shot_scaling.png") is not None
    assert data.figure_path("../../results/main_summary.csv") is None
    assert data.figure_path("fig_shot_scaling.pdf") is None


def test_zero_shot_custom_prompts():
    names, prompts = app.ZeroShotBackend.class_prompts(None, "cat, dog , ,car")
    assert names == ["cat", "dog", "car"]
    assert prompts[0] == ["a photo of a cat."]
    with pytest.raises(ValueError):
        app.ZeroShotBackend.class_prompts(None, "only-one")


def test_zero_shot_dataset_prompts():
    names, prompts = app.ZeroShotBackend.class_prompts("eurosat", None)
    assert len(names) == 10 and len(prompts) == 10 and all(prompts)


# ------------------------------------------------------------------ HTTP server
class _NoBackend(app.ZeroShotBackend):
    def status(self):
        return {"available": False, "missing_packages": ["open_clip"], "loaded_models": []}


@pytest.fixture(scope="module")
def server(data):
    srv = app.create_server("127.0.0.1", 0, data, _NoBackend())
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def _get_json(url):
    status, ctype, body = _get(url)
    assert "application/json" in ctype
    return status, json.loads(body)


def test_http_index(server):
    status, ctype, body = _get(server + "/")
    assert status == 200 and "text/html" in ctype
    assert b"Live zero-shot" in body and b"<script>" in body


def test_http_api_endpoints(server):
    assert _get_json(server + "/api/meta")[1]["n_configs"] == 18
    st, s = _get_json(server + "/api/summary?model=clip_vit_b16&dataset=dtd&shot=4")
    assert st == 200 and len(s["methods"]) == 6
    assert len(_get_json(server + "/api/ranking")[1]["grid"]) == 18
    assert len(_get_json(server + "/api/global")[1]["tests"]) == 5
    assert len(_get_json(server + "/api/lambda?model=clip_vit_b16&dataset=dtd&shot=1")[1]["points"]) == 9
    assert _get_json(server + "/api/errors?model=siglip_vit_b16&dataset=dtd")[1]["shot"] == 16
    assert _get_json(server + "/api/zeroshot/status")[1]["available"] is False


def test_http_figure(server):
    status, ctype, body = _get(server + "/figures/fig_prolip_lambda.png")
    assert status == 200 and ctype == "image/png" and body[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("path,code", [
    ("/api/summary?model=clip_vit_b16&dataset=dtd&shot=7", 400),
    ("/api/nope", 404),
    ("/figures/..%2F..%2Fresults%2Fmain_summary.csv", 404),
])
def test_http_errors(server, path, code):
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(server + path, timeout=10)
    assert exc.value.code == code


def test_http_zeroshot_graceful(server):
    png = base64.b64encode((REPO_ROOT / "paper" / "figures" / "fig_shot_scaling.png").read_bytes()).decode()
    req = urllib.request.Request(server + "/api/zeroshot", method="POST",
                                 data=json.dumps({"image_b64": "data:image/png;base64," + png,
                                                  "dataset": "eurosat"}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        out = json.loads(r.read())
    assert out["ok"] is False and "unavailable" in out["message"]


def test_http_zeroshot_bad_payload(server):
    req = urllib.request.Request(server + "/api/zeroshot", method="POST", data=b"not json",
                                 headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 400
