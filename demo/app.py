"""Live demo for the CENG 463 C1 project (few-shot CLIP/SigLIP adaptation).

Zero extra dependencies: the server is built on the standard library
(``http.server`` + ``csv`` + ``json``) and the UI is a single self-contained
HTML/JS page (no CDN), so it opens offline on any machine with the project
``.venv``::

    python demo/app.py                    # http://127.0.0.1:7860 (opens browser)
    python demo/app.py --port 7860 --no-browser

Tabs
----
1. Results & ranking explorer   -> results/main_summary.csv,
                                   results/significance_summary.csv,
                                   results/global_wilcoxon.csv
2. ProLIP lambda ablation &      -> results/ablations/prolip_lambda_ablation.csv,
   error analysis                   results/ablations/error_analysis.json,
                                   paper/figures/*.png
3. Live single-image zero-shot   -> optional; needs torch + open_clip + cached /
                                   downloadable weights. Fails gracefully with an
                                   explanatory message, tabs 1-2 never depend on it.

All numbers shown come from the real 5-seed Colab T4 result files; nothing is
recomputed or invented here (only means/std over seeds for the lambda table).
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import statistics
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "results"
DEFAULT_FIGURES = REPO_ROOT / "paper" / "figures"

MODELS: Dict[str, str] = {"clip_vit_b16": "CLIP ViT-B/16", "siglip_vit_b16": "SigLIP ViT-B/16"}
DATASETS: Dict[str, str] = {"eurosat": "EuroSAT", "dtd": "DTD", "flowers102": "Flowers102"}
SHOTS: List[int] = [1, 4, 16]
METHODS: Dict[str, str] = {
    "zero_shot": "Zero-Shot",
    "linear_probe": "Linear Probe",
    "tip_adapter": "Tip-Adapter",
    "tip_adapter_f": "Tip-Adapter-F",
    "clip_adapter": "CLIP-Adapter",
    "prolip": "ProLIP",
}
# open_clip identifiers, identical to the feature-extraction setup (BAGLAM.md).
OPEN_CLIP_SPECS: Dict[str, Tuple[str, str]] = {
    "clip_vit_b16": ("ViT-B-16", "openai"),
    "siglip_vit_b16": ("ViT-B-16-SigLIP", "webli"),
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Data layer (pure, testable)
# --------------------------------------------------------------------------- #
def _num(value: str) -> Any:
    """Convert a CSV cell to int/float/bool when possible."""
    if value in ("True", "False"):
        return value == "True"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    if f.is_integer() and "." not in value and "e" not in value.lower():
        return int(f)
    return f


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _check_choice(value: Any, allowed, name: str):
    if value not in allowed:
        raise ValueError(f"Unknown {name} '{value}'. Choose from {list(allowed)}.")
    return value


def parse_shot(value: Any) -> int:
    try:
        shot = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid shot '{value}'. Choose from {SHOTS}.") from None
    return _check_choice(shot, SHOTS, "shot")


def significance_badge(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarise per-seed Holm-corrected McNemar outcomes of ProLIP vs a baseline."""
    if row is None:
        return {"label": "reference", "kind": "ref", "text": "ProLIP (reference)"}
    n = int(row["n_seeds"])
    n_sig = int(row["n_seeds_sig"])
    n_pb = int(row["n_seeds_sig_prolip_better"])
    n_bb = n_sig - n_pb
    if n_pb == n:
        kind, label = "prolip_better", f"ProLIP better {n_pb}/{n}"
    elif n_bb == n:
        kind, label = "prolip_worse", f"Baseline better {n_bb}/{n}"
    else:
        kind, label = "mixed", f"Not consistent ({n_sig}/{n} sig.)"
    text = (f"Holm-McNemar over {n} seeds: {n_sig} significant "
            f"({n_pb} favour ProLIP, {n_bb} favour baseline); "
            f"mean diff (ProLIP - baseline) = {row['mean_acc_diff'] * 100:+.2f} pp")
    return {"label": label, "kind": kind, "text": text, "n_seeds": n, "n_sig": n_sig,
            "n_prolip_better": n_pb, "n_baseline_better": n_bb,
            "mean_acc_diff": row["mean_acc_diff"], "max_p_holm": row["max_p_holm"]}


class DemoData:
    """Loads every result file once and answers the JSON API queries."""

    def __init__(self, results_dir: Path = DEFAULT_RESULTS, figures_dir: Path = DEFAULT_FIGURES):
        self.results_dir = Path(results_dir)
        self.figures_dir = Path(figures_dir)
        abl = self.results_dir / "ablations"
        self.summary = read_csv(self.results_dir / "main_summary.csv")
        self.significance = read_csv(self.results_dir / "significance_summary.csv")
        self.wilcoxon = read_csv(self.results_dir / "global_wilcoxon.csv")
        self.lambda_rows = read_csv(abl / "prolip_lambda_ablation.csv")
        with open(abl / "error_analysis.json", encoding="utf-8") as fh:
            self.error_analysis = json.load(fh)
        self._summary_idx = {(r["model"], r["dataset"], int(r["shot"]), r["method"]): r
                             for r in self.summary}
        self._sig_idx = {(r["model"], r["dataset"], int(r["shot"]), r["method_b"]): r
                         for r in self.significance}

    # ---------------------------------------------------------------- meta
    def figures(self) -> List[str]:
        if not self.figures_dir.is_dir():
            return []
        return sorted(p.name for p in self.figures_dir.glob("*.png"))

    def meta(self) -> Dict[str, Any]:
        n_seeds = sorted({int(r["n_runs"]) for r in self.summary})
        commits = sorted({str(r["git_commit"]) for r in self.summary})
        return {"models": MODELS, "datasets": DATASETS, "shots": SHOTS, "methods": METHODS,
                "n_seeds": n_seeds, "git_commits": commits, "figures": self.figures(),
                "n_configs": len({(r["model"], r["dataset"], int(r["shot"])) for r in self.summary})}

    # ------------------------------------------------------------- tab 1
    def config_summary(self, model: str, dataset: str, shot: Any) -> Dict[str, Any]:
        _check_choice(model, MODELS, "model")
        _check_choice(dataset, DATASETS, "dataset")
        shot = parse_shot(shot)
        rows = []
        for method, label in METHODS.items():
            r = self._summary_idx.get((model, dataset, shot, method))
            if r is None:
                continue
            sig = None if method == "prolip" else self._sig_idx.get((model, dataset, shot, method))
            rows.append({
                "method": method, "label": label, "n_runs": int(r["n_runs"]),
                "acc_mean": r["top1_acc_mean"], "acc_std": r["top1_acc_std"],
                "acc_ci95": r["top1_acc_ci95"],
                "f1_mean": r["macro_f1_mean"], "f1_std": r["macro_f1_std"],
                "trainable_params": int(r["trainable_params_mean"]),
                "train_time_sec": r["train_time_sec_mean"],
                "search_time_sec": r["search_time_sec_mean"],
                "infer_ms_per_sample": r["infer_ms_per_sample_mean"],
                "significance": significance_badge(sig) if method != "prolip" else significance_badge(None),
            })
        if not rows:
            raise ValueError(f"No results for {model}/{dataset}/{shot}-shot.")
        order = sorted(rows, key=lambda x: -x["acc_mean"])
        for rank, row in enumerate(order, start=1):
            row["rank"] = rank
        prolip = next((r for r in rows if r["method"] == "prolip"), None)
        return {"model": model, "dataset": dataset, "shot": shot, "methods": rows,
                "best_method": order[0]["method"],
                "prolip_rank": prolip["rank"] if prolip else None}

    def ranking_grid(self) -> List[Dict[str, Any]]:
        """Best method and ProLIP rank for all 18 (model, dataset, shot) configurations."""
        grid = []
        for model in MODELS:
            for dataset in DATASETS:
                for shot in SHOTS:
                    try:
                        s = self.config_summary(model, dataset, shot)
                    except ValueError:
                        continue
                    best = next(r for r in s["methods"] if r["method"] == s["best_method"])
                    prolip = next(r for r in s["methods"] if r["method"] == "prolip")
                    grid.append({"model": model, "dataset": dataset, "shot": shot,
                                 "best_method": s["best_method"], "best_acc": best["acc_mean"],
                                 "prolip_acc": prolip["acc_mean"], "prolip_rank": s["prolip_rank"]})
        return grid

    def backbone_means(self) -> Dict[str, Dict[str, float]]:
        """Mean top-1 accuracy over the 9 (dataset, shot) configs, per backbone and method."""
        out: Dict[str, Dict[str, float]] = {}
        for model in MODELS:
            out[model] = {}
            for method in METHODS:
                vals = [r["top1_acc_mean"] for r in self.summary
                        if r["model"] == model and r["method"] == method]
                if vals:
                    out[model][method] = sum(vals) / len(vals)
        return out

    def global_tests(self) -> List[Dict[str, Any]]:
        keep = ("method_a", "method_b", "n_configs", "n_wins", "n_losses", "n_ties",
                "mean_diff", "wilcoxon_pvalue", "wilcoxon_p_holm")
        return [{k: r[k] for k in keep} for r in self.wilcoxon]

    # ------------------------------------------------------------- tab 2
    def lambda_curve(self, model: str, dataset: str, shot: Any) -> Dict[str, Any]:
        _check_choice(model, MODELS, "model")
        _check_choice(dataset, DATASETS, "dataset")
        shot = parse_shot(shot)
        groups: Dict[float, List[Dict[str, Any]]] = {}
        for r in self.lambda_rows:
            if r["model"] == model and r["dataset"] == dataset and int(r["shot"]) == shot:
                groups.setdefault(float(r["lam"]), []).append(r)
        if not groups:
            raise ValueError(f"No lambda ablation rows for {model}/{dataset}/{shot}-shot.")

        def ms(vals: List[float]) -> Tuple[float, float]:
            return (statistics.fmean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)

        points = []
        for lam in sorted(groups):
            rows = groups[lam]
            acc_m, acc_s = ms([r["test_acc"] for r in rows])
            val_m, _ = ms([r["val_acc"] for r in rows])
            wf_m, wf_s = ms([r["weight_shift_fro"] for r in rows])
            loss_m, _ = ms([r["final_train_loss"] for r in rows])
            points.append({"lam": lam, "n_seeds": len(rows), "test_acc_mean": acc_m,
                           "test_acc_std": acc_s, "val_acc_mean": val_m,
                           "weight_shift_fro_mean": wf_m, "weight_shift_fro_std": wf_s,
                           "final_train_loss_mean": loss_m})
        zs = self._summary_idx.get((model, dataset, shot, "zero_shot"))
        main = self._summary_idx.get((model, dataset, shot, "prolip"))
        return {"model": model, "dataset": dataset, "shot": shot, "points": points,
                "zero_shot_acc": zs["top1_acc_mean"] if zs else None,
                "main_prolip_acc": main["top1_acc_mean"] if main else None}

    def error_entry(self, model: str, dataset: str) -> Dict[str, Any]:
        _check_choice(model, MODELS, "model")
        _check_choice(dataset, DATASETS, "dataset")
        for e in self.error_analysis.get("entries", []):
            if e["model"] == model and e["dataset"] == dataset:
                return {"model": model, "dataset": dataset, "shot": e["shot"],
                        "num_classes": e["num_classes"],
                        "zero_shot_acc": e["zero_shot"]["test_acc"],
                        "prolip_acc_mean": e["prolip"]["test_acc_mean"],
                        "prolip_selection": e["prolip"].get("selection", ""),
                        "per_seed": e["prolip"]["per_seed"],
                        "pair_changes": e["zero_shot_pair_changes"],
                        "new_prolip_pairs": e["new_prolip_pairs"],
                        "summary": e["summary"],
                        "note": self.error_analysis.get("note", "")}
        raise ValueError(f"No error analysis entry for {model}/{dataset}.")

    def figure_path(self, name: str) -> Optional[Path]:
        """Return the path of a whitelisted figure (no path traversal possible)."""
        return self.figures_dir / name if name in self.figures() else None


# --------------------------------------------------------------------------- #
# Optional live zero-shot backend (tab 3)
# --------------------------------------------------------------------------- #
class ZeroShotBackend:
    """Lazy CLIP/SigLIP zero-shot classifier; every failure becomes a readable message."""

    def __init__(self):
        self._lock = threading.Lock()
        self._models: Dict[str, Any] = {}

    def status(self) -> Dict[str, Any]:
        import importlib.util as iu
        missing = [m for m in ("torch", "open_clip", "PIL") if iu.find_spec(m) is None]
        return {"available": not missing, "missing_packages": missing,
                "siglip_tokenizer_available": iu.find_spec("transformers") is not None,
                "loaded_models": sorted(self._models)}

    @staticmethod
    def class_prompts(dataset: Optional[str], custom: Optional[str]) -> Tuple[List[str], List[List[str]]]:
        if custom and custom.strip():
            names = [c.strip() for c in custom.split(",") if c.strip()]
            if len(names) < 2:
                raise ValueError("Please give at least two comma-separated class names.")
            if len(names) > 200:
                raise ValueError("At most 200 custom classes are supported.")
            return names, [[f"a photo of a {n}."] for n in names]
        _check_choice(dataset, DATASETS, "dataset")
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.data.prompts import get_class_names, get_templates  # project prompts
        names = list(get_class_names(dataset))
        templates = get_templates(dataset, ensemble=True)
        return names, [[t.format(n) for t in templates] for n in names]

    def _load(self, model_key: str):
        with self._lock:
            if model_key not in self._models:
                import open_clip
                import torch
                arch, pretrained = OPEN_CLIP_SPECS[model_key]
                kwargs = {"force_quick_gelu": True} if pretrained == "openai" else {}
                model, _, preprocess = open_clip.create_model_and_transforms(
                    arch, pretrained=pretrained, **kwargs)
                model.eval()
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model.to(device)
                self._models[model_key] = (model, preprocess, open_clip.get_tokenizer(arch), device)
            return self._models[model_key]

    def predict(self, image_bytes: bytes, model_key: str = "clip_vit_b16",
                dataset: Optional[str] = "eurosat", custom: Optional[str] = None,
                top_k: int = 10) -> Dict[str, Any]:
        st = self.status()
        if not st["available"]:
            return {"ok": False, "message": "Live zero-shot is unavailable: missing packages "
                    f"{st['missing_packages']}. Tabs 1-2 work without them."}
        try:
            _check_choice(model_key, OPEN_CLIP_SPECS, "model")
            names, prompts = self.class_prompts(dataset, custom)
            from PIL import Image
            try:
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            except Exception:
                return {"ok": False, "message": "Could not decode the uploaded file as an image."}
        except ValueError as exc:
            return {"ok": False, "message": str(exc)}
        try:
            model, preprocess, tokenizer, device = self._load(model_key)
        except ModuleNotFoundError as exc:  # e.g. SigLIP tokenizer needs `transformers`
            return {"ok": False, "message": (
                f"Could not load {MODELS[model_key]}: missing optional package '{exc.name}'. "
                "Try the other backbone; tabs 1-2 are unaffected.")}
        except Exception as exc:  # no internet / weights not cached / OOM ...
            return {"ok": False, "message": (
                f"Could not load {MODELS[model_key]} weights ({type(exc).__name__}: {exc}). "
                "This usually means no internet connection and no cached weights. "
                "Tabs 1-2 are unaffected.")}
        try:
            import torch
            with torch.no_grad():
                img = preprocess(image).unsqueeze(0).to(device)
                img_f = model.encode_image(img)
                img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                protos = []
                for plist in prompts:
                    t = model.encode_text(tokenizer(plist).to(device))
                    t = t / t.norm(dim=-1, keepdim=True)
                    p = t.mean(dim=0)
                    protos.append(p / p.norm())
                text_f = torch.stack(protos)
                scale = model.logit_scale.exp()
                logits = scale * img_f @ text_f.T
                bias = getattr(model, "logit_bias", None)
                if bias is not None:
                    logits = logits + bias
                probs = logits.softmax(dim=-1)[0].float().cpu().tolist()
        except Exception as exc:
            return {"ok": False, "message": f"Inference failed: {type(exc).__name__}: {exc}"}
        ranked = sorted(zip(names, probs), key=lambda x: -x[1])[: max(1, int(top_k))]
        return {"ok": True, "model": model_key, "n_classes": len(names), "device": device,
                "predictions": [{"class": c, "prob": p} for c, p in ranked],
                "note": "Softmax over prompt-ensembled class prototypes (logit scale from the checkpoint)."}


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def make_handler(data: DemoData, backend: Optional[ZeroShotBackend] = None):
    backend = backend or ZeroShotBackend()

    class Handler(BaseHTTPRequestHandler):
        server_version = "C1Demo/1.0"

        def log_message(self, fmt, *args):  # keep the console quiet during the talk
            pass

        def _send(self, status: int, body: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200):
            body = json.dumps(_json_safe(payload)).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            path = url.path
            try:
                if path in ("/", "/index.html"):
                    self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                elif path == "/api/meta":
                    self._json(data.meta())
                elif path == "/api/summary":
                    self._json(data.config_summary(q.get("model"), q.get("dataset"), q.get("shot")))
                elif path == "/api/ranking":
                    self._json({"grid": data.ranking_grid(), "backbone_means": data.backbone_means()})
                elif path == "/api/global":
                    self._json({"tests": data.global_tests()})
                elif path == "/api/lambda":
                    self._json(data.lambda_curve(q.get("model"), q.get("dataset"), q.get("shot")))
                elif path == "/api/errors":
                    self._json(data.error_entry(q.get("model"), q.get("dataset")))
                elif path == "/api/zeroshot/status":
                    self._json(backend.status())
                elif path.startswith("/figures/"):
                    fp = data.figure_path(path[len("/figures/"):])
                    if fp is None:
                        self._json({"error": "figure not found"}, 404)
                    else:
                        self._send(200, fp.read_bytes(), "image/png")
                else:
                    self._json({"error": f"unknown endpoint {path}"}, 404)
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/api/zeroshot":
                self._json({"error": f"unknown endpoint {path}"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > 2 * MAX_UPLOAD_BYTES:
                self._json({"ok": False, "message": "Empty or too large request."}, 400)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                b64 = payload.get("image_b64", "")
                if "," in b64[:100]:
                    b64 = b64.split(",", 1)[1]  # strip data-URL prefix
                image_bytes = base64.b64decode(b64, validate=False)
            except Exception:
                self._json({"ok": False, "message": "Malformed JSON / base64 payload."}, 400)
                return
            if not image_bytes:
                self._json({"ok": False, "message": "No image provided."}, 400)
                return
            if len(image_bytes) > MAX_UPLOAD_BYTES:
                self._json({"ok": False, "message": "Image larger than 10 MB."}, 400)
                return
            result = backend.predict(image_bytes, payload.get("model", "clip_vit_b16"),
                                     payload.get("dataset"), payload.get("classes"),
                                     int(payload.get("top_k", 10) or 10))
            self._json(result)

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 7860, data: Optional[DemoData] = None,
                  backend: Optional[ZeroShotBackend] = None) -> ThreadingHTTPServer:
    data = data or DemoData()
    server = ThreadingHTTPServer((host, port), make_handler(data, backend))
    server.daemon_threads = True
    return server


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="CENG 463 C1 live demo (stdlib only).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    ap.add_argument("--figures-dir", default=str(DEFAULT_FIGURES))
    args = ap.parse_args(argv)
    data = DemoData(Path(args.results_dir), Path(args.figures_dir))
    server = create_server(args.host, args.port, data)
    url = f"http://{args.host}:{server.server_address[1]}"
    print(f"[demo] {len(data.summary)} summary rows, {len(data.lambda_rows)} lambda rows, "
          f"{len(data.figures())} figures loaded", flush=True)
    print(f"[demo] serving on {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] stopped")
    finally:
        server.server_close()


# --------------------------------------------------------------------------- #
# Front-end (single self-contained page, no external assets)
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Few-shot CLIP/SigLIP adaptation - live demo</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d2329;--mut:#5f6b76;--line:#e2e4e7;--acc:#2a6fdb;
--pro:#d9622b;--good:#1f8a4c;--bad:#b4373b;--mix:#8a8f96}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 22px;background:#1d2329;color:#fff}header h1{margin:0;font-size:18px}
header p{margin:2px 0 0;color:#b9c2cb;font-size:12.5px}
nav{display:flex;gap:4px;padding:0 22px;background:#1d2329}
nav button{background:none;border:0;color:#b9c2cb;padding:9px 14px;font-size:14px;cursor:pointer;border-bottom:3px solid transparent}
nav button.on{color:#fff;border-color:var(--pro)}
main{padding:18px 22px;max-width:1240px;margin:auto}.tab{display:none}.tab.on{display:block}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:14px}
.card h2{font-size:15px;margin:0 0 10px}.row{display:flex;gap:14px;flex-wrap:wrap}.row>.card{flex:1;min-width:340px}
label{font-size:12.5px;color:var(--mut);margin-right:4px}select,input[type=text]{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:5px;margin-right:12px}
.seg button{font:inherit;padding:4px 11px;border:1px solid var(--line);background:#fff;cursor:pointer;margin-right:-1px}
.seg button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 7px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:12px}
tr.pro td{background:#fdf1ea}.badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11.5px;color:#fff;white-space:nowrap}
.b-prolip_better{background:var(--good)}.b-prolip_worse{background:var(--bad)}.b-mixed{background:var(--mix)}.b-ref{background:var(--pro)}
.bar{display:flex;align-items:center;gap:8px;margin:5px 0}.bar .nm{width:110px;font-size:13px}.bar .tr{flex:1;background:#eef0f2;height:20px;border-radius:4px;position:relative}
.bar .fl{height:100%;border-radius:4px;background:var(--acc)}.bar .fl.pro{background:var(--pro)}
.bar .err{position:absolute;top:4px;height:12px;border-left:2px solid #1d2329;border-right:2px solid #1d2329}
.bar .vl{width:120px;font-size:12.5px;font-variant-numeric:tabular-nums}
.mut{color:var(--mut);font-size:12.5px}.figs{display:flex;flex-wrap:wrap;gap:10px}.figs img{max-width:380px;width:100%;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:zoom-in}
.grid td.c1{background:#e7f4ec}.grid td.cx{background:#fbeaea}.msg{padding:10px;border-radius:6px;background:#fff6e0;border:1px solid #f0d58a}
svg text{font-size:11px;fill:#5f6b76}#lightbox{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;z-index:9}
#lightbox img{max-width:94vw;max-height:94vh;background:#fff}
</style></head><body>
<header><h1>Adapting CLIP / SigLIP to a new domain with a few examples</h1>
<p>CENG 463 term project (C1) &middot; live demo on the real 5-seed Colab T4 results &middot; <span id="metaline"></span></p></header>
<nav><button data-t="t1" class="on">1 &middot; Results &amp; ranking</button><button data-t="t2">2 &middot; ProLIP &lambda; ablation &amp; errors</button><button data-t="t3">3 &middot; Live zero-shot</button></nav>
<main>
<section id="t1" class="tab on">
 <div class="card"><label>Backbone</label><span class="seg" id="s-model"></span>&nbsp;&nbsp;
  <label>Dataset</label><span class="seg" id="s-dataset"></span>&nbsp;&nbsp;<label>Shots K</label><span class="seg" id="s-shot"></span></div>
 <div class="row">
  <div class="card"><h2 id="t1-title">Top-1 accuracy</h2><div id="bars"></div>
   <p class="mut">Bars: mean over seeds; whiskers: &plusmn;1 std. Orange = ProLIP.</p></div>
  <div class="card"><h2>ProLIP vs each baseline (per-seed McNemar, Holm-corrected)</h2><div id="sigtable"></div></div>
 </div>
 <div class="card"><h2>Details</h2><div id="detail"></div></div>
 <div class="row">
  <div class="card"><h2>Who wins where? (all 18 configurations)</h2><div id="grid"></div></div>
  <div class="card"><h2>Global Wilcoxon over 18 configurations (ProLIP vs X)</h2><div id="global"></div>
   <h2 style="margin-top:14px">Mean accuracy over the 9 configs per backbone</h2><div id="bbmeans"></div></div>
 </div>
</section>
<section id="t2" class="tab">
 <div class="card"><label>Backbone</label><span class="seg" id="l-model"></span>&nbsp;&nbsp;
  <label>Dataset</label><span class="seg" id="l-dataset"></span>&nbsp;&nbsp;<label>Shots K</label><span class="seg" id="l-shot"></span></div>
 <div class="row">
  <div class="card"><h2>Test accuracy vs &lambda; (mean &plusmn; std over seeds)</h2><div id="lchart"></div><div id="lnote" class="mut"></div></div>
  <div class="card"><h2>&lambda; table</h2><div id="ltable"></div></div>
 </div>
 <div class="card"><h2 id="err-title">Zero-Shot &rarr; ProLIP: most confused class pairs</h2><div id="errs"></div></div>
 <div class="card"><h2>Paper figures</h2><div class="figs" id="figs"></div></div>
</section>
<section id="t3" class="tab">
 <div class="card"><h2>Single-image zero-shot classification</h2>
  <p class="mut">Optional. Needs torch + open_clip and either cached weights or internet. If unavailable you get a message; nothing else breaks.</p>
  <div id="zs-status" class="mut"></div><br>
  <label>Backbone</label><select id="z-model"><option value="clip_vit_b16">CLIP ViT-B/16</option><option value="siglip_vit_b16">SigLIP ViT-B/16</option></select>
  <label>Classes</label><select id="z-dataset"><option value="eurosat">EuroSAT</option><option value="dtd">DTD</option><option value="flowers102">Flowers102</option><option value="custom">custom...</option></select>
  <input type="text" id="z-custom" placeholder="cat, dog, car" style="width:260px;display:none">
  <input type="file" id="z-file" accept="image/*"> <button id="z-run">Classify</button>
  <div class="row" style="margin-top:12px"><div style="flex:0 0 260px"><img id="z-prev" style="max-width:250px;display:none;border-radius:6px"></div><div style="flex:1" id="z-out"></div></div>
 </div>
</section>
</main>
<div id="lightbox"><img></div>
<script>
const $=s=>document.querySelector(s);let META=null;
const st={model:'clip_vit_b16',dataset:'eurosat',shot:16,lmodel:'siglip_vit_b16',ldataset:'eurosat',lshot:16};
const pct=(x,d=2)=>x==null?'-':(100*x).toFixed(d);
const fmtInt=n=>n.toLocaleString('en-US');
async function api(p){const r=await fetch(p);const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
function seg(el,opts,key,cb){el.innerHTML='';for(const[v,l]of opts){const b=document.createElement('button');b.textContent=l;
 if(String(st[key])===String(v))b.className='on';b.onclick=()=>{st[key]=v;seg(el,opts,key,cb);cb()};el.appendChild(b)}}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button,.tab').forEach(x=>x.classList.remove('on'));
 b.classList.add('on');$('#'+b.dataset.t).classList.add('on')});
function badge(s){return `<span class="badge b-${s.kind}" title="${s.text}">${s.label}</span>`}
async function loadT1(){
 const d=await api(`/api/summary?model=${st.model}&dataset=${st.dataset}&shot=${st.shot}`);
 $('#t1-title').textContent=`Top-1 accuracy - ${META.models[d.model]}, ${META.datasets[d.dataset]}, K=${d.shot}`;
 const lo=Math.max(0,Math.min(...d.methods.map(m=>m.acc_mean-m.acc_std))-0.05),hi=1,sc=v=>100*(v-lo)/(hi-lo);
 $('#bars').innerHTML=d.methods.map(m=>`<div class="bar"><div class="nm">${m.label}</div><div class="tr">
  <div class="fl ${m.method==='prolip'?'pro':''}" style="width:${sc(m.acc_mean)}%"></div>
  <div class="err" style="left:${sc(m.acc_mean-m.acc_std)}%;width:${Math.max(0.3,sc(m.acc_mean+m.acc_std)-sc(m.acc_mean-m.acc_std))}%"></div></div>
  <div class="vl">${pct(m.acc_mean)} &plusmn; ${pct(m.acc_std)} %</div></div>`).join('')+`<p class="mut">Axis starts at ${pct(lo,0)}%. Best: <b>${META.methods[d.best_method]}</b>; ProLIP rank <b>${d.prolip_rank}/6</b>.</p>`;
 $('#sigtable').innerHTML='<table><tr><th>Baseline</th><th>&Delta; acc (pp)</th><th>Outcome</th></tr>'+d.methods.filter(m=>m.method!=='prolip').map(m=>
  `<tr><td>${m.label}</td><td>${(100*m.significance.mean_acc_diff).toFixed(2)}</td><td>${badge(m.significance)}</td></tr>`).join('')+'</table><p class="mut">&Delta; = ProLIP &minus; baseline. Green: ProLIP significantly better on every seed; red: baseline significantly better on every seed; grey: not consistent.</p>';
 $('#detail').innerHTML='<table><tr><th>Method</th><th>Rank</th><th>Top-1 (%)</th><th>95% CI</th><th>Macro-F1 (%)</th><th>Trainable params</th><th>Train time (s)</th><th>HP search (s)</th><th>Inference (ms/img)</th></tr>'+
  d.methods.map(m=>`<tr class="${m.method==='prolip'?'pro':''}"><td>${m.label}</td><td>${m.rank}</td><td>${pct(m.acc_mean)} &plusmn; ${pct(m.acc_std)}</td><td>&plusmn;${pct(m.acc_ci95)}</td>
  <td>${pct(m.f1_mean)} &plusmn; ${pct(m.f1_std)}</td><td>${fmtInt(m.trainable_params)}</td><td>${m.train_time_sec.toFixed(3)}</td><td>${m.search_time_sec.toFixed(2)}</td><td>${m.infer_ms_per_sample.toFixed(4)}</td></tr>`).join('')+'</table><p class="mut">Feature-cache timings on a Colab T4 (heads only; backbone frozen). n = '+d.methods[0].n_runs+' seeds.</p>';
}
async function loadStatic(){
 const r=await api('/api/ranking');
 let h='<table class="grid"><tr><th>Backbone</th><th>Dataset</th>'+META.shots.map(k=>`<th>K=${k}</th>`).join('')+'</tr>';
 for(const m in META.models)for(const ds in META.datasets){h+=`<tr><td>${META.models[m]}</td><td>${META.datasets[ds]}</td>`;
  for(const k of META.shots){const g=r.grid.find(x=>x.model===m&&x.dataset===ds&&x.shot===k);
   h+=`<td class="${g.prolip_rank===1?'c1':(g.prolip_rank>=3?'cx':'')}" title="best ${pct(g.best_acc)}%, ProLIP ${pct(g.prolip_acc)}%">${META.methods[g.best_method]}<br><span class="mut">ProLIP #${g.prolip_rank}</span></td>`}h+='</tr>'}
 $('#grid').innerHTML=h+'</table><p class="mut">Cell = best method by mean accuracy; green = ProLIP first, red = ProLIP third or lower. Hover for numbers.</p>';
 let b='<table><tr><th>Method</th>'+Object.values(META.models).map(x=>`<th>${x}</th>`).join('')+'</tr>';
 for(const me in META.methods)b+=`<tr class="${me==='prolip'?'pro':''}"><td>${META.methods[me]}</td>`+Object.keys(META.models).map(m=>`<td>${pct(r.backbone_means[m][me])}</td>`).join('')+'</tr>';
 $('#bbmeans').innerHTML=b+'</table>';
 const g=await api('/api/global');
 $('#global').innerHTML='<table><tr><th>vs</th><th>W/L/T</th><th>mean &Delta; (pp)</th><th>p</th><th>p (Holm)</th></tr>'+g.tests.map(t=>
  `<tr><td>${META.methods[t.method_b]}</td><td>${t.n_wins}/${t.n_losses}/${t.n_ties}</td><td>${(100*t.mean_diff).toFixed(2)}</td><td>${t.wilcoxon_pvalue.toExponential(2)}</td><td><b>${t.wilcoxon_p_holm.toExponential(2)}</b></td></tr>`).join('')+'</table><p class="mut">Pooled over both backbones; the CLIP/SigLIP split is visible in the grid.</p>';
 $('#figs').innerHTML=META.figures.map(f=>`<figure style="margin:0"><img src="/figures/${f}" alt="${f}"><figcaption class="mut">${f}</figcaption></figure>`).join('')||'<p class="mut">No figures found.</p>';
 document.querySelectorAll('.figs img').forEach(i=>i.onclick=()=>{$('#lightbox img').src=i.src;$('#lightbox').style.display='flex'});
}
$('#lightbox').onclick=()=>$('#lightbox').style.display='none';
function lineChart(pts,zs,main){
 const W=560,H=260,P={l:44,r:12,t:12,b:34},xs=pts.map((_,i)=>i),ys=pts.flatMap(p=>[p.test_acc_mean-p.test_acc_std,p.test_acc_mean+p.test_acc_std]).concat([zs,main].filter(v=>v!=null));
 const y0=Math.floor(Math.min(...ys)*50)/50,y1=Math.ceil(Math.max(...ys)*50)/50,X=i=>P.l+i*(W-P.l-P.r)/(xs.length-1),Y=v=>H-P.b-(v-y0)/(y1-y0)*(H-P.t-P.b);
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%">`;
 for(let k=0;k<=4;k++){const v=y0+k*(y1-y0)/4;s+=`<line x1="${P.l}" x2="${W-P.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eee"/><text x="${P.l-6}" y="${Y(v)+4}" text-anchor="end">${(100*v).toFixed(0)}</text>`}
 pts.forEach((p,i)=>s+=`<text x="${X(i)}" y="${H-P.b+16}" text-anchor="middle">${p.lam}</text>`);
 s+=`<text x="${(W)/2}" y="${H-4}" text-anchor="middle">&lambda; (categorical axis)</text>`;
 if(zs!=null)s+=`<line x1="${P.l}" x2="${W-P.r}" y1="${Y(zs)}" y2="${Y(zs)}" stroke="#8a8f96" stroke-dasharray="4 3"/><text x="${W-P.r}" y="${Y(zs)-4}" text-anchor="end">zero-shot</text>`;
 if(main!=null)s+=`<line x1="${P.l}" x2="${W-P.r}" y1="${Y(main)}" y2="${Y(main)}" stroke="#2a6fdb" stroke-dasharray="2 3"/><text x="${P.l+4}" y="${Y(main)-4}">main-protocol ProLIP</text>`;
 const up=pts.map((p,i)=>`${X(i)},${Y(p.test_acc_mean+p.test_acc_std)}`),dn=pts.map((p,i)=>`${X(i)},${Y(p.test_acc_mean-p.test_acc_std)}`).reverse();
 s+=`<polygon points="${up.concat(dn).join(' ')}" fill="#d9622b" opacity=".15"/><polyline fill="none" stroke="#d9622b" stroke-width="2" points="${pts.map((p,i)=>`${X(i)},${Y(p.test_acc_mean)}`).join(' ')}"/>`;
 pts.forEach((p,i)=>s+=`<circle cx="${X(i)}" cy="${Y(p.test_acc_mean)}" r="3" fill="#d9622b"><title>lambda=${p.lam}: ${pct(p.test_acc_mean)}%</title></circle>`);
 return s+'</svg>'}
async function loadT2(){
 const d=await api(`/api/lambda?model=${st.lmodel}&dataset=${st.ldataset}&shot=${st.lshot}`);
 $('#lchart').innerHTML=lineChart(d.points,d.zero_shot_acc,d.main_prolip_acc);
 const best=d.points.reduce((a,b)=>b.test_acc_mean>a.test_acc_mean?b:a);
 $('#lnote').innerHTML=`Zero-shot ${pct(d.zero_shot_acc)}%, main-protocol ProLIP (&lambda; grid starts at 0.01) ${pct(d.main_prolip_acc)}%, highest mean over this &lambda; grid ${pct(best.test_acc_mean)}% at &lambda;=${best.lam} (descriptive only; selection is on validation).`;
 $('#ltable').innerHTML='<table><tr><th>&lambda;</th><th>test (%)</th><th>val (%)</th><th>&#8214;&Delta;W&#8214;<sub>F</sub></th><th>final train loss</th></tr>'+d.points.map(p=>
  `<tr><td>${p.lam}</td><td>${pct(p.test_acc_mean)} &plusmn; ${pct(p.test_acc_std)}</td><td>${pct(p.val_acc_mean)}</td><td>${p.weight_shift_fro_mean.toFixed(3)}</td><td>${p.final_train_loss_mean.toFixed(4)}</td></tr>`).join('')+'</table>';
 const e=await api(`/api/errors?model=${st.lmodel}&dataset=${st.ldataset}`);
 $('#err-title').innerHTML=`Zero-Shot &rarr; ProLIP (K=${e.shot}): most confused class pairs - ${META.models[e.model]}, ${META.datasets[e.dataset]}`;
 $('#errs').innerHTML=`<p>Zero-shot ${pct(e.zero_shot_acc)}% &rarr; ProLIP ${pct(e.prolip_acc_mean)}% (validation-selected &lambda; per seed: ${e.per_seed.map(s=>s.best_lam).join(', ')}).
  Top-10 zero-shot pairs: <b>${e.summary.improved}</b> improved, ${e.summary.unchanged} unchanged, ${e.summary.worsened} worsened.</p><div class="row"><div style="flex:3;min-width:420px"><table><tr><th>True &rarr; predicted</th><th>Zero-shot rate</th><th>ProLIP rate</th><th>&Delta; (pp)</th></tr>`+
  e.pair_changes.map(p=>`<tr><td>${p.true_class} &rarr; ${p.pred_class}</td><td>${pct(p.zero_shot_rate,1)}%</td><td>${pct(p.prolip_rate,2)}%</td><td style="color:${p.delta_rate<0?'var(--good)':'var(--bad)'}">${(100*p.delta_rate).toFixed(1)}</td></tr>`).join('')+
  `</table></div><div style="flex:2;min-width:300px"><b>New ProLIP confusions</b> (not in zero-shot top-10)<table><tr><th>True &rarr; predicted</th><th>rate</th></tr>`+
  (e.new_prolip_pairs.map(p=>`<tr><td>${p.true_class} &rarr; ${p.pred_class}</td><td>${pct(p.rate,1)}%</td></tr>`).join('')||'<tr><td colspan=2>none</td></tr>')+`</table></div></div><p class="mut">${e.note}</p>`;
}
async function zsStatus(){const s=await api('/api/zeroshot/status');$('#zs-status').innerHTML=s.available?
 `Backend packages found. Loaded models: ${s.loaded_models.join(', ')||'none yet (first request downloads/loads weights, may take a while)'}.`+
 (s.siglip_tokenizer_available?'':' SigLIP needs the optional <code>transformers</code> package (not installed) - use CLIP here.'):
 `<div class="msg">Live zero-shot unavailable (missing: ${s.missing_packages.join(', ')}). Tabs 1-2 work fully.</div>`}
$('#z-dataset').onchange=()=>$('#z-custom').style.display=$('#z-dataset').value==='custom'?'inline':'none';
$('#z-file').onchange=()=>{const f=$('#z-file').files[0];if(!f)return;$('#z-prev').src=URL.createObjectURL(f);$('#z-prev').style.display='block'};
$('#z-run').onclick=async()=>{const f=$('#z-file').files[0];if(!f){$('#z-out').innerHTML='<div class="msg">Choose an image first.</div>';return}
 $('#z-out').innerHTML='<p class="mut">Running... (first call loads the model)</p>';
 const b64=await new Promise(res=>{const r=new FileReader();r.onload=()=>res(r.result);r.readAsDataURL(f)});
 const ds=$('#z-dataset').value,body={image_b64:b64,model:$('#z-model').value,dataset:ds==='custom'?null:ds,classes:ds==='custom'?$('#z-custom').value:null,top_k:10};
 try{const r=await fetch('/api/zeroshot',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const j=await r.json();
  if(!j.ok){$('#z-out').innerHTML=`<div class="msg">${j.message}</div>`;return}
  $('#z-out').innerHTML=j.predictions.map(p=>`<div class="bar"><div class="nm" style="width:220px">${p.class}</div><div class="tr"><div class="fl" style="width:${100*p.prob}%"></div></div><div class="vl">${pct(p.prob,1)}%</div></div>`).join('')+
   `<p class="mut">${j.n_classes} classes, device ${j.device}. ${j.note}</p>`;zsStatus()}catch(err){$('#z-out').innerHTML=`<div class="msg">Request failed: ${err}</div>`}};
(async()=>{META=await api('/api/meta');
 $('#metaline').textContent=`${META.n_configs} configurations, ${META.n_seeds.join('/')} seeds, commit ${META.git_commits.join(', ')}`;
 const mo=Object.entries(META.models),dso=Object.entries(META.datasets),sho=META.shots.map(k=>[k,String(k)]);
 seg($('#s-model'),mo,'model',loadT1);seg($('#s-dataset'),dso,'dataset',loadT1);seg($('#s-shot'),sho,'shot',loadT1);
 seg($('#l-model'),mo,'lmodel',loadT2);seg($('#l-dataset'),dso,'ldataset',loadT2);seg($('#l-shot'),sho,'lshot',loadT2);
 await loadT1();await loadStatic();await loadT2();zsStatus()})().catch(e=>document.body.insertAdjacentHTML('afterbegin',`<div class="msg">Failed to load data: ${e}</div>`));
</script></body></html>
"""

if __name__ == "__main__":
    main()
