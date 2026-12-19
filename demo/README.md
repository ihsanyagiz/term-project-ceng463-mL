# Live demo (stdlib only, no extra packages)

1. From the repo root, with the project `.venv` active: `python demo/app.py` (opens `http://127.0.0.1:7860`).
2. Headless / custom port: `python demo/app.py --port 7860 --no-browser`; stop with `Ctrl+C`.
3. **Tab 1 - Results & ranking:** pick backbone / dataset / K to see 5-seed mean ± std, Macro-F1, params, timings and Holm-McNemar badges (ProLIP vs each baseline), plus the 18-config "who wins" grid and global Wilcoxon table.
4. **Tab 2 - λ ablation & errors:** ProLIP accuracy, ‖ΔW‖_F and train loss vs λ, zero-shot → ProLIP confusion-pair changes (K=16) and the `paper/figures/*.png` gallery (click to enlarge).
5. **Tab 3 - Live zero-shot (optional):** upload an image and use EuroSAT / DTD / Flowers102 prompts or your own comma-separated classes.
6. Tab 3 needs `torch` + `open_clip` and cached weights (or internet); SigLIP additionally needs `transformers`. If anything is missing the tab shows a message - Tabs 1-2 never depend on it.
7. Data is read live from `results/` (`main_summary.csv`, `significance_summary.csv`, `global_wilcoxon.csv`, `ablations/`); nothing is recomputed except seed means/std in the λ table.
8. Other locations: `--results-dir` and `--figures-dir`.
9. Tests (no model download): `pytest tests/test_demo.py -v`.
10. Tip for the talk: open the page once before presenting; the first zero-shot request loads the model (~25 s).
