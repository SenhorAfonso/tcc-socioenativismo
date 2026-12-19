"""Multi-seed WESAD LOSO evaluation (seeds 42–46) for GRU, LightGBM, and XGBoost.

Runs the exact repository training scripts (`wesad/models/{gru,lightgbm,xgboost}/main.py`)
with identical hyperparameters and LOSO splits across multiple random seeds, without
modifying the original model scripts. Each run executes in an isolated subprocess and
its per-subject output CSV is saved under `results/wesad_multiseed/` before the next
run overwrites `wesad/output/loso_*.csv`.

After all runs complete, the script computes 5-seed per-subject averages (n = 15),
descriptive statistics, paired comparisons (reusing `analysis/paired_stats.py`),
and seed-to-seed stability metrics.

Usage (from repository root, after `python wesad/main.py`):
    python round4/run_wesad_multiseed.py
    python round4/run_wesad_multiseed.py --seeds 43 44 45 46
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from paired_stats import compare, describe, holm  # noqa: E402

MODELS = [
    ("lightgbm", ROOT / "wesad/models/lightgbm/main.py", "loso_lightgbm.csv", "mod.LGBM_PARAMS['random_state'] = {seed}"),
    ("xgboost",  ROOT / "wesad/models/xgboost/main.py",  "loso_xgboost.csv",  "mod.XGB_PARAMS['random_state'] = {seed}"),
    ("gru",      ROOT / "wesad/models/gru/main.py",      "loso_gru.csv",      "mod.SEED = {seed}"),
]
LABELS = {"gru": "GRU", "lightgbm": "LightGBM", "xgboost": "XGBoost"}


def run_model_seed(model: str, script: Path, out_name: str, patch_line: str, seed: int, dst: Path) -> tuple[float, float, float]:
    """Execute one model script for a given seed in an isolated subprocess."""
    code = (
        "import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('wesad_run', {str(script)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        f"{patch_line.format(seed=seed)}; "
        "mod.main()"
    )
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{model} seed {seed} failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
    src_csv = ROOT / "wesad" / "output" / out_name
    shutil.copy2(src_csv, dst)
    df = pd.read_csv(dst, comment="#")
    return dt, float(df["accuracy"].mean()), float(df["f1"].mean())


def summarize(out_dir: Path, seeds: list[int]) -> None:
    """Compute per-subject multi-seed descriptives, paired comparisons, and seed stability."""
    frames = []
    for m, _, _, _ in MODELS:
        for s in seeds:
            p = out_dir / f"wesad_{m}_seed{s}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p, comment="#")
            df["model"] = LABELS[m]
            df["seed"] = s
            frames.append(df)
    if not frames:
        return
    all_df = pd.concat(frames, ignore_index=True)
    per_subj = all_df.groupby(["model", "subject"]).mean(numeric_only=True).reset_index()

    desc_rows, comp_rows, stab_rows = [], [], []
    order = ["GRU", "LightGBM", "XGBoost"]
    for metric in ("accuracy", "f1"):
        series = {name: per_subj[per_subj["model"] == name].set_index("subject")[metric] for name in order}
        desc_rows += [dict(metric=metric, **describe(name, s.to_numpy())) for name, s in series.items()]
        rows = [compare(a, series[a], b, series[b], metric) for a, b in combinations(series, 2)]
        adj = holm([r["wilcoxon_p"] for r in rows])
        for r, q in zip(rows, adj):
            r["wilcoxon_p_holm"] = q
        comp_rows += rows
        for name in order:
            by_seed = all_df[all_df["model"] == name].groupby("seed")[metric].mean()
            stab_rows.append(dict(
                metric=metric,
                model=name,
                n_seeds=len(by_seed),
                mean_over_seeds=by_seed.mean(),
                sd_across_seeds=by_seed.std(ddof=1) if len(by_seed) > 1 else np.nan,
                min_seed=by_seed.min(),
                max_seed=by_seed.max(),
                per_seed=", ".join(f"{s}:{v:.4f}" for s, v in by_seed.items()),
            ))

    D, C, S = pd.DataFrame(desc_rows), pd.DataFrame(comp_rows), pd.DataFrame(stab_rows)
    D.to_csv(out_dir / "wesad_multiseed_descriptives.csv", index=False)
    C.to_csv(out_dir / "wesad_multiseed_paired.csv", index=False)
    S.to_csv(out_dir / "wesad_multiseed_seed_stability.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    md = (
        f"# WESAD Multi-Seed LOSO Summary (Seeds {min(seeds)}–{max(seeds)}, n = 15 subjects)\n\n"
        "## Descriptives (mean over seeds per subject; SD = sample SD, n-1)\n\n"
        + D.round(4).to_string(index=False)
        + "\n\n## Paired comparisons (A - B, n = 15)\n\n"
        + C.round(4).to_string(index=False)
        + "\n\n## Seed stability\n\n"
        + S.round(4).to_string(index=False)
        + "\n"
    )
    (out_dir / "wesad_multiseed_summary.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", default=str(ROOT / "results" / "wesad_multiseed"))
    ap.add_argument("--skip-existing", action="store_true", help="Skip (model, seed) CSVs that already exist")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings_path = out_dir / "wesad_multiseed_timings.csv"
    timings = pd.read_csv(timings_path).to_dict("records") if timings_path.exists() else []

    for seed in args.seeds:
        for model, script, out_name, patch_line in MODELS:
            dst = out_dir / f"wesad_{model}_seed{seed}.csv"
            if args.skip_existing and dst.exists():
                print(f"SKIP {model:8s} seed {seed} (exists: {dst.name})", flush=True)
                continue
            dt, acc, f1 = run_model_seed(model, script, out_name, patch_line, seed, dst)
            print(f"DONE {model:8s} seed {seed} | {dt:6.1f}s | acc={acc:.4f} | f1={f1:.4f} -> {dst.name}", flush=True)
            timings.append(dict(model=model, seed=seed, duration_s=round(dt, 2), mean_acc=round(acc, 6), mean_f1=round(f1, 6), note="ok"))
            pd.DataFrame(timings).to_csv(timings_path, index=False)

    summarize(out_dir, sorted(set(args.seeds)))
    print(f"Environment: Python {platform.python_version()} | {platform.platform()}")


if __name__ == "__main__":
    main()
