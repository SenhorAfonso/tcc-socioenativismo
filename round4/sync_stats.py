"""Paired statistics and seed-stability summary for the synchronized DREAMER experiment.

Input : results/round4/sync_per_subject_seed.csv   (written by sync_dreamer_fusion.py)
Output: results/round4/sync_descriptives.csv, sync_paired.csv, sync_seed_stability.csv, sync_summary.md

Unit of analysis = held-out subject (n = 23). For each arm and subject the metric is first
averaged over seeds; the paired analysis uses the same methods as analysis/paired_stats.py
(mean paired difference, 95% Student t CI, percentile bootstrap CI, two-sided Wilcoxon signed-rank,
Holm adjustment within each family of three dimensions, Cohen's dz). Seed stability is reported
separately (spread of the 23-subject mean across seeds, and in how many seeds the sign of the
fusion - EEG difference is the same).

Usage:  python round4/sync_stats.py [path/to/sync_per_subject_seed.csv] [output_dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from paired_stats import compare, describe, holm  # noqa: E402

DIMS = {"Valence": "Val", "Arousal": "Aro", "Dominance": "Dom"}
# (family name, A, B): difference is A - B
FAMILIES = [
    ("fusion benefit over EEG", "fusion_masked", "eeg_masked"),
    ("fusion benefit over ECG", "fusion_masked", "ecg_masked"),
    ("length-aware vs unmasked pooling (EEG)", "eeg_masked", "eeg_unmasked"),
    ("scaling effect (EEG, unmasked)", "eeg_unmasked", "eeg_orig"),
    ("EEG vs training-mean baseline", "eeg_masked", "mean_baseline"),
    ("fusion vs training-mean baseline", "fusion_masked", "mean_baseline"),
]


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "round4" / "sync_per_subject_seed.csv"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.parent
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    arms = [a for a in df["arm"].unique()]
    n_seeds = df.groupby("arm")["seed"].nunique().to_dict()
    per_subj = df.groupby(["arm", "subject"]).mean(numeric_only=True).reset_index()

    desc, comps, stab = [], [], []
    for metric in ("MAE", "R2"):
        for dim, short in DIMS.items():
            col = f"{metric}_{short}"
            for arm in arms:
                s = per_subj[per_subj["arm"] == arm].set_index("subject")[col]
                desc.append(dict(metric=f"{metric}_{dim}", **describe(arm, s.to_numpy())))
    for metric in ("MAE", "R2"):
        for fam, a, b in FAMILIES:
            if a not in arms or b not in arms:
                continue
            rows = []
            for dim, short in DIMS.items():
                col = f"{metric}_{short}"
                sa = per_subj[per_subj["arm"] == a].set_index("subject")[col]
                sb = per_subj[per_subj["arm"] == b].set_index("subject")[col]
                r = compare(a, sa, b, sb, f"{metric}_{dim}")
                r["family"] = fam
                rows.append(r)
            adj = holm([r["wilcoxon_p"] for r in rows])
            for r, q in zip(rows, adj):
                r["wilcoxon_p_holm"] = q
            comps += rows
    # seed stability
    for arm in arms:
        d = df[df["arm"] == arm]
        for dim, short in DIMS.items():
            m = d.groupby("seed")[f"MAE_{short}"].mean()
            stab.append(dict(arm=arm, dimension=dim, n_seeds=len(m), mean_MAE_over_seeds=m.mean(),
                             sd_across_seeds=m.std(ddof=1) if len(m) > 1 else np.nan, min_seed=m.min(), max_seed=m.max()))
    sign = []
    if {"fusion_masked", "eeg_masked"} <= set(arms):
        for dim, short in DIMS.items():
            piv = df.pivot_table(index="seed", columns="arm", values=f"MAE_{short}", aggfunc="mean")
            diff = piv["fusion_masked"] - piv["eeg_masked"]
            sign.append(dict(dimension=dim, seeds=len(diff), seeds_fusion_worse=int((diff > 0).sum()),
                             seeds_fusion_better=int((diff < 0).sum()), mean_diff_per_seed=", ".join(f"{x:+.3f}" for x in diff)))
    D, C, S = pd.DataFrame(desc), pd.DataFrame(comps), pd.DataFrame(stab)
    D.to_csv(out / "sync_descriptives.csv", index=False)
    C.to_csv(out / "sync_paired.csv", index=False)
    S.to_csv(out / "sync_seed_stability.csv", index=False)
    pd.DataFrame(sign).to_csv(out / "sync_fusion_sign_by_seed.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    with open(out / "sync_summary.md", "w") as f:
        f.write(f"# Synchronized DREAMER EEG+ECG experiment\nSeeds per arm: {n_seeds}\n\n")
        f.write("## Descriptives (mean over seeds per subject; SD = sample SD, n-1)\n\n"
                + D.round(3).to_string(index=False) + "\n\n## Paired comparisons (A - B)\n\n"
                + C.round(4).to_string(index=False) + "\n\n## Seed stability\n\n"
                + S.round(3).to_string(index=False) + "\n\n## Sign of fusion - EEG MAE difference by seed\n\n"
                + pd.DataFrame(sign).to_string(index=False) + "\n")
    print((out / "sync_summary.md").read_text())


if __name__ == "__main__":
    main()
