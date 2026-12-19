"""Synchronized EEG + ECG fusion inside DREAMER (strict leave-one-subject-out).

Purpose (revision round 4, Reviewer 2): every EEG window and ECG window comes from the SAME
subject, the SAME film clip and the SAME 10-second interval, so the two modalities are really
synchronized (unlike the earlier cross-dataset random-pairing feasibility test).

Design guarantees (this is what "fully nested" means here)
  * Nothing is shared between training and held-out subject: the feature scaler (train-fold
    mean/SD), every neural-network weight (both encoders AND the fusion head, trained jointly
    end-to-end) and the training schedule (fixed number of epochs, no early stopping on the test
    subject, no hyper-parameter selection) are fitted on the 22 training subjects only.
  * One identical training recipe for all arms (Adam, lr 1e-3, weight decay 1e-4, batch 8,
    15 epochs, L1 loss), so differences between arms are not caused by training budget.
  * Several seeds (default 5); the unit of analysis stays the held-out subject (n = 23).

Arms
  mean_baseline : predicts the training-subjects mean rating (no learning; gives R2 context)
  eeg_orig      : the published recipe (raw band powers, no scaling, unmasked mean pooling)
  eeg_unmasked  : EEG only, train-fold scaling, unmasked mean pooling (as published)
  eeg_masked    : EEG only, train-fold scaling, length-aware (packed) LSTM + masked mean pooling
  ecg_masked    : ECG only, same recipe
  fusion_masked : EEG + ECG, joint end-to-end training, same HybridFusion head as the paper
                  (256-d projections, concatenation, lambda_align = 0.01)

Usage
  python round4/sync_dreamer_fusion.py --mat datasets/DREAMER/DREAMER.mat
  python round4/sync_dreamer_fusion.py --synthetic --seeds 42 --subjects 4      # smoke test only

Outputs (default results/round4/): sync_per_subject_seed.csv (long format, resumable),
sync_features_cache.npz (so the signals are processed only once).
"""
import argparse
import warnings
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message="An input array is constant")

EEG_FS, ECG_FS = 128, 256
WIN_S, OVERLAP = 10, 0.5
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
DIMS = ["Val", "Aro", "Dom"]
ALL_ARMS = ["mean_baseline", "eeg_orig", "eeg_unmasked", "eeg_masked", "ecg_masked", "fusion_masked"]


# ----------------------------------------------------------------------------------------------
# Feature extraction (same band-power definition as dreamer/features.py)
# ----------------------------------------------------------------------------------------------
def _windows(sig, fs):
    size = int(WIN_S * fs)
    step = int(size * (1 - OVERLAP))
    n = (sig.shape[0] - size) // step + 1
    return [sig[i * step:i * step + size] for i in range(max(n, 0))]


def _bandpower(x, fs, band):
    from scipy.signal import welch
    f, p = welch(x, fs=fs, nperseg=fs * 2)
    m = (f >= band[0]) & (f <= band[1])
    return float(np.trapezoid(p[m], f[m]))


def eeg_window_features(win):
    """win: (samples, 14) -> (14 * 7,) in the order channel-major, then delta..gamma, 2 ratios."""
    out = []
    for c in range(win.shape[1]):
        bp = {k: _bandpower(win[:, c], EEG_FS, b) for k, b in BANDS.items()}
        r1 = bp["beta"] / bp["alpha"] if bp["alpha"] != 0 else 0.0
        den = bp["alpha"] + bp["theta"]
        r2 = (bp["beta"] + bp["gamma"]) / den if den != 0 else 0.0
        out += [bp["delta"], bp["theta"], bp["alpha"], bp["beta"], bp["gamma"], r1, r2]
    return np.asarray(out, np.float32)


def _hrv(x, fs):
    """Mean heart rate (bpm), SDNN (ms), RMSSD (ms) from one ECG window; NaN if unreliable."""
    from scipy.signal import butter, filtfilt, find_peaks
    try:
        b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band")
        y = filtfilt(b, a, x - np.mean(x))
        if np.std(y) == 0:
            return [np.nan] * 3
        pk, _ = find_peaks(y, distance=int(0.3 * fs), prominence=1.0 * np.std(y))
        if len(pk) < 4:
            return [np.nan] * 3
        rr = np.diff(pk) / fs * 1000.0
        rr = rr[(rr > 333) & (rr < 1500)]  # 40-180 bpm
        if len(rr) < 3:
            return [np.nan] * 3
        return [60000.0 / rr.mean(), rr.std(ddof=1), np.sqrt(np.mean(np.diff(rr) ** 2))]
    except Exception:
        return [np.nan] * 3


def ecg_window_features(win):
    """win: (samples, 2) -> mean/std/min/max per lead (as in the WESAD pipeline) + HR, SDNN, RMSSD."""
    f = []
    for c in range(win.shape[1]):
        s = win[:, c].astype(np.float64)
        f += [s.mean(), s.std(), s.min(), s.max()]
    h = [_hrv(win[:, c].astype(np.float64), ECG_FS) for c in range(win.shape[1])]
    # use the lead that gives the most plausible (non-NaN) estimate
    best = next((x for x in h if not np.isnan(x[0])), [np.nan] * 3)
    return np.asarray(f + list(best), np.float32)


def load_real(mat_path, cache):
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return list(z["eeg"]), list(z["ecg"]), z["y"], z["subj"]
    from scipy.io import loadmat
    raw = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    data = raw["DREAMER"].Data
    eeg_l, ecg_l, ys, subj = [], [], [], []
    t0 = time.time()
    for s, sub in enumerate(data):
        for v in range(len(sub.EEG.stimuli)):
            we = _windows(np.asarray(sub.EEG.stimuli[v], np.float64), EEG_FS)
            wc = _windows(np.asarray(sub.ECG.stimuli[v], np.float64), ECG_FS)
            T = min(len(we), len(wc))
            if T < 1:
                raise RuntimeError(f"subject {s} video {v}: no complete 10-s window")
            eeg_l.append(np.stack([eeg_window_features(w) for w in we[:T]]))
            ecg_l.append(np.stack([ecg_window_features(w) for w in wc[:T]]))
            ys.append([sub.ScoreValence[v], sub.ScoreArousal[v], sub.ScoreDominance[v]])
            subj.append(s)
        print(f"  features: subject {s + 1}/{len(data)} ({time.time() - t0:.0f}s)", flush=True)
    y, subj = np.asarray(ys, np.float32), np.asarray(subj)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, eeg=np.array(eeg_l, dtype=object), ecg=np.array(ecg_l, dtype=object), y=y, subj=subj)
    return eeg_l, ecg_l, y, subj


def load_synthetic(n_subjects=6, n_videos=18, seed=0):
    """Random data with the real shapes. ONLY for checking that the code runs; never report it."""
    rng = np.random.default_rng(seed)
    eeg_l, ecg_l, ys, subj = [], [], [], []
    for s in range(n_subjects):
        for v in range(n_videos):
            T = int(rng.integers(12, 70))
            lat = rng.normal()
            eeg_l.append((np.abs(rng.normal(size=(T, 98))) * 10 ** rng.uniform(0, 3, size=98) + lat).astype(np.float32))
            ecg_l.append((rng.normal(size=(T, 11)) + lat).astype(np.float32))
            ys.append(np.clip(3 + lat + rng.normal(size=3), 1, 5))
            subj.append(s)
    return eeg_l, ecg_l, np.asarray(ys, np.float32), np.asarray(subj)


# ----------------------------------------------------------------------------------------------
# Data handling
# ----------------------------------------------------------------------------------------------
def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


class Scaler:
    """Train-fold only: signed-log transform, then z-score with NaN-aware mean/SD."""

    def __init__(self, seqs):
        a = signed_log(np.concatenate(seqs, axis=0).astype(np.float64))
        self.m = np.nanmean(a, axis=0)
        self.s = np.nanstd(a, axis=0)
        self.s[~np.isfinite(self.s) | (self.s < 1e-8)] = 1.0

    def __call__(self, seqs):
        out = []
        for q in seqs:
            z = (signed_log(q.astype(np.float64)) - self.m) / self.s
            out.append(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
        return out


def pad(seqs):
    import torch
    L = torch.tensor([len(q) for q in seqs])
    T = int(L.max())
    x = torch.zeros(len(seqs), T, seqs[0].shape[1])
    for i, q in enumerate(seqs):
        x[i, :len(q)] = torch.from_numpy(q)
    mask = torch.arange(T)[None, :] >= L[:, None]  # True where padded
    return x, mask, L


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def build_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    class SeqEncoder(nn.Module):
        """Conv1d -> BiLSTM -> temporal mean pooling (same layers as dreamer/models/cnnbilstm)."""

        def __init__(self, d_in, pool):
            super().__init__()
            self.pool = pool
            self.conv = nn.Conv1d(d_in, 64, 3, padding=1)
            self.bn = nn.BatchNorm1d(64)
            self.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)

        def forward(self, x, mask, lengths):
            h = F.relu(self.bn(self.conv(x.transpose(1, 2)))).transpose(1, 2)
            h = h.masked_fill(mask.unsqueeze(-1), 0.0)
            if self.pool == "unmasked":  # published implementation: mean over the padded length
                out, _ = self.lstm(h)
                return out.mean(dim=1)
            packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
            valid = (~mask).unsqueeze(-1).float()
            return (out * valid).sum(dim=1) / valid.sum(dim=1)

    class Unimodal(nn.Module):
        def __init__(self, d_in, pool):
            super().__init__()
            self.enc = SeqEncoder(d_in, pool)
            self.fc1, self.fc2, self.drop = nn.Linear(256, 128), nn.Linear(128, 3), nn.Dropout(0.3)

        def forward(self, xs, mask, lengths):
            z = self.enc(xs[0], mask, lengths)
            return self.fc2(self.drop(F.relu(self.fc1(z)))), z.new_zeros(())

    class Fusion(nn.Module):
        """Two encoders + the HybridFusion head of the paper, trained jointly (end to end)."""

        def __init__(self, d_eeg, d_ecg, pool, lam=0.01):
            super().__init__()
            self.e1, self.e2 = SeqEncoder(d_eeg, pool), SeqEncoder(d_ecg, pool)
            self.p1, self.p2 = nn.Linear(256, 256), nn.Linear(256, 256)
            self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 3))
            self.lam = lam

        def forward(self, xs, mask, lengths):
            h1 = F.relu(self.p1(self.e1(xs[0], mask, lengths)))
            h2 = F.relu(self.p2(self.e2(xs[1], mask, lengths)))
            return self.head(torch.cat([h1, h2], dim=1)), self.lam * F.mse_loss(h1, h2)

    return Unimodal, Fusion


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y, p):
    from scipy.stats import pearsonr
    from sklearn.metrics import r2_score
    row = {}
    for i, d in enumerate(DIMS):
        row[f"MAE_{d}"] = float(np.mean(np.abs(p[:, i] - y[:, i])))
        row[f"RMSE_{d}"] = float(np.sqrt(np.mean((p[:, i] - y[:, i]) ** 2)))
        row[f"R2_{d}"] = float(r2_score(y[:, i], p[:, i]))
        row[f"r_{d}"] = float(pearsonr(y[:, i], p[:, i])[0]) if np.std(p[:, i]) > 0 and np.std(y[:, i]) > 0 else np.nan
    return row


def fit_predict(arm, tr, te, seed, epochs, device):
    """tr/te: dicts with eeg (list), ecg (list), y (array). Returns predictions for te."""
    import torch
    import torch.nn as nn
    Unimodal, Fusion = build_models()
    scale = arm != "eeg_orig"
    pool = "masked" if arm.endswith("_masked") else "unmasked"
    use_eeg = arm.startswith(("eeg", "fusion"))
    use_ecg = arm.startswith(("ecg", "fusion"))

    def prep(split, fit_scalers=None):
        mods = []
        if use_eeg:
            mods.append(split["eeg"])
        if use_ecg:
            mods.append(split["ecg"])
        return mods

    tr_m, te_m = prep(tr), prep(te)
    if scale:
        scalers = [Scaler(m) for m in tr_m]            # fitted on training subjects only
        tr_m = [sc(m) for sc, m in zip(scalers, tr_m)]
        te_m = [sc(m) for sc, m in zip(scalers, te_m)]
    else:
        tr_m = [[q.astype(np.float32) for q in m] for m in tr_m]
        te_m = [[q.astype(np.float32) for q in m] for m in te_m]
    dims = [m[0].shape[1] for m in tr_m]
    model = (Fusion(dims[0], dims[1], pool) if arm.startswith("fusion") else Unimodal(dims[0], pool)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    ytr = torch.from_numpy(tr["y"]).float()
    n = len(ytr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g).tolist()
        for i in range(0, n, 8):
            idx = perm[i:i + 8]
            xs, mask, L = None, None, None
            xs = []
            for m in tr_m:
                x, mk, L = pad([m[j] for j in idx])
                xs.append(x.to(device))
                mask = mk.to(device)
            opt.zero_grad()
            out, aux = model(xs, mask, L)
            (loss_fn(out, ytr[idx].to(device)) + aux).backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(te["y"]), 8):
            idx = list(range(i, min(i + 8, len(te["y"]))))
            xs = []
            for m in te_m:
                x, mk, L = pad([m[j] for j in idx])
                xs.append(x.to(device))
                mask = mk.to(device)
            preds.append(model(xs, mask, L)[0].cpu().numpy())
    return np.vstack(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default=str(ROOT / "datasets" / "DREAMER" / "DREAMER.mat"))
    ap.add_argument("--out", default=str(ROOT / "results" / "round4"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--subjects", type=int, default=0, help="debug: use only the first N subjects")
    ap.add_argument("--synthetic", action="store_true", help="random data, smoke test only")
    ap.add_argument("--check", action="store_true", help="only extract features, print diagnostics and exit")
    a = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        eeg, ecg, y, subj = load_synthetic()
        res_path = out / "SYNTHETIC_smoke_test_do_not_report.csv"
    else:
        eeg, ecg, y, subj = load_real(a.mat, out / "sync_features_cache.npz")
        res_path = out / "sync_per_subject_seed.csv"
    subjects = sorted(set(subj.tolist()))
    if a.check:
        T = np.array([len(q) for q in eeg])
        allecg = np.concatenate(ecg)
        print(f"sequences={len(y)} subjects={len(subjects)} windows/sequence min/median/max={T.min()}/{int(np.median(T))}/{T.max()}")
        print(f"EEG feature dim={eeg[0].shape[1]}  ECG feature dim={ecg[0].shape[1]}  EEG==ECG window counts: {all(len(e) == len(c) for e, c in zip(eeg, ecg))}")
        print("ECG NaN fraction per feature (last 3 = HR, SDNN, RMSSD):", np.round(np.isnan(allecg).mean(axis=0), 3))
        print("median HR (bpm), SDNN (ms), RMSSD (ms):", np.round(np.nanmedian(allecg[:, -3:], axis=0), 1))
        print("ratings per dimension: min/max", y.min(axis=0), y.max(axis=0), " mean", np.round(y.mean(axis=0), 2))
        return
    if a.subjects:
        subjects = subjects[:a.subjects]
    print(f"device={device}  sequences={len(y)}  subjects={len(subjects)}  arms={a.arms}  seeds={a.seeds}")

    done = set()
    rows = []
    if res_path.exists():
        old = pd.read_csv(res_path)
        rows = old.to_dict("records")
        done = set(zip(old["arm"], old["seed"], old["subject"]))

    for seed in a.seeds:
        for arm in a.arms:
            t0 = time.time()
            for s in subjects:
                if (arm, seed, s) in done:
                    continue
                tr_i = [i for i in range(len(y)) if subj[i] != s]
                te_i = [i for i in range(len(y)) if subj[i] == s]
                tr = {"eeg": [eeg[i] for i in tr_i], "ecg": [ecg[i] for i in tr_i], "y": y[tr_i]}
                te = {"eeg": [eeg[i] for i in te_i], "ecg": [ecg[i] for i in te_i], "y": y[te_i]}
                if arm == "mean_baseline":
                    p = np.tile(tr["y"].mean(axis=0), (len(te_i), 1))
                else:
                    fold_seed = seed * 100 + int(s)
                    set_seed(fold_seed)
                    p = fit_predict(arm, tr, te, fold_seed, a.epochs, device)
                rows.append(dict(arm=arm, seed=seed, subject=int(s), n_test=len(te_i), **metrics(te["y"], p)))
                pd.DataFrame(rows).to_csv(res_path, index=False)  # resumable after every fold
            print(f"seed {seed} arm {arm:14s} done in {time.time() - t0:5.0f}s", flush=True)
    print(f"saved {res_path}")


if __name__ == "__main__":
    main()
