#!/usr/bin/env python
"""Codec forensics: acoustic physics of asymmetric real-voice drift + blind
channel estimation + test-time codec-adaptive score calibration.

CPU-ONLY analysis (numpy/scipy/soundfile; no torch, no GPU). Consumes:

  data_cache/clean/{urdu,hindi}                      benchmark + FTTest + train pool
  data_cache/cond/{urdu,hindi}/{opus-12k,opus-16k,opus-32k,
                    aac-32k,multihop-2x,telephony-opus16k}
  results_sota_indic.json   (8,400 per-sample bonafide scores, 6 models x 7 conds x 2 tracks)
  results_finetune.json       (900 per-sample scores, 3 variants x 5 conds, FTTest Urdu)

Part 1 — Acoustic physics of the asymmetric real-voice drift
  * Sub-band energy ratios (0-300 / 300-3400 / 3400-6000 / 6000-8000 Hz),
    spectral flatness, centroid, roll-off (85%/95%), frame-to-frame temporal
    modulation variance, per track/condition/generator group.
  * Paired clean-vs-condition waveform damage: gain-matched SNR and gated
    Log-Spectral Distance (full-band + per-band), computed separately for
    real vs synthetic (Spoofed_TTS / Spoofed_Tacotron / freevc24 / xtts_v2).
  * Clean-manifold margin analysis: distance of every clip to the clean
    real-class vs fake-class centroids in standardized feature space —
    does compression pull *real* clips into the fake manifold while fakes
    barely move?
  * Wilcoxon signed-rank (within-group, clean vs cond) and Mann-Whitney U
    (real vs fake damage) hypothesis tests.
  * Per-file correlation (Spearman) between measured acoustic damage and the
    per-sample detector score drift recorded in results_sota_indic.json.

Part 2 — Blind channel/compression estimator + codec-adaptive calibration
  * Dependency-free 8-feature blind estimator (float32 STFT, ~0.43 ms/clip on
    one CPU core) predicting the channel distortion regime:
        clean/high-bitrate  {clean, opus-32k, aac-32k}
        low-bitrate/multihop{opus-12k, opus-16k, multihop-2x}
        telephony-bandlimited{telephony-opus16k}
    trained on the non-benchmark cache files (FTTrain/HITrain/Probe pool),
    evaluated on the benchmark + FTTest files it never saw.
  * Continuous distortion-index ridge regressor (ordinal severity 0-5).
  * Test-time codec-adaptive calibration of the per-sample detector scores
    (5-fold CV, file-disjoint, polarity-audited): static vs blind-regime
    threshold vs oracle-regime vs blind score-shift vs oracle-condition.
    Headline: FRR reduction on genuine voices under opus-12k / multihop-2x /
    telephony-opus16k at a fixed FAR=5% clean operating point, with the FAR
    guard reported alongside.

Outputs: results_codec_forensics.json, results_codec_forensics.csv,
         codec_forensics_report_fragments.md  (all under PROJECT_ROOT)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.fft as sfft
from numpy.lib.stride_tricks import sliding_window_view, as_strided
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import correlate, get_window

import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SR = 16000
CLIP_LEN = 64600  # 4.04 s @ 16 kHz, matches the benchmark cache

CONDITIONS = [
    "clean",
    "opus-12k",
    "opus-16k",
    "opus-32k",
    "aac-32k",
    "multihop-2x",
    "telephony-opus16k",
]
DAMAGE_CONDITIONS = [c for c in CONDITIONS if c != "clean"]
FOCUS_CONDITIONS = ["opus-12k", "multihop-2x", "telephony-opus16k"]

# Blind-regime definition (channel distortion regime taxonomy)
REGIME_MAP = {
    "clean": "clean/high-bitrate",
    "opus-32k": "clean/high-bitrate",
    "aac-32k": "clean/high-bitrate",
    "opus-12k": "low-bitrate/multihop",
    "opus-16k": "low-bitrate/multihop",
    "multihop-2x": "low-bitrate/multihop",
    "telephony-opus16k": "telephony-bandlimited",
}
REGIMES = ["clean/high-bitrate", "low-bitrate/multihop", "telephony-bandlimited"]

# Ordinal codec severity for the continuous distortion-index regressor
SEVERITY = {
    "clean": 0.0,
    "opus-32k": 1.0,
    "aac-32k": 1.0,
    "opus-16k": 2.0,
    "opus-12k": 3.0,
    "multihop-2x": 4.0,
    "telephony-opus16k": 5.0,
}

# Sub-bands (Hz) at 16 kHz sampling
BANDS = [
    ("low", 0.0, 300.0),
    ("mid", 300.0, 3400.0),
    ("upper", 3400.0, 6000.0),
    ("high", 6000.0, 8000.0),
]

CACHE = PROJECT_ROOT / "data_cache"

# Groups: (class label, generator tag) per track
URDU_GROUPS = {
    "real_bonafide": ("Bonafide_", None),
    "fake_Spoofed_TTS": ("Spoofed_TTS_", "Spoofed_TTS"),
    "fake_Spoofed_Tacotron": ("Spoofed_Tacotron_", "Spoofed_Tacotron"),
}
HINDI_GROUPS = {
    "real_IndicVoices": ("IndicVoices_", None),
    "fake_xtts_v2": ("IndicSynth_", "xtts_v2"),
    "fake_freevc24": ("IndicSynth_", "freevc24"),
}


# ----------------------------------------------------------------------------
# Audio loading
# ----------------------------------------------------------------------------

def load_audio(path: Path, max_len: int = CLIP_LEN) -> np.ndarray | None:
    """Read a cached WAV as float32 @16 kHz mono, trimmed to max_len."""
    try:
        x, sr = sf.read(str(path), dtype="float32")
    except Exception:
        return None
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR or len(x) < SR // 2:  # wrong rate or < 0.5 s
        return None
    return np.ascontiguousarray(x[:max_len], dtype=np.float32)


def cond_path(track: str, condition: str, sample_id: str) -> Path:
    if condition == "clean":
        return CACHE / "clean" / track / f"{sample_id}.wav"
    return CACHE / "cond" / track / condition / f"{sample_id}.wav"


# ----------------------------------------------------------------------------
# Detailed per-clip spectral features (offline physics; STFT 2048 / hop 512)
# ----------------------------------------------------------------------------

DET_NFFT = 2048
DET_HOP = 512
_DET_WIN = get_window("hann", DET_NFFT, fftbins=True).astype(np.float32)
_DET_FREQS = np.fft.rfftfreq(DET_NFFT, 1 / SR).astype(np.float32)
_DET_BAND_MASKS = {
    name: (_DET_FREQS >= lo) & (_DET_FREQS < hi) for name, lo, hi in BANDS
}
# rfft bin index of 85% / 95% roll-off is computed on the fly


def stft_psd(x: np.ndarray) -> np.ndarray:
    """Hann-windowed power STFT. Returns (n_frames, n_bins) float32 PSD."""
    n_frames = 1 + (len(x) - DET_NFFT) // DET_HOP
    if n_frames < 4:
        pad = np.zeros(DET_NFFT + 3 * DET_HOP - len(x), dtype=np.float32)
        x = np.concatenate([x, pad])
        n_frames = 1 + (len(x) - DET_NFFT) // DET_HOP
    frames = sliding_window_view(x, DET_NFFT)[::DET_HOP][:n_frames]
    spec = np.fft.rfft(frames * _DET_WIN, axis=1)
    return (spec.real**2 + spec.imag**2).astype(np.float32)


def _active_mask(psd: np.ndarray, rel_db: float = -50.0) -> np.ndarray:
    """Frames within `rel_db` of the loudest frame (energy gate)."""
    pw = psd.sum(axis=1)
    if len(pw) == 0:
        return np.zeros(0, dtype=bool)
    thr = pw.max() * 10 ** (rel_db / 10.0)
    act = pw >= thr
    if act.sum() < 20:  # very quiet clip: fall back to top 40% frames
        k = max(1, int(0.4 * len(pw)))
        act = np.zeros(len(pw), dtype=bool)
        act[np.argsort(pw)[-k:]] = True
    return act


def detailed_features(x: np.ndarray) -> dict:
    """Full forensic feature set for one clip (see module docstring)."""
    out: dict = {}
    psd = stft_psd(x)
    act = _active_mask(psd)
    psd_a = psd[act]
    mean_psd = psd_a.mean(axis=0) + 1e-12
    total = mean_psd.sum()

    # --- sub-band energy ratios (global, energy-gated) ---
    for name, mask in _DET_BAND_MASKS.items():
        out[f"band_ratio_{name}"] = float(mean_psd[mask].sum() / total)

    # --- per-frame band-energy (dB) series for modulation analysis ---
    # micro-modulation = std of frame-to-frame differences within active speech
    for name, mask in _DET_BAND_MASKS.items():
        e_db = 10.0 * np.log10(psd[:, mask].sum(axis=1) + 1e-12)
        d = np.diff(e_db)
        keep = act[1:] & act[:-1]
        out[f"mod_std_{name}"] = float(d[keep].std()) if keep.sum() > 5 else float("nan")
    # full-band envelope modulation
    e_db = 10.0 * np.log10(psd.sum(axis=1) + 1e-12)
    d = np.diff(e_db)
    keep = act[1:] & act[:-1]
    out["mod_std_full"] = float(d[keep].std()) if keep.sum() > 5 else float("nan")

    # --- spectral flatness (geometric/arithmetic mean of PSD, active frames) ---
    logp = np.log(psd_a.astype(np.float64) + 1e-12)
    flat = np.exp(logp.mean(axis=1)) / (psd_a.mean(axis=1) + 1e-12)
    out["flatness"] = float(flat.mean())

    # --- spectral centroid (Hz) ---
    centroid = (_DET_FREQS[None, :] * psd_a).sum(axis=1) / (psd_a.sum(axis=1) + 1e-12)
    out["centroid"] = float(centroid.mean())

    # --- spectral roll-off 85% / 95% (Hz) ---
    for q, key in ((0.85, "rolloff85"), (0.95, "rolloff95")):
        cum = np.cumsum(psd_a, axis=1)
        tot = cum[:, -1:]
        idx = (cum < q * tot).sum(axis=1)
        out[key] = float(_DET_FREQS[idx].mean())

    # --- band-limited flatness in the high band (HF texture, not just energy) ---
    hi_mask = _DET_BAND_MASKS["high"]
    logp_hi = np.log(psd_a[:, hi_mask].astype(np.float64) + 1e-12)
    flat_hi = np.exp(logp_hi.mean(axis=1)) / (psd_a[:, hi_mask].mean(axis=1) + 1e-12)
    out["flatness_high"] = float(flat_hi.mean())

    out["active_frac"] = float(act.mean())
    return out


# ----------------------------------------------------------------------------
# Paired damage metrics: alignment + SNR + gated LSD
# ----------------------------------------------------------------------------

def align_pair(x: np.ndarray, y: np.ndarray, max_lag: int = 1500):
    """Return (x_al, y_al) time-aligned by FFT cross-correlation."""
    if len(y) == len(x) and np.array_equal(x, y):
        return x, y
    cc = correlate(x, y, mode="full", method="fft")
    # lag 0 sits at index len(y)-1
    center = len(y) - 1
    lo, hi = max(0, center - max_lag), min(len(cc), center + max_lag + 1)
    k = lo + int(np.argmax(cc[lo:hi]))
    lag = k - center  # y delayed by `lag` samples relative to x
    if lag >= 0:
        x_al, y_al = x[lag:], y[: len(x) - lag] if lag < len(x) else y[:0]
    else:
        x_al, y_al = x[: lag], y[-lag:]
    n = min(len(x_al), len(y_al))
    return x_al[:n], y_al[:n]


def damage_metrics(x_clean: np.ndarray, x_cond: np.ndarray) -> dict:
    """Waveform-domain damage of one (clean, condition) pair."""
    out: dict = {}
    xa, ya = align_pair(x_clean, x_cond)
    n = min(len(xa), len(ya), CLIP_LEN)
    xa, ya = xa[:n].astype(np.float64), ya[:n].astype(np.float64)

    # gain-matched SNR: y scaled by alpha = <x,y>/<y,y>
    denom = float(ya @ ya)
    alpha = float(xa @ ya) / denom if denom > 0 else 1.0
    err = xa - alpha * ya
    sig = float(xa @ xa)
    out["gain_db"] = float(20.0 * np.log10(abs(alpha))) if alpha != 0 else float("nan")
    out["snr_db"] = float(10.0 * np.log10(sig / (float(err @ err) + 1e-20) + 1e-20))

    # gated log-spectral distance (clean-side energy gate)
    psd_x = stft_psd(xa.astype(np.float32))
    psd_y = stft_psd(ya.astype(np.float32))
    nf = min(len(psd_x), len(psd_y))
    psd_x, psd_y = psd_x[:nf], psd_y[:nf]
    act = _active_mask(psd_x)
    lx = 10.0 * np.log10(psd_x.astype(np.float64) + 1e-12)
    ly = 10.0 * np.log10(psd_y.astype(np.float64) + 1e-12)
    diff2 = (lx - ly) ** 2
    out["lsd_db"] = float(np.sqrt(diff2[act].mean(axis=1)).mean())
    for name, mask in _DET_BAND_MASKS.items():
        out[f"lsd_{name}_db"] = float(np.sqrt(diff2[act][:, mask].mean(axis=1)).mean())
    return out


# ----------------------------------------------------------------------------
# Fast blind features (<0.5 ms / clip, float32, one CPU core)
# ----------------------------------------------------------------------------

FAST_NFFT = 4096
FAST_HOP = 4096
_FAST_WIN = get_window("hann", FAST_NFFT, fftbins=True).astype(np.float32)
_FAST_FREQS = np.fft.rfftfreq(FAST_NFFT, 1 / SR).astype(np.float32)
_FAST_BIN = float(_FAST_FREQS[1])
_SUB_S = 8   # bin subsampling for frame-level statistics (flux / speccorr)
_SUB_C = 4   # bin subsampling for harmonic-crest resolution
_K10 = 13    # ~10th-percentile index of the subsampled 300-3400 Hz band


def _bidx(f0: float, f1: float):
    return int(np.ceil(f0 / _FAST_BIN)), int(np.ceil(f1 / _FAST_BIN))


_I_LF = _bidx(60.0, 300.0)
_I_MID = _bidx(300.0, 3400.0)
_I_HF = _bidx(3400.0, 8000.0)

FAST_FEATURES = [
    "lf_db",       # 10log10[E(60-300)/E(300-3400)] on speech frames: telephony HP tell
    "hf_db",       # 10log10[E(3400-8000)/E(300-3400)]: band-limiting / HF-loss tell
    "flux_std",    # frame-to-frame log-spectral flux: low-bitrate smoothing tell
    "speccorr",    # lag-1 spectral correlation: codec spectral freeze tell
    "logharm",     # harmonic crest (p95/p10) in 300-3400: SILK excitation noising tell
    "qflat",      # flatness in the quietest 25% frames: pause noise-fill tell
    "rolloff95",   # 95% spectral roll-off (Hz)
    "env20",       # std of 20-ms log-envelope increments: micro-modulation tell
]


def fast_features(x: np.ndarray) -> np.ndarray:
    """8 blind channel features, ~0.43 ms/clip on one CPU core (float32 STFT).

    All features are normalised *within the clip* (speech-band-relative or
    envelope-relative), so they transfer across recording levels. Order of
    the returned vector = FAST_FEATURES.
    """
    x = np.ascontiguousarray(x[:CLIP_LEN], dtype=np.float32)
    n = len(x)
    if n < FAST_NFFT:
        x = np.concatenate([x, np.zeros(FAST_NFFT - n, dtype=np.float32)])
        n = FAST_NFFT
    n_frames = min(16, max(1, (n - FAST_NFFT) // FAST_HOP + 1))
    frames = sliding_window_view(x, FAST_NFFT)[::FAST_HOP][:n_frames]
    spec = sfft.rfft(frames * _FAST_WIN, axis=1)
    P = (spec.real**2 + spec.imag**2).astype(np.float32)

    fp = P.sum(axis=1)
    ka = max(1, int(0.6 * len(P)))
    kq = max(1, int(0.25 * len(P)))
    act = np.argpartition(fp, -ka)[-ka:]
    quiet = np.argpartition(fp, kq - 1)[:kq]
    Pa, Pq = P[act], P[quiet]

    lf = float(Pa[:, _I_LF[0]:_I_LF[1]].sum())
    mid = float(Pa[:, _I_MID[0]:_I_MID[1]].sum())
    hf = float(Pa[:, _I_HF[0]:_I_HF[1]].sum())
    lf_db = 10.0 * np.log10((lf + 1e-12) / (mid + 1e-12))
    hf_db = 10.0 * np.log10((hf + 1e-12) / (mid + 1e-12))

    lps = np.log10(P[:, ::_SUB_S].astype(np.float32) + 1e-14)
    flux_std = float(np.linalg.norm(np.diff(lps, axis=0), axis=1).mean())
    a, b = lps[:-1].ravel(), lps[1:].ravel()
    speccorr = float(((a - a.mean()) * (b - b.mean())).mean()
                     / (a.std() * b.std() + 1e-14))

    Pm = Pa[:, _I_MID[0]:_I_MID[1]:_SUB_C].astype(np.float32) + 1e-14
    p10 = np.partition(Pm, _K10, axis=1)[:, _K10]
    logharm = float(np.median(np.log10(Pm.max(axis=1) / p10)))

    Pqs = Pq[:, ::_SUB_S].astype(np.float32) + 1e-14
    qflat = float(np.exp(np.log(Pqs).mean()) / Pqs.mean())

    csf = np.cumsum(P.sum(axis=0))
    roll95 = float(_FAST_FREQS[int(np.searchsorted(csf, 0.95 * csf[-1]))])

    ne = len(x) // 320
    e32 = as_strided(x, shape=(ne, 320), strides=(320 * 4, 4))
    env2 = np.einsum("ij,ij->i", e32, e32)
    env20 = float(np.diff(0.5 * np.log(env2 + 1e-18)).std())

    return np.array(
        [lf_db, hf_db, flux_std, speccorr, logharm, qflat, roll95, env20],
        dtype=np.float64,
    )


# ----------------------------------------------------------------------------
# Lightweight learners (numpy/scipy only)
# ----------------------------------------------------------------------------

class SoftmaxRegression:
    """Multinomial logistic regression, L2-regularised, L-BFGS-B."""

    def __init__(self, n_classes: int, lam: float = 1e-3):
        self.lam = lam
        self.n_classes = n_classes
        self.W = None  # (n_features+1, n_classes)
        self.classes_ = None

    def _nll(self, w, X, y_onehot, cw):
        d = X.shape[1]
        W = w.reshape(d + 1, self.n_classes)
        logits = np.hstack([X, np.ones((len(X), 1))]) @ W
        logits -= logits.max(axis=1, keepdims=True)
        logZ = np.log(np.exp(logits).sum(axis=1, keepdims=True))
        per = logZ - (logits * y_onehot).sum(axis=1)
        nll = float((cw * per).sum() / cw.sum())
        return nll + self.lam * float((W**2).sum())

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        y_onehot = np.zeros((len(y), K))
        for k, c in enumerate(self.classes_):
            y_onehot[:, k] = y == c
        # balanced class weights: n / (K * count(class))
        cls_idx = {c: i for i, c in enumerate(self.classes_)}
        counts = np.array([(y == c).sum() for c in self.classes_], float)
        cw = np.array([len(y) / (K * max(counts[cls_idx[yy]], 1)) for yy in y])
        w0 = np.zeros((X.shape[1] + 1) * K)
        res = minimize(
            self._nll, w0, args=(X, y_onehot, cw), method="L-BFGS-B",
            options={"maxiter": 1000},
        )
        self.W = res.x.reshape(X.shape[1] + 1, K)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = np.hstack([X, np.ones((len(X), 1))]) @ self.W
        return self.classes_[np.argmax(logits, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = np.hstack([X, np.ones((len(X), 1))]) @ self.W
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


class RidgeRegression:
    """Closed-form ridge with intercept."""

    def __init__(self, lam: float = 1.0):
        self.lam = lam
        self.w = None
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        A = np.hstack([X, np.ones((len(X), 1))])
        d = A.shape[1]
        reg = np.eye(d) * self.lam
        reg[-1, -1] = 0.0
        sol = np.linalg.solve(A.T @ A + reg, A.T @ y)
        self.w, self.b = sol[:-1], float(sol[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b


def standardizer_fit(X: np.ndarray):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return mu, sd


def standardize(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (X - mu) / sd


# ----------------------------------------------------------------------------
# Metric helpers
# ----------------------------------------------------------------------------

def eer_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    """EER (%) = min over thresholds of max(FRR, FAR); higher score = more real.

    Equivalent to the standard equal-error-rate up to threshold interpolation.
    """
    real = np.sort(scores[labels == 1])
    fake = np.sort(scores[labels == 0])
    if len(real) == 0 or len(fake) == 0:
        return float("nan")
    thrs = np.unique(np.concatenate([real, fake]))
    best = 1.0
    for t in thrs:
        frr = np.searchsorted(real, t, side="right") / len(real)
        far = 1.0 - np.searchsorted(fake, t, side="right") / len(fake)
        best = min(best, max(frr, far))
        if frr > best and far > best:
            break  # both monotone past the crossing
    return float(best * 100.0)


def frr_far_at_threshold(scores, labels, thr):
    """FRR/FAR (%) with accept-if-score>thr convention."""
    real = labels == 1
    frr = float((scores[real] <= thr).mean() * 100.0)
    far = float((scores[~real] > thr).mean() * 100.0)
    return frr, far


def far5_threshold(fake_scores: np.ndarray) -> float:
    """Threshold accepting ~5% of fakes (95th percentile)."""
    if len(fake_scores) == 0:
        return float("nan")
    return float(np.quantile(fake_scores, 0.95))


def spearman_with_p(x: np.ndarray, y: np.ndarray):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return float("nan"), float("nan")
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta: P(a > b) - P(a < b); 0 = no separation."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    lt = np.sum(a[:, None] > b[None, :])
    gt = np.sum(a[:, None] < b[None, :])
    return float((lt - gt) / (len(a) * len(b)))


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------

def main():
    t_start = time.time()
    rng = np.random.default_rng(42)

    print("=" * 78)
    print("CODEC FORENSICS ANALYSIS (CPU-only)")
    print("=" * 78)

    # ------------------------------------------------------------------ #
    # 0. Load per-sample scores
    # ------------------------------------------------------------------ #
    with open(PROJECT_ROOT / "results_sota_indic.json") as f:
        sota = json.load(f)
    with open(PROJECT_ROOT / "results_finetune.json") as f:
        ftj = json.load(f)

    # scores[(track, model, condition)][sample_id] = (label, generator, score)
    S = defaultdict(dict)
    for r in sota["sample_records"]:
        S[(r["track"], r["model"], r["condition"])][r["sample_id"]] = (
            r["label"], r.get("generator", ""), float(r["score"]),
        )
    # finetune scores: FT[(variant, condition)][sample_id] = (label, score)
    FT = defaultdict(dict)
    for r in ftj["sample_records"]:
        FT[(r["variant"], r["condition"])][r["sample_id"]] = (
            r["label"], float(r["score"]),
        )

    bench_ids = {"urdu": set(), "hindi": set()}
    for (track, _m, _c), d in S.items():
        bench_ids[track].update(d.keys())
    ft_ids = set(FT[("A", "clean")].keys())

    print(f"Benchmark ids: urdu={len(bench_ids['urdu'])}, hindi={len(bench_ids['hindi'])}; "
          f"FTTest ids={len(ft_ids)}")

    # File inventory (snapshot once; the main agent may add new files later)
    cache_files = {}
    for track in ("urdu", "hindi"):
        files = set(f.stem for f in (CACHE / "clean" / track).glob("*.wav"))
        for cond in DAMAGE_CONDITIONS:
            d = CACHE / "cond" / track / cond
            if d.exists():
                files &= set(f.stem for f in d.glob("*.wav"))
        cache_files[track] = files
    train_pool = {
        t: sorted(v - bench_ids[t] - {i for i in ft_ids})
        for t, v in cache_files.items()
    }
    print(f"Files present in all 7 conditions: urdu={len(cache_files['urdu'])}, "
          f"hindi={len(cache_files['hindi'])}")
    print(f"Blind-estimator train pool (non-benchmark, non-FTTest): "
          f"urdu={len(train_pool['urdu'])}, hindi={len(train_pool['hindi'])}")

    # ------------------------------------------------------------------ #
    # 1. Fast blind features for EVERY cached file/condition
    # ------------------------------------------------------------------ #
    print("\n[1] Fast blind features (all cached files) ...", flush=True)
    fast = {}  # (track, condition, sample_id) -> 8-vector
    t0 = time.time()
    n_fast = 0
    for track in ("urdu", "hindi"):
        for cond in CONDITIONS:
            for sid in sorted(cache_files[track]):
                p = cond_path(track, cond, sid)
                x = load_audio(p)
                if x is None:
                    continue
                fast[(track, cond, sid)] = fast_features(x)
                n_fast += 1
    print(f"    {n_fast} clips in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------ #
    # 2. Detailed forensic features (benchmark + FTTest sets)
    # ------------------------------------------------------------------ #
    print("[2] Detailed forensic features (benchmark + FTTest) ...", flush=True)
    det = {}  # (track, condition, sample_id) -> feature dict
    ftset_ids = {"urdu": sorted(bench_ids["urdu"] | set(ft_ids)),
                 "hindi": sorted(bench_ids["hindi"])}
    t0 = time.time()
    n_det = 0
    for track in ("urdu", "hindi"):
        for cond in CONDITIONS:
            for sid in ftset_ids[track]:
                p = cond_path(track, cond, sid)
                if not p.exists():
                    continue
                x = load_audio(p)
                if x is None:
                    continue
                det[(track, cond, sid)] = detailed_features(x)
                n_det += 1
    print(f"    {n_det} clips in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------ #
    # 3. Group assignment + paired damage metrics (clean vs condition)
    # ------------------------------------------------------------------ #
    print("[3] Paired SNR / LSD damage per (clip, condition) ...", flush=True)
    dmg = {}  # (track, cond, sid) -> damage dict
    t0 = time.time()
    for track in ("urdu", "hindi"):
        clean_audio_cache = {}
        for sid in ftset_ids[track]:
            xc = load_audio(cond_path(track, "clean", sid))
            if xc is None:
                continue
            clean_audio_cache[sid] = xc
            for cond in DAMAGE_CONDITIONS:
                p = cond_path(track, cond, sid)
                if not p.exists():
                    continue
                y = load_audio(p)
                if y is None:
                    continue
                dmg[(track, cond, sid)] = damage_metrics(xc, y)
    print(f"    {len(dmg)} pairs in {time.time()-t0:.1f}s")

    def group_of(track: str, sid: str) -> str:
        if track == "urdu":
            if sid.startswith("Bonafide_"):
                return "real_bonafide"
            if sid.startswith("Spoofed_TTS_"):
                return "fake_Spoofed_TTS"
            if sid.startswith("Spoofed_Tacotron_"):
                return "fake_Spoofed_Tacotron"
            if sid.startswith("FTTest_Bonafide"):
                return "real_bonafide"
            if sid.startswith("FTTest_Spoofed_TTS"):
                return "fake_Spoofed_TTS"
            if sid.startswith("FTTest_Spoofed_Tacotron"):
                return "fake_Spoofed_Tacotron"
        else:
            if sid.startswith("IndicVoices"):
                return "real_IndicVoices"
            if "xtts_v2" in sid:
                return "fake_xtts_v2"
            if "freevc24" in sid:
                return "fake_freevc24"
        return "other"

    REAL_GROUPS = {"urdu": "real_bonafide", "hindi": "real_IndicVoices"}
    FAKE_GROUPS = {
        "urdu": ["fake_Spoofed_TTS", "fake_Spoofed_Tacotron"],
        "hindi": ["fake_xtts_v2", "fake_freevc24"],
    }

    # ------------------------------------------------------------------ #
    # 4. Part 1a — group feature/damage statistics + hypothesis tests
    # ------------------------------------------------------------------ #
    print("[4] Group statistics + Wilcoxon/Mann-Whitney tests ...", flush=True)
    DET_KEYS = [k for k in det[next(iter(det))].keys()]
    DMG_KEYS = ["snr_db", "gain_db", "lsd_db", "lsd_low_db", "lsd_mid_db",
                "lsd_upper_db", "lsd_high_db"]

    group_rows = []          # wide table: track/condition/group -> feature means
    test_rows = []           # hypothesis tests
    damage_deltas = {}      # (track, cond, sid) -> delta feature dict (cond-clean)

    # per-file paired deltas of the detailed features
    for track in ("urdu", "hindi"):
        for sid in ftset_ids[track]:
            dc = det.get((track, "clean", sid))
            if dc is None:
                continue
            for cond in DAMAGE_CONDITIONS:
                dn = det.get((track, cond, sid))
                if dn is None:
                    continue
                damage_deltas[(track, cond, sid)] = {
                    k: dn[k] - dc[k] for k in DET_KEYS if k != "active_frac"
                }

    DELTA_KEYS = [f"d_{k}" for k in DET_KEYS if k != "active_frac"]
    for track in ("urdu", "hindi"):
        groups = [REAL_GROUPS[track]] + FAKE_GROUPS[track]
        for cond in CONDITIONS:
            for grp in groups:
                sids = [s for s in ftset_ids[track]
                        if group_of(track, s) == grp and (track, cond, s) in det]
                if not sids:
                    continue
                row = {
                    "section": "group_feature_stats",
                    "track": track, "condition": cond, "group": grp,
                    "n": len(sids),
                }
                for k in DET_KEYS:
                    vals = np.array([det[(track, cond, s)][k] for s in sids], float)
                    row[k] = float(np.nanmean(vals))
                    row[k + "_std"] = float(np.nanstd(vals))
                group_rows.append(row)
        # damage table (paired)
        for cond in DAMAGE_CONDITIONS:
            for grp in groups:
                sids = [s for s in ftset_ids[track]
                        if group_of(track, s) == grp and (track, cond, s) in dmg]
                if not sids:
                    continue
                row = {
                    "section": "damage_stats",
                    "track": track, "condition": cond, "group": grp,
                    "n": len(sids),
                }
                for k in DMG_KEYS:
                    vals = np.array([dmg[(track, cond, s)][k] for s in sids], float)
                    row[k] = float(np.nanmean(vals))
                    row[k + "_std"] = float(np.nanstd(vals))
                for k in DELTA_KEYS:
                    vals = np.array([damage_deltas[(track, cond, s)][k[2:]]
                                     for s in sids], float)
                    row[k] = float(np.nanmean(vals))
                    row[k + "_std"] = float(np.nanstd(vals))
                group_rows.append(row)

    # Hypothesis tests:
    #  (a) within-group paired clean-vs-condition (Wilcoxon signed-rank)
    #  (b) real-vs-fake damage difference (Mann-Whitney U + Cliff's delta)
    TEST_FEATURES = [
        "band_ratio_high", "band_ratio_upper", "flatness", "flatness_high",
        "centroid", "rolloff95", "mod_std_full", "mod_std_upper", "mod_std_high",
    ]
    for track in ("urdu", "hindi"):
        groups = [REAL_GROUPS[track]] + FAKE_GROUPS[track]
        for cond in DAMAGE_CONDITIONS:
            for grp in groups:
                sids = [s for s in ftset_ids[track]
                        if group_of(track, s) == grp
                        and (track, cond, s) in damage_deltas
                        and (track, cond, s) in dmg]
                if len(sids) < 6:
                    continue
                for k in TEST_FEATURES:
                    dv = np.array([damage_deltas[(track, cond, s)][k] for s in sids])
                    if np.allclose(dv, 0):
                        continue
                    try:
                        stat, p = stats.wilcoxon(dv)
                    except ValueError:
                        continue
                    test_rows.append({
                        "section": "hypothesis_tests",
                        "track": track, "condition": cond, "group": grp,
                        "comparison": f"paired delta clean->{cond}",
                        "feature": f"d_{k}",
                        "median_delta": float(np.median(dv)),
                        "mean_delta": float(np.mean(dv)),
                        "test": "wilcoxon_signed_rank",
                        "p_value": float(p), "n": len(sids),
                    })
                # damage metrics
                for k in ("snr_db", "lsd_db", "lsd_high_db", "lsd_upper_db"):
                    pass  # SNR/LSD are absolute; tested via real-vs-fake below
            # real vs fake damage
            real_sids = [s for s in ftset_ids[track]
                         if group_of(track, s) == REAL_GROUPS[track]
                         and (track, cond, s) in dmg]
            for grp in FAKE_GROUPS[track]:
                fake_sids = [s for s in ftset_ids[track]
                             if group_of(track, s) == grp
                             and (track, cond, s) in dmg]
                if len(real_sids) < 6 or len(fake_sids) < 6:
                    continue
                for k in ("snr_db", "lsd_db", "lsd_high_db", "lsd_upper_db") + \
                         tuple(f"d_{fk}" for fk in TEST_FEATURES):
                    if k.startswith("d_"):
                        a = np.array([damage_deltas[(track, cond, s)][k[2:]]
                                      for s in real_sids])
                        b = np.array([damage_deltas[(track, cond, s)][k[2:]]
                                      for s in fake_sids])
                    else:
                        a = np.array([dmg[(track, cond, s)][k] for s in real_sids])
                        b = np.array([dmg[(track, cond, s)][k] for s in fake_sids])
                    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                    test_rows.append({
                        "section": "hypothesis_tests",
                        "track": track, "condition": cond, "group": grp,
                        "comparison": f"real({REAL_GROUPS[track]}) vs {grp}",
                        "feature": k,
                        "median_delta": float(np.median(a) - np.median(b)),
                        "mean_delta": float(np.mean(a) - np.mean(b)),
                        "test": "mannwhitney_u",
                        "cliffs_delta": cliffs_delta(a, b),
                        "p_value": float(p),
                        "n_real": len(a), "n_fake": len(b),
                    })

    # ------------------------------------------------------------------ #
    # 5. Part 1b — clean-manifold margin (compression pulls real->fake?)
    # ------------------------------------------------------------------ #
    print("[5] Clean-manifold margin analysis ...", flush=True)
    MARGIN_FEATURES = [
        "band_ratio_high", "band_ratio_upper", "band_ratio_low",
        "flatness", "flatness_high", "centroid", "rolloff95",
        "mod_std_full", "mod_std_upper", "mod_std_high",
    ]
    margin_out = {}
    for track in ("urdu", "hindi"):
        bench = sorted(bench_ids[track])
        clean_feats = {s: det[(track, "clean", s)] for s in bench
                       if (track, "clean", s) in det}
        real_c = [clean_feats[s] for s in bench if group_of(track, s) == REAL_GROUPS[track]]
        fake_c = [clean_feats[s] for s in bench if group_of(track, s) != REAL_GROUPS[track]]
        R = np.array([[f[k] for k in MARGIN_FEATURES] for f in real_c])
        F = np.array([[f[k] for k in MARGIN_FEATURES] for f in fake_c])
        mu = np.vstack([R, F]).mean(axis=0)
        sd = np.vstack([R, F]).std(axis=0)
        sd[sd < 1e-9] = 1.0
        Rz, Fz = (R - mu) / sd, (F - mu) / sd
        c_real, c_fake = Rz.mean(axis=0), Fz.mean(axis=0)

        def margin(track_, cond, sid):
            d = det.get((track_, cond, sid))
            if d is None:
                return float("nan")
            z = (np.array([d[k] for k in MARGIN_FEATURES]) - mu) / sd
            return float(np.linalg.norm(z - c_fake) - np.linalg.norm(z - c_real))

        rows = []
        for cond in CONDITIONS:
            for grp in [REAL_GROUPS[track]] + FAKE_GROUPS[track]:
                vals = np.array([margin(track, cond, s) for s in bench
                                 if group_of(track, s) == grp], float)
                rows.append({
                    "condition": cond, "group": grp, "n": int(np.isfinite(vals).sum()),
                    "margin_mean": float(np.nanmean(vals)),
                    "margin_std": float(np.nanstd(vals)),
                })
        margin_out[track] = {
            "features": MARGIN_FEATURES,
            "rows": rows,
            "clean_mean_margin": {
                r["group"]: r["margin_mean"] for r in rows if r["condition"] == "clean"
            },
        }
        print(f"    {track}: clean real margin "
              f"{margin_out[track]['clean_mean_margin'][REAL_GROUPS[track]]:.2f} z-units; "
              f"telephony real margin "
              f"{[r for r in rows if r['condition']=='telephony-opus16k' and r['group']==REAL_GROUPS[track]][0]['margin_mean']:.2f}")

    # ------------------------------------------------------------------ #
    # 6. Part 1c — per-file physics-damage vs detector score drift
    # ------------------------------------------------------------------ #
    print("[6] Physics damage <-> detector score drift correlations ...", flush=True)
    drift_rows = []
    DRIFT_PREDICTORS = [
        ("snr_db", "dmg"), ("lsd_db", "dmg"), ("lsd_high_db", "dmg"),
        ("lsd_upper_db", "dmg"),
        ("d_band_ratio_high", "delta"), ("d_band_ratio_upper", "delta"),
        ("d_mod_std_full", "delta"), ("d_mod_std_upper", "delta"),
        ("d_mod_std_high", "delta"), ("d_flatness_high", "delta"),
        ("d_rolloff95", "delta"),
    ]
    models = sorted({m for (_t, m, _c) in S.keys()})
    for track in ("urdu", "hindi"):
        bench = sorted(bench_ids[track])
        for model in models:
            for cond in DAMAGE_CONDITIONS:
                for lab, tag in ((1, "real"), (0, "fake")):
                    sids = [s for s in bench
                            if (track, model, cond) in S
                            and s in S[(track, model, cond)]
                            and S[(track, model, cond)][s][0] == lab
                            and (track, cond, s) in dmg]
                    if len(sids) < 10:
                        continue
                    drift = np.array([
                        S[(track, model, cond)][s][2] - S[(track, model, "clean")][s][2]
                        for s in sids
                    ])
                    for pred, kind in DRIFT_PREDICTORS:
                        if kind == "dmg":
                            pv = np.array([dmg[(track, cond, s)][pred] for s in sids])
                        else:
                            pv = np.array([damage_deltas[(track, cond, s)][pred[2:]]
                                           for s in sids])
                        rho, p = spearman_with_p(pv, drift)
                        drift_rows.append({
                            "section": "drift_correlation",
                            "track": track, "model": model, "condition": cond,
                            "class": tag, "predictor": pred,
                            "spearman_rho": rho, "p_value": p, "n": len(sids),
                        })

    # finetune variants: physics damage <-> real-score drift on FTTest
    ft_conds_drift = sorted({c for (v, c) in FT.keys() if c != "clean"})
    for variant in ("A", "B", "C"):
        for cond in ft_conds_drift:
            for lab, tag in ((1, "real"), (0, "fake")):
                sids = [s for s in sorted(ft_ids)
                        if s in FT.get((variant, cond), {})
                        and FT[(variant, cond)][s][0] == lab
                        and ("urdu", cond, s) in dmg]
                if len(sids) < 10:
                    continue
                drift = np.array([
                    FT[(variant, cond)][s][1] - FT[(variant, "clean")][s][1]
                    for s in sids
                ])
                for pred, kind in DRIFT_PREDICTORS:
                    if kind == "dmg":
                        pv = np.array([dmg[("urdu", cond, s)][pred] for s in sids])
                    else:
                        pv = np.array([damage_deltas[("urdu", cond, s)][pred[2:]]
                                       for s in sids])
                    rho, p = spearman_with_p(pv, drift)
                    drift_rows.append({
                        "section": "finetune_drift_correlation",
                        "track": "urdu", "model": f"FT-{variant}",
                        "condition": cond, "class": tag, "predictor": pred,
                        "spearman_rho": rho, "p_value": p, "n": len(sids),
                    })

    # margin-drop vs drift (real clips): does the physics margin drop
    # (clip entering the fake manifold) predict the detector score drop?
    margin_drift_rows = []
    for track in ("urdu", "hindi"):
        bench = sorted(bench_ids[track])
        real_c = [det[(track, "clean", s)] for s in bench
                  if group_of(track, s) == REAL_GROUPS[track]]
        fake_c = [det[(track, "clean", s)] for s in bench
                  if group_of(track, s) != REAL_GROUPS[track]]
        R = np.array([[f[k] for k in MARGIN_FEATURES] for f in real_c])
        F = np.array([[f[k] for k in MARGIN_FEATURES] for f in fake_c])
        mu = np.vstack([R, F]).mean(axis=0)
        sd = np.vstack([R, F]).std(axis=0)
        sd[sd < 1e-9] = 1.0
        c_real = ((R - mu) / sd).mean(axis=0)
        c_fake = ((F - mu) / sd).mean(axis=0)

        def margin_(cond, sid):
            d = det.get((track, cond, sid))
            if d is None:
                return float("nan")
            z = (np.array([d[k] for k in MARGIN_FEATURES]) - mu) / sd
            return float(np.linalg.norm(z - c_fake) - np.linalg.norm(z - c_real))

        for model in models:
            for cond in DAMAGE_CONDITIONS:
                sids = [s for s in bench
                        if s in S.get((track, model, cond), {})
                        and S[(track, model, cond)][s][0] == 1
                        and (track, cond, s) in dmg]
                if len(sids) < 10:
                    continue
                dr = np.array([
                    S[(track, model, cond)][s][2] - S[(track, model, "clean")][s][2]
                    for s in sids
                ])
                md = np.array([margin_(cond, s) - margin_("clean", s) for s in sids])
                rho, p = spearman_with_p(md, dr)
                margin_drift_rows.append({
                    "section": "margin_drift_correlation",
                    "track": track, "model": model, "condition": cond,
                    "predictor": "margin_drop",
                    "spearman_rho": rho, "p_value": p, "n": len(sids),
                })

    # ------------------------------------------------------------------ #
    # 7. Part 2a — blind channel estimator
    # ------------------------------------------------------------------ #
    print("[7] Blind channel estimator (softmax + ridge severity) ...", flush=True)

    def feat_matrix(pairs):
        return np.array([fast[k] for k in pairs])

    train_pairs, train_labels, train_sev = [], [], []
    for track in ("urdu", "hindi"):
        for sid in train_pool[track]:
            for cond in CONDITIONS:
                k = (track, cond, sid)
                if k in fast:
                    train_pairs.append(k)
                    train_labels.append(REGIME_MAP[cond])
                    train_sev.append(SEVERITY[cond])
    Xtr = feat_matrix(train_pairs)
    ytr = np.array(train_labels)
    mu_f, sd_f = standardizer_fit(Xtr)
    Xtr_z = standardize(Xtr, mu_f, sd_f)

    clf = SoftmaxRegression(n_classes=3, lam=1e-3).fit(Xtr_z, ytr)

    # held-out evaluation on benchmark + FTTest files
    eval_pairs = []
    eval_id_sets = {"urdu": bench_ids["urdu"] | set(ft_ids),
                    "hindi": set(bench_ids["hindi"])}
    for track in ("urdu", "hindi"):
        for sid in sorted(eval_id_sets[track]):
            for cond in CONDITIONS:
                k = (track, cond, sid)
                if k in fast:
                    eval_pairs.append(k)
    Xev = standardize(feat_matrix(eval_pairs), mu_f, sd_f)
    yev_true_regime = np.array([REGIME_MAP[c] for (_t, c, _s) in eval_pairs])
    yev_true_cond = np.array([c for (_t, c, _s) in eval_pairs])
    yev_sev = np.array([SEVERITY[c] for (_t, c, _s) in eval_pairs])
    pred = clf.predict(Xev)
    proba = clf.predict_proba(Xev)  # columns follow clf.classes_ order
    # reorder proba columns to match REGIMES order
    _order = [list(clf.classes_).index(r) for r in REGIMES]
    proba = proba[:, _order]

    acc = float((pred == yev_true_regime).mean())
    conf = np.zeros((3, 3), int)
    for t, p_ in zip(yev_true_regime, pred):
        conf[REGIMES.index(t), REGIMES.index(p_)] += 1
    per_cond_acc = {}
    for cond in CONDITIONS:
        m = yev_true_cond == cond
        per_cond_acc[cond] = float((pred[m] == REGIME_MAP[cond]).mean())
    per_regime_recall = {
        REGIMES[i]: float(conf[i, i] / max(conf[i].sum(), 1))
        for i in range(3)
    }

    # 5-fold CV within the train pool (stability check)
    idx = rng.permutation(len(train_pairs))
    folds = np.array_split(idx, 5)
    cv_acc = []
    for i in range(5):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(5) if j != i])
        c = SoftmaxRegression(3, 1e-3).fit(Xtr_z[tr], ytr[tr])
        cv_acc.append(float((c.predict(Xtr_z[te]) == ytr[te]).mean()))

    # 7-way condition classifier (how far can 8 features go?)
    ytr7 = np.array([c for (_t, c, _s) in train_pairs])
    cond_classes = np.unique(ytr7)
    ytr7_idx = np.searchsorted(cond_classes, ytr7)
    clf7 = SoftmaxRegression(len(cond_classes), 1e-3).fit(Xtr_z, ytr7_idx)
    pred7 = cond_classes[clf7.predict(Xev)]
    acc7 = float((pred7 == yev_true_cond).mean())
    per_cond_acc7 = {
        cond: float((pred7[yev_true_cond == cond] == cond).mean())
        for cond in CONDITIONS
    }

    # severity ridge regressor -> blind distortion index
    sev_model = RidgeRegression(lam=1.0).fit(Xtr_z, np.array(train_sev, float))
    sev_pred = sev_model.predict(Xev)
    rho_sev, p_sev = spearman_with_p(sev_pred, yev_sev)
    sev_mae = float(np.abs(sev_pred - yev_sev).mean())

    # feature importance (standardised |weights|, averaged over classes)
    Wabs = np.abs(clf.W[:-1]).mean(axis=1)
    feat_imp = {
        f: float(w) for f, w in sorted(
            zip(FAST_FEATURES, Wabs), key=lambda kv: -kv[1]
        )
    }

    # latency benchmark (feature extraction + linear inference, single core)
    lat_x = []
    keys = rng.choice(sorted(fast.keys()), size=min(400, len(fast)), replace=False)
    Wbuf = clf.W.copy()
    for k in keys:
        track, cond, sid = k
        x = load_audio(cond_path(track, cond, sid))
        if x is None:
            continue
        t0 = time.perf_counter()
        v = fast_features(x)  # type: ignore[arg-type]
        z = (v - mu_f) / sd_f
        logits = np.append(z, 1.0) @ Wbuf
        _ = np.argmax(logits)
        lat_x.append((time.perf_counter() - t0) * 1e3)
    lat_x = np.array(lat_x)

    print(f"    held-out 3-regime accuracy: {acc*100:.1f}%  "
          f"(CV on train pool: {np.mean(cv_acc)*100:.1f}%)  "
          f"7-way condition acc: {acc7*100:.1f}%")
    print(f"    severity index Spearman={rho_sev:.3f} (p={p_sev:.2g}), MAE={sev_mae:.2f}")
    print(f"    latency: p50={np.percentile(lat_x,50):.3f} ms, "
          f"p95={np.percentile(lat_x,95):.3f} ms (n={len(lat_x)})")

    blind_out = {
        "features": FAST_FEATURES,
        "regimes": REGIMES,
        "regime_map": REGIME_MAP,
        "n_train_clips": len(train_pairs),
        "n_eval_clips": len(eval_pairs),
        "train_pool_sizes": {t: len(train_pool[t]) for t in train_pool},
        "heldout_regime_accuracy": acc,
        "confusion_matrix": conf.tolist(),
        "confusion_labels": REGIMES,
        "per_condition_regime_accuracy": per_cond_acc,
        "per_regime_recall": per_regime_recall,
        "cv_accuracy_on_train_pool": cv_acc,
        "seven_way_condition_accuracy": acc7,
        "seven_way_per_condition_accuracy": per_cond_acc7,
        "feature_importance": feat_imp,
        "severity_regressor": {
            "spearman_rho": rho_sev, "p_value": p_sev, "mae": sev_mae,
            "weights": dict(zip(FAST_FEATURES, sev_model.w.round(4).tolist())),
        },
        "latency_ms": {
            "n": int(len(lat_x)),
            "mean": float(lat_x.mean()),
            "p50": float(np.percentile(lat_x, 50)),
            "p95": float(np.percentile(lat_x, 95)),
        },
    }

    # blind predictions stored for the calibration stage
    regime_pred = {(t, c, s): str(p_)
                   for (t, c, s), p_ in zip(eval_pairs, pred)}
    regime_proba = {(t, c, s): proba[i].copy()
                    for i, (t, c, s) in enumerate(eval_pairs)}
    sev_index = {(t, c, s): float(v) for (t, c, s), v in zip(eval_pairs, sev_pred)}

    # ------------------------------------------------------------------ #
    # 8. Part 2b — test-time codec-adaptive score calibration
    # ------------------------------------------------------------------ #
    print("[8] Codec-adaptive calibration (5-fold CV) ...", flush=True)
    N_FOLDS = 5

    def run_calibration(ids, get_score, get_regime, conditions, index_track,
                       op_point="far5"):
        """5-fold file-disjoint evaluation of adaptive thresholds/shifts.

        ids: list of sample ids (files); get_score(id, cond) -> (label, score)
        get_regime(id, cond) -> blind regime string (or None if unavailable)
        index_track: track key for the blind severity index of these files
        op_point: operating-point convention for every threshold method:
            "far5" -> threshold at the 95th percentile of *calibration fakes*
                      under each channel pool (security-priority protocol,
                      matches FRR@FAR5% in EXPERIMENT_REPORT.md)
            "frr5" -> threshold at the 5th percentile of *calibration reals*
                      (usability-priority protocol, matches the frozen
                      clean-FRR deployment convention of the fine-tune runs)
        Returns (results, eers, polarity_flipped):
          results[cond][method] = {frr_pct, far_pct, n_real, n_fake}
        """
        ids = sorted(ids)
        labels = {i: get_score(i, "clean")[0] for i in ids}
        real_ids = [i for i in ids if labels[i] == 1]
        fake_ids = [i for i in ids if labels[i] == 0]
        rng_ = np.random.default_rng(2026)
        rperm = rng_.permutation(real_ids)
        fperm = rng_.permutation(fake_ids)
        r_folds = np.array_split(rperm, N_FOLDS)
        f_folds = np.array_split(fperm, N_FOLDS)

        def thr_of(pool_scores):
            """Threshold for the chosen operating point (None -> fallback)."""
            if not len(pool_scores):
                return None
            arr = np.array(pool_scores, float)
            if op_point == "frr5":
                return float(np.quantile(arr, 0.05))
            return far5_threshold(arr)

        counts = {c: {m: [0, 0, 0, 0] for m in (
            "static", "blind_regime", "blind_prob_blend", "oracle_regime",
            "blind_shift_lin", "blind_shift_regime", "blind_shift_prob",
            "oracle_cond", "oracle_shift_cond")}
            for c in conditions}
        adjusted = {c: {"static": [], "blind_shift_lin": []} for c in conditions}
        flipped = False

        for fi in range(N_FOLDS):
            cal_r = [i for j, f in enumerate(r_folds) if j != fi for i in f]
            cal_f = [i for j, f in enumerate(f_folds) if j != fi for i in f]
            ev_r = list(r_folds[fi])
            ev_f = list(f_folds[fi])

            # polarity audit on the clean calibration split
            cal_real_sc = np.array([get_score(i, "clean")[1] for i in cal_r])
            cal_fake_sc = np.array([get_score(i, "clean")[1] for i in cal_f])
            if np.median(cal_real_sc) < np.median(cal_fake_sc):
                flipped = True
            sgn = -1.0 if flipped else 1.0

            def sc(i, cond):
                lab, s = get_score(i, cond)
                return lab, sgn * s

            # clean operating point
            thr_clean = thr_of([sc(i, "clean")[1] for i in
                                (cal_f if op_point == "far5" else cal_r)])

            # regime-conditional thresholds (pool the op_point class across
            # the member conditions of each regime)
            thr_regime = {}
            for reg in REGIMES:
                pool_ids = cal_f if op_point == "far5" else cal_r
                pool = [sc(i, c)[1] for i in pool_ids for c in conditions
                        if REGIME_MAP.get(c) == reg]
                thr_regime[reg] = thr_of(pool)
                if thr_regime[reg] is None:
                    thr_regime[reg] = thr_clean
            thr_cond = {}
            for c in conditions:
                pool_ids = cal_f if op_point == "far5" else cal_r
                thr_cond[c] = thr_of([sc(i, c)[1] for i in pool_ids])
                if thr_cond[c] is None:
                    thr_cond[c] = thr_clean

            # blind score-shift regressions fitted on REAL calibration files
            # drift_ic = s_clean - s_cond, predicted from blind severity index
            Xs, ys, regd = [], [], defaultdict(list)
            for i in cal_r:
                s0 = sc(i, "clean")[1]
                for c in conditions:
                    d = s0 - sc(i, c)[1]
                    idx = sev_index.get((index_track, c, i))
                    if idx is None:
                        continue
                    Xs.append([idx])
                    ys.append(d)
                    regd[REGIME_MAP.get(c, "clean/high-bitrate")].append(d)
            shift_model, sd_x = None, 1.0
            if len(Xs) >= 10:
                Xs_arr = np.array(Xs)
                sd_x = Xs_arr.std()
                if sd_x < 1e-9:
                    sd_x = 1.0
                shift_model = RidgeRegression(lam=1.0).fit(Xs_arr / sd_x, np.array(ys))
            mean_drift_regime = {r: float(np.mean(v)) if v else 0.0
                                 for r, v in regd.items()}
            mean_drift_cond = {
                c: float(np.mean([sc(i, "clean")[1] - sc(i, c)[1] for i in cal_r]))
                for c in conditions
            }

            # ---- evaluation on the held-out fold ----
            for c in conditions:
                for i in ev_r:
                    lab, s = sc(i, c)
                    reg = get_regime(i, c)
                    pv = regime_proba.get((index_track, c, i))
                    accept = {}
                    accept["static"] = s > thr_clean
                    accept["oracle_regime"] = s > thr_regime[REGIME_MAP[c]]
                    accept["oracle_cond"] = s > thr_cond[c]
                    accept["blind_regime"] = (
                        s > thr_regime[reg] if reg is not None else s > thr_clean
                    )
                    if pv is not None:
                        # posterior-weighted threshold blend
                        thr_blend = float(
                            sum(pv[k] * thr_regime[r] for k, r in enumerate(REGIMES))
                        )
                        # posterior-weighted regime drift shift
                        s_shp = s + float(
                            sum(pv[k] * mean_drift_regime.get(r, 0.0)
                                for k, r in enumerate(REGIMES))
                        )
                    else:
                        thr_blend, s_shp = thr_clean, s
                    accept["blind_prob_blend"] = s > thr_blend
                    accept["blind_shift_prob"] = s_shp > thr_clean
                    if reg is not None and reg in mean_drift_regime:
                        s_shr = s + mean_drift_regime[reg]
                    else:
                        s_shr = s
                    accept["blind_shift_regime"] = s_shr > thr_clean
                    if shift_model is not None:
                        idx = sev_index.get((index_track, c, i))
                        if idx is not None:
                            s_shl = s + float(
                                shift_model.predict(np.array([[idx]]) / sd_x)[0])
                        else:
                            s_shl = s
                    else:
                        s_shl = s
                    accept["blind_shift_lin"] = s_shl > thr_clean
                    accept["oracle_shift_cond"] = (
                        s + mean_drift_cond[c] > thr_clean
                    )
                    for m, a in accept.items():
                        counts[c][m][0] += int(not a)
                        counts[c][m][1] += 1
                    adjusted[c]["static"].append((s, 1))
                    adjusted[c]["blind_shift_lin"].append((s_shl, 1))
                for i in ev_f:
                    lab, s = sc(i, c)
                    reg = get_regime(i, c)
                    pv = regime_proba.get((index_track, c, i))
                    accept = {}
                    accept["static"] = s > thr_clean
                    accept["oracle_regime"] = s > thr_regime[REGIME_MAP[c]]
                    accept["oracle_cond"] = s > thr_cond[c]
                    accept["blind_regime"] = (
                        s > thr_regime[reg] if reg is not None else s > thr_clean
                    )
                    if pv is not None:
                        thr_blend = float(
                            sum(pv[k] * thr_regime[r] for k, r in enumerate(REGIMES))
                        )
                        s_shp = s + float(
                            sum(pv[k] * mean_drift_regime.get(r, 0.0)
                                for k, r in enumerate(REGIMES))
                        )
                    else:
                        thr_blend, s_shp = thr_clean, s
                    accept["blind_prob_blend"] = s > thr_blend
                    accept["blind_shift_prob"] = s_shp > thr_clean
                    s_shr = s + mean_drift_regime.get(reg, 0.0) if reg else s
                    accept["blind_shift_regime"] = s_shr > thr_clean
                    if shift_model is not None:
                        idx = sev_index.get((index_track, c, i))
                        s_shl = (
                            s + float(shift_model.predict(
                                np.array([[idx]]) / sd_x)[0])
                            if idx is not None else s
                        )
                    else:
                        s_shl = s
                    accept["blind_shift_lin"] = s_shl > thr_clean
                    accept["oracle_shift_cond"] = (
                        s + mean_drift_cond[c] > thr_clean
                    )
                    for m, a in accept.items():
                        counts[c][m][2] += int(a)
                        counts[c][m][3] += 1
                    adjusted[c]["static"].append((s, 0))
                    adjusted[c]["blind_shift_lin"].append((s_shl, 0))

        res = {}
        for c in conditions:
            res[c] = {}
            for m, (nr, tr, nf, tf) in counts[c].items():
                frr = 100.0 * nr / tr if tr else float("nan")
                far = 100.0 * nf / tf if tf else float("nan")
                res[c][m] = {"frr_pct": frr, "far_pct": far,
                             "n_real": tr, "n_fake": tf}
        # EER with and without blind linear shift
        eers = {}
        for c in conditions:
            eers[c] = {}
            for m in ("static", "blind_shift_lin"):
                scs = np.array([a for a, _ in adjusted[c][m]])
                lbs = np.array([b for _, b in adjusted[c][m]])
                eers[c][m] = eer_from_scores(scs, lbs)
        return res, eers, flipped

    calib_results = {}
    calib_rows = []

    for track in ("urdu", "hindi"):
        bench = sorted(bench_ids[track])
        for model in models:
            if model == "VoiceGuard-AASIST":
                continue  # degenerate checkpoint (near-constant scores)
            if (track, model, "clean") not in S:
                continue
            ids = [i for i in bench if i in S[(track, model, "clean")]]
            if len(ids) < 40:
                continue

            def get_score(i, cond, _t=track, _m=model):
                lab, _g, s = S[(_t, _m, cond)][i]
                return lab, s

            def get_regime(i, cond, _t=track):
                return regime_pred.get((_t, cond, i))

            for op in ("far5", "frr5"):
                res, eers, flipped = run_calibration(
                    ids, get_score, get_regime, CONDITIONS, track, op_point=op)
                if f"{track}/{model}" not in calib_results:
                    calib_results[f"{track}/{model}"] = {}
                calib_results[f"{track}/{model}"][op] = {
                    "polarity_flipped": flipped,
                    "frr_far": res,
                    "eer": eers,
                }
                if op == "far5":
                    calib_results[f"{track}/{model}"]["eer"] = eers
                for cond in CONDITIONS:
                    for m, v in res[cond].items():
                        calib_rows.append({
                            "section": "adaptive_calibration",
                            "track": track, "model": model, "condition": cond,
                            "op_point": op, "method": m,
                            "frr_pct": v["frr_pct"], "far_pct": v["far_pct"],
                            "n_real": v["n_real"], "n_fake": v["n_fake"],
                            "polarity_flipped": flipped,
                        })
                for m in ("static", "blind_shift_lin"):
                    for cond in CONDITIONS:
                        calib_rows.append({
                            "section": "eer_score_shift",
                            "track": track, "model": model, "condition": cond,
                            "method": m, "eer_pct": eers[cond][m],
                            "polarity_flipped": flipped,
                        })
                msg = f"    {track:5s} {model:26s} [{op}]"
                for cond in FOCUS_CONDITIONS:
                    st = res[cond]["static"]
                    bl = res[cond]["blind_prob_blend"]
                    sh = res[cond]["blind_shift_prob"]
                    msg += (f" | {cond.replace('telephony-opus16k', 'tel')}: "
                            f"FRR {st['frr_pct']:.0f}"
                            f"->{bl['frr_pct']:.0f}(bl)/{sh['frr_pct']:.0f}(sh)"
                            f" FAR {st['far_pct']:.0f}"
                            f"->{bl['far_pct']:.0f}/{sh['far_pct']:.0f}")
                print(msg)

    # ---- finetune variants on FTTest (Urdu, held-out speakers) ----
    ft_conds = sorted({c for (_v, c) in FT.keys()})
    for variant in ("A", "B", "C"):
        if (variant, "clean") not in FT:
            continue

        def get_score(i, cond, _v=variant):
            lab, s = FT[(_v, cond)][i]
            return lab, s

        def get_regime(i, cond):
            return regime_pred.get(("urdu", cond, i))

        for op in ("far5", "frr5"):
            res, eers, flipped = run_calibration(
                sorted(ft_ids), get_score, get_regime, ft_conds, "urdu",
                op_point=op)
            if f"FTTest/{variant}" not in calib_results:
                calib_results[f"FTTest/{variant}"] = {}
            calib_results[f"FTTest/{variant}"][op] = {
                "polarity_flipped": flipped, "frr_far": res, "eer": eers,
            }
            for cond in ft_conds:
                for m, v in res[cond].items():
                    calib_rows.append({
                        "section": "finetune_adaptive",
                        "track": "urdu-FTTest", "model": f"FT-{variant}",
                        "condition": cond, "op_point": op, "method": m,
                        "frr_pct": v["frr_pct"], "far_pct": v["far_pct"],
                        "n_real": v["n_real"], "n_fake": v["n_fake"],
                        "polarity_flipped": flipped,
                    })
            print(f"    FTTest FT-{variant} [{op}]: " + " | ".join(
                f"{c}: FRR {res[c]['static']['frr_pct']:.0f}"
                f"->{res[c]['blind_prob_blend']['frr_pct']:.0f}"
                f"/{res[c]['blind_shift_prob']['frr_pct']:.0f}"
                f" FAR {res[c]['static']['far_pct']:.0f}"
                f"->{res[c]['blind_prob_blend']['far_pct']:.0f}"
                f"/{res[c]['blind_shift_prob']['far_pct']:.0f}"
                for c in ft_conds if c != "clean"))

    # ------------------------------------------------------------------ #
    # 9. Save outputs
    # ------------------------------------------------------------------ #
    print("\n[9] Writing outputs ...", flush=True)

    # ---- JSON ----
    out = {
        "experiment": "Codec forensics: asymmetric real-voice drift physics + "
                      "blind channel estimation + codec-adaptive calibration",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "sample_rate": SR,
            "clip_len_samples": CLIP_LEN,
            "conditions": CONDITIONS,
            "bands": {n: [lo, hi] for n, lo, hi in BANDS},
            "stft": {"n_fft": DET_NFFT, "hop": DET_HOP},
            "regime_map": REGIME_MAP,
            "severity_ordinal": SEVERITY,
            "n_fast_clips": n_fast,
            "n_detailed_clips": n_det,
            "n_benchmark": {t: len(bench_ids[t]) for t in bench_ids},
            "n_fttest": len(ft_ids),
            "n_folds_adaptive": N_FOLDS,
            "operating_points": {
                "far5": "threshold = 95th percentile of calibration FAKE scores "
                        "under each channel pool (security-priority; matches "
                        "FRR@FAR5% in EXPERIMENT_REPORT.md)",
                "frr5": "threshold = 5th percentile of calibration REAL scores "
                        "(usability-priority; matches the frozen clean-FRR "
                        "deployment convention of the fine-tune runs)",
            },
            "protocol": "5-fold file-disjoint CV, polarity-audited on the "
                       "clean calibration split",
        },
        "group_stats": group_rows,
        "hypothesis_tests": test_rows,
        "manifold_margin": margin_out,
        "drift_correlation": drift_rows,
        "margin_drift_correlation": margin_drift_rows,
        "blind_estimator": blind_out,
        "adaptive_calibration": calib_results,
    }

    # per-clip detail (compact) for reproducibility
    det_compact = {}
    for (t, c, s), d in det.items():
        det_compact[f"{t}|{c}|{s}"] = {k: round(v, 5) for k, v in d.items()}
    dmg_compact = {}
    for (t, c, s), d in dmg.items():
        dmg_compact[f"{t}|{c}|{s}"] = {k: round(v, 4) for k, v in d.items()}
    out["per_clip_features"] = det_compact
    out["per_clip_damage"] = dmg_compact

    with open(PROJECT_ROOT / "results_codec_forensics.json", "w") as f:
        json.dump(out, f, indent=1)

    # ---- CSV (single pass: every section in one table) ----
    csv_path = PROJECT_ROOT / "results_codec_forensics.csv"
    margin_csv_rows = []
    for track in ("urdu", "hindi"):
        for r in margin_out[track]["rows"]:
            margin_csv_rows.append({"section": "manifold_margin", "track": track, **r})
    blind_csv_rows = [
        {"section": "blind_estimator", "metric": "heldout_regime_accuracy",
         "value": blind_out["heldout_regime_accuracy"]},
        {"section": "blind_estimator", "metric": "cv_accuracy_on_train_pool",
         "value": float(np.mean(cv_acc))},
    ]
    for cond, a in blind_out["per_condition_regime_accuracy"].items():
        blind_csv_rows.append({"section": "blind_estimator",
                               "metric": "regime_accuracy", "condition": cond,
                               "value": a})
    for i, reg in enumerate(REGIMES):
        for j, preg in enumerate(REGIMES):
            blind_csv_rows.append({"section": "blind_estimator",
                                   "metric": "confusion", "regime": reg,
                                   "detail": preg,
                                   "value": int(blind_out["confusion_matrix"][i][j])})
    blind_csv_rows.append({"section": "blind_estimator",
                           "metric": "seven_way_condition_accuracy",
                           "value": blind_out["seven_way_condition_accuracy"]})
    for cond, a in blind_out["seven_way_per_condition_accuracy"].items():
        blind_csv_rows.append({"section": "blind_estimator",
                                "metric": "seven_way_accuracy", "condition": cond,
                                "value": a})
    blind_csv_rows += [
        {"section": "blind_estimator", "metric": "severity_spearman",
         "value": rho_sev},
        {"section": "blind_estimator", "metric": "severity_mae", "value": sev_mae},
        {"section": "blind_estimator", "metric": "latency_p50_ms",
         "value": blind_out["latency_ms"]["p50"]},
        {"section": "blind_estimator", "metric": "latency_p95_ms",
         "value": blind_out["latency_ms"]["p95"]},
    ]

    rows_all = (group_rows + test_rows + drift_rows + margin_drift_rows
                + calib_rows + margin_csv_rows + blind_csv_rows)
    fieldnames = []
    for r in rows_all:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows_all:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"    wrote results_codec_forensics.json")
    print(f"    wrote results_codec_forensics.csv  ({len(rows_all)} rows)")
    print(f"\nDone in {time.time()-t_start:.1f}s total.")


if __name__ == "__main__":
    main()
