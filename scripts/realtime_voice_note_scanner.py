#!/usr/bin/env python
"""Real-time voice-note deepfake scanner: CLI + live end-to-end demo suite.

Single-file mode
----------------
Scan any incoming WhatsApp / Telegram voice note (.wav / .ogg / .m4a / ...) on
device (default: CPU, single thread - a budget smartphone core):

    uv run python scripts/realtime_voice_note_scanner.py --input note.ogg
    uv run python scripts/realtime_voice_note_scanner.py --input note.wav \
        --simulate-condition opus-12k
    uv run python scripts/realtime_voice_note_scanner.py --input note.m4a --json

Prints a rich terminal alert card (green / yellow / red) with per-window
bonafide scores, CPU latency, Real-Time Factor and the blind channel-regime
diagnosis.  ``--json`` emits machine-readable output for a mobile app.

Demo-suite mode
---------------
    uv run python scripts/realtime_voice_note_scanner.py --demo-suite --device cpu

Runs a live end-to-end verification across real & fake Urdu (CSALT, held-out
speakers 11-15) and Hindi (IndicVoices vs IndicSynth) voice notes under four
channel conditions (clean, opus-12k, multihop-2x, telephony-opus16k):

  * CPU single-thread per-window latency (ms) and Real-Time Factor (RTF)
  * blind spectral channel diagnostics (< 0.5 ms) vs the true condition
  * warning accuracy (green for real voices, red for deepfakes), WITH the
    channel-aware threshold adaptation and WITHOUT it (static-threshold
    ablation - quantifies the FRR protection the adaptation buys)
  * a composite partial-spoof voice note (real speaker, then spliced
    synthetic segment) that must trigger the red partial-spoof alert

Results are saved to ``results_scanner_demo.json`` (project root).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aasist.ondevice_scanner import (  # noqa: E402
    ChannelRegime,
    DEFAULT_CHANNEL_OFFSETS,
    ScanResult,
    Verdict,
    load_audio_16k_mono,
    plan_windows,
)
from aasist.transcoder import CONDITION_SPECS  # noqa: E402

CACHE_ROOT = PROJECT_ROOT / "data_cache"
DEMO_CONDITIONS = ["clean", "opus-12k", "multihop-2x", "telephony-opus16k"]
ALL_CONDITIONS = ["clean"] + sorted(CONDITION_SPECS)
DEFAULT_OUTPUT = PROJECT_ROOT / "results_scanner_demo.json"

# ANSI helpers ---------------------------------------------------------------
_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    if not _USE_COLOR:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def bold(t: str) -> str:
    return _c("1", t)


def dim(t: str) -> str:
    return _c("2", t)


def colored(color: str, t: str) -> str:
    return _c({"green": "32", "yellow": "33", "red": "31", "cyan": "36",
               "magenta": "35"}[color], t)


def verdict_colored(verdict: Verdict) -> str:
    return colored(verdict.color, f"{verdict.emoji} {verdict.headline}")


def rule(color: str = "cyan") -> str:
    return colored(color, "\u2500" * 66)


# ---------------------------------------------------------------------------
# Terminal alert card
# ---------------------------------------------------------------------------
def render_alert_card(res: ScanResult) -> str:
    v = res.verdict_enum
    lines: List[str] = []
    lines.append(rule(v.color))
    lines.append(f"  {verdict_colored(v)}")
    if v is Verdict.SUSPICIOUS_COMPRESSED_VOICE:
        lines.append(colored("yellow",
                             "  Compression pushed this voice near the decision "
                             "boundary. Listen carefully before trusting it."))
    elif v is Verdict.DEEPFAKE_SPOOF_ALERT:
        lines.append(colored("red",
                             "  Synthetic speech (TTS / voice conversion) detected. "
                             "Do NOT trust this voice note."))
    lines.append(rule(v.color))
    lines.append(f"  {'file':<11}: {Path(res.source).name}")
    if res.simulated_condition:
        lines.append(f"  {'':<11} {dim('(simulated channel: ' + res.simulated_condition + ')')}")
    n_win = len(res.windows)
    dur = f"{res.duration_s:.2f} s"
    if res.duration_s * 16000 < 64600:
        dur += dim("  (shorter than one 4.04 s window - single-pass analysis)")
    lines.append(f"  {'duration':<11}: {dur}  ({n_win} analysis window"
                 f"{'s' if n_win != 1 else ''})")
    ch = res.channel
    lines.append(f"  {'channel':<11}: {bold(str(ch.regime))}"
                 f"  {dim('(confidence %.2f)' % ch.confidence)}")
    lines.append(f"  {'':<11} {dim(ch.note)}")
    lines.append(f"  {'':<11} high-band(3.4-8k) {ch.high_band_ratio:.4f}"
                 f" | low(<300Hz) {ch.low_band_ratio:.4f}"
                 f" | flatness {ch.spectral_flatness:.4f}"
                 f" {dim('[diag %.2f ms]' % ch.latency_ms)}")
    lines.append(
        f"  {'score':<11}: {res.aggregate_score:+.2f}"
        f"   {dim('threshold %+0.2f = base %+0.2f + channel %+0.2f' %
                (res.effective_threshold, res.base_threshold, res.channel_offset))}"
    )
    lines.append(f"  {'reason':<11}: {res.verdict_reason}")
    if n_win:
        lines.append(f"  {'windows':<11}:")
        lines.append(f"  {'':<11} {dim('#   time             score      ms      class')}")
        for w in res.windows:
            wcol = {"spoof": "red", "boundary": "yellow", "genuine": "green"}[
                w.window_class
            ]
            lines.append(
                f"  {'':<11} {w.index:<3d} {w.start_s:5.2f}-{w.end_s:5.2f}s"
                f"  {w.bonafide_score:+7.2f}  {w.latency_ms:6.1f}   "
                f"{colored(wcol, w.window_class.upper())}"
            )
    lines.append(
        f"  {'speed':<11}: median {res.per_window_ms_median:.1f} ms/window"
        f" | p95 {res.per_window_ms_p95:.1f} ms"
        f" | RTF {res.realtime_factor:.3f}"
        f" {dim('(%.0fx faster than realtime)' % (1.0 / max(res.realtime_factor, 1e-6)))}"
    )
    mi = res.model_info
    lines.append(
        f"  {'model':<11}: {mi['model_type']}"
        + (f" | {mi['params']:,} params" if "params" in mi else "")
        + f" | {mi['backend']}"
        + (f" | fp16" if mi.get("fp16") else "")
        + f" | {mi['device']}, {mi['threads']} thread(s)"
    )
    lines.append(f"  {'':<11} {dim(mi['weights'])}")
    lines.append(rule(v.color))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo suite
# ---------------------------------------------------------------------------
def _spread(n_total: int, n_pick: int) -> List[int]:
    """Deterministic evenly-spread indices (speaker variety in the demo)."""
    if n_pick >= n_total:
        return list(range(n_total))
    idx = np.linspace(0, n_total - 1, n_pick).round().astype(int)
    out, seen = [], set()
    for i in idx:
        if int(i) not in seen:
            seen.add(int(i))
            out.append(int(i))
    return out


def _demo_samples(track: str, label: int, n: int) -> List[Path]:
    """Pick demo clips from the benchmark cache.

    Urdu uses the fine-tuning *held-out* speakers (FTTest_*, speakers 11-15);
    Hindi clips were never seen by the Urdu fine-tune at all.
    """
    d = CACHE_ROOT / "clean" / track
    if track == "urdu":
        pattern = "FTTest_Bonafide_*.wav" if label == 1 else "FTTest_Spoofed_*.wav"
    else:
        pattern = "IndicVoices_*.wav" if label == 1 else "IndicSynth_*.wav"
    files = sorted(d.glob(pattern))
    idx = _spread(len(files), n)
    return [files[i] for i in idx]


def _condition_path(track: str, condition: str, clean_path: Path) -> Path:
    """Cached condition WAV (transcoded on the fly and cached on first use)."""
    if condition == "clean":
        return clean_path
    p = CACHE_ROOT / "cond" / track / condition / clean_path.name
    if not p.exists():
        from aasist.transcoder import transcode_condition

        p.parent.mkdir(parents=True, exist_ok=True)
        transcode_condition(clean_path, condition, output_path=p)
    return p


def scan_demo_suite(
    scanner,
    conditions: Sequence[str],
    n_per_class: int,
    output_path: Path,
    run_static_ablation: bool = True,
) -> Dict[str, Any]:
    from aasist.ondevice_scanner import OnDeviceScanner

    print(bold("Live end-to-end demo: on-device voice-note scanning"))
    print(f"  model   : {scanner.model_info['model_type']} | "
          f"{scanner.model_info.get('params', '?'):,} params | "
          f"backend {scanner.model_info['backend']} | "
          f"{scanner.model_info['device']} x{scanner.model_info['threads']} thread(s)")
    print(f"  weights : {scanner.model_info['weights']}")
    print(f"  samples : {n_per_class} real + {n_per_class} fake per track, "
          f"conditions {', '.join(conditions)}")
    print(f"  Urdu clips are the fine-tune held-out speakers (11-15); "
          f"Hindi clips are entirely unseen.\n")

    adaptive_offsets = dict(scanner.channel_offsets)
    static_offsets = {k: 0.0 for k in adaptive_offsets}

    scans: List[Dict[str, Any]] = []
    composites: List[Dict[str, Any]] = []

    def one_pass(offsets: Dict[str, float], tag: str) -> List[Dict[str, Any]]:
        scanner.channel_offsets = dict(offsets)
        records: List[Dict[str, Any]] = []
        for track in ("urdu", "hindi"):
            for label, label_name in ((1, "REAL "), (0, "FAKE ")):
                samples = _demo_samples(track, label, n_per_class)
                for cond in conditions:
                    for clean_path in samples:
                        t0 = time.perf_counter()
                        cpath = _condition_path(track, cond, clean_path)
                        res = scanner.scan_file(cpath)
                        reg_str = (
                            res.channel.regime.value
                            if hasattr(res.channel.regime, "value")
                            else str(res.channel.regime)
                        )
                        rec = {
                            "tag": tag,
                            "track": track,
                            "label": label,
                            "sample": clean_path.name,
                            "condition": cond,
                            "verdict": res.verdict.value if hasattr(res.verdict, "value") else str(res.verdict),
                            "verdict_level": res.verdict_enum.color,
                            "aggregate_score": round(res.aggregate_score, 3),
                            "channel_regime": reg_str,
                            "window_ms_median": round(res.per_window_ms_median, 2),
                            "diag_ms": round(res.channel.latency_ms, 3),
                            "rtf": round(res.realtime_factor, 5),
                            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                            "full": res.to_dict(),
                        }
                        records.append(rec)
                        sym = {"green": "\u2705", "yellow": "\u26a0\ufe0f ",
                               "red": "\U0001F6A8"}[res.verdict_enum.color]
                        print(f"  [{tag:>7}] {track:5s}/{cond:<17s} "
                              f"{label_name} {clean_path.name[:44]:<44s} "
                              f"{sym} {res.verdict:<26s} "
                              f"score {res.aggregate_score:+7.2f}  "
                              f"{res.per_window_ms_median:5.1f} ms  "
                              f"RTF {res.realtime_factor:.3f}")
        return records

    t_start = time.perf_counter()
    scans.extend(one_pass(adaptive_offsets, "adaptive"))
    if run_static_ablation:
        print(dim("\n  static-threshold ablation (channel offsets disabled) ..."))
        scans.extend(one_pass(static_offsets, "static"))
    scanner.channel_offsets = adaptive_offsets

    # -- composite partial-spoof voice notes -------------------------------
    print(dim("\n  composite partial-spoof voice notes (real speaker, then a "
              "spliced synthetic segment) ..."))
    for track in ("urdu", "hindi"):
        real = _demo_samples(track, 1, 1)[0]
        fake = _demo_samples(track, 0, 1)[0]
        x_r, _ = load_audio_16k_mono(real)
        x_f, _ = load_audio_16k_mono(fake)
        composite = np.concatenate([x_r, x_f]).astype(np.float32)
        with tempfile.NamedTemporaryFile(
            suffix=".wav", prefix=f"composite_{track}_", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        import soundfile as sf

        sf.write(str(tmp_path), composite, 16000)
        try:
            from aasist.transcoder import transcode_condition

            cpath = transcode_condition(tmp_path, "opus-12k")
            res = scanner.scan_file(cpath)
        finally:
            tmp_path.unlink(missing_ok=True)
            Path(cpath).unlink(missing_ok=True)
        composites.append(
            {
                "track": track,
                "real_part": real.name,
                "fake_part": fake.name,
                "condition": "opus-12k",
                "expected": str(Verdict.DEEPFAKE_SPOOF_ALERT),
                "result": res.to_dict(),
            }
        )
        sym = {"green": "\u2705", "yellow": "\u26a0\ufe0f ",
               "red": "\U0001F6A8"}[res.verdict_enum.color]
        print(f"  [{track:5s}] {real.name[:28]} + {fake.name[:28]:<28s} {sym} "
              f"{res.verdict:<26s} ({res.spoof_window_fraction:.0%} spoof windows)")

    wall_s = time.perf_counter() - t_start

    # -- aggregate metrics ---------------------------------------------------
    def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
        by: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for rec in records:
            key = (rec["track"], rec["condition"])
            b = by.setdefault(
                key,
                {"real": {"green": 0, "yellow": 0, "red": 0},
                 "fake": {"green": 0, "yellow": 0, "red": 0}},
            )
            bucket = b["real"] if rec["label"] == 1 else b["fake"]
            bucket[rec["verdict_level"]] += 1
        summary = {}
        for (track, cond), b in sorted(by.items()):
            n_r = sum(b["real"].values())
            n_f = sum(b["fake"].values())
            correct = b["real"]["green"] + b["fake"]["red"]
            total = n_r + n_f
            summary[f"{track}/{cond}"] = {
                **b,
                "real_total": n_r,
                "fake_total": n_f,
                "warning_accuracy_pct": round(100.0 * correct / total, 1),
                "real_false_alarm_pct": round(100.0 * b["real"]["red"] / n_r, 1)
                if n_r else 0.0,
                "fake_miss_pct": round(100.0 * b["fake"]["green"] / n_f, 1)
                if n_f else 0.0,
            }
        # overall latency stats across all scans
        wms = np.array([r["window_ms_median"] for r in records])
        dms = np.array([r["diag_ms"] for r in records])
        rtfs = np.array([r["rtf"] for r in records])
        accs = [v["warning_accuracy_pct"] for v in summary.values()]
        return {
            "per_track_condition": summary,
            "warning_accuracy_pct_mean": round(float(np.mean(accs)), 1),
            "per_window_ms": {
                "mean": round(float(wms.mean()), 2),
                "median": round(float(np.median(wms)), 2),
                "p95": round(float(np.percentile(wms, 95)), 2),
                "max": round(float(wms.max()), 2),
            },
            "channel_diagnostics_ms": {
                "mean": round(float(dms.mean()), 3),
                "p95": round(float(np.percentile(dms, 95)), 3),
                "max": round(float(dms.max()), 3),
            },
            "realtime_factor": {
                "mean": round(float(rtfs.mean()), 4),
                "median": round(float(np.median(rtfs)), 4),
                "max": round(float(rtfs.max()), 4),
            },
            "n_scans": len(records),
        }

    adaptive = aggregate([r for r in scans if r["tag"] == "adaptive"])
    static = aggregate([r for r in scans if r["tag"] == "static"]) \
        if run_static_ablation else None

    # channel-regime diagnosis accuracy vs the true condition
    regime_truth = []
    for rec in [r for r in scans if r["tag"] == "adaptive"]:
        truth = (
            "WIDEBAND_CLEAN" if rec["condition"] == "clean"
            else "NARROWBAND_TELEPHONY" if rec["condition"] == "telephony-opus16k"
            else "MESSAGING_COMPRESSED_OPUS_AAC"
        )
        regime_truth.append(rec["channel_regime"] == truth)
    channel_regime_accuracy_pct = round(
        100.0 * float(np.mean(regime_truth)), 1
    ) if regime_truth else None

    # -- verification checks -------------------------------------------------
    checks = []

    def check(name: str, measured: Any, target: Any, ok: bool, unit: str = ""):
        checks.append(
            {"name": name, "measured": measured, "target": target,
             "unit": unit, "pass": bool(ok)}
        )

    check("channel diagnostics p95 < 1.0 ms",
          adaptive["channel_diagnostics_ms"]["p95"], 1.0,
          adaptive["channel_diagnostics_ms"]["p95"] < 1.0, "ms")
    check("CPU per-window latency p95 < 750 ms (realtime 4.04s window)",
          adaptive["per_window_ms"]["p95"], 750.0,
          adaptive["per_window_ms"]["p95"] < 750.0, "ms")
    check("realtime factor median < 1.0 (realtime capable)",
          adaptive["realtime_factor"]["median"], 1.0,
          adaptive["realtime_factor"]["median"] < 1.0, "x")
    check("channel regime diagnosis >= 60% correct",
          channel_regime_accuracy_pct, 60.0,
          (channel_regime_accuracy_pct or 0.0) >= 60.0, "%")
    composite_ok = all(
        c["result"]["verdict"] in (str(Verdict.DEEPFAKE_SPOOF_ALERT), Verdict.DEEPFAKE_SPOOF_ALERT.value)
        for c in composites
    )
    check("composite partial-spoof notes trigger red alert",
          f"{sum(c['result']['verdict'] in (str(Verdict.DEEPFAKE_SPOOF_ALERT), Verdict.DEEPFAKE_SPOOF_ALERT.value) for c in composites)}"
          f"/{len(composites)} red", "all red", composite_ok, "")
    if static:
        delta = round(
            adaptive["warning_accuracy_pct_mean"]
            - static["warning_accuracy_pct_mean"], 1
        )
        check("channel-aware threshold does not reduce warning accuracy",
              f"adaptive {adaptive['warning_accuracy_pct_mean']}% vs static "
              f"{static['warning_accuracy_pct_mean']}% (delta {delta:+.1f})",
              "delta >= 0", delta >= 0, "%")

    report = {
        "experiment": "on-device realtime voice-note scanner demo suite",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scanner_config": {
            **scanner.model_info,
            "base_threshold": scanner.base_threshold,
            "yellow_margin": scanner.yellow_margin,
            "red_window_fraction": scanner.red_window_fraction,
            "channel_offsets_adaptive": adaptive_offsets,
        },
        "conditions": list(conditions),
        "samples_per_class": n_per_class,
        "note": (
            "Urdu clips = CSALT fine-tune held-out speakers 11-15; Hindi clips "
            "unseen by the Urdu fine-tune. 'adaptive' rows use channel-aware "
            "threshold offsets; 'static' rows freeze the threshold at the "
            "clean-calibrated value (deployment ablation)."
        ),
        "adaptive": adaptive,
        "static_threshold_ablation": static,
        "channel_regime_accuracy_pct": channel_regime_accuracy_pct,
        "partial_spoof_composites": composites,
        "checks": checks,
        "wall_clock_sec": round(wall_s, 1),
        "scans": scans,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    # -- summary card -------------------------------------------------------
    print("\n" + bold("Demo summary"))
    hdr = (f"  {'track/condition':<26s}"
           f"{'real G/Y/R':<14s}{'fake G/Y/R':<14s}"
           f"{'warn-acc':>9s}{'(static)':>9s}")
    print(hdr)
    print("  " + "\u2500" * (len(hdr) - 2))
    static_map = (
        static["per_track_condition"] if static else {}
    )
    for key, v in adaptive["per_track_condition"].items():
        r, fk = v["real"], v["fake"]
        sacc = static_map.get(key, {}).get("warning_accuracy_pct")
        print(f"  {key:<26s}"
              f"{r['green']}/{r['yellow']}/{r['red']:<6d}"
              f"{fk['green']}/{fk['yellow']}/{fk['red']:<6d}"
              f"{v['warning_accuracy_pct']:>8.1f}%"
              f"{(str(sacc) + '%') if sacc is not None else '':>9s}")
    print("  " + "\u2500" * (len(hdr) - 2))
    print(f"  overall warning accuracy (adaptive): "
          f"{bold(str(adaptive['warning_accuracy_pct_mean']))}%"
          + (f" | static-threshold ablation: {static['warning_accuracy_pct_mean']}%"
             if static else ""))
    print(f"  channel-regime diagnosis accuracy: "
          f"{channel_regime_accuracy_pct}%")
    print(f"  per-window latency: median {adaptive['per_window_ms']['median']} ms"
          f" | p95 {adaptive['per_window_ms']['p95']} ms (CPU, "
          f"{scanner.model_info['threads']} thread)")
    print(f"  channel diagnostics: p95 "
          f"{adaptive['channel_diagnostics_ms']['p95']} ms")
    print(f"  realtime factor: median {adaptive['realtime_factor']['median']}"
          f" | max {adaptive['realtime_factor']['max']}  "
          f"({bold('REALTIME CAPABLE') if all(c['pass'] for c in checks if 'realtime' in c['name']) else 'NOT REALTIME'})")
    print(f"  total wall clock: {wall_s:.0f} s for "
          f"{adaptive['n_scans'] + (static['n_scans'] if static else 0)} scans")

    print("\n" + bold("Verification checks"))
    for c in checks:
        mark = colored("green", "PASS") if c["pass"] else colored("red", "FAIL")
        print(f"  [{mark}] {c['name']}"
              f"{dim('  -> ' + str(c['measured']) + ' ' + c['unit'])}")
    print(f"\n  full report saved to {output_path}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="realtime_voice_note_scanner",
        description="On-device real-time deepfake scanner for WhatsApp/Telegram "
                    "voice notes (Hindi & Urdu, under messaging compression).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  uv run python scripts/realtime_voice_note_scanner.py --input note.ogg\n"
            "  uv run python scripts/realtime_voice_note_scanner.py --input note.wav \\\n"
            "       --simulate-condition multihop-2x --device cpu\n"
            "  uv run python scripts/realtime_voice_note_scanner.py --input note.m4a --json\n"
            "  uv run python scripts/realtime_voice_note_scanner.py --demo-suite --device cpu\n"
        ),
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=str, default=None,
                     help="audio file to scan (.wav/.ogg/.m4a/.mp3/...)")
    mode.add_argument("--demo-suite", action="store_true",
                     help="run the full end-to-end demo/verification suite")
    p.add_argument("--simulate-condition", type=str, default=None,
                   choices=ALL_CONDITIONS,
                   help="transcode the input through a simulated messaging "
                        "channel before scanning (opus-12k, multihop-2x, "
                        "telephony-opus16k, ...)")
    p.add_argument("--model", type=str, default="AASIST-L",
                   choices=["AASIST-L", "AASIST"],
                   help="backbone (default AASIST-L, 85K params)")
    p.add_argument("--weights", type=str, default=None,
                   help="explicit .pth weights path (default: auto-resolve "
                        "Indic-CodecKD -> indic-clean -> indic-codec -> base)")
    p.add_argument("--torchscript", type=str, default=None,
                   help="explicit TorchScript .pt model path")
    p.add_argument("--fp16", action="store_true",
                   help="run the model in half precision")
    p.add_argument("--device", type=str, default="cpu",
                   help="torch device (default cpu - the on-device scenario; "
                        "use cuda only for lab experiments)")
    p.add_argument("--threads", type=int, default=4,
                   help="torch CPU threads (default 4 = quad-core smartphone CPU)")
    p.add_argument("--base-threshold", type=float, default=1.5,
                   help="bonafide-score decision boundary (default 1.5 for Indic-CodecKD)")
    p.add_argument("--yellow-margin", type=float, default=1.0,
                   help="score margin around the threshold treated as "
                        "'near boundary' (default 1.0 logits)")
    p.add_argument("--red-window-fraction", type=float, default=0.25,
                   help="fraction of spoof windows that triggers a red "
                        "partial-spoof alert (default 0.25)")
    p.add_argument("--window", type=float, default=4.04,
                   help="analysis window in seconds (default 4.04)")
    p.add_argument("--hop", type=float, default=1.5,
                   help="window hop in seconds (default 1.5)")
    p.add_argument("--json", action="store_true",
                   help="single-file mode: print JSON instead of the card "
                        "(for mobile app integration)")
    p.add_argument("--demo-samples", type=int, default=8,
                   help="demo suite: clips per class per track (default 8)")
    p.add_argument("--demo-conditions", type=str,
                   default=",".join(DEMO_CONDITIONS),
                   help="demo suite: comma-separated conditions")
    p.add_argument("--no-static-ablation", action="store_true",
                   help="demo suite: skip the static-threshold ablation pass")
    p.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                   help="demo suite: output JSON path "
                        f"(default {DEFAULT_OUTPUT.name})")
    p.add_argument("--no-color", action="store_true",
                    help="disable ANSI colours")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    global _USE_COLOR
    args = build_arg_parser().parse_args(argv)
    if args.no_color:
        _USE_COLOR = False

    from aasist.ondevice_scanner import OnDeviceScanner

    scanner = OnDeviceScanner(
        model_type=args.model,
        weights_path=args.weights,
        torchscript_path=args.torchscript,
        device=args.device,
        fp16=args.fp16,
        threads=args.threads,
        base_threshold=args.base_threshold,
        yellow_margin=args.yellow_margin,
        red_window_fraction=args.red_window_fraction,
        window_s=args.window,
        hop_s=args.hop,
    )

    if args.demo_suite:
        conditions = [c.strip() for c in args.demo_conditions.split(",") if c.strip()]
        scan_demo_suite(
            scanner,
            conditions=conditions,
            n_per_class=args.demo_samples,
            output_path=Path(args.output),
            run_static_ablation=not args.no_static_ablation,
        )
        return 0

    res = scanner.scan_file(args.input, simulate_condition=args.simulate_condition)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(render_alert_card(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
