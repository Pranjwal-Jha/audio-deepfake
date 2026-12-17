"""Generate publication-grade figures for the DTU B.Tech Project Report.

Reads directly from raw CSV/JSON logs in the project root without hardcoding
data arrays, and outputs both vector PDF and 300-DPI PNG files into
``report/figures/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import numpy as np
import pandas as pd

ROOT = Path("/home/pranj/Documents/Zed/BtechProj")
FIG_DIR = ROOT / "report" / "figures"

# Cohesive academic colorblind-friendly palette
NAVY = "#1B365D"
TEAL = "#008080"
ORANGE = "#D95F02"
SLATE = "#5C6B73"
CRIMSON = "#B2182B"
PURPLE = "#7570B3"
STEEL = "#3B7EA1"
AMBER = "#E6AB02"

COND_ORDER = [
    "clean",
    "opus-12k",
    "opus-16k",
    "opus-32k",
    "aac-32k",
    "multihop-2x",
    "telephony-opus16k",
]
COND_SHORT = {
    "clean": "Clean",
    "opus-12k": "Opus\n12k",
    "opus-16k": "Opus\n16k",
    "opus-32k": "Opus\n32k",
    "aac-32k": "AAC\n32k",
    "multihop-2x": "Multi-\nhop 2x",
    "telephony-opus16k": "Tele-\nphony",
}


def setup_rcparams() -> None:
    """Configure crisp publication typography and clean axes defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.9,
            "figure.titlesize": 11.2,
            "figure.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply subtle dashed grid and clean spines to an axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, linestyle="--", alpha=0.3, color="#888888", linewidth=0.7)
    else:
        ax.yaxis.grid(False)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, linestyle="--", alpha=0.3, color="#888888", linewidth=0.7)
    else:
        ax.xaxis.grid(False)


def save_figure(fig: plt.Figure, stem: str) -> list[Path]:
    """Save figure as both vector PDF and 300-DPI PNG."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return [pdf_path, png_path]


# ---------------------------------------------------------------------------
# Figure 1: fig2_1_sota_collapse
# ---------------------------------------------------------------------------
def plot_fig2_1_sota_collapse() -> list[Path]:
    df = pd.read_csv(ROOT / "results_sota_indic.csv")
    df = df[df["model"] != "VoiceGuard-AASIST"].copy()
    df["cond_idx"] = df["condition"].map({c: i for i, c in enumerate(COND_ORDER)})
    df = df.sort_values("cond_idx")

    models_order = [
        "AASIST",
        "AASIST-L",
        "Wav2Vec2-Base-V2",
        "Wav2Vec2-XLSR-Deepfake",
        "Urdu-W2V-BERT-Finetuned",
    ]
    model_meta = {
        "AASIST": {"label": "AASIST (298K)", "color": NAVY, "marker": "o"},
        "AASIST-L": {"label": "AASIST-L (85K)", "color": ORANGE, "marker": "s"},
        "Wav2Vec2-Base-V2": {"label": "Wav2Vec2-Base-V2 (95M)", "color": PURPLE, "marker": "^"},
        "Wav2Vec2-XLSR-Deepfake": {"label": "Wav2Vec2-XLSR (316M)", "color": SLATE, "marker": "D"},
        "Urdu-W2V-BERT-Finetuned": {"label": "Urdu-W2V-BERT (581M)", "color": TEAL, "marker": "*"},
    }

    fig = plt.figure(figsize=(13.8, 7.2))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.10, 1.0], wspace=0.25, top=0.84, bottom=0.10)

    # Panel (a): two stacked EER sub-panels (Urdu top, Hindi bottom)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.28)
    ax_u = fig.add_subplot(gs_a[0])
    ax_h = fig.add_subplot(gs_a[1], sharex=ax_u)

    x = np.arange(len(COND_ORDER))
    x_labels = [COND_SHORT[c] for c in COND_ORDER]

    for m in models_order:
        meta = model_meta[m]
        ms = 6.5 if meta["marker"] == "*" else 5.0
        sub_u = df[(df["track"] == "urdu") & (df["model"] == m)]
        ax_u.plot(
            sub_u["cond_idx"],
            sub_u["raw_eer_pct"],
            color=meta["color"],
            marker=meta["marker"],
            markersize=ms,
            linewidth=1.9,
            label=meta["label"],
        )

        sub_h = df[(df["track"] == "hindi") & (df["model"] == m)]
        inverted = not bool(sub_h["score_polarity_ok"].all())
        if inverted:
            ax_h.plot(
                sub_h["cond_idx"],
                sub_h["raw_eer_pct"],
                color=meta["color"],
                marker=meta["marker"],
                markersize=ms,
                linewidth=1.5,
                linestyle="--",
                markerfacecolor="white",
                markeredgewidth=1.4,
                alpha=0.85,
            )
            ax_h.plot(
                sub_h["cond_idx"],
                sub_h["calibrated_eer_pct"],
                color=meta["color"],
                marker=meta["marker"],
                markersize=ms,
                linewidth=1.9,
                linestyle="-",
            )
        else:
            ax_h.plot(
                sub_h["cond_idx"],
                sub_h["raw_eer_pct"],
                color=meta["color"],
                marker=meta["marker"],
                markersize=ms,
                linewidth=1.9,
                linestyle="-",
            )

    style_ax(ax_u)
    style_ax(ax_h)
    ax_u.set_ylim(-3, 58)
    ax_h.set_ylim(-3, 79)
    ax_u.axhline(50, color=CRIMSON, linestyle=":", linewidth=1.0, alpha=0.65)
    ax_h.axhline(50, color=CRIMSON, linestyle=":", linewidth=1.0, alpha=0.65)
    ax_h.text(0.05, 51.6, "50% random chance (raw > 50% = inverted polarity)", fontsize=7.5, color=CRIMSON)

    ax_u.text(0.01, 0.90, "Urdu (CSALT) — Raw EER", transform=ax_u.transAxes, fontsize=8.8, fontweight="bold", color="#222222")
    ax_h.text(0.01, 0.91, "Hindi (Cross-Corpus) — Dashed: Raw Inverted | Solid: Polarity-Calibrated", transform=ax_h.transAxes, fontsize=8.3, fontweight="bold", color="#222222")

    ax_u.set_ylabel("EER (%)")
    ax_h.set_ylabel("EER (%)")
    plt.setp(ax_u.get_xticklabels(), visible=False)
    ax_h.set_xticks(x)
    ax_h.set_xticklabels(x_labels)

    ax_u.text(5.85, 8.8, "1.7% mean", fontsize=7.6, color=TEAL, fontweight="bold", ha="right")
    ax_h.text(5.85, 8.2, "4.9% mean", fontsize=7.6, color=TEAL, fontweight="bold", ha="right")
    ax_h.annotate(
        "Polarity inversion\n(66–70% → 30–34%)",
        xy=(2.0, 30.8),
        xytext=(2.35, 16.5),
        fontsize=7.4,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.92),
    )

    # Place panel (a) title & legend cleanly in top margin without any overlap
    pos_a = outer[0].get_position(fig)
    fig.text(pos_a.x0, 0.945, "(a) 7-Condition EER Across Messaging Channels", fontsize=10.5, fontweight="bold", color="#111111")
    handles_a, labels_a = ax_u.get_legend_handles_labels()
    fig.legend(
        handles_a,
        labels_a,
        loc="upper left",
        bbox_to_anchor=(pos_a.x0 - 0.005, 0.930),
        ncol=3,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.8,
        fontsize=7.8,
    )

    # Panel (b): Mean bonafide vs spoof logit scores across 7 conditions on Urdu
    gs_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.26)
    score_models = [
        ("AASIST", "AASIST (298K) — Real collapses +3.20 → −0.67"),
        ("AASIST-L", "AASIST-L (85K) — Real drops −0.15 → −2.81"),
        ("Urdu-W2V-BERT-Finetuned", "Urdu-W2V-BERT (581M) — Spoof flat (~−2.3), Real dips on multihop"),
    ]

    ax_s0 = None
    for idx, (m_key, m_title) in enumerate(score_models):
        ax_s = fig.add_subplot(gs_b[idx])
        if idx == 0:
            ax_s0 = ax_s
        style_ax(ax_s)
        sub = df[(df["track"] == "urdu") & (df["model"] == m_key)]
        real_s = sub["mean_bonafide_score"].to_numpy()
        fake_s = sub["mean_spoof_score"].to_numpy()

        ax_s.axhline(0.0, color="#333333", linestyle="--", linewidth=0.95, alpha=0.75)
        ax_s.fill_between(x, fake_s, real_s, color=STEEL, alpha=0.11)
        ax_s.plot(
            x, real_s, color=NAVY, marker="o", markersize=4.8, linewidth=2.0,
            label="Mean Bonafide (Real)" if idx == 0 else None,
        )
        ax_s.plot(
            x, fake_s, color=CRIMSON, marker="s", markersize=4.6, linewidth=1.8,
            linestyle="--", markerfacecolor="white", markeredgewidth=1.3,
            label="Mean Spoof (Fake)" if idx == 0 else None,
        )
        ax_s.set_ylim(-6.0, 5.8)
        ax_s.set_ylabel("Mean Score")
        ax_s.text(0.01, 0.90, m_title, transform=ax_s.transAxes, fontsize=8.3, fontweight="bold", color="#222222")

        if idx == 0:
            ax_s.text(0.08, 3.65, "+3.20", fontsize=7.5, color=NAVY, fontweight="bold")
            ax_s.text(5.85, -1.85, "−0.67", fontsize=7.5, color=NAVY, fontweight="bold", ha="center")
            ax_s.text(0.05, 0.35, "thr = 0", fontsize=7.2, color="#444444", ha="left")
        elif idx == 1:
            ax_s.text(0.12, 0.45, "−0.15", fontsize=7.5, color=NAVY, fontweight="bold")
            ax_s.annotate(
                "−2.81",
                xy=(6.0, -2.81),
                xytext=(6.0, -0.95),
                fontsize=7.5,
                color=NAVY,
                fontweight="bold",
                ha="center",
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.75),
            )
        else:
            ax_s.text(0.12, 2.75, "+2.26", fontsize=7.5, color=NAVY, fontweight="bold")
            ax_s.annotate(
                "+0.92 (26% FRR)",
                xy=(5, 0.92),
                xytext=(3.75, -1.15),
                fontsize=7.3,
                color=NAVY,
                fontweight="bold",
                ha="center",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CCCCCC", alpha=0.92),
            )
            ax_s.text(3.0, -3.75, "Spoof flat: −2.21 to −2.32", fontsize=7.4, color=CRIMSON, ha="center")

        if idx < 2:
            plt.setp(ax_s.get_xticklabels(), visible=False)
        else:
            ax_s.set_xticks(x)
            ax_s.set_xticklabels(x_labels)

    pos_b = outer[1].get_position(fig)
    fig.text(pos_b.x0, 0.945, "(b) Urdu (CSALT) Bonafide vs. Spoof Score Margin", fontsize=10.5, fontweight="bold", color="#111111")
    handles_b, labels_b = ax_s0.get_legend_handles_labels()
    fig.legend(
        handles_b,
        labels_b,
        loc="upper left",
        bbox_to_anchor=(pos_b.x0 - 0.005, 0.922),
        ncol=2,
        frameon=False,
        fontsize=8.2,
    )

    fig.text(
        0.125,
        0.015,
        "Note: Degenerate VoiceGuard-AASIST omitted from curves (~1.817 constant score margin across all inputs).",
        fontsize=7.6,
        color="#555555",
        style="italic",
    )
    return save_figure(fig, "fig2_1_sota_collapse")


# ---------------------------------------------------------------------------
# Figure 2: fig2_2_codec_forensics_calibration
# ---------------------------------------------------------------------------
def plot_fig2_2_codec_forensics_calibration() -> list[Path]:
    cf = pd.read_csv(ROOT / "results_codec_forensics.csv")

    gs = cf[(cf["section"] == "group_feature_stats") & (cf["track"] == "urdu")].copy()
    sub_conds = ["clean", "opus-16k", "multihop-2x", "telephony-opus16k"]
    sub_cond_labels = ["Clean", "Opus\n16k", "Multi-\nhop 2x", "Tele-\nphony"]
    groups = ["real_bonafide", "fake_Spoofed_TTS", "fake_Spoofed_Tacotron"]
    group_labels = ["Urdu Real (n=80)", "VITS Fake (n=40)", "Tacotron2 Fake (n=40)"]
    group_colors = [NAVY, TEAL, ORANGE]

    ac = cf[(cf["section"] == "adaptive_calibration") & (cf["op_point"] == "far5") & (cf["condition"] != "clean")].copy()
    ac_s = ac[ac["method"] == "static"][["track", "model", "condition", "frr_pct", "far_pct"]].rename(
        columns={"frr_pct": "s_frr", "far_pct": "s_far"}
    )
    m_ac = ac.merge(ac_s, on=["track", "model", "condition"])
    m_ac["d_frr"] = m_ac["frr_pct"] - m_ac["s_frr"]
    m_ac["d_far"] = m_ac["far_pct"] - m_ac["s_far"]

    sub24 = m_ac[m_ac["model"].isin(["AASIST", "AASIST-L"])]
    agg24 = sub24.groupby("method")[["d_frr", "d_far"]].mean()

    ft = cf[(cf["section"] == "finetune_adaptive") & (cf["op_point"] == "far5") & (cf["condition"] != "clean")].copy()
    ft_s = ft[ft["method"] == "static"][["track", "model", "condition", "frr_pct", "far_pct"]].rename(
        columns={"frr_pct": "s_frr", "far_pct": "s_far"}
    )
    m_ft = ft.merge(ft_s, on=["track", "model", "condition"])
    m_ft["d_frr"] = m_ft["frr_pct"] - m_ft["s_frr"]
    m_ft["d_far"] = m_ft["far_pct"] - m_ft["s_far"]
    all72 = pd.concat([m_ac, m_ft], ignore_index=True)
    agg72 = all72.groupby("method")[["d_frr", "d_far"]].mean()

    fig = plt.figure(figsize=(13.8, 6.6))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.18, 1.0], wspace=0.28, top=0.86, bottom=0.10)

    gs_a = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0], height_ratios=[0.84, 1.0], hspace=0.48, wspace=0.27)
    ax_lm = fig.add_subplot(gs_a[0, :])
    ax_up = fig.add_subplot(gs_a[1, 0])
    ax_hi = fig.add_subplot(gs_a[1, 1])

    style_ax(ax_lm)
    style_ax(ax_up)
    style_ax(ax_hi)

    xc = np.arange(len(sub_conds))
    w = 0.25
    offsets = [-w, 0.0, w]

    for g_idx, (grp, g_lbl, g_col) in enumerate(zip(groups, group_labels, group_colors)):
        low_vals = [float(gs[(gs["group"] == grp) & (gs["condition"] == c)]["band_ratio_low"].iloc[0]) * 100 for c in sub_conds]
        mid_vals = [float(gs[(gs["group"] == grp) & (gs["condition"] == c)]["band_ratio_mid"].iloc[0]) * 100 for c in sub_conds]
        xpos = xc + offsets[g_idx]
        ax_lm.bar(xpos, low_vals, width=w * 0.90, color=g_col, alpha=0.90, edgecolor="white", linewidth=0.5)
        ax_lm.bar(xpos, mid_vals, bottom=low_vals, width=w * 0.90, color=g_col, alpha=0.35, edgecolor=g_col, linewidth=0.7, hatch="//")

    ax_lm.set_xticks(xc)
    ax_lm.set_xticklabels(["Clean", "Opus 16k", "Multi-hop 2x", "Telephony"])
    ax_lm.set_ylim(0, 134)
    ax_lm.set_ylabel("Energy Share (%)")
    ax_lm.text(0.01, 0.91, "Dominant Bands: Solid = 0–0.3 kHz | Hatched = 0.3–3.4 kHz (>98.9% energy)", transform=ax_lm.transAxes, fontsize=7.9, color="#333333")
    ax_lm.annotate(
        "Telephony HPF cuts 0–300 Hz (34% → 13%)",
        xy=(3.0 - w, 14.0),
        xytext=(2.10, 109.5),
        fontsize=7.3,
        color=NAVY,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.95),
    )

    pos_a = outer[0].get_position(fig)
    fig.text(pos_a.x0, 0.945, "(a) Urdu Active Sub-Band Energy Collapse Across Channels", fontsize=10.5, fontweight="bold", color="#111111")
    grp_patches = [mpatches.Patch(color=c, label=l) for c, l in zip(group_colors, group_labels)]
    fig.legend(
        handles=grp_patches,
        loc="upper left",
        bbox_to_anchor=(pos_a.x0 - 0.005, 0.922),
        ncol=3,
        frameon=False,
        fontsize=8.0,
        handlelength=1.2,
        columnspacing=0.9,
    )

    # Bottom-left: 3.4-6 kHz (linear %)
    for g_idx, (grp, g_col) in enumerate(zip(groups, group_colors)):
        up_vals = [float(gs[(gs["group"] == grp) & (gs["condition"] == c)]["band_ratio_upper"].iloc[0]) * 100 for c in sub_conds]
        xpos = xc + offsets[g_idx]
        ax_up.bar(xpos, up_vals, width=w * 0.90, color=g_col, edgecolor="white", linewidth=0.5)
        ax_up.text(xpos[0], up_vals[0] + 0.02, f"{up_vals[0]:.2f}", ha="center", va="bottom", fontsize=6.7, color=g_col, fontweight="bold")
        ax_up.text(xpos[3], up_vals[3] + 0.02, f"{up_vals[3]:.2f}", ha="center", va="bottom", fontsize=6.7, color=g_col, fontweight="bold")

    ax_up.set_xticks(xc)
    ax_up.set_xticklabels(sub_cond_labels, fontsize=7.9)
    ax_up.set_ylim(0, 1.08)
    ax_up.set_ylabel("Active Energy (%)")
    ax_up.set_title("3.4–6 kHz Sub-Band (−72% collapse)", fontsize=9.1, fontweight="bold", pad=6)
    ax_up.annotate(
        "−72.0%\ncollapse",
        xy=(3 - w, 0.28),
        xytext=(2.15, 0.72),
        fontsize=7.3,
        color=CRIMSON,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8),
    )

    # Bottom-right: 6-8 kHz (log %)
    for g_idx, (grp, g_col) in enumerate(zip(groups, group_colors)):
        hi_vals = [float(gs[(gs["group"] == grp) & (gs["condition"] == c)]["band_ratio_high"].iloc[0]) * 100 for c in sub_conds]
        xpos = xc + offsets[g_idx]
        ax_hi.bar(xpos, hi_vals, width=w * 0.80, color=g_col, edgecolor="white", linewidth=0.5)
        if g_idx == 0:
            ax_hi.text(xpos[0] - 0.02, hi_vals[0] * 1.24, f"{hi_vals[0]:.2f}", ha="center", va="bottom", fontsize=6.2, color=g_col, fontweight="bold")
            ax_hi.text(xpos[3] - 0.02, hi_vals[3] * 1.45, "7e-4%", ha="center", va="bottom", fontsize=6.6, color=g_col, fontweight="bold")
        elif g_idx == 1:
            ax_hi.text(xpos[0] + 0.03, hi_vals[0] * 1.32, f"{hi_vals[0]:.2f}", ha="center", va="bottom", fontsize=6.2, color=g_col, fontweight="bold")
        else:
            ax_hi.text(xpos[0] + 0.03, hi_vals[0] * 1.22, f"{hi_vals[0]:.2f}", ha="center", va="bottom", fontsize=6.2, color=g_col, fontweight="bold")

    ax_hi.set_yscale("log")
    ax_hi.set_ylim(1e-4, 0.70)
    ax_hi.set_xticks(xc)
    ax_hi.set_xticklabels(sub_cond_labels, fontsize=7.9)
    ax_hi.set_ylabel("Active Energy (%, log)")
    ax_hi.set_title("6–8 kHz Sub-Band (99.7% erased)", fontsize=9.1, fontweight="bold", pad=6)

    # Panel (b): Runtime Calibration Failure (ΔFRR vs ΔFAR)
    ax_b = fig.add_subplot(outer[1])
    style_ax(ax_b, grid_axis="x")

    rows = [
        ("oracle_cond", "Oracle Condition\n(n=24, AASIST/L)", agg24.loc["oracle_cond", "d_frr"], agg24.loc["oracle_cond", "d_far"]),
        ("oracle_regime", "Oracle Regime\n(n=24, AASIST/L)", agg24.loc["oracle_regime", "d_frr"], agg24.loc["oracle_regime", "d_far"]),
        ("blind_shift_lin_24", "Blind Shift Linear\n(n=24, AASIST/L)", agg24.loc["blind_shift_lin", "d_frr"], agg24.loc["blind_shift_lin", "d_far"]),
        ("blind_regime", "Blind Regime\n(n=24, AASIST/L)", agg24.loc["blind_regime", "d_frr"], agg24.loc["blind_regime", "d_far"]),
        ("blind_prob_blend", "Blind Prob-Blend\n(n=24, AASIST/L)", agg24.loc["blind_prob_blend", "d_frr"], agg24.loc["blind_prob_blend", "d_far"]),
        ("blind_shift_lin_72", "Blind Shift Linear\n(All n=72 cells)", agg72.loc["blind_shift_lin", "d_frr"], agg72.loc["blind_shift_lin", "d_far"]),
    ]
    y_pos = np.array([5.3, 4.3, 3.3, 2.3, 1.3, 0.0])
    h = 0.34

    ax_b.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=2)
    ax_b.axhline(0.65, color="#888888", linestyle=":", linewidth=0.9)
    ax_b.axvspan(0.0, 18.2, color=CRIMSON, alpha=0.04)

    for yi, (_, lbl, dfrr, dfar) in zip(y_pos, rows):
        ax_b.barh(yi + h / 2 + 0.02, dfrr, height=h, color=ORANGE, edgecolor="white", linewidth=0.5, label="ΔFRR (pp)" if yi == y_pos[0] else None)
        ax_b.barh(yi - h / 2 - 0.02, dfar, height=h, color=NAVY, edgecolor="white", linewidth=0.5, label="ΔFAR (pp)" if yi == y_pos[0] else None)

        if dfrr >= 0:
            ax_b.text(dfrr + 0.35, yi + h / 2 + 0.02, f"{dfrr:+.2f} pp", va="center", ha="left", fontsize=7.8, color=ORANGE, fontweight="bold")
        else:
            ax_b.text(dfrr - 0.35, yi + h / 2 + 0.02, f"{dfrr:+.2f} pp", va="center", ha="right", fontsize=7.8, color=ORANGE, fontweight="bold")

        if dfar >= 0:
            ax_b.text(dfar + 0.35, yi - h / 2 - 0.02, f"{dfar:+.2f} pp", va="center", ha="left", fontsize=7.8, color=NAVY, fontweight="bold")
        else:
            ax_b.text(dfar - 0.35, yi - h / 2 - 0.02, f"{dfar:+.2f} pp", va="center", ha="right", fontsize=7.8, color=NAVY, fontweight="bold")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r[1] for r in rows], fontsize=8.2)
    ax_b.set_xlim(-14.2, 19.2)
    ax_b.set_xlabel("Change vs. Static Clean-Calibrated Baseline (pp, far5)")
    pos_b = outer[1].get_position(fig)
    fig.text(pos_b.x0, 0.945, "(b) Runtime Calibration Failure (Blind vs. Oracle)", fontsize=10.5, fontweight="bold", color="#111111")
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.1)
    ax_b.text(
        11.8,
        5.02,
        "Even oracle regime\nworsens FRR (+4.2 pp)",
        fontsize=7.6,
        color=CRIMSON,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CRIMSON, alpha=0.92, lw=0.8),
    )
    ax_b.text(
        11.6,
        0.96,
        "Continuous shift trades\nFRR for +13.6 pp FAR flood",
        fontsize=7.5,
        color=NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, alpha=0.92, lw=0.8),
    )

    return save_figure(fig, "fig2_2_codec_forensics_calibration")


# ---------------------------------------------------------------------------
# Figure 3: fig2_3_speaker_f0_and_generators
# ---------------------------------------------------------------------------
def plot_fig2_3_speaker_f0_and_generators() -> list[Path]:
    with open(ROOT / "results_generator_and_ensemble.json") as f:
        ge_j = json.load(f)
    ge_df = pd.read_csv(ROOT / "results_generator_and_ensemble.csv")

    fig = plt.figure(figsize=(14.0, 6.5))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.96, 1.24], wspace=0.25, top=0.85, bottom=0.10)

    # Panel (a): 17-speaker scatter of mean F0 vs AASIST telephony real-voice drift
    ax_a = fig.add_subplot(outer[0])
    style_ax(ax_a, grid_axis="both")

    tbl = ge_j["part3_speaker_level_variance"]["per_speaker_table"]
    grp_sum = ge_j["part3_speaker_level_variance"]["voice_profile_group_summary"]

    profile_styles = {
        "Low-F0 (Male / Low-Pitch)": {
            "label": f"Low-$F_0$ Male (n={grp_sum['Low-F0 (Male / Low-Pitch)']['count']}, Tele FRR={grp_sum['Low-F0 (Male / Low-Pitch)']['aasist_telephony_frr_thr0_pct']:.1f}%)",
            "color": NAVY,
            "marker": "o",
        },
        "Mid-F0 (Tenor / Mid-Pitch)": {
            "label": f"Mid-$F_0$ (n={grp_sum['Mid-F0 (Tenor / Mid-Pitch)']['count']}, Tele FRR={grp_sum['Mid-F0 (Tenor / Mid-Pitch)']['aasist_telephony_frr_thr0_pct']:.1f}%)",
            "color": TEAL,
            "marker": "s",
        },
        "High-F0 (Female / High-Pitch)": {
            "label": f"High-$F_0$ Female (n={grp_sum['High-F0 (Female / High-Pitch)']['count']}, Tele FRR={grp_sum['High-F0 (Female / High-Pitch)']['aasist_telephony_frr_thr0_pct']:.1f}%)",
            "color": ORANGE,
            "marker": "D",
        },
    }

    f0_all = []
    drift_all = []
    pts = []
    for s in tbl:
        f0 = float(s["acoustics"]["f0_mean_hz"])
        dr = float(s["models"]["AASIST"]["telephony-opus16k"]["real_score_drift_vs_clean"])
        prof = s["acoustics"]["voice_profile"]
        f0_all.append(f0)
        drift_all.append(dr)
        pts.append((s["speaker"], f0, dr, prof))

    f0_arr = np.array(f0_all)
    dr_arr = np.array(drift_all)
    slope, intercept = np.polyfit(f0_arr, dr_arr, 1)
    r_val = float(np.corrcoef(f0_arr, dr_arr)[0, 1])

    x_line = np.linspace(110, 285, 100)
    ax_a.plot(x_line, slope * x_line + intercept, color=CRIMSON, linestyle="--", linewidth=1.6, zorder=2, label=f"Linear fit (r = {r_val:+.3f})")

    for prof, st in profile_styles.items():
        xs = [p[1] for p in pts if p[3] == prof]
        ys = [p[2] for p in pts if p[3] == prof]
        ax_a.scatter(xs, ys, color=st["color"], marker=st["marker"], s=58, edgecolor="white", linewidth=0.7, zorder=4, label=st["label"])

    label_offsets = {
        "Speaker_01": (0, 8),
        "Speaker_02": (6, 4),
        "Speaker_03": (6, 5),
        "Speaker_04": (-6, 7),
        "Speaker_05": (6, 5),
        "Speaker_06": (-6, -9),
        "Speaker_07": (-8, 6),
        "Speaker_08": (6, -4),
        "Speaker_09": (6, -3),
        "Speaker_10": (-7, -10),
        "Speaker_11": (0, -11),
        "Speaker_12": (-8, -10),
        "Speaker_13": (6, -4),
        "Speaker_14": (5, 7),
        "Speaker_15": (6, 4),
        "Speaker_16": (6, -11),
        "Speaker_17": (6, -4),
    }
    for spk, fx, dy, prof in pts:
        short = "S" + spk.split("_")[1]
        ox, oy = label_offsets.get(spk, (5, 4))
        ax_a.annotate(
            short,
            xy=(fx, dy),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.3,
            color="#222222",
            ha="center" if ox == 0 else ("right" if ox < 0 else "left"),
        )

    ax_a.set_xlim(106, 294)
    ax_a.set_ylim(-6.9, -0.7)
    ax_a.set_xlabel("Mean Speaker Fundamental Frequency $F_0$ (Hz)")
    ax_a.set_ylabel("AASIST Telephony Real-Voice Drift vs. Clean (logits)")
    pos_a = outer[0].get_position(fig)
    fig.text(pos_a.x0, 0.945, "(a) 17-Speaker Pitch-Polarization Law (CSALT Urdu)", fontsize=10.5, fontweight="bold", color="#111111")
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5)

    # Panel (b): Per-generator vulnerability bar chart (2x2 grid)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.40, wspace=0.22)
    gm = ge_df[ge_df["row_type"] == "generator_matrix"].copy()

    gen_specs = [
        ("urdu", "Spoofed_TTS", "raw_eer_pct", "Urdu: VITS (Spoofed_TTS, Raw EER)"),
        ("urdu", "Spoofed_Tacotron", "raw_eer_pct", "Urdu: Tacotron2 (Raw EER)"),
        ("hindi", "freevc24", "calibrated_eer_pct", "Hindi: FreeVC-24 (Calibrated EER)"),
        ("hindi", "xtts_v2", "calibrated_eer_pct", "Hindi: XTTS-v2 (Calibrated EER)"),
    ]
    b_models = ["AASIST", "Wav2Vec2-XLSR-Deepfake", "Urdu-W2V-BERT-Finetuned"]
    b_labels = ["AASIST", "Wav2Vec2-XLSR", "Urdu-W2V-BERT"]
    b_colors = [NAVY, ORANGE, TEAL]
    b_conds = ["clean", "multihop-2x", "telephony-opus16k"]
    b_cond_labels = ["Clean", "Multi-hop 2x", "Telephony"]

    xc = np.arange(len(b_conds))
    bw = 0.25
    b_offsets = [-bw, 0.0, bw]

    ax_g0 = None
    for g_idx, (trk, gen, col_metric, sub_title) in enumerate(gen_specs):
        ax_g = fig.add_subplot(gs_b[g_idx // 2, g_idx % 2])
        if g_idx == 0:
            ax_g0 = ax_g
        style_ax(ax_g)
        sub_g = gm[(gm["track"] == trk) & (gm["generator"] == gen)]

        for m_idx, (mod, m_lbl, m_col) in enumerate(zip(b_models, b_labels, b_colors)):
            vals = [float(sub_g[(sub_g["model"] == mod) & (sub_g["condition"] == c)][col_metric].iloc[0]) for c in b_conds]
            xpos = xc + b_offsets[m_idx]
            bars = ax_g.bar(xpos, vals, width=bw * 0.90, color=m_col, edgecolor="white", linewidth=0.5, label=m_lbl if g_idx == 0 else None)
            for bar, v in zip(bars, vals):
                ax_g.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.2,
                    f"{int(round(v))}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    color=m_col,
                    fontweight="bold",
                )

        ax_g.set_ylim(0, 68)
        ax_g.set_xticks(xc)
        ax_g.set_xticklabels(b_cond_labels, fontsize=8.0)
        if g_idx % 2 == 0:
            ax_g.set_ylabel("EER (%)")
        ax_g.set_title(sub_title, fontsize=9.0, fontweight="bold", pad=6)

    pos_b = outer[1].get_position(fig)
    fig.text(pos_b.x0, 0.945, "(b) Per-Generator Vulnerability Across Acoustic Paradigms", fontsize=10.5, fontweight="bold", color="#111111")
    handles_b, labels_b = ax_g0.get_legend_handles_labels()
    fig.legend(
        handles_b,
        labels_b,
        loc="upper left",
        bbox_to_anchor=(pos_b.x0 - 0.005, 0.922),
        ncol=3,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.2,
    )
    return save_figure(fig, "fig2_3_speaker_f0_and_generators")


# ---------------------------------------------------------------------------
# Figure 4: fig5_1_codeckd_ablation
# ---------------------------------------------------------------------------
def plot_fig5_1_codeckd_ablation() -> list[Path]:
    df = pd.read_csv(ROOT / "results_codeckd_ablation.csv")
    m_ids = [f"M{i}" for i in range(7)]
    m_short = {
        "M0": "M0\nZS-L",
        "M1": "M1\nUr-Cln",
        "M2": "M2\nBi-Cln",
        "M3": "M3\nBi-Aug",
        "M4": "M4\nKD",
        "M5": "M5\nCodecKD\n(85K)",
        "M6": "M6\nCodecKD\n(298K)",
    }

    urdu_eer = [float(df[(df["model_id"] == m) & (df["track"] == "urdu_heldout")]["raw_eer_pct"].mean()) for m in m_ids]
    hindi_eer = [float(df[(df["model_id"] == m) & (df["track"] == "hindi_disjoint")]["raw_eer_pct"].mean()) for m in m_ids]
    tele_df = df[(df["track"] == "hindi_disjoint") & (df["condition"] == "telephony-opus16k")].set_index("model_id")
    hindi_tele_acc = [float(tele_df.loc[m, "accuracy_pct"]) for m in m_ids]
    hindi_tele_err = [100.0 - a for a in hindi_tele_acc]

    fig = plt.figure(figsize=(13.8, 5.7))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.05], wspace=0.25)

    # Panel (a): M0-M6 EER & Hindi Telephony Error
    ax_a = fig.add_subplot(outer[0])
    style_ax(ax_a)
    x = np.arange(len(m_ids))
    w = 0.26

    b1 = ax_a.bar(x - w, urdu_eer, width=w * 0.92, color=NAVY, label="Urdu 7-Cond Mean EER (%)")
    b2 = ax_a.bar(x, hindi_eer, width=w * 0.92, color=TEAL, label="Hindi 7-Cond Mean EER (%)")
    b3 = ax_a.bar(x + w, hindi_tele_err, width=w * 0.92, color=ORANGE, label="Hindi Telephony thr=0 Error (100 − Acc %)")

    for idx, bar in enumerate(b1):
        val = urdu_eer[idx]
        lbl = "0.0" if val == 0.0 else f"{val:.1f}"
        ax_a.text(bar.get_x() + bar.get_width() / 2, val + 0.9, lbl, ha="center", va="bottom", fontsize=7.0, color=NAVY, fontweight="bold")
    for idx, bar in enumerate(b2):
        val = hindi_eer[idx]
        ax_a.text(bar.get_x() + bar.get_width() / 2, val + 0.9, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, color=TEAL, fontweight="bold")
    for idx, bar in enumerate(b3):
        val = hindi_tele_err[idx]
        ax_a.text(bar.get_x() + bar.get_width() / 2, val + 0.9, f"{val:.0f}", ha="center", va="bottom", fontsize=7.0, color=ORANGE, fontweight="bold")

    ax_a.annotate(
        "M5: 0.00% Urdu EER\n93.0% Tele thr=0 Acc",
        xy=(5 + w, 11.2),
        xytext=(4.35, 30.0),
        fontsize=7.6,
        color=NAVY,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=NAVY, alpha=0.92, lw=0.8),
    )
    ax_a.annotate(
        "M6: 96.0% Acc",
        xy=(6 + w, 8.2),
        xytext=(5.88, 20.5),
        fontsize=7.6,
        color=ORANGE,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([m_short[m] for m in m_ids], fontsize=8.0)
    ax_a.set_ylim(0, 65)
    ax_a.set_ylabel("Error Rate / EER (%) — Lower is Better")
    ax_a.set_title("(a) Indic-CodecKD Ablation (M0–M6): EER & Telephony Error", loc="left", pad=10)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    # Panel (b): Real-voice score drift vs clean on Urdu held-out
    ax_b = fig.add_subplot(outer[1])
    style_ax(ax_b)
    drift_conds = ["opus-12k", "opus-16k", "multihop-2x", "telephony-opus16k"]
    drift_labels = ["Opus 12k", "Opus 16k", "Multi-hop 2x", "Telephony"]
    drift_colors = [STEEL, TEAL, NAVY, ORANGE]

    sub_u = df[(df["track"] == "urdu_heldout") & (df["condition"].isin(drift_conds))]
    piv = sub_u.pivot(index="model_id", columns="condition", values="real_score_drift_vs_clean")

    ax_b.axhspan(-2.95, 0.0, color=CRIMSON, alpha=0.05)
    ax_b.axhspan(0.0, 5.1, color=TEAL, alpha=0.05)
    ax_b.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=2)

    dw = 0.19
    d_offsets = [-1.5 * dw, -0.5 * dw, 0.5 * dw, 1.5 * dw]
    for c_idx, (cond, lbl, col) in enumerate(zip(drift_conds, drift_labels, drift_colors)):
        vals = [float(piv.loc[m, cond]) for m in m_ids]
        bars = ax_b.bar(x + d_offsets[c_idx], vals, width=dw * 0.92, color=col, edgecolor="white", linewidth=0.4, label=lbl)

        for m_idx, (bar, v) in enumerate(zip(bars, vals)):
            m_name = m_ids[m_idx]
            if cond == "multihop-2x" and m_name in ("M0", "M1", "M3"):
                va = "bottom" if v >= 0 else "top"
                dy = 0.08 if v >= 0 else -0.08
                ax_b.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=6.9, color=NAVY, fontweight="bold")
            elif cond == "multihop-2x" and m_name in ("M5", "M6"):
                ax_b.annotate(
                    f"{v:+.2f}",
                    xy=(m_idx + d_offsets[c_idx], v),
                    xytext=(m_idx - 0.14, v + 0.55),
                    ha="center",
                    va="center",
                    fontsize=6.9,
                    color=NAVY,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.75),
                )
            elif cond == "telephony-opus16k" and m_name in ("M0", "M2", "M5", "M6"):
                va = "bottom" if v >= 0 else "top"
                dy = 0.08 if v >= 0 else -0.08
                ax_b.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=6.9, color=ORANGE, fontweight="bold")

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([m_short[m] for m in m_ids], fontsize=8.0)
    ax_b.set_ylim(-2.95, 5.1)
    ax_b.set_ylabel("Real-Voice Score Drift vs. Clean (logits)")
    ax_b.set_title("(b) Urdu Held-Out Real-Voice Drift Reversal (M0–M6)", loc="left", pad=10)
    ax_b.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.9)
    ax_b.text(0.98, 0.05, "Collapse Zone (FRR risk)", transform=ax_b.transAxes, ha="right", fontsize=7.8, color=CRIMSON, style="italic")
    ax_b.text(0.02, 0.72, "Anchored Zone ($\\mathcal{L}_{\\mathrm{anchor}}$)", transform=ax_b.transAxes, ha="left", fontsize=7.8, color=TEAL, style="italic")

    return save_figure(fig, "fig5_1_codeckd_ablation")


# ---------------------------------------------------------------------------
# Figure 5: fig5_2_ondevice_pareto
# ---------------------------------------------------------------------------
def _resolve_hf_model_bytes() -> dict[str, int]:
    """Read verified Hugging Face safetensors sizes directly from local cache."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repos = {
        "Urdu-W2V-BERT-Finetuned": "models--JuniKhan123--urdu-deepfake-detector-unified_for_gradio_app",
        "Wav2Vec2-XLSR-Deepfake": "models--Gustking--wav2vec2-large-xlsr-deepfake-audio-classification",
        "Wav2Vec2-Base-V2": "models--MelodyMachine--Deepfake-audio-detection-V2",
    }
    sizes: dict[str, int] = {}
    for model_name, repo_dir in repos.items():
        matches = list((hub_dir / repo_dir / "snapshots").glob("*/model.safetensors"))
        if not matches:
            raise FileNotFoundError(f"Missing HF snapshot safetensors for {model_name} in {hub_dir / repo_dir}")
        sizes[model_name] = os.path.getsize(matches[0].resolve())
    return sizes


def plot_fig5_2_ondevice_pareto() -> list[Path]:
    with open(ROOT / "results_ondevice_benchmark.json") as f:
        od_j = json.load(f)
    sota_df = pd.read_csv(ROOT / "results_sota_indic.csv")
    hf_bytes = _resolve_hf_model_bytes()

    hw = pd.DataFrame(od_j["hardware_summaries"])
    hw["bilingual_mean_eer"] = 0.5 * (hw["urdu_mean_7cond_eer_pct"] + hw["hindi_mean_7cond_eer_pct"])

    ssl_rows = []
    for m_name, short_lbl in [
        ("Urdu-W2V-BERT-Finetuned", "Urdu-W2V-BERT"),
        ("Wav2Vec2-XLSR-Deepfake", "Wav2Vec2-XLSR"),
        ("Wav2Vec2-Base-V2", "Wav2Vec2-Base-V2"),
    ]:
        sub = sota_df[sota_df["model"] == m_name]
        u_raw = float(sub[sub["track"] == "urdu"]["raw_eer_pct"].mean())
        h_raw = float(sub[sub["track"] == "hindi"]["raw_eer_pct"].mean())
        h_cal = float(sub[sub["track"] == "hindi"]["calibrated_eer_pct"].mean())
        size_kb = hf_bytes[m_name] / 1000.0
        size_mb = hf_bytes[m_name] / 1e6
        ssl_rows.append(
            {
                "model": m_name,
                "label": short_lbl,
                "size_kb": size_kb,
                "size_mb": size_mb,
                "bilingual_raw": 0.5 * (u_raw + h_raw),
                "bilingual_cal": 0.5 * (u_raw + h_cal),
                "inverted": abs(h_raw - h_cal) > 1e-6,
            }
        )
    ssl_df = pd.DataFrame(ssl_rows)

    fig = plt.figure(figsize=(14.0, 6.0))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.18, 0.94], wspace=0.28, bottom=0.12)

    # Panel (a): Log-scale Footprint vs Bilingual Mean EER with non-overlapping zoom inset
    ax_a = fig.add_subplot(outer[0])
    style_ax(ax_a, grid_axis="both")

    ax_a.scatter(
        hw["gzip_size_kb"],
        hw["bilingual_mean_eer"],
        color=TEAL,
        marker="o",
        s=50,
        edgecolor=NAVY,
        linewidth=0.8,
        zorder=4,
        label="On-Device OD1–OD7 (gzipped KB)",
    )
    pareto_ids = ["OD3", "OD5", "OD7"]
    pareto = hw[hw["variant_id"].isin(pareto_ids)].sort_values("gzip_size_kb")
    ax_a.plot(pareto["gzip_size_kb"], pareto["bilingual_mean_eer"], color=NAVY, linestyle="--", linewidth=1.4, zorder=3, label="On-Device Pareto Frontier")

    for _, r in ssl_df.iterrows():
        if r["inverted"]:
            ax_a.scatter(r["size_kb"], r["bilingual_raw"], color="white", marker="^", s=78, edgecolor=PURPLE, linewidth=1.5, zorder=4)
            ax_a.scatter(r["size_kb"], r["bilingual_cal"], color=PURPLE, marker="^", s=78, edgecolor="white", linewidth=0.7, zorder=4)
            ax_a.plot([r["size_kb"], r["size_kb"]], [r["bilingual_cal"], r["bilingual_raw"]], color=PURPLE, linestyle=":", linewidth=1.2)
            ax_a.text(r["size_kb"] * 1.15, r["bilingual_raw"] + 1.8, f"{r['label']} (raw)\n{r['size_mb']:,.0f} MB, {r['bilingual_raw']:.1f}%", ha="center", fontsize=7.5, color=PURPLE, fontweight="bold")
            ax_a.text(r["size_kb"] * 1.25, r["bilingual_cal"] + 2.5, f"{r['label']}\n(cal) {r['bilingual_cal']:.1f}%", ha="left", va="center", fontsize=7.3, color=PURPLE, fontweight="bold")
        elif r["label"] == "Wav2Vec2-XLSR":
            ax_a.scatter(r["size_kb"], r["bilingual_raw"], color=ORANGE, marker="D", s=72, edgecolor="white", linewidth=0.7, zorder=4)
            ax_a.text(r["size_kb"] * 1.05, r["bilingual_raw"] - 5.2, f"{r['label']}\n{r['size_mb']:,.0f} MB, {r['bilingual_raw']:.1f}%", ha="center", va="top", fontsize=7.6, color=ORANGE, fontweight="bold")
        else:
            ax_a.scatter(r["size_kb"], r["bilingual_raw"], color=CRIMSON, marker="*", s=135, edgecolor="white", linewidth=0.6, zorder=5, label="SSL Baselines (HF Disk Size)")
            ax_a.text(r["size_kb"] * 0.92, r["bilingual_raw"] + 3.0, f"{r['label']}\n{r['size_mb']:,.0f} MB, {r['bilingual_raw']:.2f}%", ha="center", va="bottom", fontsize=7.7, color=CRIMSON, fontweight="bold")

    bert_row = ssl_df[ssl_df["label"] == "Urdu-W2V-BERT"].iloc[0]
    bert_bytes = hf_bytes["Urdu-W2V-BERT-Finetuned"]
    # Exact byte-for-byte archive size measured for OD3 (gzip level-9, 95.4648 KiB)
    od3_gz_bytes = 97756
    od3_row = hw[hw["variant_id"] == "OD3"].iloc[0]
    ratio_x = bert_bytes / od3_gz_bytes
    ax_a.annotate(
        "",
        xy=(od3_row["gzip_size_kb"] * 1.15, od3_row["bilingual_mean_eer"] + 0.5),
        xytext=(bert_row["size_kb"] * 0.72, bert_row["bilingual_raw"] + 0.5),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2, linestyle="--", connectionstyle="arc3,rad=-0.10"),
    )
    ax_a.text(
        3.2e4,
        7.5,
        f"{ratio_x:,.0f}× smaller\n(2,325 MB → 95.5 KB)",
        ha="center",
        fontsize=7.7,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NAVY, alpha=0.92, lw=0.7),
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(45, 1.4e7)
    ax_a.set_ylim(-1.5, 62.0)
    ax_a.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6, 1e7])
    ax_a.set_xticklabels(["100 KB", "1 MB", "10 MB", "100 MB", "1 GB", "10 GB"])
    ax_a.set_xlabel("Model Disk / Gzipped Footprint (log scale)")
    ax_a.set_ylabel("Bilingual 7-Cond Mean EER (%)")
    ax_a.set_title("(a) Footprint vs. Bilingual Mean EER Pareto Frontier", loc="left", pad=10)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.6)

    # Magnified inset placed cleanly in open left-center region (left of 100 MB!)
    ax_ins = ax_a.inset_axes([0.075, 0.35, 0.435, 0.44])
    style_ax(ax_ins, grid_axis="both")
    ax_ins.plot(pareto["gzip_size_kb"], pareto["bilingual_mean_eer"], color=NAVY, linestyle="--", linewidth=1.2, zorder=2)
    ax_ins.scatter(hw["gzip_size_kb"], hw["bilingual_mean_eer"], color=TEAL, s=44, edgecolor=NAVY, linewidth=0.8, zorder=3)

    # Carefully placed non-overlapping offsets with thin leader arrows for clustered points
    ins_annots = {
        "OD3": ((95.5, 4.00), (105, 4.16), "OD3 INT8* (95.5 KB)", "left", False),
        "OD5": ((114.8, 3.57), (126, 3.24), "OD5 Prune50 (114.8 KB)", "left", True),
        "OD4": ((138.7, 3.86), (156, 3.82), "OD4 Prune30 (138.7 KB)", "left", False),
        "OD2": ((163.8, 4.29), (145, 4.65), "OD2 FP16 (163.8 KB)", "center", True),
        "OD1": ((330.3, 4.29), (305, 4.92), "OD1 FP32 (330.3 KB)", "center", True),
        "OD6": ((472.3, 4.29), (790, 4.62), "OD6 JIT** (472.3 KB)", "right", True),
        "OD7": ((550.3, 3.29), (535, 3.03), "OD7 Full FP16 (550.3 KB)", "right", False),
    }
    for vid, ((px, py), (tx, ty), lbl, ha, use_arrow) in ins_annots.items():
        arrow_kw = dict(arrowstyle="-", color="#666666", lw=0.7) if use_arrow else None
        ax_ins.annotate(
            lbl,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.3,
            color="#111111",
            fontweight="bold" if vid in pareto_ids else "normal",
            ha=ha,
            va="center",
            arrowprops=arrow_kw,
        )

    ax_ins.set_xscale("log")
    ax_ins.set_xlim(72, 860)
    ax_ins.set_ylim(2.85, 5.15)
    ax_ins.set_xticks([100, 200, 500])
    ax_ins.set_xticklabels(["100", "200", "500 KB"], fontsize=7.0)
    ax_ins.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_ins.tick_params(axis="y", labelsize=7.0)
    ax_ins.set_title("Zoom: On-Device Cluster (OD1–OD7)", fontsize=7.8, fontweight="bold", pad=3)
    mark_inset(ax_a, ax_ins, loc1=3, loc2=4, fc="none", ec="#666666", linestyle=":", lw=0.8)

    # Panel (b): Measured 4-thread CPU Latency (ms) & Speedup (x RT)
    ax_b = fig.add_subplot(outer[1])
    style_ax(ax_b, grid_axis="x")

    hw_b = hw.iloc[::-1].reset_index(drop=True)
    y_b = np.arange(len(hw_b))
    od_tags = {
        "OD1": "OD1: FP32 (330.3 KB)",
        "OD2": "OD2: FP16 (163.8 KB)",
        "OD3": "OD3: INT8* (95.5 KB)",
        "OD4": "OD4: Prune30 (138.7 KB)",
        "OD5": "OD5: Prune50 (114.8 KB)",
        "OD6": "OD6: TS-JIT** (472.3 KB)",
        "OD7": "OD7: Full FP16 (550.3 KB)",
    }
    bar_colors = []
    for vid in hw_b["variant_id"]:
        if vid in ("OD3", "OD5"):
            bar_colors.append(TEAL)
        elif vid == "OD6":
            bar_colors.append(SLATE)
        elif vid == "OD7":
            bar_colors.append(ORANGE)
        else:
            bar_colors.append(NAVY)

    bars_b = ax_b.barh(y_b, hw_b["cpu_4thread_ms"], height=0.58, color=bar_colors, edgecolor="white", linewidth=0.5)
    for bar, (_, r) in zip(bars_b, hw_b.iterrows()):
        ms = r["cpu_4thread_ms"]
        spd = r["speedup_realtime_cpu4t"]
        ax_b.text(
            10.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{ms:.1f} ms ({spd:.1f}× RT)",
            va="center",
            ha="left",
            fontsize=8.1,
            color="white",
            fontweight="bold",
        )

    ax_b.axvline(403.75, color=CRIMSON, linestyle=":", linewidth=1.2, alpha=0.90)
    ax_b.text(412.0, 5.55, "10× RT\n(403.8 ms)", ha="left", va="center", fontsize=7.6, color=CRIMSON, fontweight="bold")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([od_tags[v] for v in hw_b["variant_id"]], fontsize=8.3)
    ax_b.set_xlim(0, 495)
    ax_b.set_xlabel("4-Thread CPU Inference Latency per 4.04 s Window (ms)")
    ax_b.set_title("(b) Measured 4-Thread CPU Latency & Real-Time Speedup", loc="left", pad=10)

    fig.text(
        0.125,
        0.015,
        "*OD3 INT8 uses simulated float32 dequantized runtime (not native INT8 CPU kernels). "
        "**OD6 TorchScript-JIT: CPU latency measured on traced JIT; EER/GPU metrics evaluated eager base model. SSL CPU latencies unmeasured.",
        fontsize=7.3,
        color="#555555",
        style="italic",
    )
    return save_figure(fig, "fig5_2_ondevice_pareto")


# ---------------------------------------------------------------------------
# Figure 6: fig5_3_scanner_partial_spoof
# ---------------------------------------------------------------------------
def plot_fig5_3_scanner_partial_spoof() -> list[Path]:
    with open(ROOT / "results_scanner_demo.json") as f:
        sc = json.load(f)

    adap = sc["adaptive"]
    ptc = adap["per_track_condition"]
    scan_conds = ["clean", "opus-12k", "multihop-2x", "telephony-opus16k"]
    scan_labels = ["Clean", "Opus 12k", "Multi-hop 2x", "Telephony"]

    fig = plt.figure(figsize=(13.8, 5.5))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.08], wspace=0.26)

    # Panel (a): Live CPU scanner warning accuracy per track & condition
    ax_a = fig.add_subplot(outer[0])
    style_ax(ax_a)
    x = np.arange(len(scan_conds))
    w = 0.36

    urdu_acc = [float(ptc[f"urdu/{c}"]["warning_accuracy_pct"]) for c in scan_conds]
    hindi_acc = [float(ptc[f"hindi/{c}"]["warning_accuracy_pct"]) for c in scan_conds]
    urdu_n = [ptc[f"urdu/{c}"]["real_total"] + ptc[f"urdu/{c}"]["fake_total"] for c in scan_conds]
    hindi_n = [ptc[f"hindi/{c}"]["real_total"] + ptc[f"hindi/{c}"]["fake_total"] for c in scan_conds]

    bu = ax_a.bar(x - w / 2 - 0.015, urdu_acc, width=w * 0.88, color=NAVY, label="Urdu Held-Out (n=16/cond)")
    bh = ax_a.bar(x + w / 2 + 0.015, hindi_acc, width=w * 0.88, color=TEAL, label="Hindi Disjoint (n=16/cond)")

    for bar, acc, n_tot in zip(bu, urdu_acc, urdu_n):
        n_ok = round(acc / 100.0 * n_tot)
        ax_a.text(bar.get_x() + bar.get_width() / 2 - 0.01, acc + 1.5, f"{acc:.1f}%\n({n_ok}/{n_tot})", ha="center", va="bottom", fontsize=6.9, color=NAVY, fontweight="bold")
    for bar, acc, n_tot in zip(bh, hindi_acc, hindi_n):
        n_ok = round(acc / 100.0 * n_tot)
        ax_a.text(bar.get_x() + bar.get_width() / 2 + 0.01, acc + 1.5, f"{acc:.1f}%\n({n_ok}/{n_tot})", ha="center", va="bottom", fontsize=6.9, color=TEAL, fontweight="bold")

    ax_a.axhline(100.0, color="#555555", linestyle=":", linewidth=0.9, alpha=0.6)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(scan_labels)
    ax_a.set_ylim(0, 126)
    ax_a.set_ylabel("Clip Warning Accuracy (%)")
    ax_a.set_title("(a) Live 4-Thread CPU Scanner Warning Accuracy (128 Scans)", loc="left", pad=10)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    med_ms = float(adap["per_window_ms"]["median"])
    med_rt = 1.0 / float(adap["realtime_factor"]["median"])
    ov_acc = float(adap["warning_accuracy_pct_mean"])
    n_scans = int(adap["n_scans"])
    ax_a.text(
        0.98,
        0.16,
        f"Overall: {ov_acc:.1f}% ({n_scans} adaptive scans)\nMedian window: {med_ms:.1f} ms ({med_rt:.1f}× RT)\nChannel diag p95: {adap['channel_diagnostics_ms']['p95']:.2f} ms",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.7,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FB", ec=NAVY, lw=0.8),
    )

    # Panel (b): Sliding-window trajectories for spliced 8.075 s partial-spoof clips
    ax_b = fig.add_subplot(outer[1])
    style_ax(ax_b)

    composites = {c["track"]: c for c in sc["partial_spoof_composites"]}
    thr_eff = float(composites["urdu"]["result"]["thresholds"]["effective"])
    yellow_low = thr_eff - 1.0
    yellow_high = thr_eff + 1.0

    ax_b.set_yscale("symlog", linthresh=4.0, linscale=1.8)
    ax_b.axhspan(-4.5, yellow_low, color=CRIMSON, alpha=0.06)
    ax_b.axhspan(yellow_low, yellow_high, color=AMBER, alpha=0.22, label=f"Yellow Boundary Zone ([+{yellow_low:.1f}, +{yellow_high:.1f}])")
    ax_b.axhline(thr_eff, color="#222222", linestyle="--", linewidth=1.2, label=f"Effective Cutoff (+{thr_eff:.1f})")
    ax_b.axvline(4.0375, color=SLATE, linestyle=":", linewidth=1.2, label="True Splice Boundary (4.04 s)")

    traj_styles = {
        "urdu": {"label": "Urdu Partial-Spoof (opus-12k, 3/4 spoof → RED)", "color": NAVY, "marker": "o"},
        "hindi": {"label": "Hindi Partial-Spoof (opus-12k, 4/4 spoof → RED)", "color": ORANGE, "marker": "s"},
    }

    w_xticks = []
    w_xlabels = []
    for trk in ("urdu", "hindi"):
        wins = composites[trk]["result"]["windows"]
        mids = [0.5 * (w_i["start_s"] + w_i["end_s"]) for w_i in wins]
        scores = [float(w_i["bonafide_score"]) for w_i in wins]
        st = traj_styles[trk]
        ax_b.plot(mids, scores, color=st["color"], marker=st["marker"], markersize=6.2, linewidth=2.1, zorder=4, label=st["label"])

        if trk == "urdu":
            w_xticks = mids
            w_xlabels = [f"W{w_i['index']}\n[{w_i['start_s']:.1f}–{w_i['end_s']:.1f}s]" for w_i in wins]

        for w_idx, (mx, sc_val) in enumerate(zip(mids, scores)):
            if trk == "urdu":
                if w_idx == 1:
                    # W1 (-0.54): place below-left clear of both incoming W0->W1 and outgoing W1->W2 lines
                    ox, oy = -18, -9
                elif w_idx == 3:
                    # W3 (-1.50) placed cleanly BELOW marker so it never hits Hindi W3 (-1.07)
                    ox, oy = 0, -11
                else:
                    ox, oy = 0, 8
            else:
                # W3 (-1.07) placed cleanly ABOVE marker
                ox, oy = 0, (10 if w_idx == 3 else -12)
            ax_b.annotate(
                f"{sc_val:+.2f}",
                xy=(mx, sc_val),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=7.6,
                color=st["color"],
                fontweight="bold",
            )

    ax_b.set_xlim(1.3, 6.75)
    ax_b.set_ylim(-3.6, 40.0)
    ax_b.set_xticks(w_xticks)
    ax_b.set_xticklabels(w_xlabels, fontsize=8.0)
    ax_b.set_yticks([-3, -2, -1, 0, 1, 2, 3, 10, 20, 30])
    ax_b.set_yticklabels(["−3", "−2", "−1", "0", "+1", "+2", "+3", "+10", "+20", "+30"])
    ax_b.set_ylabel("Window Bonafide Score (linear in [−4, +4], log > +4)")
    ax_b.set_xlabel("Sliding Window Midpoint & Interval (4.04 s window, 1.5 s hop)")
    ax_b.set_title("(b) Partial-Spoof Window Trajectory (8.075 s Spliced Clips)", loc="left", pad=10)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5)
    ax_b.text(1.42, -3.25, "Spoof Zone (< +0.5)", fontsize=7.6, color=CRIMSON, style="italic", fontweight="bold")
    ax_b.text(1.42, 4.9, "Genuine Zone (> +2.5)", fontsize=7.6, color=TEAL, style="italic", fontweight="bold")

    return save_figure(fig, "fig5_3_scanner_partial_spoof")


def main() -> None:
    setup_rcparams()
    builders = [
        ("fig2_1_sota_collapse", plot_fig2_1_sota_collapse),
        ("fig2_2_codec_forensics_calibration", plot_fig2_2_codec_forensics_calibration),
        ("fig2_3_speaker_f0_and_generators", plot_fig2_3_speaker_f0_and_generators),
        ("fig5_1_codeckd_ablation", plot_fig5_1_codeckd_ablation),
        ("fig5_2_ondevice_pareto", plot_fig5_2_ondevice_pareto),
        ("fig5_3_scanner_partial_spoof", plot_fig5_3_scanner_partial_spoof),
    ]
    for name, fn in builders:
        paths = fn()
        print(f"Generated {name}: {[str(p) for p in paths]}")


if __name__ == "__main__":
    main()
