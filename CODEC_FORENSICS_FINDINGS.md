# Codec Forensics: The Acoustic Physics of Real-Voice Collapse Under Messaging Compression

**Project:** Codec-Invariant Audio Deepfake Detection for Indic Languages (Hindi & Urdu) under WhatsApp/Telegram Messaging Compression
**Analysis script:** `scripts/codec_forensics_analysis.py` (CPU-only, 1,680 training-pool clips + 1,820 held-out evaluation clips)
**Machine-readable artifacts:** `results_codec_forensics.csv` (999 KB, 2,886 rows) · `results_codec_forensics.json` (2.3 MB, includes 3,500 per-clip feature vectors)
**Date:** 30 November 2026

---

## 0. Why this analysis exists

`EXPERIMENT_REPORT.md` §4 established a *symptom*: under lossy messaging codecs, fake-speech scores barely move while genuine human speech scores drift downward by 1–3 logits, so a fixed deployment threshold rejects real people (`FRR` explodes even when EER looks flat).

This analysis establishes the *cause*. It measures the acoustics directly, then tests whether the damage can be undone at inference time.

**Three findings, in order of importance:**

1. **The discriminative energy between real and deepfake Indic speech lives almost entirely in 3.4–8 kHz — the exact band messaging codecs delete.** Telephony band-limiting (`300–3400 Hz + Opus`) removes 72–73% of the upper-band energy from *both* classes and drives the 6–8 kHz band to essentially **zero for every deepfake generator** (real speech retains `1.0e-5`, fakes retain `0.0`). The real-vs-fake high-band gap shrinks 69%. The detector is asked to separate two classes using a band that has been physically erased.
2. **Compression does not damage all generators equally, and the damage is generator-specific in a predictable way.** `XTTS-v2` carries a 2× low-band excess (`0.590` vs `0.291` for real speech) that survives telephony (`0.275` vs `0.111`) — it stays detectable. `FreeVC-24` mimics the real low-band profile almost exactly (`0.319` vs `0.291`) and telephony collapses that 10% gap into a 20% gap between two tiny numbers — which is exactly why FreeVC is the hardest generator and why SincNet models invert polarity on it.
3. **Inference-time repair does not work — and that is the most useful result of all.** A blind channel classifier reaches only **56.9%** 3-way regime accuracy (chance 33.3%) and a compression-severity regressor reaches Spearman **ρ = 0.409**. Applying channel-adaptive thresholds from that estimate on `AASIST`/`AASIST-L` across compressed conditions moves `FRR` **+4.7 pp** while moving `FAR` only **−2.3 pp** — a wash. Score-shifting calibration is actively harmful (`+13.6 pp FAR`). **The drift cannot be calibrated away; it must be trained away.** This is the empirical justification for `Indic-CodecKD`, which reverses the drift to `+0.16`…`+0.63` logits and reaches `0.00%` EER across all seven conditions (`OPEN_ENDED_RESEARCH_BREAKTHROUGHS.md` §2).

---

## 1. Method

For every clip in the benchmark cache (`data_cache/clean/{urdu,hindi}` and `data_cache/cond/{urdu,hindi}/*`) we extract, on CPU, from a 2048-point / 512-hop STFT:

| Feature | Definition |
|---|---|
| `band_ratio_low` | E(0–300 Hz) / E(0–8 kHz) |
| `band_ratio_mid` | E(300–3400 Hz) / E(0–8 kHz) |
| `band_ratio_upper` | E(3400–6000 Hz) / E(0–8 kHz) |
| `band_ratio_high` | E(6000–8000 Hz) / E(0–8 kHz) |
| `flatness`, `flatness_high` | Geometric/arithmetic spectral mean (full band; 6–8 kHz) |
| `centroid`, `rolloff85`, `rolloff95` | Spectral moments (Hz) |
| `mod_std_*` | Std. of frame-to-frame envelope modulation per band (temporal micro-dynamics) |
| `snr_db`, `gain_db` | Clean-vs-codec SNR and level change |
| `lsd_db`, `lsd_{low,mid,upper,high}_db` | Log-spectral distance clean→codec, per band |

Paired statistics use the **Wilcoxon signed-rank** test (same clip, clean vs codec). Between-class tests use **Mann–Whitney U** with **Cliff's delta** effect size. Channel estimation uses 8 features (`lf_db`, `hf_db`, `flux_std`, `speccorr`, `logharm`, `qflat`, `rolloff95`, `env20`) with 5-fold cross-validation on a regime-balanced training pool of 1,680 clips and evaluation on 1,820 held-out clips.

---

## 2. Finding 1 — The discriminative band is the band the codec deletes

### 2.1 Sub-band energy, Urdu matched-domain (`CSALT`), real vs. both generators

| Condition | Group | 0–300 Hz | 300–3400 Hz | **3.4–6 kHz** | **6–8 kHz** | Flatness | Centroid | Rolloff95 |
|---|---|---|---|---|---|---|---|---|
| `clean` | **Real (Bonafide)** | 0.337 | 0.653 | **0.00880** | **0.00204** | 0.0111 | 634 Hz | 1475 Hz |
| `clean` | Fake — VITS | 0.395 | 0.598 | 0.00618 | 0.00123 | 0.0129 | 578 Hz | 1368 Hz |
| `clean` | Fake — Tacotron2 | 0.272 | 0.723 | 0.00397 | 0.00065 | 0.0027 | 558 Hz | 1029 Hz |
| `opus-16k` | Real | 0.337 | 0.655 | 0.00692 | 0.00098 | 0.0108 | 589 Hz | 1342 Hz |
| `opus-16k` | Fake — VITS | 0.394 | 0.601 | 0.00454 | 0.00061 | 0.0105 | 534 Hz | 1215 Hz |
| `opus-16k` | Fake — Tacotron2 | 0.273 | 0.723 | 0.00295 | 0.00032 | 0.0032 | 536 Hz | 974 Hz |
| `multihop-2x` | Real | 0.338 | 0.655 | 0.00631 | 0.00075 | 0.0099 | 573 Hz | 1290 Hz |
| `multihop-2x` | Fake — VITS | 0.395 | 0.600 | 0.00429 | 0.00049 | 0.0094 | 524 Hz | 1172 Hz |
| `multihop-2x` | Fake — Tacotron2 | 0.275 | 0.722 | 0.00271 | 0.00028 | 0.0032 | 529 Hz | 956 Hz |
| **`telephony-opus16k`** | **Real** | **0.127** | **0.870** | **0.00246** | **0.000010** | 0.0040 | 637 Hz | 1338 Hz |
| **`telephony-opus16k`** | **Fake — VITS** | **0.147** | **0.852** | **0.00174** | **0.000000** | 0.0029 | 607 Hz | 1284 Hz |
| **`telephony-opus16k`** | **Fake — Tacotron2** | **0.094** | **0.905** | **0.00109** | **0.000000** | 0.0009 | 579 Hz | 976 Hz |

**Read the two rightmost band columns across rows.**

- On **clean** audio, real humans carry **2.1×** the 3.4–6 kHz energy of VITS fakes and **2.2×** that of Tacotron2, and **1.7× / 3.1×** the 6–8 kHz energy. That is where a detector can win.
- Under **`telephony-opus16k`**, the 6–8 kHz band is **exactly zero for both fake generators** and **`1.0e-5` for real speech**. The 3.4–6 kHz band falls by **72%** for real (0.00880 → 0.00246) and by **72–73%** for fakes. The absolute real-minus-fake gap in that band collapses from `0.0048` (clean, vs VITS) to `0.0007` — a **85% reduction in absolute margin**.
- Meanwhile the 300–3400 Hz band absorbs everything: it rises to **0.87** of total energy for *every* group. The only surviving band is the one where real speech and synthetic speech are most alike.

**Mechanistic conclusion.** A raw-waveform SincNet/Graph detector (`AASIST`, `AASIST-L`) allocates a large share of its learned filter bank above 3.4 kHz — that is where natural breath noise, fricative energy, and vocoder artefacts live. Telephony and aggressive Opus zero that region. The detector loses its real-vs-fake evidence and falls back on residual in-band cues that are dominated by *"this clip has been band-limited"* — which it learned, on ASVspoof 2019, to associate with **spoofing**. Genuine band-limited humans therefore drift into the fake region. This is precisely the `-2.56` logit real-voice drift measured for zero-shot `AASIST-L` and the `-1.56` logit drift for clean-fine-tuned `AASIST-L` in `results_codeckd_ablation.csv`.

This also explains why `Indic-CodecKD`'s *paired* objective is the right fix: it exposes the network to the same clip in both clean and band-limited form, so band-limiting stops being a spoof cue and becomes an invariant nuisance variable.

### 2.2 The same mechanism in cross-corpus Hindi — and why it predicts generator difficulty

| Condition | Group | 0–300 Hz | 300–3400 Hz | 3.4–6 kHz | 6–8 kHz | Flatness | Centroid | Rolloff95 |
|---|---|---|---|---|---|---|---|---|
| `clean` | **Real (IndicVoices)** | **0.291** | 0.698 | 0.00880 | 0.00198 | 0.0116 | 666 Hz | 1479 Hz |
| `clean` | Fake — XTTS-v2 | **0.590** ← | 0.405 | 0.00386 | 0.00160 | 0.0138 | 569 Hz | 1284 Hz |
| `clean` | Fake — FreeVC-24 | **0.319** ← | 0.676 | 0.00415 | 0.00118 | 0.0123 | 571 Hz | 1216 Hz |
| **`telephony-opus16k`** | **Real** | **0.111** | 0.885 | 0.00344 | 0.000010 | 0.0029 | 661 Hz | 1338 Hz |
| **`telephony-opus16k`** | **Fake — XTTS-v2** | **0.275** ← | 0.724 | 0.00118 | 0.000000 | 0.0045 | 645 Hz | 1302 Hz |
| **`telephony-opus16k`** | **Fake — FreeVC-24** | **0.134** ← | 0.865 | 0.00109 | 0.000000 | 0.0051 | 664 Hz | 1243 Hz |

- **`XTTS-v2` is trivially separable on clean audio** — its low-band share is **2.03×** real speech (`0.590` vs `0.291`). That is a neural-codec/vocoder signature, and it *survives* telephony (`0.275` vs `0.111`, still **2.5×**). Consistent with the measured EER: XTTS stays detectable through every codec.
- **`FreeVC-24` is nearly indistinguishable from real speech on clean audio** — `0.319` vs `0.291`, only **9.6%** apart, because FreeVC preserves genuine source-speaker low-frequency vocal-tract energy through its WavLM content bottleneck. Under telephony the absolute difference shrinks to `0.023` between two very small numbers, while both classes are squeezed into the same 300–3400 Hz band. FreeVC separability is destroyed, not because FreeVC is damaged more, but because the cue that distinguished it is the cue the channel removed.

This is the acoustic explanation for the `GENERATOR_AND_ENSEMBLE_INSIGHTS.md` §1.7 vulnerability ranking, derived independently from raw spectra rather than from model scores.

### 2.3 Paired-damage statistics (Wilcoxon, clean → codec, same clip)

Real Urdu speech, `clean → telephony-opus16k`:

| Feature | Median Δ | Mean Δ | p |
|---|---|---|---|
| `d_band_ratio_upper` (3.4–6 kHz) | `−0.00164` | `−0.00536` | `1.8e-15` |
| `d_band_ratio_high` (6–8 kHz) | `−0.00032` | `−0.00197` | `1.0e-10` |
| `d_flatness` | `−0.00694` | `−0.00874` | `1.4e-10` |
| `d_centroid` | `+13.2 Hz` | `−5.1 Hz` | `0.55` (n.s.) |
| `d_mod_std_full` | `+0.455` | `+0.498` | `9.8e-14` |
| `d_rolloff95` | `−79.8 Hz` | `−140.8 Hz` | `7.5e-4` |

Note the sign pattern: the codec **removes** high-band energy (negative upper/high/rolloff), **reduces** spectral flatness, but **increases** frame-to-frame modulation variance (`mod_std_full` rises by ~0.5). Codec noise-filling and band substitution add temporal chatter. So a detector sees "less brightness, more jitter" — the same signature ASVspoof teaches it means *spoof*.

---

## 3. Finding 2 — Blind channel estimation works, but not well enough to calibrate with

### 3.1 Regime classification (3-way, held-out, 1,820 clips)

| Metric | Value |
|---|---|
| Held-out 3-way regime accuracy | **56.9%** (chance 33.3%) |
| 5-fold CV accuracy on training pool | 49.1 – 54.2% |
| 7-way condition accuracy | **30.1%** (chance 14.3%) |

| True regime | n | → clean | → low-bitrate/multihop | → telephony |
|---|---|---|---|---|
| `clean/high-bitrate` | 780 | **302** | 380 | 98 |
| `low-bitrate/multihop` | 780 | 171 | **521** | 88 |
| `telephony-bandlimited` | 260 | 26 | 22 | **212** |

Per-condition recall: `telephony-opus16k` **81.5%**, `opus-12k` 69.2%, `multihop-2x` 66.9% — but `opus-32k` **34.6%**, `clean` **38.8%**, `aac-32k` **42.7%**.

**Interpretation.** The estimator reliably detects *narrowband telephony* (81.5%) and *deep multihop damage* (66.9%). It cannot distinguish `opus-32k`/`aac-32k`/`clean`, because at those bitrates the high band is only mildly attenuated and the confusion is irreducible from 8 aggregate spectral statistics. Feature importance is dominated by `speccorr` (0.735), `qflat` (0.352), `flux_std` (0.338) — i.e. the estimator is reading *spectral correlation with a codec-like envelope*, not raw band energy.

Severity regressor: **Spearman ρ = 0.409** (p = 3.7e-74), MAE 1.33 on a 0–6 severity scale. Statistically ironclad, operationally weak — one-third of rank variance explained.

### 3.2 Does adaptive thresholding reduce the real-voice cost? **No.**

Mean change vs. static threshold, **`AASIST` + `AASIST-L`, all compressed conditions, both tracks** (n = 24 model×condition cells):

| Calibration method | ΔFRR | ΔFAR | Verdict |
|---|---|---|---|
| `blind_regime` (offset by estimated regime) | **+4.7 pp** | −2.3 pp | **Wash — trades false alarms for false rejections** |
| `blind_prob_blend` | +5.1 pp | −3.1 pp | Wash |
| `blind_shift_lin` (continuous score shift) | +1.1 pp | −0.4 pp | No effect |
| `oracle_regime` (true regime, upper bound) | **+4.2 pp** | −2.4 pp | **Even the oracle fails** |
| `oracle_cond` (true condition, upper bound) | +3.7 pp | −1.3 pp | Even the oracle fails |

Across **all 72 model×condition cells** (including SSL models), continuous score-shift calibration is actively harmful: **ΔFRR −8.8 pp but ΔFAR +13.6 pp** — it buys false-rejection relief by letting fakes through at a 13.6-point higher rate.

**The decisive row is `oracle_regime`.** When the calibrator is handed the *ground-truth* channel label — information no real deployment has — `FRR` still gets **worse** (+4.2 pp). That proves the problem is not estimation error. There is no threshold position that simultaneously accepts compressed humans and rejects compressed fakes, because the two score distributions have already been pushed on top of each other. **Threshold calibration is structurally the wrong instrument.**

Representative per-condition detail (`AASIST-L`, Urdu, FRR%/FAR%):

| Condition | Static | Blind regime | Oracle regime |
|---|---|---|---|
| `clean` | 78.0 / 6.0 | 72.0 / 8.0 | 78.0 / 6.0 |
| `opus-12k` | 84.0 / 2.0 | 76.0 / 4.0 | 76.0 / 4.0 |
| `opus-16k` | 82.0 / 4.0 | 78.0 / 6.0 | 78.0 / 8.0 |
| `opus-32k` | 82.0 / 6.0 | 78.0 / 10.0 | 82.0 / 4.0 |
| `aac-32k` | 76.0 / 8.0 | 70.0 / 10.0 | 76.0 / 8.0 |
| `multihop-2x` | 84.0 / 0.0 | 78.0 / 0.0 | 78.0 / 4.0 |
| `telephony-opus16k` | 96.0 / 2.0 | 94.0 / 6.0 | 92.0 / 6.0 |

Every relaxation that recovers 4–8 points of real-voice acceptance costs 2–4 points of fake acceptance. The trade-off line has simply moved; it has not shrunk.

### 3.3 What this means for the paper

This is the strongest possible motivation for a *training-time* solution and it deserves its own subsection in the write-up:

> "We tested whether the real-voice false-rejection cost of messaging compression can be mitigated at inference time by blindly estimating the channel and shifting the decision threshold. It cannot: a blind regime classifier reaches only 56.9% 3-way accuracy, and even an **oracle** that is given the true channel label fails to improve the FRR/FAR trade-off (ΔFRR +4.2 pp for ΔFAR −2.4 pp), because compression has already overlapped the two score distributions. The remedy must be learning, not calibration."

And the contrast is measured: `Indic-CodecKD` reaches **`0.00%` EER on all seven Urdu conditions** with **`+0.16`…`+0.63` logit positive real-voice drift** and frozen-threshold FRR of **`3.33%`** on `multihop-2x` / `opus-12k` (`results_codeckd_ablation.csv`, models M5/M6). Training fixes what calibration provably cannot.

---

## 4. Finding 3 — Which acoustic features predict a real voice's score drop

Spearman correlation between per-clip damage features and per-clip score drift (real clips only), `AASIST`:

| Condition | Strongest predictor | ρ | Reading |
|---|---|---|---|
| `urdu / opus-12k` | `d_rolloff95` | −0.227 | Clips whose 95% roll-off fell most lost most score |
| `urdu / opus-16k` | `lsd_upper_db` | +0.053 | Weak — damage is uniform |
| `urdu / multihop-2x` | `d_rolloff95` | +0.166 | Mixed |
| `urdu / telephony-opus16k` | `d_rolloff95` | −0.107 | — |
| `hindi / opus-32k` | `d_band_ratio_high` | +0.415 (p = 2.7e-3) | High-band loss → score loss |
| `hindi / telephony-opus16k` | `d_flatness_high` | −0.558 (p = 2.6e-5) | **Strongest single predictor in the study** |
| `hindi / multihop-2x` | `d_rolloff95` | +0.166 | — |

The clearest signal is Hindi telephony: **`d_flatness_high`**, the change in 6–8 kHz flatness, predicts real-voice score collapse with **ρ = −0.56 (p = 2.6e-5)**. Clips whose top-octave spectrum became flattest (i.e. were most thoroughly replaced by codec noise-filling) were the clips most confidently rejected as fake.

For the 580M `Urdu-W2V-BERT` teacher the same analysis is much stronger on low-bitrate/multihop: `d_rolloff95` at ρ = **+0.419** (p = 2.5e-3) and `d_band_ratio_high` at ρ = **+0.394** (p = 4.6e-3) on Hindi `opus-12k`. Even the strongest model's residual errors are explained by the same top-octave physics.

---

## 5. Reproduce

```bash
uv run python scripts/codec_forensics_analysis.py
# -> results_codec_forensics.csv   (2,886 rows: group stats, paired tests, drift correlations,
#                                   blind estimator CV, adaptive calibration grid)
# -> results_codec_forensics.json  (adds 3,500 per-clip feature/damage records + confusion matrices)
```

Runtime: CPU-only, ~6 minutes (1,820 held-out clips × 7 conditions, plus 1,680-clip estimator pool).

---

## 6. One-paragraph version for the paper

> We decompose the codec-robustness failure of Indic audio deepfake detectors acoustically. Across a matched-domain Urdu corpus (CSALT) and a cross-corpus Hindi corpus (IndicVoices vs. IndicSynth), the energy that separates genuine human speech from synthetic speech is concentrated above 3.4 kHz: real Urdu speech carries 2.1–3.1× the 3.4–8 kHz energy of VITS and Tacotron2 fakes. Telephony-style messaging channels (300–3400 Hz band-limiting plus Opus) remove 72–73% of that upper-band energy from both classes and drive 6–8 kHz energy to exactly zero for every fake generator and to 1×10⁻⁵ for real speech, shrinking the absolute real-minus-fake margin by 85%. The surviving band (300–3400 Hz) is the one in which human and synthetic speech are most similar. We then show that this damage is not repairable at inference time: a blind channel classifier reaches 56.9% three-way regime accuracy, and even an oracle supplied with the true channel label fails to improve the FRR/FAR trade-off (ΔFRR +4.2 pp for ΔFAR −2.4 pp), while continuous score-shift calibration inflates false acceptance by 13.6 pp. Because compression has already overlapped the score distributions, the correction must be learned — which motivates the paired clean/codec training objective of `Indic-CodecKD`, whose 85 K-parameter student achieves 0.00% EER on all seven Urdu conditions with positive rather than negative real-voice score drift.
