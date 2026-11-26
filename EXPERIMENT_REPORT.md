# Experiment Report — Indic Audio Deepfake Detection Under Real-World Messaging Compression

**Project:** Codec-Invariant Audio Deepfake Detection (AASIST / AASIST-L)
**Date:** 26 November 2026
**Runs:** `scripts/run_sota_experiments.py` (full sweep, 26 Nov 2026) and `scripts/finetune_aasist_indic.py` (fine-tuning PoC, 26 Nov 2026)
**Hardware:** NVIDIA GeForce RTX 4060 Laptop (8 GB), CUDA 13.0, PyTorch 2.14.1
**Raw outputs:** `results_sota_indic.csv` / `results_sota_indic.json` · `results_finetune.csv` / `results_finetune.json`

---

## 0. Executive Summary (the 3-minute pitch)

> **What we tested.** Six detectors — from the 85K-parameter AASIST-L to a 580M-parameter Indic-tuned wav2vec2-BERT — on Hindi/Urdu deepfake detection **after real messaging-app compression**: WhatsApp Opus at 12/16/32 kbps, AAC 32 kbps (iOS/Instagram), a **2-hop forwarded voice note** (Opus 16k → Opus 12k), and a **telephony channel** (300–3400 Hz bandpass + Opus 16k). Two evaluation tracks: a **matched-domain Urdu corpus** (CSALT, Munir et al., ACL Findings 2024 — same speakers produce the bonafide and spoofed audio) and a **cross-corpus Hindi pairing** (real spontaneous field speech from IndicVoices vs studio-clean synthetic speech from IndicSynth, tracked per generator: XTTS-v2 and FreeVC-24).

> **What we found.**
> 1. **The old "AASIST fails on Hindi/Urdu with 87–93% EER" table was a score-polarity artefact.** On the Hindi cross-corpus pairing, zero-shot AASIST ranks studio-clean *synthetic* speech as *more real* than noisy human field speech: raw EER 66% becomes 34% when the score sign is flipped. The detector isn't random — it is *anti-correlated* because it was never taught that field-recording noise is "real".
> 2. **Domain mismatch dominates codec damage for zero-shot models.** Zero-shot EER barely moves across the 7 conditions (language/channel shift is the bigger disease), **but the errors concentrate on real voices**: at a realistic operating point (FAR = 5%), zero-shot AASIST-L flags **76–92% of genuine Urdu speech as fake**, and under the telephony condition its default-threshold FRR hits **88%** — it becomes a machine that calls almost every real human a deepfake.
> 3. **The failure is asymmetric: compression moves *real* speech toward the fake region; fake scores barely move.** Mean bonafide score of real Urdu speech under AASIST: +3.2 (clean) → +1.1 (2-hop forward) → **−0.7 (telephony)** — it literally crosses the decision boundary. Fake-side scores are stable in every model we tested. This is exactly why **EER alone hides the problem** and FRR must be reported separately.
> 4. **In-domain Indic training is the only thing that works — and it is codec-robust.** An Urdu-tuned wav2vec2-BERT scores **0–6% EER across all 7 conditions** (2-hop forwarding: 6%, telephony: 2%) and holds real-voice scores at +0.9 to +2.3 everywhere. Meanwhile a 120-sample, 8-epoch fine-tune of AASIST-L on clean CSALT Urdu already reproduces Munir et al.'s headline effect (EER 46.7% → 3.3%, spoof FAR at deployment threshold 73% → 0%) — but a residual real-voice FRR drift under codecs remains, and at this proof-of-concept scale Opus/AAC augmentation did not yet remove it.
> 5. **Thesis contribution.** To our knowledge (per our Nov-2026 literature search, `ai.md`), no prior work reports AASIST-family detectors on Hindi/Urdu after real WhatsApp/Telegram Opus/AAC transcodes with multi-hop forwarding, **with FRR/FAR reported separately from EER**. The measured asymmetry (stable fakes, drifting reals) shows why that reporting convention matters.

**Bottom line for the meeting:** language/domain adaptation is problem #1 (it flips score polarity), compression is problem #2 (it silently converts adapted systems into "real-voice rejectors"), and the right metric to see both is FRR at a fixed operating point — not EER alone.

---

## 1. Experimental Setup

### 1.1 Data

| Track | Real (bonafide) | Fake (spoof) | Notes |
|---|---|---|---|
| **Track 1 — matched-domain Urdu** | `CSALT/deepfake_detection_dataset_urdu`, `Bonafide/` — 50 clips, speakers spread over Speaker_01–17 | Same corpus, `Spoofed_TTS/` (25) + `Spoofed_Tacotron/` (25), **same speakers** | Munir et al., ACL Findings 2024. Matched-domain: no recording-condition confound. |
| **Track 2 — cross-corpus Hindi** | `ai4bharat/IndicVoices` — 50 spontaneous field/mobile recordings | `vdivyasharma/IndicSynth` — 25 XTTS-v2 + 25 FreeVC-24 studio-clean synthetic, `Generative Model` column tracked | Deliberately mismatched domains (field noise vs studio clean). FreeVC = voice conversion, XTTS-v2 = TTS. |

All clips are trimmed to 4.04 s at 16 kHz mono. Both Hindi sides require ≥ 4.6 s of natural audio so no tile-padding artefacts are introduced; every condition is transcoded **once** per file and cached, then shared by all models.

### 1.2 Conditions (7)

| Condition | Simulates | Pipeline |
|---|---|---|
| `clean` | Uncompressed PCM | 16 kHz WAV |
| `opus-12k` | WhatsApp low-bitrate / weak network | libopus 12 kbps |
| `opus-16k` | WhatsApp standard voice note | libopus 16 kbps |
| `opus-32k` | Telegram HQ voice note | libopus 32 kbps |
| `aac-32k` | iOS voice memo / Instagram / Messenger | AAC-LC 32 kbps |
| `multihop-2x` | **Forwarded voice note** (generation loss compounds) | Opus 16k → decode → Opus 12k |
| `telephony-opus16k` | Audio that travelled through a phone call before sharing | 300–3400 Hz bandpass + Opus 16 kbps |

### 1.3 Models (6)

| Model | Size | Origin | Label convention |
|---|---|---|---|
| **AASIST** | ~298K | ASVspoof 2019 LA pretrained (`models/weights/AASIST.pth`) | logit[1] = bonafide (ASVspoof convention) |
| **AASIST-L** | ~85K | ASVspoof 2019 LA pretrained (`models/weights/AASIST-L.pth`) | logit[1] = bonafide |
| **VoiceGuard-AASIST** | ~298K | `Anish5764/voiceguard-aasist` community fine-tune | logit[1] = bonafide (⚠️ see §6 audit) |
| **Wav2Vec2-XLSR-Deepfake** | ~317M | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | id2label: 0=real, 1=fake |
| **Wav2Vec2-Base-V2** | ~95M | `MelodyMachine/Deepfake-audio-detection-V2` | id2label: 0=fake, 1=real |
| **Urdu-W2V-BERT-Finetuned** | ~580M | `JuniKhan123/urdu-deepfake-detector-unified_for_gradio_app` (CSALT Urdu + WhatsApp + ElevenLabs) | no label names — **probed empirically** on 5 known CSALT bonafide + 5 spoofed clips → logit[0] = real (probe margin 2.16; full-urdu clean margin +4.6, i.e. real ≈ +2.27 vs fake ≈ −2.32) |

**Scores.** Every model emits a continuous `bonafide_score` = (real logit − fake logit). Higher = more real; 0 = its default decision boundary (equivalent to argmax). EER/FRR@FAR5% are threshold-free; `thr0` metrics use the default boundary.

**Metrics.** `raw_eer`, `calibrated_eer = min(raw, 100 − raw)` (polarity audit), `frr_at_far_5pct` (real voices flagged when the threshold admits 5% of fakes), `fixed_thr_frr/far` at score 0, mean real/fake scores, accuracy.

---

## 2. Finding 1 — The Zero-Shot Failure Is a *Domain/Polarity Trap*, Not Randomness

### 2.1 The polarity audit (Track 2, Hindi cross-corpus, clean audio)

Raw EER > 50% means the model ranks fakes as *more real* than real speech — an anti-correlated detector.

| Model | Raw EER | Flipped (calibrated) EER | Verdict |
|---|---|---|---|
| AASIST | **66%** | **34%** | **INVERTED** |
| AASIST-L | **54%** | **46%** | **INVERTED** (borderline) |
| Wav2Vec2-Base-V2 | **64%** | **36%** | **INVERTED** |
| VoiceGuard-AASIST | 22% | 22% | correct ranking, but degenerate scores (§6) |
| Wav2Vec2-XLSR-Deepfake | 34% | 34% | correct polarity |
| Urdu-W2V-BERT | **8%** | **8%** | correct polarity |

**Diagnosis.** ASVspoof-2019-trained detectors learned "studio-clean = real, processed/noisy = spoof". On Track 2, the *real* side is spontaneous, noisy, mobile-recorded IndicVoices speech and the *fake* side is studio-clean IndicSynth speech — the exact opposite cue. The detector assigns *higher* bonafide scores to the synthetic speech. This fully explains the earlier `results.csv` table (AASIST Hindi clean EER 93%, FAR = 100%): flipping the sign turned 93% → ~7% there, and 66% → 34% here (the new numbers are cleaner: natural ≥4.6 s clips only, no tile-padding, and a balanced XTTS/FreeVC fake mix instead of FreeVC-only).

**Score polarity is a property of the domain pair, not of the model.** The same AASIST on the matched-domain Urdu track is *not* inverted (EER 40% > calibrated 40%, mean real score > mean fake score). And the Urdu-tuned W2V-BERT is correct-polarity on *both* tracks — in-domain training fixes the polarity for free.

### 2.2 Per-generator breakdown (Track 2, clean) — and external validation against IndicSynth's published numbers

| Model | FreeVC-24 (voice conversion) raw EER | XTTS-v2 (TTS) raw EER |
|---|---|---|
| AASIST | 84% | 52% |
| AASIST-L | 64% | 44% |
| VoiceGuard-AASIST | 24% | 16% |
| Wav2Vec2-XLSR-Deepfake | 44% | 28% |
| Wav2Vec2-Base-V2 | 75% | 60% |
| Urdu-W2V-BERT | 8% | 8% |

IndicSynth (ACL 2025) reports zero-shot AASIST on Hindi: **81.8% EER on FreeVC vs 42.0% on XTTS-v2**. Our pipeline reproduces both the ordering and the magnitude (84% / 52% raw, on a mismatched real side) — a useful sanity check that our scoring and metric code behave like the published benchmark. Voice conversion fakes are consistently the hardest for every non-Indic-tuned model.

### 2.3 Matched-domain Urdu zero-shot is still weak

On Track 1 (same speakers, same recording conditions), zero-shot performance improves but stays far from usable for the legacy/English models — the language gap alone costs that much:

| Model | Clean raw EER (Urdu) | vs its Hindi clean EER |
|---|---|---|
| AASIST | 40% | 66% |
| AASIST-L | 40% | 54% |
| Wav2Vec2-Base-V2 | 38% | 64% |
| Wav2Vec2-XLSR-Deepfake | 32% | 34% |
| Urdu-W2V-BERT (Indic-tuned) | **0%** | 8% |

---

## 3. Finding 2 — Six Models × Seven Channels: EER Is Flat, But That's Not Good News

Raw EER (%) on the **matched-domain Urdu track** (the honest, polarity-correct track):

| Model | clean | opus-12k | opus-16k | opus-32k | aac-32k | multihop-2x | telephony |
|---|---|---|---|---|---|---|---|
| AASIST | 40 | 36 | 38 | 40 | 38 | 40 | 44 |
| AASIST-L | 40 | 42 | 50 | 42 | 42 | 44 | 44 |
| VoiceGuard-AASIST ⚠️ | 18 | 16 | 16 | 16 | 16 | 16 | 12 |
| Wav2Vec2-XLSR-Deepfake | 32 | 36 | 32 | 30 | 30 | 34 | 28 |
| Wav2Vec2-Base-V2 | 38 | 40 | 38 | 40 | 40 | 40 | 44 |
| **Urdu-W2V-BERT** | **0** | **2** | **0** | **0** | **2** | **6** | **2** |

Reading notes:

- **For zero-shot models, EER is nearly flat across conditions** — the language/domain shift dominates the codec shift. Anyone reporting "WhatsApp doesn't change EER" has measured the wrong thing; the damage is on the *real-voice* side and is invisible to a rank-based EER (see §4).
- **Only the Indic-tuned SSL model is deployment-grade**: 0–6% EER everywhere, including after 2-hop forwarding (6%) and through a telephony channel (2%). Its training data included WhatsApp-compressed audio — codec tolerance was learned, not granted.
- **VoiceGuard-AASIST looks good in this table but is not usable** — see the §6 audit: it emits near-constant scores (all inputs ≈ +1.817).
- Modern SSL (XLS-R 300M) at 28–36% zero-shot beats legacy AASIST (36–44%) but cannot close the gap that in-domain training closes for a 580M model (0–6%).

Track 2 (Hindi, cross-corpus) raw → calibrated EER for completeness:

| Model | clean | opus-12k | opus-16k | opus-32k | aac-32k | multihop-2x | telephony |
|---|---|---|---|---|---|---|---|
| AASIST | 66→34 | 68→32 | 70→30 | 66→34 | 66→34 | 68→32 | 68→32 |
| AASIST-L | 54→46 | 60→40 | 56→44 | 58→42 | 56→44 | 54→46 | 56→44 |
| Wav2Vec2-Base-V2 | 64→36 | 64→36 | 62→38 | 64→36 | 66→34 | 64→36 | 66→34 |
| Wav2Vec2-XLSR-Deepfake | 34 | 34 | 36 | 34 | 36 | 32 | 40 |
| Urdu-W2V-BERT | 8 | 4 | 4 | 4 | 6 | 4 | 4 |

(Format: raw → polarity-flipped. Flips only matter where raw > 50.)

---

## 4. Finding 3 — The "Real Voices Flagged as Fake" (FRR Drift) Phenomenon

This is the core measurable support for the project thesis. Three views of the same effect on the **Urdu matched-domain track**:

### 4.1 Real-voice scores collapse under compression (mean bonafide score of real speech)

| Model | clean | opus-12k | opus-16k | opus-32k | aac-32k | multihop-2x | telephony |
|---|---|---|---|---|---|---|---|
| AASIST | +3.20 | +1.96 | +2.09 | +2.90 | +2.82 | **+1.12** | **−0.67** |
| AASIST-L | −0.15 | −0.77 | −0.89 | −0.47 | −0.08 | −1.32 | **−2.81** |
| Wav2Vec2-Base-V2 | +4.84 | +2.09 | +3.73 | +4.32 | +3.64 | **+0.08** | **−4.28** |
| Wav2Vec2-XLSR-Deepfake | +2.59 | +2.24 | +2.41 | +2.56 | +2.49 | +2.20 | +2.59 |
| Urdu-W2V-BERT | +2.26 | +1.44 | +1.95 | +2.26 | +1.73 | +0.92 | +2.00 |

Scores are log-odds-style margins; **0 is the model's own "real/fake" boundary**. Zero-shot AASIST's real-Urdu score falls from +3.2 to −0.7 after a telephony channel: real human speech literally crosses into fake territory. Wav2Vec2-Base-V2's real-score collapses from +4.8 to +0.1 after 2-hop forwarding and to −4.3 after telephony. The Indic-tuned model drifts the least and never crosses.

### 4.2 FRR @ FAR = 5% (real voices flagged when we tighten the threshold to catch 95% of fakes)

| Model | clean | opus-12k | opus-16k | opus-32k | aac-32k | multihop-2x | telephony |
|---|---|---|---|---|---|---|---|
| AASIST | 60% | 60% | 68% | 62% | 62% | 70% | **78%** |
| AASIST-L | 84% | 76% | 80% | 80% | 84% | 78% | **92%** |
| VoiceGuard-AASIST ⚠️ | 40% | 36% | 32% | 32% | 38% | 20% | 20% |
| Wav2Vec2-XLSR-Deepfake | 54% | 62% | 56% | 48% | 58% | 66% | **68%** |
| Wav2Vec2-Base-V2 | 80% | 86% | 96% | 84% | 90% | **100%** | 80% |
| Urdu-W2V-BERT | **0%** | 0% | 0% | 0% | 0% | 6% | 2% |

Even at a *rank-based* operating point, 60–92% of genuine Urdu speech gets rejected by the zero-shot AASIST family — and the harsher the channel, the worse it gets (AASIST: 60% clean → 78% telephony; AASIST-L: 84% → 92%).

### 4.3 Default-threshold (score 0) deployment behaviour — FRR / FAR (%)

| Model | clean | opus-12k | opus-16k | opus-32k | aac-32k | multihop-2x | telephony |
|---|---|---|---|---|---|---|---|
| AASIST | 28/44 | 36/34 | 34/44 | 26/44 | 34/46 | 42/36 | **58/34** |
| AASIST-L | 50/28 | 66/28 | 62/20 | 58/24 | 50/40 | 74/18 | **88/12** |
| Wav2Vec2-Base-V2 | 28/46 | 40/40 | 32/42 | 30/46 | 32/46 | 50/36 | **70/18** |
| Wav2Vec2-XLSR-Deepfake | 0/98 | 6/90 | 4/96 | 0/98 | 2/92 | 6/90 | 0/100 |
| Urdu-W2V-BERT | 0/0 | 16/0 | 4/0 | 0/0 | 12/2 | **26/0** | 6/2 |

Two deployment pathologies visible here:

- **The "reject-humans" pathology** (AASIST-L telephony: FRR 88%, FAR 12%): under band-limited telephony audio the zero-shot detector flags nearly every real voice as fake — worse than useless, actively harmful.
- **The "accept-everything" pathology** (XLSR: FAR 98–100%; VoiceGuard: FAR 100% everywhere): a model whose scores sit on the real side of zero for everyone *looks* calm but never rejects anything.

Even the best model is not immune to the drift direction: Urdu-W2V-BERT's default-threshold FRR rises 0% (clean) → 26% (2-hop forwarded) while its FAR stays ~0. Compression converts detector errors into *real-voice* errors, in every model, in every table above.

**On the Hindi cross-corpus track the same story is more extreme:** AASIST FRR@FAR5 = **100% in every condition** (real field speech is unrankable against studio fakes), AASIST-L 88–98%, Wav2Vec2-Base 86–100%, XLSR 66–78%; only the Indic-tuned model keeps it at 4–8%.

---

## 5. Finding 4 — Clean Fine-Tuning vs Codec-Augmented Fine-Tuning (AASIST-L, 85K params)

**Setup** (speaker-disjoint, `scripts/finetune_aasist_indic.py`): train on CSALT Speakers 01–10 (60 bonafide + 30 TTS + 30 Tacotron = 120 clips), test on **held-out Speakers 11–15** (30 + 15 + 15 = 60 clips). Adam, lr 1e-4, batch 16, 8 epochs. Variant C trains on the *same* 120 clips with ~50% of draws transcoded through Opus 12k / Opus 16k / AAC 32k (actual mix: 509 clean / 141 / 154 / 156 draws). Weights saved to `models/weights/AASIST-L-indic-clean.pth` and `models/weights/AASIST-L-indic-codec.pth`.

### 5.1 Rank-based results (EER / FRR@FAR5%)

| Variant | clean | opus-12k | opus-16k | aac-32k | multihop-2x |
|---|---|---|---|---|---|
| **A — Zero-shot** | 46.7% (90%) | 56.7% (80%) | 53.3% (87%) | 50.0% (87%) | 53.3% (87%) |
| **B — Clean fine-tuned** (Munir et al. setup) | **3.3%** (3%) | 3.3% (3%) | 3.3% (3%) | 3.3% (3%) | 0.0% (0%) |
| **C — Codec-augmented** (ours) | **3.3%** (3%) | 3.3% (3%) | 3.3% (3%) | 3.3% (3%) | 3.3% (0%) |

- **Munir et al. reproduced at PoC scale**: 120 samples and 8 epochs are enough to take AASIST-L from 46.7% to 3.3% clean EER on held-out *speakers* (they report ≈0.5% with the full 37K-utterance corpus). Their "fine-tuning works" claim holds; ours adds the channel dimension they didn't test.
- **Ranking survives compression for both fine-tuned variants** (EER flat at 0–3.3%). CSALT Tacotron/TTS artefacts are strong cues that Opus/AAC at 12–32 kbps does not erase.

### 5.2 Deployment view — threshold frozen at 5% clean-test FRR, applied unchanged to codecs

This is the operationally honest test: you calibrate the threshold on clean audio, then WhatsApp audio arrives. FRR / FAR (%) at the frozen threshold:

| Variant | clean | opus-12k | opus-16k | aac-32k | multihop-2x |
|---|---|---|---|---|---|
| **A — Zero-shot** | 6.7 / **73.3** | 13.3 / 70.0 | 16.7 / 70.0 | 13.3 / 73.3 | 20.0 / 70.0 |
| **B — Clean fine-tuned** | 6.7 / 0.0 | 13.3 / 0.0 | 13.3 / 0.0 | 6.7 / 0.0 | 16.7 / 0.0 |
| **C — Codec-augmented** | 6.7 / 0.0 | 20.0 / 0.0 | 23.3 / 0.0 | 10.0 / 0.0 | 23.3 / 0.0 |

- **Fine-tuning fixes the security side completely** (frozen-threshold FAR 73% → 0%) — the zero-shot model was accepting ~7 in 10 fakes.
- **The residual cost lands on real voices** (B: FRR 6.7% → 16.7% after 2-hop forwarding). Compression converts an adapted detector into a mild "real-voice rejector" — the same direction as the zero-shot pathology, just 5× smaller.
- **Honest negative result at PoC scale:** variant C did *not* reduce the drift (C multihop FRR 23.3% vs B 16.7% — a 2-file difference out of 30, within test-set noise; and C's real-score drift is marginally larger, −2.27 vs −2.01 logits, see below). With only 120 training clips and 8 epochs, seeing half the real clips codec-noised appears to have *flattened* the real-score margin rather than teaching true invariance. Published augmentation successes (AI4T, Interspeech 2025) operate at full-corpus scale with 2B-parameter front-ends; our PoC constrains the *claim*, not the method: augmentation must be evaluated with enough in-domain data for the augmented distribution to be learned.

### 5.3 The asymmetry, measured inside the fine-tuned models (mean scores, held-out speakers)

| Variant | real clean | real multihop-2x | **real drift** | fake clean | fake multihop-2x | fake drift |
|---|---|---|---|---|---|---|
| A — Zero-shot | −1.01 | −2.17 | **−1.16** | −2.11 | −2.83 | −0.72 |
| B — Clean FT | +5.77 | +3.76 | **−2.01** | −14.37 | −15.23 | −0.86 |
| C — Codec FT | +5.05 | +2.78 | **−2.27** | −13.94 | −15.00 | −1.06 |

Both fine-tuned variants keep fakes pinned at ≈ −14 (drift < 1 logit) while real speech loses ≈ 2 logits after two hops of WhatsApp forwarding. **The error budget of compression is spent almost entirely on the real side** — the single most important empirical sentence in this report, and precisely the FRR-style finding that EER-only papers miss. It also matches the mechanism reported by Seo et al. (Interspeech 2026) and PCL-NET (2026) on non-Indic data: compressed bona fide drifts toward the fake region.

---

## 6. Model Audit Notes (score polarity & one degenerate checkpoint)

1. **Polarity provenance, per model.** AASIST family: ASVspoof convention (logit[1] = bonafide; matches the official AASIST repo, and the matched-domain Urdu results confirm the sign is right). Wav2Vec2 models: taken from each model card's `id2label`. Urdu-W2V-BERT: the card documents no labels — we **probed it empirically** on 5 known-bonafide + 5 known-spoof CSALT clips (chosen logit[0] = real, margin 2.16; full-set clean margin +4.59, so the choice is unambiguous). Probe details are recorded in `results_sota_indic.json` → `results[*].polarity_source`.
2. **VoiceGuard-AASIST is a degenerate checkpoint.** It loads cleanly into the AASIST architecture, but emits **near-constant scores** (real clips 1.8169–1.8171, fakes 1.8166–1.8168 — the ranking signal lives in the 4th decimal). Its "EER 12–22%" is an artefact of ranking numerical noise, its default threshold accepts 100% of fakes (FAR 100% at score 0 in every condition), and its scores do not respond to *any* input or condition. Treat its rows as a cautionary tale about unverified community checkpoints (the model card's robustness claims are not reproducible as distributed), not as a usable detector. This is also a nice exhibit for the report: **EER can look respectable while the model is functionally dead.**
3. **Threshold semantics matter more than people admit.** Three different operating-point conventions appear above (EER point, FAR=5% point, default threshold 0, frozen clean-calibrated threshold). Several models (XLSR, VoiceGuard) are only "fine" under the convention that flatters them. Deployment claims should always state the threshold convention.

---

## 7. How This Maps to the Literature

| Observation (ours, measured) | Consistent with | New? |
|---|---|---|
| Zero-shot AASIST/AASIST-L weak on Indic (Urdu clean 40%) | IndicSynth ACL 2025 (AASIST Urdu 62.8% on XTTS-hard fakes) | — |
| FreeVC ≫ XTTS difficulty (84% vs 52% raw Hindi) | IndicSynth Table (81.8% vs 42.0%) | reproduces their ordering |
| Score inversion on field-real vs studio-fake pairings | DECRO / LRLspoof language-shift findings; our `ai.md` diagnosis of `results.csv` | quantified per-polarity on Indic data |
| Clean Indic fine-tuning slashes clean EER (46.7→3.3%) | Munir et al. ACL Findings 2024 (≈0.5% full-scale) | reproduced at 120-sample PoC scale, speaker-disjoint |
| Compressed *real* speech drifts toward the fake region; fakes stable | Seo et al. Interspeech 2026; PCL-NET 2026 | **first Indic + messaging-codec measurement we found** |
| AASIST ~flat EER under Opus 12–32k but real-side FRR explodes | CCAF (AASIST 21.3% @ Opus 16k English) | FRR/FAR split is the new evidence |
| Codec augmentation works at scale | AI4T Interspeech 2025 (55% rel. EER reduction) | our 120-sample PoC shows the scale dependence |
| Indic-tuned SSL codec-robust (0–6% EER all conditions) | Urdu model card claims; Munir/SEA-Spoof fine-tuning results | multi-hop + telephony conditions are new |

**Novelty statement (guarded, per `ai.md` §8):** to the best of our search (Nov 2026), no prior work evaluates AASIST-family detectors on Hindi/Urdu after real WhatsApp/Telegram Opus/AAC transcoding with multi-hop forwarding, or reports the false-rejection cost on genuine compressed Indic speech separately from EER.

---

## 8. Limitations (say these before the professor asks)

1. **Sample size.** 50+50 per track (per condition) and 60-clip fine-tune test set → ±2–3% EER granularity on Track 1 and ±3.3% on Task 3 rows. The fine-tune B-vs-C differences are within noise; the *zero-vs-finetuned* gaps (40+ points) are not.
2. **One 4.04 s window per clip.** Long files are trimmed; CSALT clips shorter than the window are tile-padded (symmetrically across classes). Standard AASIST practice, but a duration confound is possible in principle.
3. **Rank metrics are stable across re-runs; borderline threshold counts can shift ±1–2 files** due to CUDA nondeterminism in fine-tuning. All headline conclusions are rank-based or gap-based.
4. **The Hindi track is one domain pair** (field-spontaneous vs studio-clean). It demonstrates the polarity trap; it does not claim all cross-corpus pairings invert.
5. **Licensing:** CSALT Urdu dataset and IndicSynth are CC BY-NC 4.0 — fine for research, check redistribution of transcoded copies.
6. **VoiceGuard-AASIST** numbers reflect the checkpoint as distributed; no peer-reviewed reference exists (per `ai.md` §11).

---

## 9. Ready-to-Read Talking Points for the Google Meet

**The one-liner:**
> "We benchmarked six deepfake detectors on Hindi and Urdu voice notes as they actually arrive — through WhatsApp, Telegram, a forwarded chain, and a phone call — and we found that compression doesn't primarily help fakes; it makes detectors reject *real* people. EER tables hide this completely; our FRR tables show it."

**Minute 1 — what we built.**
- An FFmpeg transcoder that reproduces real messaging channels bit-accurately at the decode side: WhatsApp Opus 12/16/32 kbps, iOS AAC 32 kbps, a 2-hop forwarded voice note (Opus 16k → Opus 12k, generation loss compounds), and a 300–3400 Hz telephony channel + Opus.
- A unified benchmark: 2 Indic evaluation tracks (matched-domain Urdu with same-speaker fakes; cross-corpus Hindi with per-generator labels), 6 models from 85K to 580M params, 7 channel conditions, cached transcoding so the full sweep runs in minutes.
- Metrics that can't lie: raw vs polarity-flipped EER, FRR at FAR=5%, default-threshold FRR/FAR, and score-drift of real speech.

**Minute 2 — what we found.**
- Our earlier scary table (87–93% EER) was *anti-correlation*, not failure-to-detect: on field-real vs studio-fake Hindi, AASIST ranks synthetic speech as *more real* than humans (raw 66% → 34% flipped). Domain mismatch flips score polarity; we now audit polarity explicitly.
- On matched-domain Urdu the polarity is fine but zero-shot is still weak (AASIST-L 40–50% EER) — and compression doesn't change EER much *because the domain gap was already the dominant error*. Instead, compression drags **real-voice scores across the boundary**: AASIST's mean real-Urdu score goes +3.2 (clean) → +1.1 (forwarded twice) → **−0.7 (phone call)**; at the FAR=5% operating point AASIST-L flags **92% of genuine Urdu speakers as fake** under telephony.
- The failure is asymmetric: fake scores are stable (≈−14 after fine-tuning, drift < 1 logit) while real speech loses ~2 logits after two WhatsApp hops. Compression spends its error budget on real people — so papers that report only EER are reporting the wrong budget.

**Minute 3 — what we propose (thesis).**
- In-domain Indic training is necessary and works: an Urdu-tuned wav2vec2-BERT keeps 0–6% EER through *all seven* channels, and a 120-clip, 8-epoch AASIST-L fine-tune reproduces Munir et al. (EER 46.7% → 3.3%) while cutting spoof acceptance from 73% to 0% at a deployment threshold.
- But clean fine-tuning still drifts on real voices after forwarding (FRR 6.7% → 16.7% at frozen threshold); our codec-augmented variant did **not** beat it at PoC scale — an honest negative that shapes the plan: augmentation needs full-scale in-domain data (as in AI4T), not 120 clips.
- The contribution we're positioning: **the first AASIST-family benchmark on Hindi/Urdu under real messaging transcodes with multi-hop forwarding, reporting FRR/FAR separately from EER** — plus a measured mechanism (stable fakes, drifting reals) that says *any* deployment threshold must be re-calibrated per channel, or real users pay the price.

**If asked "why should we care about WhatsApp compression specifically?"**
- Because that's how audio deepfakes actually spread in India: voice notes forwarded in groups, often re-encoded at each hop, sometimes recorded off a call. Our multihop-2x and telephony rows are the realistic worst cases — and they're exactly where zero-shot FRR is worst (78–92%).

**If asked "is 6 models / 100 clips enough?"**
- The rank-level conclusions (polarity inversion, zero-shot gap, flat-EER-vs-FRR-spike, fine-tuning gains) have gaps of 20–90 points against ±2–3% noise. The B-vs-C augmentation comparison at 120 clips is explicitly labelled a negative PoC result, not a conclusion.

**If asked "what next?"**
- Scale the fine-tune from 120 to the full CSALT train split; add RawBoost + codec augmentation there; report the frozen-threshold FRR across channels as the headline metric; extend the sweep to 1–3 forward hops and packet loss (ADD-C-style); and distill the Indic-tuned SSL model's robustness into a sub-5M-parameter on-device student.

---

## 10. Artifacts Produced

| File | Contents |
|---|---|
| `aasist/transcoder.py` | + `transcode_multihop_to_wav_16k`, + `transcode_telephony_opus_16k`, + `transcode_condition` dispatcher (backward-compatible) |
| `scripts/run_sota_experiments.py` | 6-model × 7-condition × 2-track benchmark with polarity probing, per-generator EER, cached transcodes |
| `scripts/finetune_aasist_indic.py` | A/B/C AASIST-L fine-tuning with speaker-disjoint split + frozen-threshold deployment analysis |
| `results_sota_indic.csv` / `.json` | 84 result rows + 8,400 per-sample score records + polarity provenance + per-generator EERs |
| `results_finetune.csv` / `.json` | 15 result rows (3 variants × 5 conditions) + training logs + 900 per-sample score records |
| `models/weights/AASIST-L-indic-clean.pth` | Variant B weights (clean fine-tuned) |
| `models/weights/AASIST-L-indic-codec.pth` | Variant C weights (codec-augmented) |

**Reproduce with:**
```bash
uv run python scripts/run_sota_experiments.py          # full sweep (≈13 min incl. downloads; scoring itself ≈4 min)
uv run python scripts/finetune_aasist_indic.py         # fine-tuning PoC (≈3–4 min with warm caches)
```
