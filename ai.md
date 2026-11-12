# AI Literature Notes — Audio Deepfake Detection in Indian Languages (and after Compression)

**Project:** Codec-Invariant Audio Deepfake Detection (AASIST / AASIST-L)
**Prepared:** 9 November 2026
**Companion to:** `Audio Deepfake Detection Prior Implementations and Shortcomings.pdf`

This note answers one question for the team:

> Has anyone already done audio deepfake detection (ADD) in Indian languages, and has anyone done it **after compression**?

**Short answer:** Yes to both separately. Indian-language ADD is an active area (2022–2026), and codec-robust ADD is an active area (2023–2026). But the **exact intersection** — AASIST/AASIST-L on Hindi/Urdu voice notes after real WhatsApp/Telegram Opus/AAC compression, with false-positive control — **does not appear to have been published**. The closest works are **BhashaBluff** (Hindi/English + neural compression) and **Indic-CodecFake / SEA-CF** (Indic languages + neural audio codecs). Neither uses Opus/AAC at 12–32 kbps or multi-hop forwarding.

Also important: **our exact models have already been tested on Indian languages.** IndicSynth (ACL 2025) benchmarks AASIST and AASIST-L zero-shot on 12 Indian languages, and Munir et al. (ACL Findings 2024) fine-tune AASIST-L on Urdu. So "AASIST on Hindi/Urdu" is not novel by itself; "AASIST/AASIST-L on Hindi/Urdu **after messaging compression**, with FRR/FAR reported separately" still is.

**If you only read five papers:**
1. **IndicSynth** (ACL 2025) — AASIST/AASIST-L zero-shot on 12 Indian languages. Closest to our baseline.
2. **Munir et al.** (ACL Findings 2024) — AASIST-L fine-tuned on Urdu. Closest to our Urdu experiment.
3. **BhashaBluff** (IEEE TBIOM 2026) — Hindi/English + 7 neural compression techniques. Closest Indic + compression.
4. **Indic-CodecFake / SATYAM** (ACL Findings 2026) — 12 Indic languages + neural audio codecs. Closest Indic + codec.
5. **ADD-C / CCAF / PCL-NET** (2025–2026) — how the field measures codec robustness (telephony, Opus/AAC, neural codecs).

---

## 1. How to read this note

- **Indic / Indian languages** = Hindi, Urdu, Bengali, Tamil, Telugu, Malayalam, Kannada, Marathi, Gujarati, Punjabi, Odia, Assamese, Sanskrit, etc.
- **"Compression" is not one thing.** Prior work uses at least four different meanings:
  1. **Post-hoc conventional codecs** — MP3, AAC, Opus, AMR-WB, EVS, Speex, SILK, IVAS.
  2. **Neural audio codecs (NACs)** — EnCodec, DAC, SoundStream, SpeechTokenizer, FunCodec, AudioDec, SNAC, Mimi. These are used both to *compress* speech and to *generate* "CodecFakes".
  3. **Channel effects** — packet loss, jitter, resampling, telephony band-limiting (300–3400 Hz).
  4. **Model compression** — pruning/quantisation/distillation. This is **not** audio compression and is often confused with it in abstracts.
- Confidence levels are summarized in Section 11.
- "EER" below is always the paper's reported number. Numbers are **not directly comparable** across papers because datasets, languages, fakes, and thresholds differ.

---

## 2. Closest prior work at a glance

| Work | Languages | Audio compression studied | Model / size | Why it matters to us |
|---|---|---|---|---|
| **IndicSynth** (ACL 2025) | 12 Indic | **None** | AASIST, AASIST-L, RawNet2 | Already benchmarks **our exact models** on Indic data; no codec |
| **Munir et al.** (ACL Findings 2024) | Urdu | **None** | AASIST-L | Already fine-tunes **AASIST-L on Urdu**; no codec |
| **BhashaBluff** (IEEE TBIOM 2026) | Hindi, English, code-mixed | **7 neural compression techniques** | Benchmarks SOTA models | **Closest Indic + compression**, but not Opus/AAC messaging |
| **Indic-CodecFake + SATYAM** (ACL Findings 2026) | 12 Indic | **Neural audio codecs (NACs)** | 7B ALM (SATYAM) | **Closest Indic + codec-fake**, but not messaging codecs |
| **SEA-CF** (IJCAI 2026) | Hindi, Tamil + 4 SEA | **NACs** | Small ALM (GARUDA) | Same idea, SEA + Indic, lightweight model |
| **SEA-Spoof** (Interspeech 2026) | Hindi, Tamil + 4 SEA | **None** | AASIST, AASIST3, MoLEx | Cross-lingual baseline; no codec |
| **IndicFake + SAFARI-LLM** (TMLR 2025) | English + 17 Indic | **None** | 7B LLM | Large Indic dataset; no codec |
| **LRLspoof** (Interspeech 2026) | 66 languages incl. Indic | **None** | 11 CMs incl. AASIST3 | Shows language shift alone can break detectors |
| **MSS / WavSpeech-AASIST** (CBMI 2025; EAAI 2026) | Hindi, Urdu, English code-switch | **None** | AASIST-based | Code-switching is a real Indian condition; no codec |
| **CCAF** (2026 preprint) | English | **Opus 16 kbps + AAC** | AASIST / RawNet2 / CCAF | Closest **Opus/AAC** work, but not Indic |
| **ADD-C** (EUSIPCO 2025) | English | Telephony codecs + packet loss | GMM, LCNN, AASIST | Closest codec benchmark; no AAC/messaging |
| **PCL-NET** (2026 preprint) | English | NACs + MP3/AAC/Opus | XLS-R 300M | Best-known codec-consistency method; too big |
| **FP-NAC** (2026 preprint) | English | NACs + Opus/MP3 | AASIST / AASIST-L / RawNet2 | Codec design for forensics; not Indic |

**Bottom line from the table:** the only two works that combine **Indian languages + compression** are BhashaBluff and Indic-CodecFake/SEA-CF. Both study **neural codecs**, not the Opus/AAC messaging pipeline we care about.

---

## 3. Indian-language ADD datasets / benchmarks

| Dataset | Venue / year | Languages | Size | Fake generation | Compression? | Access |
|---|---|---|---|---|---|---|
| **IndicSynth** | ACL 2025 | 12 Indic: Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu | ~4,000 h, 989 speakers (456 F / 533 M) | XTTS-v2, VITS, FreeVC24; mimicry + diversity subsets | No | Public (CC BY-NC 4.0) |
| **IndicFake** | TMLR 2025 | English + 17 Indian languages across Indo-European, Dravidian, Sino-Tibetan | 4.2 M samples, 7,350 h | Multiple TTS/VC systems | No | Public project page |
| **BhashaBluff** | IEEE TBIOM 2026 | Hindi, English, code-mixed | ~2,500 h; 3.88 M samples; 21 generation methods | 21 methods | **7 neural compression techniques**; 4 noise types | Licence request (IAB-RUBRIC) |
| **Indic-CodecFake (ICF)** | ACL Findings 2026 | 12 Indic (from IndicSUPERB) | Real + NAC-resynthesised speech; seen/unseen NAC splits | 8 NAC families: DAC, EnCodec, SoundStream, SpeechTokenizer, FunCodec, AudioDec, SNAC, Mimi | **NAC compression/resynthesis** | Code + pipeline released |
| **SEA-Spoof** | Interspeech 2026 | Hindi, Tamil, Thai, Indonesian, Malay, Vietnamese | 711 h total (356 h spoof + 355 h bona fide) | 10 open-source + 4 commercial TTS/VC | No | Public (HF) |
| **SEA-CF** | IJCAI 2026 | Same 6 SEA languages, incl. Hindi/Tamil | Large NAC-resynthesised benchmark | 8 NAC families | **NAC compression/resynthesis** | Public |
| **MLADDC** | NeurIPS 2024 Workshop | 20 languages; 6-language Indian track | 400 K files, 1,125+ h | HiFi-GAN, BigVGAN; half-truth subset | No | Public tracks |
| **IndieFake** | arXiv 2025 | Indian English | 27.17 h; 50 speakers; 8,164 real + 11,396 fake | Amazon Polly, Play.ht, ElevenLabs | No | Public |
| **MSS** | CBMI 2025 / EAAI 2026 | Hindi, Urdu, English code-switching | 472,486 utterances; 154 speakers; 5 VC systems | FreeVC, Diff-HierVC, HierSpeech++, KNN-VC, SeedVC | No | Public (Kaggle/HF) |
| **HAV-DF** | arXiv 2024 | Hindi | 508 videos (200 real, 308 fake) | FaceSwap, lip-sync, voice cloning | No | Public |
| **Urdu Deepfake Dataset** | ACL Findings 2024 | Urdu | 20,451 bonafide + 16,830 fake utterances | Tacotron, VITS TTS | No | Public (CC BY-NC 4.0) |
| **BanglaFake** | arXiv 2025 | Bengali | 12,260 real + 13,260 fake utterances | VITS-based TTS | No | Public |
| **LRLspoof** | Interspeech 2026 | 66 languages, incl. many Indic | 2,732 h; 24 open-source TTS | TTS only (spoof-only corpus) | No | Public (HF) |
| **MLAAD** | IJCNN 2024; v10 2026 | 54 languages (Indic coverage to verify in v10) | 1,002.9 h; 175 TTS models | TTS | No | Public |
| **SpeechFake** | ACL 2025 | 46 languages (CommonVoice; Indic coverage to verify) | 3 M+ samples, 3,000+ h | 40 TTS/VC/NV tools | No | Public |

**Takeaway:** the data problem for Indian languages is largely solved for *clean* TTS/VC fakes. The data problem for *compressed* Indian-language fakes is **not** solved.

---

## 4. Indian-language ADD detectors and studies

| Work | Language(s) | Method | Key result | Compression? |
|---|---|---|---|---|
| **IndicSynth baseline study** (ACL 2025) | 12 Indic | AASIST, AASIST-L, RawNet2 trained on ASVspoof 2019 LA, evaluated zero-shot | AASIST EER: Hindi 42.0% (XTTS) / 81.8% (FreeVC); Urdu 62.8% / 78.1%. AASIST-L: Hindi 45.4% / 81.9%; Urdu 55.4% / 79.8% | No |
| **Munir et al.** (ACL Findings 2024) | Urdu | AASIST-L + RawNet2 on Tacotron/VITS fakes | AASIST-L EER ≈ 0.50% (VITS) and 0.52% (Tacotron); human AUC 0.63 | No |
| **Ambili & Roy** (ICITIIT 2022) | Hindi, Malayalam, Tamil, Telugu | MFCC + GMM/SVM/DNN; joint spoof detection + language ID | SVM 1.98% EER; DNN 1.19% EER | No |
| **Bhatia et al.** (arXiv 2022) | Hindi | Bicoherence phase/magnitude, MFCC, delta features; VGG16 and custom CNN | 99.83% (VGG16), 99.99% (CNN) accuracy on a curated set | No |
| **Chakravarty & Dua** (Multimedia Tools & Applications 2024) | Hindi | Improved feature extraction for impersonation attack detection | Reported improved Hindi impersonation detection | No |
| **SoundVerify** (IEEE CONECCT 2025) | Hindi | Transformer on mel-spectrograms + wav2vec2 speaker ID | Two-stage Hindi mimicry detection + speaker profiling | No |
| **Gaikawad & Ghosh** (IEEE ISPCC 2025) | Marathi, Hindi, Tamil, Telugu, Malayalam, Kannada | CNN + Transformer, mel/LFCC/wav2vec fusion; pruning/quantisation/KD for edge | 98.07% test accuracy; ~10 K samples/language | No |
| **AudioGuard** (IEEE ICCCNT 2024) | Telugu | MobileNetV2, ResNet50, VGG16, AlexNet | MobileNetV2 99.5% accuracy; Flask web app | No |
| **Tamil hybrid CNN** (IEEE WiSPNET 2025) | Tamil | Chromagram/MFCC/mel + CNN-LSTM, CNN-GRU, SVM | 97.42% validation accuracy (CNN-LSTM) | No |
| **Zero-Shot to Zero-Lies** (arXiv 2025) | Bengali | Zero-shot SSL/CNN/ViT; fine-tuned ResNet18, LCNN, ViT-B16, CNN-BiLSTM | Best zero-shot XLSR-53: 53.8% acc, 46.2% EER; best fine-tuned ResNet18: 79.17% acc, 24.35% EER | No |
| **Bangla prosodic/spectral** (Procedia CS 2026) | Bengali | RF, SVM, GB, LR, NB, KNN on prosodic + spectral features | GB best on full dataset | No |
| **BanglaVoiceGuard** (IEEE PECCI 2026) | Bengali | Deep spectral feature learning | Robust Bangla deepfake detection | No |
| **MSS / WavSpeech-AASIST** (CBMI 2025; EAAI 2026) | Hindi, Urdu, English code-switch | Wav2Vec2 + UniSpeech into AASIST | 0.38% / 0.99% / 2.46% EER on ASVspoof 2019 LA / 2021 LA / 2021 DF; multilingual training helps | No |
| **MFCC-EffNet** (BMVC 2025 workshop) | Urdu, Hindi, English code-switch | MFCC + spectrogram fusion, EfficientNetV2 + cross-attention | 250 K parameters; strong cross-dataset generalisation; edge-friendly | No |
| **Deepfake Urdu Audio Detection** (IEEE INMIC 2024) | Urdu | Spectral features for ASV | Deep learning detection for low-resource Urdu | No |
| **Explainable ADD** (IIT Madras, 2025 poster) | Hindi + MLAAD Indic + English | RawNet2, RawGAT-ST, AASIST, SSL W2V2, Conformer; 9 datasets, 8 metrics | SSL W2V2 best across Indian languages; notes compression as a real-world issue but does not test it | Mentions, no test |
| **Indic speech-encoder study** (arXiv 2026) | 22 Indic | AST, Vaani-FastConformer, Wav2vec2, Whisper, BEATs; 4 TTS systems | Language-discriminability vs spontaneity trade-off; OOD generalisation predicted by TTS embedding proximity | No |
| **LRLspoof** (Interspeech 2026) | 66 languages incl. Indic | 11 CMs incl. AASIST3, SSL-AASIST, W2V2-300/1B, SLS | Hindi spoof rejection ranged from 0% to 98% across CMs; language is an independent domain shift | No |
| **IndicFake + SAFARI-LLM** (TMLR 2025) | English + 17 Indic | Whisper + m-HuBERT fusion + LoRA LLaMA-7B | Strong cross-lingual transfer; 94.21% English→Japanese, 84.48% English→Chinese | No |
| **BhashaBluff** (IEEE TBIOM 2026) | Hindi, English, code-mixed | Benchmarks SOTA ADD models across bilingual/noise/compression axes | Substantial degradation under noise and compression | **Neural compression** |
| **Indic-CodecFake / SATYAM** (ACL Findings 2026) | 12 Indic | Whisper + TRILLsson, hyperbolic fusion, Qwen2-7B decoder | SATYAM 98.32% acc / 3.27% EER on ICF; AASIST in-domain 90.60% acc / 12.47% EER; AASIST trained on CodecFake drops to ~48% acc on ICF | **NACs** |
| **SEA-CF / GARUDA** (IJCAI 2026) | Hindi, Tamil + 4 SEA | Small ALM for codec-fake detection | Beats larger ALMs while lightweight | **NACs** |
| **SEA-Spoof** (Interspeech 2026) | Hindi, Tamil + 4 SEA | AASIST, AASIST3, MoLEx; fine-tuning | MoLEx 43.8% EER zero-shot → 0.2% after fine-tuning; Hindi 64.50% → 0.06% | No |

**Takeaway:** the Indic literature is broad but **almost entirely clean-audio**. AASIST/AASIST-L transfer poorly without adaptation (IndicSynth), but fine-tuning on in-language clean data can work very well (Munir et al. for Urdu; SEA-Spoof for Hindi/Tamil; MSS for code-switched speech).

---

## 5. Compression / codec-robust ADD (not Indic)

| Work | Codecs / compression | Model | Key result | Relevance |
|---|---|---|---|---|
| **ADD-C** (EUSIPCO 2025) | Telephony codecs + packet loss; multiple combinations | GMM, LCNN, AASIST | Baselines lose ~5.30% EER on average once codecs are applied; augmentation keeps EER flatter; needs ~1.83 M clips | Closest benchmark methodology; no AAC/messaging |
| **CCAF** (2026 preprint) | **Opus 16 kbps + AAC**, VoIP/streaming | AASIST, RawNet2, CCAF | CCAF 5.40% EER at 16 kbps Opus vs AASIST 21.30% and RawNet2 28.45% | **Closest Opus/AAC work**; English only |
| **PCL-NET** (2026 preprint) | 7 NACs + MP3/AAC/Opus at 12/24/48/96 kbps | XLS-R 300M | Average EER 28.67% → 12.77% under neural codecs; compressed bona fide often misclassified as fake | Best codec-consistency idea; too big, not Indic |
| **FP-NAC** (2026 preprint) | DAC, EnCodec, X-Codec, Opus, MP3 | AASIST, AASIST-L, RawNet2 | At 0.5 kbps, AASIST EER 63.47% → 13.66% with forensic-preserving codec | Codec design angle; not Indic |
| **MGATF** (2025 preprint) | AMR-WB, EVS, Opus, Speex, SILK, IVAS | 3.74 M model | 0.15% average EER on ADD-C; 10.34% EER in unseen severe conditions | Small + codec-robust; telephone codecs only |
| **AI4T** (Interspeech 2025) | AAC + Opus augmentation (50/50) | Wav2Vec2-XLS-R-2B features + logistic regression | 55% relative EER reduction on In-the-Wild (1.7% absolute); 63% on AI4T | Data-centric + codec augmentation; 8 languages (not Indic) |
| **SAFE Challenge system** (2025) | Task 2: AAC, MP3, Opus, resampling | AASIST + WavLM-Large + RawBoost | 2nd place in Task 1 and Task 3; Task 2 specifically tests compression | AASIST-based; 9 languages, not Indic |
| **Measuring robustness under corruption** (2025/2026) | 18 corruptions incl. EnCodec, MP3, AAC, noise | 10 models incl. foundation models | Most models robust to noise but vulnerable to compression; neural codecs hurt most | Confirms compression is the weak axis |
| **Hard-positive training** (Seo et al., Interspeech 2026) | Neural codecs | Not stated in abstract | Better robustness under neural codecs; key finding: compressed real speech drifts toward "fake" | Directly supports our FRR/FAR framing |
| **Joint pruning + KD** (He et al., 2026 preprint) | No audio codec testing ("compression" = model compression) | 317 M → 31.9 M | 7.83% EER In-the-Wild; 6.3× fewer FLOPs; FoR EER rises 14.89% → 22.44% | Model-size baseline; not audio codec |

**Takeaway:** codec-robust ADD is a real field, but the codecs studied are usually **telephony** (AMR-WB, EVS) or **neural** (EnCodec, DAC). **Opus/AAC messaging at 12–32 kbps with multi-hop forwarding is rare**, and essentially absent for Indian languages.

---

## 6. The exact intersection: Indian languages × compression

### 6.1 BhashaBluff — the closest Indic + compression work

- **Paper:** Ranjan, Vatsa, Singh, *BhashaBluff: A Dataset and Benchmark for Detecting Bilingual, Noisy, Compressed Deepfakes and Synthetic Audio*, IEEE Transactions on Biometrics, Behavior, and Identity Science, 2026. DOI: `10.1109/TBIOM.2026.3700531`.
- **Data:** ~2,500 h, 3.88 M samples, 21 generation methods; Hindi, English, and code-mixed speech; four environmental noise types.
- **Compression:** the abstract says **seven neural compression techniques**. It does **not** say WhatsApp/Telegram Opus/AAC transcoding, and the full text is paywalled — verify the exact codec list before citing it as a messaging-codec benchmark.
- **Why it matters:** it is the only work we found that explicitly evaluates ADD on **Hindi + compressed** audio.
- **Gap for us:** no Opus/AAC 12–32 kbps, no multi-hop forwarding, no AASIST/AASIST-L FRR/FAR breakdown, no on-device model.

### 6.2 Indic-CodecFake + SATYAM — the closest Indic + codec-fake work

- **Paper:** Girish, Akhtar, Phukan, Buduru, *Indic-CodecFake meets SATYAM: Towards Detecting Neural Audio Codec Synthesized Speech Deepfakes in Indic Languages*, Findings of ACL 2026. arXiv: `2604.19949`. DOI: `10.18653/v1/2026.findings-acl.2159`.
- **Data:** Indic-CodecFake (ICF), 12 Indic languages from IndicSUPERB; real speech is resynthesised through 8 NAC families (DAC, EnCodec, SoundStream, SpeechTokenizer, FunCodec, AudioDec, SNAC, Mimi); seen/unseen NAC splits.
- **Results:** SATYAM 98.32% accuracy / 3.27% EER; AASIST in-domain 90.60% / 12.47% EER; AASIST trained on English CodecFake drops to **~48% accuracy** on ICF.
- **Why it matters:** it is the clearest evidence that **Indic + codec artefacts** is its own hard problem, and that English-trained detectors fail.
- **Gap for us:** "codec" here means **neural audio codec used for generation**, not Opus/AAC used by messaging apps. SATYAM is also ~7B parameters and not phone-deployable.

### 6.3 SEA-CF — the lightweight follow-up

- **Paper:** Phukan, Girish, Akhtar, Buduru, *Bridging the SEA Gap: An Initial Benchmark for Neural Audio Codec-Synthesized Speech Deepfakes in South-East Asian Languages*, IJCAI 2026. DOI: `10.24963/ijcai.2026/791`.
- **Data:** Hindi, Tamil, Thai, Indonesian, Malay, Vietnamese; real speech from IndicSUPERB / Common Voice / GigaSpeech2 / Thai Dialect / VIVOS; NAC-resynthesised fakes.
- **Model:** GARUDA, a small ALM for codec-fake detection; beats larger ALMs while lightweight.
- **Gap for us:** again **NAC generation**, not messaging transcoding; no Opus/AAC 12–32 kbps; no multi-hop.

### 6.4 What is *not* covered anywhere we found

1. **Opus/AAC messaging transcodes for Indic languages.** No paper we found pushes Hindi/Urdu/Bengali/Tamil audio through `ffmpeg` Opus 12/16/32 kbps or AAC 32 kbps and evaluates AASIST/AASIST-L.
2. **Multi-hop forwarding.** WhatsApp/Telegram clips are often forwarded 1–3 times; no Indic study tests this.
3. **False positives on real compressed Indic speech.** Most Indic papers report accuracy/EER only; very few report FRR or "real voices flagged" at a fixed FAR. Seo et al. (Interspeech 2026) show this is exactly where compression hurts, but not for Indic.
4. **AASIST/AASIST-L under messaging codecs.** AASIST is routinely used as a baseline, but not in the Indic + Opus/AAC setting.
5. **A public, codec-labelled Indic benchmark.** BhashaBluff is licence-gated; ICF/SEA-CF are NAC-based; the Urdu dataset and IndicSynth are clean.

---

## 7. How our current numbers compare

Our `results.csv` (AASIST / AASIST-L, Hindi and Urdu, 200 examples, 50/50 real/fake):

| Language | Model | Clean EER | Opus 12k | Opus 16k | Opus 32k | AAC 32k |
|---|---|---|---|---|---|---|
| Hindi | AASIST | 93% | 91% | 92% | 92% | 93% |
| Hindi | AASIST-L | 75% | 77% | 79% | 76% | 78% |
| Urdu | AASIST | 87% | 86% | 87% | 87% | 86% |
| Urdu | AASIST-L | 59% | 61% | 61% | 59% | 58% |

Reference points from the literature:

| Setting | Paper | EER |
|---|---|---|
| AASIST, Hindi, XTTS-v2, no compression | IndicSynth (ACL 2025) | 42.0% |
| AASIST, Hindi, FreeVC24, no compression | IndicSynth (ACL 2025) | 81.8% |
| AASIST-L, Hindi, XTTS-v2, no compression | IndicSynth (ACL 2025) | 45.4% |
| AASIST-L, Hindi, FreeVC24, no compression | IndicSynth (ACL 2025) | 81.9% |
| AASIST, Urdu, XTTS-v2, no compression | IndicSynth (ACL 2025) | 62.8% |
| AASIST-L, Urdu, XTTS-v2, no compression | IndicSynth (ACL 2025) | 55.4% |
| AASIST-L, Urdu, VITS/Tacotron, clean, fine-tuned | Munir et al. (ACL Findings 2024) | ~0.5% |
| AASIST, English, Opus 16 kbps | CCAF (2026) | 21.3% |
| RawNet2, English, Opus 16 kbps | CCAF (2026) | 28.45% |
| PCL-NET, English, neural codecs, average | PCL-NET (2026) | 12.77% |

**Interpretation:**

- Our AASIST Hindi/Urdu EERs (87–93%) are **worse than IndicSynth's zero-shot AASIST numbers** (42–82%). That is plausible under severe domain shift, but it is extreme enough to warrant a sanity check.
- Our AASIST-L numbers (58–79%) are in the same broad range as IndicSynth's AASIST-L (45–86%), so they look more believable.
- **Compression barely moves our numbers** (AASIST Hindi 93% clean → 91–93% compressed; AASIST-L Urdu 59% clean → 58–61% compressed). So in the current setup the dominant failure is **zero-shot language/domain transfer, not codec compression**. That is an important finding for the project: fix language adaptation first, then measure the incremental codec effect.
- Munir et al.'s ~0.5% EER for AASIST-L on clean Urdu shows what **in-language fine-tuning** can do; our 59–61% shows the zero-shot gap. That gap is the opportunity.

### ⚠️ Sanity check before writing the paper

An EER **above 50%** means the detector is **anti-correlated** (it ranks fakes as more bonafide than real speech). Our AASIST rows are 87–93% EER with **FAR = 100%** — i.e., almost every fake is accepted as real. That can happen under domain shift, but it can also happen if:

1. the `real/` and `fake/` folders are swapped,
2. the score polarity is inverted, or
3. the threshold is fixed at 0 instead of at the EER point.

Quick check: if you flip the score sign, our EERs become roughly **7% (AASIST Hindi), 13% (AASIST Urdu), 25% (AASIST-L Hindi), 41% (AASIST-L Urdu)** — much closer to the literature. The fact that EER is almost **flat across clean and compressed conditions** makes a label/score problem more likely than codec sensitivity: real codec damage usually gets worse as bitrate drops. Before claiming "AASIST fails on Hindi/Urdu", verify folder labels, `bonafide_logit` vs `spoof_logit`, and the EER computation on a small held-out set. If the numbers survive that check, they are a strong result; if not, the current table may be an artefact.

Note: the official AASIST code maps `bonafide → 1`, `spoof → 0`, and uses `batch_out[:, 1]` as the bonafide score, so the convention in `aasist/predictor.py` is correct. The likely culprits are data labels or the fixed argmax threshold, not the model's output indexing.

---

## 8. What is genuinely novel (and how to word it)

We are **not** first on:
- Indian-language ADD (IndicSynth, IndicFake, BhashaBluff, ICF, SEA-Spoof, Urdu dataset, BanglaFake, etc.).
- AASIST/AASIST-L on Indian languages (IndicSynth, Munir et al., MSS).
- Codec-robust ADD (ADD-C, CCAF, PCL-NET, FP-NAC, MGATF).

We **may** be first on:
- **AASIST/AASIST-L evaluated on Hindi/Urdu after real Opus/AAC messaging transcodes at 12–32 kbps**, including multi-hop forwarding.
- **Reporting FRR (real voices flagged) separately from EER** on compressed Indic speech, at a fixed FAR.
- **A sub-5M-parameter, on-device-oriented detector** trained with codec-consistency for **Indic messaging channels**.

Suggested novelty sentence:

> "To the best of our knowledge, no prior work evaluates lightweight AASIST-family detectors on Hindi/Urdu speech after real WhatsApp/Telegram Opus/AAC transcoding, or reports the false-positive cost on genuine compressed Indic speech separately from EER. Prior Indic benchmarks (IndicSynth, IndicFake, BhashaBluff) and codec-fake benchmarks (Indic-CodecFake, SEA-CF) study clean or neural-codec conditions, not messaging-app transcodes."

Avoid "first ever" without a date-stamped search; say "we did not find" / "to the best of our search (Nov 2026)".

---

## 9. Recommended experiments and citations

### Experiments

1. **Label/score audit (1 day).** Confirm `real/` vs `fake/` folders, score polarity, and EER threshold on 20 examples. Re-run clean Hindi/Urdu with flipped scores to see if the numbers move to ~7–40% EER.
2. **Zero-shot baseline table.** Run AASIST and AASIST-L on **clean IndicSynth** (Hindi, Urdu, Bengali, Tamil, Telugu, etc.) and compare to IndicSynth Table 2. This will tell us whether our pipeline reproduces published zero-shot numbers.
3. **Messaging-codec sweep.** Opus 12/16/24/32 kbps, AAC 16/32/64 kbps, and 1–3 forward hops. Report EER, FRR@FAR=1%, FAR@FRR=1%, and "real voices flagged" per language.
4. **Fine-tune vs zero-shot.** Fine-tune AASIST-L on clean Indic data, then evaluate on compressed data. Compare to Munir et al. (Urdu) and SEA-Spoof fine-tuning (Hindi/Tamil).
5. **Codec augmentation.** Add Opus/AAC/RawBoost augmentation during training (AI4T-style) and measure FRR improvement.
6. **Distillation / small model.** If time permits, distill from XLS-R + AASIST (teacher) into AASIST-L or MFCC-EffNet-style student; compare against MGATF (3.74 M) and GARUDA (small ALM).

### Citations to add to the paper

- **Indic AASIST transfer:** IndicSynth (ACL 2025), Table 2.
- **Urdu AASIST-L:** Munir et al. (ACL Findings 2024).
- **Hindi/Urdu code-switching:** MSS (CBMI 2025 / EAAI 2026), MFCC-EffNet (BMVC 2025 workshop).
- **Indic + compression:** BhashaBluff (IEEE TBIOM 2026).
- **Indic + neural codecs:** Indic-CodecFake (ACL Findings 2026), SEA-CF (IJCAI 2026).
- **Cross-lingual gap:** SEA-Spoof (Interspeech 2026), LRLspoof (Interspeech 2026), DECRO/Ba et al. (WWW 2023).
- **Codec robustness:** ADD-C (EUSIPCO 2025), CCAF (2026), PCL-NET (2026), FP-NAC (2026), MGATF (2025), Seo et al. (Interspeech 2026).
- **Compression causes false positives:** PCL-NET; Seo et al.; CCAF.
- **AASIST baseline:** Jung et al. (ICASSP 2022).

---

## 10. Gaps and open problems

1. **No Opus/AAC messaging benchmark for Indic languages.** This is the clearest gap.
2. **Neural codecs ≠ messaging codecs.** BhashaBluff/ICF/SEA-CF study NACs; WhatsApp/Telegram use Opus/AAC. The artefacts and bitrates are different.
3. **Multi-hop forwarding is untested.** Real voice notes are re-encoded when forwarded; no Indic study measures this.
4. **False positives are under-reported.** Most papers report EER; few report "how many real voices get flagged" at a fixed FAR. This is exactly the failure mode compression creates.
5. **Language-specific cues are underexplored.** Hindi/Urdu/Tamil/Bengali have different phonetics, prosody, and code-switching patterns; a single multilingual model may hide per-language failures.
6. **Small models are rare.** SATYAM (~7B) and SAFARI-LLM (~7B) are not phone-deployable; MFCC-EffNet (250K) and GARUDA are exceptions, but neither is tested on Opus/AAC.
7. **Reproducibility is uneven.** Several 2025–2026 works are preprints or paywalled; BhashaBluff is licence-gated; PCL-NET/MGATF code availability is unclear.
8. **Dataset licensing.** IndicSynth is CC BY-NC 4.0; Urdu dataset is CC BY-NC 4.0; BhashaBluff requires a signed licence. Check before sharing transcoded copies.

---

## 11. Reliability notes

| Confidence | Works | Note |
|---|---|---|
| **Peer-reviewed, read from paper/abstract** | IndicSynth (ACL 2025), Munir et al. (ACL Findings 2024), MSS (CBMI 2025), MFCC-EffNet (BMVC 2025 workshop), SEA-CF (IJCAI 2026), Indic-CodecFake (ACL Findings 2026), SEA-Spoof (Interspeech 2026), LRLspoof (Interspeech 2026), AASIST (ICASSP 2022) | Safe to cite; check exact numbers in the PDF before quoting |
| **Peer-reviewed, abstract-only here** | SoundVerify (CONECCT 2025), Gaikawad & Ghosh (ISPCC 2025), AudioGuard (ICCCNT 2024), Tamil hybrid CNN (WiSPNET 2025), BanglaVoiceGuard (PECCI 2026), Deepfake Urdu Audio Detection (INMIC 2024), Bangla prosodic/spectral (Procedia CS 2026) | Main claim is fine; avoid quoting details not in the abstract |
| **Preprint** | IndieFake (arXiv 2025), HAV-DF (arXiv 2024), BanglaFake (arXiv 2025), Indic speech encoders (arXiv 2026), PCL-NET (arXiv 2026), FP-NAC (arXiv 2026), MGATF (2025 preprint), CCAF (2026 preprint) | Cite as preprint; check for camera-ready versions |
| **Abstract/paywalled** | BhashaBluff (IEEE TBIOM) | The "seven neural compression techniques" detail needs full-text verification |
| **Non-paper / not citable** | VoiceGuard (Hugging Face model card) | Claims WhatsApp/Telegram Opus/AAC robustness and IndicSynth Hindi/Tamil training, but no peer-reviewed paper or published numbers |

**Suspicious venue to double-check:** CCAF ("Resilient Forensics") appears on SSRN and on a journal page that does not look like a speech/forensics venue. The technical claim (AASIST 21.30% EER at 16 kbps Opus) is useful, but verify the peer-review status before citing it as established.

---

## 12. Reference list (with links)

### Indian-language datasets / benchmarks

1. Sharma, Ekbote, Gupta. **IndicSynth: A Large-Scale Multilingual Synthetic Speech Dataset for Low-Resource Indian Languages.** ACL 2025. https://aclanthology.org/2025.acl-long.1070/
2. Ranjan, Vatsa, Singh. **IndicFake Meets SAFARI-LLM: Unifying Semantic and Acoustic Intelligence for Multilingual Deepfake Detection.** TMLR 2025. https://mlanthology.org/tmlr/2025/ranjan2025tmlr-indicfake/ ; project: https://anonymousillusion.github.io/indicfake/
3. Ranjan, Vatsa, Singh. **BhashaBluff: A Dataset and Benchmark for Detecting Bilingual, Noisy, Compressed Deepfakes and Synthetic Audio.** IEEE TBIOM 2026. DOI: 10.1109/TBIOM.2026.3700531. Project: https://audioprotector.github.io/BhashaBluff.github.io/
4. Girish, Akhtar, Phukan, Buduru. **Indic-CodecFake meets SATYAM: Towards Detecting Neural Audio Codec Synthesized Speech Deepfakes in Indic Languages.** Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.2159/ ; arXiv: https://arxiv.org/abs/2604.19949
5. Phukan, Girish, Akhtar, Buduru. **Bridging the SEA Gap: An Initial Benchmark for Neural Audio Codec-Synthesized Speech Deepfakes in South-East Asian Languages.** IJCAI 2026. https://www.ijcai.org/proceedings/2026/791
6. Wu, Hou, Pan, Zhang, Sailor, Mondal. **SEA-Spoof: Bridging the Gap in Multilingual Audio Deepfake Detection for South-East Asia.** Interspeech 2026. arXiv: https://arxiv.org/abs/2509.19865
7. Shah, Purohit, Vaghera, Patil. **MLADDC: Multi-Lingual Audio Deepfake Detection Corpus.** NeurIPS 2024 Workshop on Audio Imagination. https://neurips.cc/virtual/2024/105760
8. Kumar, Verma, More. **IndieFake Dataset: A Benchmark Dataset for Audio Deepfake Detection.** arXiv 2025. https://arxiv.org/abs/2506.19014
9. Kaur, Buhari, Khandelwal, Tyagi, Sharma. **Hindi audio-video-Deepfake (HAV-DF): A Hindi language-based Audio-video Deepfake Dataset.** arXiv 2024. https://arxiv.org/abs/2411.15457
10. Hamza, Ilyas, Mir, Javed, Yousaf, Zoha. **MSS: A Multilingual Spoofed Speech Dataset with Code-Switching for Anti-Spoofing Measures.** CBMI 2025. DOI: 10.1109/CBMI66578.2025.11339326
11. Ilyas, Hamza, Mir, Javed, Yousaf, Zoha, Nawaz, Manzoor. **Multilingual code-switched spoofed speech detection using self-supervised learning models.** Engineering Applications of Artificial Intelligence 184(2):116398, 2026. DOI: 10.1016/j.engappai.2026.116398
12. Munir, Sajjad, Raza, Abbas, Azeemi, Qazi, Raza. **Deepfake Defense: Constructing and Evaluating a Specialized Urdu Deepfake Audio Dataset.** Findings of ACL 2024. https://aclanthology.org/2024.findings-acl.861/
13. Fahad, Asif, Sikder. **BanglaFake: Constructing and Evaluating a Specialized Bengali Deepfake Audio Dataset.** arXiv 2025. https://arxiv.org/abs/2505.10885
14. Borodin, Kudryavtsev, Maslov, Gorodnichev, Mkrtchian. **When Spoof Detectors Travel: Evaluation Across 66 Languages in the Low-Resource Language Spoofing Corpus.** Interspeech 2026. arXiv: https://arxiv.org/abs/2603.02364 ; dataset: https://huggingface.co/datasets/lab260/LRLspoof
15. Müller, Kawa, Choong, Casanova, Gölge, Müller, Syga, Sperl, Böttinger. **MLAAD: The Multi-Language Audio Anti-Spoofing Dataset.** IJCNN 2024; v10 2026. arXiv: https://arxiv.org/abs/2401.09512
16. Huang, Gu, Wang, Zhu, Qian. **SpeechFake: A Large-Scale Multilingual Speech Deepfake Dataset Incorporating Cutting-Edge Generation Methods.** ACL 2025. https://aclanthology.org/2025.acl-long.493/

### Indian-language detectors / studies

17. Ambili, Roy. **Multi Tasking Synthetic Speech Detection on Indian Languages.** ICITIIT 2022. DOI: 10.1109/ICITIIT54346.2022.9744221
18. Bhatia, Agrawal, Singh, Singh. **Detection of AI Synthesized Hindi Speech.** arXiv 2022. https://arxiv.org/abs/2203.03706
19. Chakravarty, Dua. **An improved feature extraction for Hindi language audio impersonation attack detection.** Multimedia Tools and Applications, 2024. DOI: 10.1007/s11042-023-18104-9
20. Furiya, Nair, Munshi, Kulkarni. **SoundVerify: Transformer-Based Detection and Profiling of Hindi Voice Impersonations.** IEEE CONECCT 2025. DOI: 10.1109/CONECCT65861.2025.11306677
21. Gaikawad, Ghosh. **A Robust and Lightweight CNN-Transformer Model for Audio Deepfake Detection in Indian Languages.** IEEE ISPCC 2025. DOI: 10.1109/ISPCC66872.2025.11039572
22. Karna, Haneesha, Jahanve, Pati, Balakrishnan. **AudioGuard: Deep Learning Based Telugu DeepFake Audio Detection.** IEEE ICCCNT 2024. DOI: 10.1109/ICCCNT61001.2024.10725692
23. Faheem M, Mohan G. **Comparative Study: Deepfake Detection in Tamil Speech using Hybrid Convolutional Networks.** IEEE WiSPNET 2025. DOI: 10.1109/WiSPNET64060.2025.11005318
24. **Zero-Shot to Zero-Lies: Detecting Bengali Deepfake Audio through Transfer Learning.** arXiv 2025. https://arxiv.org/abs/2512.21702 (authors not verified at time of writing)
25. Singha, Ghosh, Sufian. **Bangla Deepfake Audio Detection Using Prosodic and Spectral Features.** Procedia Computer Science 283:5014–5023, 2026. DOI: 10.1016/j.procs.2026.06.555
26. Hamza, Ilyas, Mir, Javed, Yousaf, Zoha. **Lightweight MFCC-EffNet for Spoofing Detection in Low-Resource South Asian Languages.** BMVC 2025 MAAAI Workshop. https://bmva-archive.org.uk/bmvc/2025/assets/workshops/MAAAI/Paper_7/paper.pdf
27. Sajjad, Alam, Nouman, Raja, Mir, Shaukat. **Deepfake Urdu Audio Detection using Spectral Features for Automatic Speaker Verification.** IEEE INMIC 2024. DOI: 10.1109/INMIC64792.2024.11004326
28. Singh, Raju, Krishnan, Ravindran. **Explainable Audio Deepfake Detection.** IIT Madras CeRAI poster, 2025. https://akankshasingh25.github.io/assets/pdf/Explainable_ADD.pdf
29. Rai, Kumar J, Pulikodan, Desai. **Evaluating Pre-trained Speech Encoders for Spontaneous Speech Detection and Out-of-Domain Synthetic Speech Generalisation in Indic Languages.** arXiv 2026. https://arxiv.org/abs/2608.12536
30. Sharma, Sharma, Gupta. **Task-Lens: Cross-Task Utility Based Speech Dataset Profiling for Low-Resource Indian Languages.** LREC 2026. https://aclanthology.org/2026.lrec-1.467.pdf

### Compression / codec-robust ADD

31. Shi et al. **Benchmarking Audio Deepfake Detection Robustness in Real-world Communication Scenarios (ADD-C).** EUSIPCO 2025. arXiv: https://arxiv.org/abs/2504.12423
32. Singh. **Resilient Forensics: A Cross-Channel Augmentation Framework for Detecting Compressed Deepfake Audio (CCAF).** 2026 preprint. SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6989336
33. Abdullah, Khan, Malik. **Exposing and Mitigating Neural Codec Vulnerabilities in Audio Deepfake Detection (PCL-NET).** arXiv 2026. https://arxiv.org/abs/2610.07216
34. Kim, Park, Koh, Lee. **Neural Audio Codec for Robust Audio Deepfake Detection (FP-NAC).** arXiv 2026. https://arxiv.org/abs/2609.39651
35. Shi et al. **MGATF: Multi-Granularity Adaptive Time-Frequency Attention Framework.** 2025 preprint. (No public code found.)
36. Combei, Stan, et al. **Unmasking real-world audio deepfakes: A data-centric approach (AI4T).** Interspeech 2025. arXiv: https://arxiv.org/abs/2506.09606
37. Ali, Subramani, Bollinani, Adupa, El-Loh. **Multilingual Dataset Integration Strategies for Robust Audio Deepfake Detection: A SAFE Challenge System.** arXiv 2025. https://arxiv.org/abs/2508.20983
38. **Measuring the Robustness of Audio Deepfake Detection under Real-World Corruption.** arXiv 2025/2026. https://arxiv.org/abs/2503.17577
39. Seo et al. **Hard Positive-targeted Training for Audio Deepfake Detection.** Interspeech 2026. (Details from prior notes; verify.)
40. He et al. **Task-Aware Joint Pruning and Distillation.** 2026 preprint. (Details from prior notes; verify.)

### Baselines / general

41. Jung, Heo, Tak, Shim, Chung, Lee, Yu, Evans. **AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks.** ICASSP 2022. arXiv: https://arxiv.org/abs/2110.01200
42. Müller, Dieckmann, Fröhlich, et al. **Does Audio Deepfake Detection Generalize? (In-the-Wild).** Interspeech 2022.
43. Tak, Todisco, Wang, Jung, Yamagishi, Evans. **Automatic Speaker Verification Spoofing and Deepfake Detection Using Wav2Vec 2.0 and Data Augmentation (RawBoost).** Odyssey 2022. arXiv: https://arxiv.org/abs/2202.12233
44. Ba, Wen, Cheng, Wang, Lin, Lu, Liu. **Transferring Audio Deepfake Detection Capability across Languages (DECRO).** WWW 2023. DOI: 10.1145/3543507.3583222

---

## 13. Search log (for reproducibility)

Searched (Nov 2026): ACL Anthology, arXiv, IEEE Xplore/DOI, OpenAlex, Semantic Scholar-indexed pages, NeurIPS/Interspeech/IJCAI proceedings pages, IAB-RUBRIC, Hugging Face datasets/model cards.

Representative queries:
- "audio deepfake detection Indian languages dataset"
- "Hindi/Urdu/Bengali/Tamil/Telugu deepfake audio detection"
- "Indic-CodecFake SATYAM"
- "BhashaBluff compressed deepfakes"
- "IndicSynth AASIST EER"
- "codec robust audio deepfake detection Opus AAC"
- "WhatsApp/Telegram voice note deepfake compression"
- "multilingual audio deepfake detection low-resource languages"

If you re-run this later, start with the **ACL Anthology** pages for IndicSynth, Indic-CodecFake, and Munir et al.; then **IEEE TBIOM** for BhashaBluff; then **arXiv** for LRLspoof/PCL-NET/FP-NAC/CCAF; then **IJCAI** for SEA-CF.

---

*If you find a newer paper that closes the Opus/AAC-Indic gap, update Sections 2, 6, and 8 first — those are the ones that determine our novelty claim.*
