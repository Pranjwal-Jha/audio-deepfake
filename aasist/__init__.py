"""AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks."""

from aasist.model import AASIST
from aasist.config import AASIST_CONFIG, AASIST_L_CONFIG
from aasist.predictor import AASISTPredictor
from aasist.transcoder import transcode_audio, transcode_to_wav_16k
from aasist.metrics import compute_eer, compute_det_curve, compute_classification_metrics

__all__ = [
    "AASIST",
    "AASIST_CONFIG",
    "AASIST_L_CONFIG",
    "AASISTPredictor",
    "transcode_audio",
    "transcode_to_wav_16k",
    "compute_eer",
    "compute_det_curve",
    "compute_classification_metrics",
]
