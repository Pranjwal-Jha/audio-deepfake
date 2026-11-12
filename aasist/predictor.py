"""High-level Predictor and Inference interface for AASIST and AASIST-L."""

from pathlib import Path
from typing import Union, List, Dict, Any, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import Tensor

from aasist.config import AASIST_CONFIG, AASIST_L_CONFIG
from aasist.model import AASIST
from aasist.transcoder import transcode_to_wav_16k


def pad_or_trim(x: np.ndarray, max_len: int = 64600) -> np.ndarray:
    """Pad (by repeating) or trim raw audio waveform to fixed length of 64,600 samples (~4.04s at 16kHz)."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, num_repeats)[:max_len]
    return padded_x


class AASISTPredictor:
    """Wrapper class for running inference with AASIST and AASIST-L models."""

    def __init__(
        self,
        model_type: str = "AASIST",
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ):
        """Initialize the predictor.

        Args:
            model_type: 'AASIST' or 'AASIST-L'.
            weights_path: Path to .pth weights file. If None, resolves from default weights dir.
            device: 'cuda', 'cpu', or None (auto-detects CUDA).
        """
        self.model_type = model_type.upper()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.model_type == "AASIST":
            self.config = AASIST_CONFIG
            default_weights = Path(__file__).parent.parent / "models" / "weights" / "AASIST.pth"
        elif self.model_type in ("AASIST-L", "AASIST_L"):
            self.config = AASIST_L_CONFIG
            default_weights = Path(__file__).parent.parent / "models" / "weights" / "AASIST-L.pth"
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Expected 'AASIST' or 'AASIST-L'.")

        self.weights_path = Path(weights_path) if weights_path else default_weights
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weight file not found: {self.weights_path}")

        # Instantiate model architecture
        self.model = AASIST(self.config).to(self.device)

        # Load weights
        state_dict = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def preprocess_audio(self, audio_path: Union[str, Path]) -> Tensor:
        """Load audio file, ensure 16kHz mono, and pad/trim to 64600 samples."""
        audio_path = Path(audio_path)
        data, sr = sf.read(str(audio_path))

        # Convert stereo to mono if necessary
        if data.ndim > 1:
            data = np.mean(data, axis=1)

        # Resample to 16kHz if needed
        if sr != 16000:
            import librosa
            data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

        # Pad or trim to 64600 samples (~4 seconds)
        data_pad = pad_or_trim(data, max_len=self.config["nb_samp"])
        tensor_audio = torch.from_numpy(data_pad).float().unsqueeze(0)  # (1, 64600)
        return tensor_audio

    @torch.no_grad()
    def predict(
        self,
        audio_path: Union[str, Path],
        simulate_codec: Optional[str] = None,
        bitrate: str = "16k",
    ) -> Dict[str, Any]:
        """Classify a single audio file as Bonafide (Real) or Spoof (Fake).

        Args:
            audio_path: Path to audio file (.wav, .flac, .mp3, .ogg, etc.)
            simulate_codec: Optional lossy codec ('opus', 'aac') to simulate messaging compression.
            bitrate: Target bitrate for simulation (e.g. '12k', '16k', '24k', '32k').

        Returns:
            Dict containing:
                - label: 'bonafide' (real) or 'spoof' (fake)
                - is_real: bool
                - bonafide_score: raw logit (higher = more likely real)
                - bonafide_prob: probability in [0, 1]
                - spoof_prob: probability in [0, 1]
                - embedding: latent feature vector (shape 160)
        """
        eval_path = Path(audio_path)
        temp_file = None

        if simulate_codec:
            temp_file = transcode_to_wav_16k(eval_path, codec=simulate_codec, bitrate=bitrate)
            eval_path = temp_file

        try:
            inp = self.preprocess_audio(eval_path).to(self.device)
            embedding, logits = self.model(inp)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            logits_np = logits.squeeze(0).cpu().numpy()

            spoof_logit, bonafide_logit = float(logits_np[0]), float(logits_np[1])
            spoof_prob, bonafide_prob = float(probs[0]), float(probs[1])

            # In ASVspoof, index 1 is bonafide, index 0 is spoof
            is_real = bonafide_logit > spoof_logit
            label = "bonafide" if is_real else "spoof"

            return {
                "label": label,
                "is_real": is_real,
                "bonafide_score": bonafide_logit,
                "bonafide_prob": bonafide_prob,
                "spoof_prob": spoof_prob,
                "embedding": embedding.squeeze(0).cpu(),
            }
        finally:
            if temp_file is not None and temp_file.exists():
                temp_file.unlink()

    @torch.no_grad()
    def predict_batch(
        self,
        audio_paths: List[Union[str, Path]],
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Classify a list of audio files in batches for efficiency."""
        results = []
        for i in range(0, len(audio_paths), batch_size):
            batch_files = audio_paths[i : i + batch_size]
            tensors = [self.preprocess_audio(f) for f in batch_files]
            batch_tensor = torch.cat(tensors, dim=0).to(self.device)

            embeddings, logits = self.model(batch_tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            logits_np = logits.cpu().numpy()

            for j in range(len(batch_files)):
                spoof_logit, bonafide_logit = float(logits_np[j, 0]), float(logits_np[j, 1])
                spoof_prob, bonafide_prob = float(probs[j, 0]), float(probs[j, 1])
                is_real = bonafide_logit > spoof_logit
                results.append(
                    {
                        "file": str(batch_files[j]),
                        "label": "bonafide" if is_real else "spoof",
                        "is_real": is_real,
                        "bonafide_score": bonafide_logit,
                        "bonafide_prob": bonafide_prob,
                        "spoof_prob": spoof_prob,
                    }
                )
        return results
