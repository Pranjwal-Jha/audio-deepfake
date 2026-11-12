"""Audio codec transcoder using FFmpeg to simulate messaging app compression (WhatsApp / Telegram).
Supports:
- Opus at bitrates 12k, 16k, 24k, 32k (typical of WhatsApp & Telegram voice notes)
- AAC at bitrates 16k, 32k, 64k
- Automatic resampling to 16 kHz mono
- Multi-hop transcoding (e.g. clean -> Opus 16k -> AAC 32k)
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Union, Optional


def run_ffmpeg(cmd: list) -> subprocess.CompletedProcess:
    """Run an ffmpeg command line safely."""
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed with return code {res.returncode}:\n{res.stderr}")
    return res


def transcode_audio(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    codec: str = "opus",
    bitrate: str = "16k",
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Transcode an audio file using FFmpeg.

    Args:
        input_path: Path to source audio file.
        output_path: Path to destination file. If None, creates a temporary file.
        codec: Audio codec ('opus', 'aac', 'mp3', or 'pcm_s16le').
        bitrate: Target bitrate (e.g. '12k', '16k', '24k', '32k').
        sample_rate: Target sample rate in Hz (default 16000 for AASIST).
        channels: Number of channels (default 1 for mono).

    Returns:
        Path to the transcoded audio file.
    """
    input_path = Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    codec_lower = codec.lower()
    if codec_lower == "opus":
        ffmpeg_codec = "libopus"
        suffix = ".ogg"
    elif codec_lower == "aac":
        ffmpeg_codec = "aac"
        suffix = ".m4a"
    elif codec_lower == "mp3":
        ffmpeg_codec = "libmp3lame"
        suffix = ".mp3"
    elif codec_lower in ("wav", "pcm"):
        ffmpeg_codec = "pcm_s16le"
        suffix = ".wav"
    else:
        ffmpeg_codec = codec
        suffix = ".wav"

    if output_path is None:
        temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        output_path = Path(temp_file.name)
        temp_file.close()
    else:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output
        "-i",
        str(input_path),
        "-c:a",
        ffmpeg_codec,
        "-b:a",
        str(bitrate),
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_path),
    ]

    run_ffmpeg(cmd)
    return output_path


def transcode_to_wav_16k(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    codec: str = "opus",
    bitrate: str = "16k",
) -> Path:
    """Simulate transmission over lossy codec (Opus/AAC) and decode back to standard 16kHz WAV.

    This represents the real-world pipeline:
    Speech -> Encoded by WhatsApp/Telegram (Opus @ 16kbps) -> Decoded by device to PCM -> Detector.

    Args:
        input_path: Clean WAV input.
        output_path: Output WAV path (decoded from compressed stream).
        codec: Lossy codec to simulate ('opus' or 'aac').
        bitrate: Compressed bitrate ('12k', '16k', '24k', '32k').

    Returns:
        Path to the lossy-decoded 16kHz WAV file.
    """
    input_path = Path(input_path)

    # 1. Encode to lossy format
    with tempfile.NamedTemporaryFile(suffix=".ogg" if codec == "opus" else ".m4a", delete=False) as tmp_comp:
        compressed_path = Path(tmp_comp.name)

    try:
        transcode_audio(
            input_path=input_path,
            output_path=compressed_path,
            codec=codec,
            bitrate=bitrate,
            sample_rate=16000,
            channels=1,
        )

        # 2. Decode back to PCM WAV (16kHz mono) for model input
        if output_path is None:
            tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            output_path = Path(tmp_wav.name)
            tmp_wav.close()
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(compressed_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            str(output_path),
        ]
        run_ffmpeg(cmd)
        return output_path
    finally:
        if compressed_path.exists():
            compressed_path.unlink()
