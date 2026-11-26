"""Audio codec transcoder using FFmpeg to simulate messaging app compression (WhatsApp / Telegram).
Supports:
- Opus at bitrates 12k, 16k, 24k, 32k (typical of WhatsApp & Telegram voice notes)
- AAC at bitrates 16k, 32k, 64k
- Automatic resampling to 16 kHz mono
- Multi-hop transcoding (e.g. clean -> Opus 16k -> Opus 12k, simulating forwarded voice notes)
- Telephony channel simulation (300-3400 Hz bandpass + Opus 16k)
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union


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
    extra_args: Optional[list] = None,
) -> Path:
    """Transcode an audio file using FFmpeg.

    Args:
        input_path: Path to source audio file.
        output_path: Path to destination file. If None, creates a temporary file.
        codec: Audio codec ('opus', 'aac', 'mp3', or 'pcm_s16le').
        bitrate: Target bitrate (e.g. '12k', '16k', '24k', '32k').
        sample_rate: Target sample rate in Hz (default 16000 for AASIST).
        channels: Number of channels (default 1 for mono).
        extra_args: Additional FFmpeg arguments (e.g. ['-af', 'highpass=f=300']).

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
    ]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(output_path))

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


def transcode_multihop_to_wav_16k(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    hops: Sequence[Tuple[str, str]] = (("opus", "16k"), ("opus", "12k")),
) -> Path:
    """Simulate multi-hop forwarding of a voice note between messaging apps.

    Each hop re-encodes the *already compressed* audio with a lossy codec
    (Opus/AAC) and decodes it back to 16 kHz PCM before the next hop,
    exactly as happens when a WhatsApp/Telegram voice note is downloaded,
    re-uploaded and forwarded:

        Clean PCM -> [Hop 1: Opus 16k] -> [Hop 2: Opus 12k] -> 16 kHz PCM WAV

    Generation loss compounds: every hop adds new quantisation noise on
    top of the artefacts introduced by the previous hop.

    Args:
        input_path: Clean WAV input.
        output_path: Output WAV path. If None, a temporary file is created.
        hops: Sequence of (codec, bitrate) pairs applied in order.
            Default simulates 2-hop WhatsApp forwarding (Opus 16k -> Opus 12k).

    Returns:
        Path to the multi-hop transcoded 16 kHz mono WAV file.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not hops:
        raise ValueError("At least one (codec, bitrate) hop is required.")

    temp_files: list[Path] = []

    try:
        # Decode target of the final hop
        if output_path is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                output_path = Path(tmp_out.name)
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

        current = input_path
        for hop_idx, (codec, bitrate) in enumerate(hops):
            # 1. Encode the current waveform with the lossy codec
            with tempfile.NamedTemporaryFile(
                suffix=".ogg" if codec == "opus" else ".m4a", delete=False
            ) as tmp_comp:
                compressed_path = Path(tmp_comp.name)
            temp_files.append(compressed_path)

            transcode_audio(
                input_path=current,
                output_path=compressed_path,
                codec=codec,
                bitrate=bitrate,
                sample_rate=16000,
                channels=1,
            )

            # 2. Decode back to 16 kHz mono PCM so the next hop re-compresses PCM
            if hop_idx < len(hops) - 1:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                    decoded_path = Path(tmp_wav.name)
                temp_files.append(decoded_path)
            else:
                decoded_path = Path(output_path)

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(compressed_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                str(decoded_path),
            ]
            run_ffmpeg(cmd)
            current = decoded_path

        return Path(output_path)
    finally:
        for f in temp_files:
            if f.exists():
                f.unlink()


def transcode_telephony_opus_16k(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    lowcut: int = 300,
    highcut: int = 3400,
    bitrate: str = "16k",
) -> Path:
    """Simulate a traditional telephony channel followed by messaging compression.

    Applies the classic narrowband telephone filter chain
    (300 Hz highpass + 3400 Hz lowpass) while encoding with Opus at the
    requested bitrate, then decodes back to 16 kHz mono PCM WAV:

        Clean PCM -> 300-3400 Hz bandpass -> Opus 16k -> 16 kHz PCM WAV

    This models audio that travelled over a 2G/PSTN-style call before being
    shared as a voice note, and is the harshest conventional condition we test:
    it destroys spectral content below 300 Hz and above 3400 Hz *and* adds
    codec artefacts on top.

    Args:
        input_path: Clean WAV input.
        output_path: Output WAV path. If None, a temporary file is created.
        lowcut: Highpass cutoff in Hz (default 300, telephony lower edge).
        highcut: Lowpass cutoff in Hz (default 3400, telephony upper edge).
        bitrate: Opus bitrate (default '16k').

    Returns:
        Path to the band-limited, lossy-decoded 16 kHz mono WAV file.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        # 1. Bandpass-filter (telephony band) while encoding with Opus
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp_comp:
            compressed_path = Path(tmp_comp.name)

        audio_filter = f"highpass=f={lowcut},lowpass=f={highcut}"
        transcode_audio(
            input_path=input_path,
            output_path=compressed_path,
            codec="opus",
            bitrate=bitrate,
            sample_rate=16000,
            channels=1,
            extra_args=["-af", audio_filter],
        )

        # 2. Decode back to 16 kHz mono PCM WAV for model input
        if output_path is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                output_path = Path(tmp_out.name)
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
        return Path(output_path)
    finally:
        if compressed_path.exists():
            compressed_path.unlink()


# Canonical benchmark conditions: name -> callable that produces a 16 kHz WAV.
CONDITION_SPECS = {
    # Single-hop messaging codecs
    "opus-12k": ("single", "opus", "12k"),
    "opus-16k": ("single", "opus", "16k"),
    "opus-24k": ("single", "opus", "24k"),
    "opus-32k": ("single", "opus", "32k"),
    "aac-32k": ("single", "aac", "32k"),
    # Multi-hop forwarded voice note: WhatsApp std -> WhatsApp low bitrate
    "multihop-2x": ("multihop", (("opus", "16k"), ("opus", "12k"))),
    # Narrowband telephony channel + Opus 16k
    "telephony-opus16k": ("telephony", "16k"),
}


def transcode_condition(
    input_path: Union[str, Path],
    condition: str,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Dispatch the named benchmark condition to the right transcode chain.

    Supported conditions (see CONDITION_SPECS):
        'opus-12k', 'opus-16k', 'opus-24k', 'opus-32k', 'aac-32k',
        'multihop-2x' (Opus 16k -> Opus 12k), 'telephony-opus16k'.

    Args:
        input_path: Clean 16 kHz WAV input.
        condition: One of the condition names above (case-insensitive).
        output_path: Output WAV path. If None, a temporary file is created.

    Returns:
        Path to the condition-distorted 16 kHz mono WAV file.
    """
    condition = condition.lower().strip()
    if condition in ("clean", "none", ""):
        return Path(input_path)
    if condition not in CONDITION_SPECS:
        raise ValueError(
            f"Unknown condition '{condition}'. Supported: {sorted(CONDITION_SPECS)}"
        )

    spec = CONDITION_SPECS[condition]
    kind = spec[0]

    if kind == "single":
        _, codec, bitrate = spec
        return transcode_to_wav_16k(
            input_path, output_path=output_path, codec=codec, bitrate=bitrate
        )
    if kind == "multihop":
        _, hops = spec
        return transcode_multihop_to_wav_16k(
            input_path, output_path=output_path, hops=hops
        )
    if kind == "telephony":
        _, bitrate = spec
        return transcode_telephony_opus_16k(
            input_path, output_path=output_path, bitrate=bitrate
        )

    raise ValueError(f"Unhandled condition spec kind: {kind}")
