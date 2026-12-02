"""Prepare local audio uploads for both native and PyTorch inference backends.

PCM/float WAV retains its original samples. Other supported containers are
decoded by FFmpeg to a bounded 44.1 kHz float WAV, preserving mono/stereo and
downmixing wider layouts to stereo. No Python audio dependencies are required.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

from wav_io import audio_info as wav_info


AUDIO_EXTENSIONS = ("wav", "wave", "mp3", "flac", "m4a", "aac", "ogg", "oga",
                    "opus", "aif", "aiff", "aifc", "wma", "webm")
NATIVE_EXTENSIONS = ("wav", "wave")
DECODE_TIMEOUT_S = 120
DECODE_RATE = 44100
# Restrict container detection to local audio containers, excluding playlists.
DEMUXERS = "wav,mp3,flac,mov,mp4,m4a,3gp,3g2,mj2,aac,ogg,aiff,asf,matroska,webm"


class AudioDecoderUnavailable(RuntimeError):
    pass


def available_formats() -> tuple[str, ...]:
    return AUDIO_EXTENSIONS if shutil.which("ffmpeg") else NATIVE_EXTENSIONS


def audio_info(data: bytes, max_seconds: float = 360) -> tuple[float, int]:
    """Validate decoded/native WAV samples, including the exact duration limit."""
    duration, rate = wav_info(data)
    if duration > max_seconds:
        raise ValueError(f"Bản thu dài {duration:.1f} giây; playground nhận tối đa {max_seconds:g} giây.")
    return duration, rate


def prepare_audio(data: bytes, destination: Path,
                  max_seconds: float = 360) -> tuple[float, int]:
    """Write engine-ready WAV and return its actual (duration, sample_rate).

    Decode at most one second beyond the limit. Overlong input is rejected;
    it is never accepted as a silently truncated transcription.
    """
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        result = audio_info(data, max_seconds)
        destination.write_bytes(data)
        return result

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioDecoderUnavailable(
            "Định dạng này cần FFmpeg. Hãy cài FFmpeg trên máy chủ rồi thử lại; "
            "WAV PCM/float vẫn dùng được trực tiếp.")

    with tempfile.TemporaryDirectory(prefix="audio-decode-", dir=destination.parent) as directory:
        source = Path(directory) / "upload.audio"
        output = Path(directory) / "decoded.wav"
        source.write_bytes(data)
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                   "-protocol_whitelist", "file,pipe", "-format_whitelist", DEMUXERS,
                   "-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn",
                   "-t", str(max_seconds + 1), "-ar", str(DECODE_RATE),
                   "-af", "aformat=channel_layouts=mono|stereo", "-map_metadata", "-1",
                   "-c:a", "pcm_f32le", "-f", "wav", str(output)]
        try:
            decoded = subprocess.run(command, capture_output=True, text=True,
                                     timeout=DECODE_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Giải mã âm thanh vượt quá 120 giây. Hãy thử tệp khác.") from exc
        except OSError as exc:
            raise AudioDecoderUnavailable(f"Không chạy được FFmpeg: {exc}") from exc
        if decoded.returncode or not output.is_file():
            raise ValueError("Không đọc được âm thanh. Tệp có thể bị hỏng, không có luồng audio "
                             "hoặc dùng codec chưa được FFmpeg trên máy hỗ trợ.")
        # The fixed sample rate, mono/stereo filter and sentinel duration bound
        # decoded storage to about 122 MiB even for a tiny, very long upload.
        maximum_bytes = int((max_seconds + 1) * DECODE_RATE * 2 * 4) + 65536
        if output.stat().st_size > maximum_bytes:
            raise ValueError("Âm thanh sau giải mã vượt quá giới hạn cho phép.")
        result = audio_info(output.read_bytes(), max_seconds)
        output.replace(destination)
        return result
