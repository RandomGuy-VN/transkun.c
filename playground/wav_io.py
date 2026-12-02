"""RIFF/WAVE parsing shared by the playground server and the GPU worker.

Supports the same inputs as tkc_wav_read_interleaved: PCM u8/s16/s24/s32 and
IEEE float32/64, including WAVE_FORMAT_EXTENSIBLE. Python's wave module rejects
float and extensible files, so the chunks are walked directly here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WavInfo:
    fmt: int
    channels: int
    rate: int
    bits: int
    data_offset: int
    data_len: int

    @property
    def frame_bytes(self) -> int:
        return (self.bits // 8) * self.channels

    @property
    def frames(self) -> int:
        return self.data_len // self.frame_bytes

    @property
    def duration(self) -> float:
        return self.frames / self.rate


def parse_wav(data: bytes) -> WavInfo:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Không phải tệp WAV. Hãy chọn tệp .wav.")
    riff_size = int.from_bytes(data[4:8], "little")
    if riff_size == 0xFFFFFFFF:
        raise ValueError("WAV RF64 chưa được hỗ trợ. Hãy xuất lại dạng WAV PCM thường.")
    limit = len(data)
    if riff_size >= 4:
        if riff_size + 8 > len(data):
            raise ValueError("Tệp WAV bị cắt hoặc header không hợp lệ.")
        limit = riff_size + 8

    fmt = channels = rate = bits = -1
    data_offset = data_len = None
    pos = 12
    while pos + 8 <= limit:
        chunk_id = data[pos:pos + 4]
        chunk_size = int.from_bytes(data[pos + 4:pos + 8], "little")
        body = pos + 8
        if body + chunk_size > limit:
            raise ValueError("Tệp WAV bị cắt hoặc chunk không hợp lệ.")
        if chunk_id == b"fmt ":
            if chunk_size < 16 or chunk_size > 65536:
                raise ValueError("WAV có chunk định dạng không hợp lệ.")
            header = data[body:body + min(chunk_size, 40)]
            fmt = int.from_bytes(header[0:2], "little")
            channels = int.from_bytes(header[2:4], "little")
            rate = int.from_bytes(header[4:8], "little")
            bits = int.from_bytes(header[14:16], "little")
            if fmt == 0xFFFE:
                if chunk_size < 40 or len(header) < 26:
                    raise ValueError("WAV EXTENSIBLE bị thiếu SubFormat.")
                fmt = int.from_bytes(header[24:26], "little")
        elif chunk_id == b"data" and data_offset is None:
            data_offset, data_len = body, chunk_size
        pos = body + chunk_size + (chunk_size & 1)

    if fmt < 0 or data_offset is None:
        raise ValueError("WAV thiếu chunk âm thanh hoặc định dạng.")
    if not 1 <= channels <= 64:
        raise ValueError("Tệp WAV cần có từ 1 đến 64 kênh.")
    if not 1 <= rate <= 768000:
        raise ValueError("Tần số lấy mẫu của WAV không hợp lệ.")
    if fmt == 1 and bits not in (8, 16, 24, 32):
        raise ValueError("WAV cần dùng PCM 8/16/24/32-bit hoặc float 32/64-bit.")
    if fmt == 3 and bits not in (32, 64):
        raise ValueError("WAV cần dùng PCM 8/16/24/32-bit hoặc float 32/64-bit.")
    if fmt not in (1, 3):
        raise ValueError("WAV cần dùng PCM 8/16/24/32-bit hoặc float 32/64-bit.")

    info = WavInfo(fmt, channels, rate, bits, data_offset, data_len)
    if not info.frames:
        raise ValueError("Tệp WAV không có mẫu âm thanh.")
    return info


def audio_info(data: bytes) -> tuple[float, int]:
    info = parse_wav(data)
    return info.duration, info.rate


def decode_wav(data: bytes):
    """Return (float32 [frames, channels], sample_rate)."""
    import numpy as np

    info = parse_wav(data)
    raw = memoryview(data)[info.data_offset:info.data_offset + info.data_len]
    channels = info.channels

    if info.fmt == 3:
        dtype = "<f4" if info.bits == 32 else "<f8"
        samples = np.frombuffer(raw, dtype=dtype)
    elif info.bits == 8:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif info.bits == 16:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif info.bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0

    frames = info.frames
    samples = samples[:frames * channels].reshape(frames, channels)
    if samples.dtype != np.float32:
        samples = samples.astype(np.float32)
    return np.ascontiguousarray(samples), info.rate
