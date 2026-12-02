"""Audio preparation regressions, with real FFmpeg fixtures when installed."""

import io
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "playground"))
import audio_io
from wav_io import parse_wav


def pcm_wave(duration=0.25, rate=44100, channels=1):
    stream = io.BytesIO()
    samples = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
                       * channels for i in range(round(duration * rate)))
    with wave.open(stream, "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples)
    return stream.getvalue()


class AudioFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.destination = self.root / "input.wav"


class AudioPreparationTests(AudioFixture):
    @mock.patch.object(audio_io.shutil, "which", return_value=None)
    def test_pcm_wave_remains_byte_identical_without_ffmpeg(self, which):
        data = pcm_wave()
        self.assertEqual(audio_io.prepare_audio(data, self.destination), (0.25, 44100))
        self.assertEqual(self.destination.read_bytes(), data)
        which.assert_not_called()

    @mock.patch.object(audio_io.subprocess, "run")
    def test_malformed_native_wav_is_rejected_without_salvage(self, run):
        with self.assertRaises(ValueError):
            audio_io.prepare_audio(pcm_wave()[:-20], self.destination)
        self.assertFalse(self.destination.exists())
        run.assert_not_called()

    @mock.patch.object(audio_io.shutil, "which", return_value=None)
    def test_missing_decoder_has_actionable_error_and_wav_only_capabilities(self, which):
        self.assertEqual(audio_io.available_formats(), ("wav", "wave"))
        with self.assertRaisesRegex(audio_io.AudioDecoderUnavailable, "FFmpeg"):
            audio_io.prepare_audio(b"compressed audio", self.destination)

    @mock.patch.object(audio_io.shutil, "which", return_value="/usr/bin/ffmpeg")
    def test_installed_decoder_advertises_extended_formats(self, which):
        self.assertIn("mp3", audio_io.available_formats())
        self.assertIn("flac", audio_io.available_formats())
        self.assertIn("m4a", audio_io.available_formats())

    @mock.patch.object(audio_io.shutil, "which", return_value="/usr/bin/ffmpeg")
    @mock.patch.object(audio_io.subprocess, "run", side_effect=subprocess.TimeoutExpired("ffmpeg", 120))
    def test_decode_timeout_cleans_temporary_files(self, run, which):
        with self.assertRaisesRegex(ValueError, "120 giây"):
            audio_io.prepare_audio(b"compressed audio", self.destination)
        self.assertEqual(list(self.root.iterdir()), [])


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is not installed")
class FFmpegAudioTests(AudioFixture):
    def encode(self, extension, codec, duration=0.25, channels=1):
        output = self.root / ("encoded." + extension)
        result = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "pipe:0",
                                 "-c:a", codec, str(output)],
                                input=pcm_wave(duration=duration, channels=channels),
                                capture_output=True, timeout=20)
        if result.returncode:
            self.fail(result.stderr.decode(errors="replace"))
        return output.read_bytes()

    def test_decodes_common_audio_containers(self):
        for extension, codec in (("mp3", "libmp3lame"), ("flac", "flac"),
                                 ("m4a", "aac"), ("aac", "aac"), ("ogg", "libvorbis"),
                                 ("opus", "libopus"), ("aiff", "pcm_s16be"),
                                 ("wma", "wmav2"), ("webm", "libopus")):
            with self.subTest(format=extension):
                data = self.encode(extension, codec)
                duration, rate = audio_io.prepare_audio(data, self.destination)
                info = parse_wav(self.destination.read_bytes())
                self.assertEqual((info.fmt, info.bits, info.channels, rate), (3, 32, 1, 44100))
                self.assertGreater(duration, 0.15)
                self.assertLess(duration, 0.4)

    def test_preserves_stereo_and_downmixes_surround(self):
        for channels in (2, 6):
            with self.subTest(channels=channels):
                data = self.encode("flac", "flac", channels=channels)
                audio_io.prepare_audio(data, self.destination)
                self.assertEqual(parse_wav(self.destination.read_bytes()).channels, 2)

    def test_lossless_decode_preserves_samples(self):
        data = self.encode("flac", "flac")
        audio_io.prepare_audio(data, self.destination)
        decoded = self.destination.read_bytes()
        info = parse_wav(decoded)
        original = pcm_wave()
        source = parse_wav(original)
        ints = struct.unpack_from(f"<{source.frames}h", original, source.data_offset)
        floats = struct.unpack_from(f"<{info.frames}f", decoded, info.data_offset)
        self.assertEqual(floats, tuple(value / 32768 for value in ints))

    def test_decoded_duration_boundary_and_overlong_input(self):
        exact = self.encode("flac", "flac", duration=1)
        self.assertEqual(audio_io.prepare_audio(exact, self.destination, max_seconds=1)[0], 1)
        self.destination.unlink()
        # The bounded decoder sees the sentinel second and rejects the input
        # instead of accepting a truncated one-second transcription.
        overlong = self.encode("flac", "flac", duration=3)
        with self.assertRaisesRegex(ValueError, "tối đa 1 giây"):
            audio_io.prepare_audio(overlong, self.destination, max_seconds=1)
        self.assertFalse(self.destination.exists())
        self.assertFalse(any(p.name.startswith("audio-decode-") for p in self.root.iterdir()))

    def test_invalid_data_and_playlists_are_rejected(self):
        for data in (b"not audio", b"#EXTM3U\nhttp://127.0.0.1:1/private.mp3\n"):
            with self.subTest(data=data):
                with self.assertRaisesRegex(ValueError, "Không đọc được âm thanh"):
                    audio_io.prepare_audio(data, self.destination)
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
