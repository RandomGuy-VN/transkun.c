#!/usr/bin/env python3
"""Unit tests for the local transkun.c playground helpers."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request


PLAYGROUND = Path(__file__).resolve().parents[1] / "playground"
SPEC = importlib.util.spec_from_file_location("playground_server", PLAYGROUND / "server.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)

WAV_SPEC = importlib.util.spec_from_file_location("playground_wav_io", PLAYGROUND / "wav_io.py")
wav_io = importlib.util.module_from_spec(WAV_SPEC)
sys.modules[WAV_SPEC.name] = wav_io
WAV_SPEC.loader.exec_module(wav_io)

VP_SPEC = importlib.util.spec_from_file_location("playground_vp_sheet", PLAYGROUND / "vp_sheet.py")
vp_sheet = importlib.util.module_from_spec(VP_SPEC)
sys.modules[VP_SPEC.name] = vp_sheet
VP_SPEC.loader.exec_module(vp_sheet)


def vlq(value):
    result = [value & 0x7F]
    value >>= 7
    while value:
        result.insert(0, 0x80 | (value & 0x7F))
        value >>= 7
    return bytes(result)


def make_midi():
    events = bytes([
        0x00, 0x90, 60, 90,       # C4 on at tick 0
        0x00, 0x90, 64, 75,       # E4 on at tick 0
    ]) + vlq(480) + bytes([
        0x80, 60, 0,               # C4 off at tick 480
    ]) + vlq(480) + bytes([
        0x80, 64, 0,               # E4 off at tick 960
        0x00, 0xFF, 0x2F, 0x00,   # end of track
    ])
    return (b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
            + b"MTrk" + struct.pack(">I", len(events)) + events)


def make_chord_midi(pitches, velocity=80):
    events = b"".join(vlq(0) + bytes([0x90, pitch, velocity]) for pitch in pitches)
    events += vlq(480) + b"".join(
        (vlq(0) if index else b"") + bytes([0x80, pitch, 0])
        for index, pitch in enumerate(pitches))
    events += vlq(0) + bytes([0xFF, 0x2F, 0x00])
    return (b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
            + b"MTrk" + struct.pack(">I", len(events)) + events)


class MidiPreviewTests(unittest.TestCase):
    def test_reads_midi_note_events(self):
        notes = server.midi_preview(make_midi())
        self.assertEqual(len(notes), 2)
        self.assertEqual(notes[0], {"start": 0.0, "end": 0.5, "pitch": 60, "velocity": 90})
        self.assertEqual(notes[1], {"start": 0.0, "end": 1.0, "pitch": 64, "velocity": 75})

    def test_reads_tempo_changes(self):
        track = (bytes([0, 0xFF, 0x51, 3, 0x07, 0xA1, 0x20])
                 + bytes([0, 0x90, 60, 80]) + vlq(480) + bytes([0x80, 60, 0])
                 + bytes([0, 0xFF, 0x2F, 0]))
        midi = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
        midi += b"MTrk" + struct.pack(">I", len(track)) + track
        self.assertEqual(server.midi_preview(midi)[0]["end"], 0.5)

    def test_rejects_invalid_midi(self):
        with self.assertRaises(ValueError):
            server.midi_preview(b"not midi")


class VpSheetTests(unittest.TestCase):
    def test_keyboard_covers_every_chromatic_key_from_c2_to_c7(self):
        vp = vp_sheet
        self.assertEqual(len(vp.VP_KEY_BY_PITCH), 61)
        self.assertEqual(sorted(vp.VP_KEY_BY_PITCH), list(range(36, 97)))
        for pitch, key in vp.VP_KEY_BY_PITCH.items():
            self.assertEqual(vp.pitch_to_vp_key(pitch), key)
        self.assertEqual(vp.pitch_to_vp_key(36), "1")
        self.assertEqual(vp.pitch_to_vp_key(60), "t")
        self.assertEqual(vp.pitch_to_vp_key(61), "T")
        self.assertEqual(vp.pitch_to_vp_key(96), "m")

    def test_chords_fast_sequences_pauses_and_line_breaks(self):
        notes = [
            {"start": 0.0, "pitch": 67}, {"start": 0.0, "pitch": 60},
            {"start": 0.02, "pitch": 64}, {"start": 0.02, "pitch": 64},
            {"start": 0.10, "pitch": 65},
            {"start": 0.40, "pitch": 62},
            {"start": 1.30, "pitch": 69},
            {"start": 4.0, "pitch": 72},
        ]
        self.assertEqual(server.notes_to_vp_sheet(notes), "[tuo]i y | p |\ns |")

    def test_folds_pitches_outside_c2_c7_by_octaves(self):
        vp = vp_sheet
        self.assertEqual(vp.fold_pitch(24), 36)
        self.assertEqual(vp.fold_pitch(21), 45)
        self.assertEqual(vp.fold_pitch(35), 47)
        self.assertEqual(vp.fold_pitch(97), 85)
        self.assertEqual(vp.fold_pitch(100), 88)
        self.assertEqual(vp.fold_pitch(108), 96)
        self.assertEqual(vp.fold_pitch(109), 85)
        notes = [
            {"start": 0.0, "pitch": 24},
            {"start": 0.0, "pitch": 100},
            {"start": 1.0, "pitch": 35},
            {"start": 2.0, "pitch": 97},
        ]
        self.assertEqual(server.notes_to_vp_sheet(notes), "[1x] | 7 | L |")
        self.assertEqual(vp.out_of_range_count(notes), 4)
        self.assertEqual(vp.out_of_range_count(
            [{"start": 0, "pitch": 60}, {"start": "x", "pitch": 24}]), 0)

    def test_wraps_long_sheets_with_bar_marks(self):
        notes = [{"start": index * 0.3, "pitch": 60} for index in range(40)]
        sheet = server.notes_to_vp_sheet(notes)
        lines = sheet.splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertTrue(line.endswith(" |"))
            self.assertLessEqual(len(line), vp_sheet.LINE_WIDTH)
        compact = sheet.replace(" ", "").replace("|", "").replace("\n", "")
        self.assertEqual(compact, "t" * 40)

    def test_empty_and_invalid_notes(self):
        self.assertEqual(server.notes_to_vp_sheet([]), "")
        self.assertEqual(server.notes_to_vp_sheet(
            [{"pitch": 60}, {"start": "bad", "pitch": 60}]), "")

    def test_midi_and_filename_helpers(self):
        self.assertEqual(server.midi_to_vp_sheet(make_midi()), "[tu] |")
        self.assertEqual(server.vp_filename("../piano take!.wav"), "piano-take-vp.txt")
        self.assertEqual(server.vp_filename("ban-thu.flac"), "ban-thu-vp.txt")


def make_wave(fmt=1, bits=16, channels=1, rate=44100, frames=4410, extensible=False,
              data=None):
    frame_bytes = (bits // 8) * channels
    if data is None:
        data = b"\x00" * frames * frame_bytes
    if extensible:
        fmt_chunk = struct.pack(
            "<HHIIHHHHI16s", 0xFFFE, channels, rate, rate * frame_bytes,
            frame_bytes, bits, 22, bits, 0, struct.pack("<H", fmt) + b"\x00" * 14)
    else:
        fmt_chunk = struct.pack("<HHIIHH", fmt, channels, rate, rate * frame_bytes,
                                frame_bytes, bits)
    body = (b"WAVE"
            + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk
            + b"data" + struct.pack("<I", len(data)) + data)
    return b"RIFF" + struct.pack("<I", len(body)) + body


class InputValidationTests(unittest.TestCase):
    def test_accepts_short_pcm_wave(self):
        duration, rate = server.audio_info(make_wave())
        self.assertAlmostEqual(duration, 0.1)
        self.assertEqual(rate, 44100)

    def test_accepts_float32_wave(self):
        # Python's wave module rejects this; the C reader supports it.
        duration, rate = server.audio_info(make_wave(fmt=3, bits=32))
        self.assertAlmostEqual(duration, 0.1)
        self.assertEqual(rate, 44100)

    def test_accepts_extensible_float32_wave(self):
        duration, _ = server.audio_info(make_wave(fmt=3, bits=32, extensible=True))
        self.assertAlmostEqual(duration, 0.1)

    def test_accepts_stereo_wave(self):
        duration, _ = server.audio_info(make_wave(channels=2))
        self.assertAlmostEqual(duration, 0.1)

    def test_accepts_eight_minute_wave(self):
        duration, _ = server.audio_info(make_wave(rate=8000, frames=8000 * 480))
        self.assertAlmostEqual(duration, 480.0)

    def test_rejects_overlong_wave(self):
        with self.assertRaisesRegex(ValueError, "tối đa 480 giây"):
            server.audio_info(make_wave(rate=8000, frames=8000 * 481))

    def test_rejects_truncated_chunk(self):
        data = make_wave()
        with self.assertRaises(ValueError):
            server.audio_info(data[:len(data) // 2])

    def test_rejects_non_wave_input(self):
        with self.assertRaises(ValueError):
            server.audio_info(b"not a wav")

    def test_sanitizes_download_name(self):
        self.assertEqual(server.safe_stem("../piano take!.wav"), "piano-take.mid")


class WavDecodeTests(unittest.TestCase):
    def test_decodes_pcm16(self):
        data = make_wave(data=struct.pack("<3h", 0, 16384, -32768))
        audio, rate = wav_io.decode_wav(data)
        self.assertEqual(audio.shape, (3, 1))
        self.assertEqual(rate, 44100)
        self.assertEqual(audio[:, 0].tolist(), [0.0, 0.5, -1.0])

    def test_decodes_float32_stereo(self):
        data = make_wave(fmt=3, bits=32, channels=2,
                         data=struct.pack("<4f", 0.25, -0.25, 0.5, -0.5))
        audio, _ = wav_io.decode_wav(data)
        self.assertEqual(audio.shape, (2, 2))
        self.assertEqual(audio[0].tolist(), [0.25, -0.25])
        self.assertEqual(audio[1].tolist(), [0.5, -0.5])

    def test_decodes_extensible_float32(self):
        data = make_wave(fmt=3, bits=32, extensible=True,
                         data=struct.pack("<2f", 0.125, -0.125))
        audio, _ = wav_io.decode_wav(data)
        self.assertEqual(audio[:, 0].tolist(), [0.125, -0.125])

    def test_decodes_pcm24(self):
        samples = [0, 0x400000, -0x800000]
        raw = b"".join((value & 0xFFFFFF).to_bytes(3, "little") for value in samples)
        audio, _ = wav_io.decode_wav(make_wave(bits=24, data=raw))
        self.assertEqual(audio[:, 0].tolist(), [0.0, 0.5, -1.0])


class NativeGpuProbeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        for name in ("playground", "include", "tools", "src"):
            (self.repo / name).mkdir()
        for name in ("Makefile", "include/tkc.h", "tools/cuda_config.py", "tools/embed_cuda.py",
                     "src/cuda.c", "src/cuda_kernels.cu"):
            (self.repo / name).touch()
        self.weights = self.repo / "model.tkw"
        self.weights.touch()
        self.binary = self.repo / "tkc-cuda"
        self.binary.touch(mode=0o755)
        modified = max(path.stat().st_mtime for path in self.repo.rglob("*") if path.is_file())
        os.utime(self.binary, (modified + 10, modified + 10))
        patcher = mock.patch.object(server, "ROOT", self.repo / "playground")
        patcher.start()
        self.addCleanup(patcher.stop)

    @mock.patch.object(server.subprocess, "run")
    def test_probes_current_native_binary_without_rebuilding(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, "Test NVIDIA GPU\n", "")
        result = server.probe_native_gpu(self.weights)
        self.assertTrue(result["available"])
        self.assertEqual(result["backend"], "native")
        self.assertEqual(result["name"], "Test NVIDIA GPU")
        self.assertEqual(run.call_args.args[0], [str(self.binary), "--cuda-info"])
        run.assert_called_once()

    @mock.patch.object(server.subprocess, "run")
    def test_builds_outdated_native_binary_before_probing(self, run):
        os.utime(self.binary, (1, 1))
        run.side_effect = [subprocess.CompletedProcess([], 0, "built", ""),
                           subprocess.CompletedProcess([], 0, "Test GPU\n", "")]
        self.assertTrue(server.probe_native_gpu(self.weights)["available"])
        self.assertEqual(run.call_args_list[0].args[0][:2], ["make", "tkc-cuda"])
        self.assertEqual(run.call_args_list[1].args[0], [str(self.binary), "--cuda-info"])

    @mock.patch.object(server.subprocess, "run")
    def test_failed_build_does_not_offer_gpu(self, run):
        self.binary.unlink()
        run.return_value = subprocess.CompletedProcess([], 2, "", "missing CUDA headers")
        result = server.probe_native_gpu(self.weights)
        self.assertFalse(result["available"])
        self.assertIn("missing CUDA headers", result["error"])
        run.assert_called_once()

    @mock.patch.object(server.subprocess, "run")
    def test_failed_probe_does_not_offer_gpu(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, "", "CUDA unavailable")
        result = server.probe_native_gpu(self.weights)
        self.assertFalse(result["available"])
        self.assertIn("CUDA unavailable", result["error"])


class PersistentWorkerTests(unittest.TestCase):
    def test_reuses_one_process_for_multiple_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "worker"
            script.write_text(
                "#!/usr/bin/env python3\n"
                "import os, sys\n"
                "print('READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    device, threads, source, output = line.rstrip('\\n').split('\\t')\n"
                "    with open(output, 'wb') as midi: midi.write(b'MThd')\n"
                "    print('OK\\tpid=' + str(os.getpid()), flush=True)\n",
                encoding="utf-8",
            )
            script.chmod(0o755)
            worker = server.PersistentWorker([str(script)], "cpu")
            self.addCleanup(worker.close)
            first = root / "first.mid"
            second = root / "second.mid"
            log1 = worker.run("cpu", 4, root / "input.wav", first)
            log2 = worker.run("cpu", 4, root / "input.wav", second)
            self.assertEqual(log1, log2)
            self.assertTrue(first.is_file())
            self.assertTrue(second.is_file())


class NativeGpuRoutingTests(unittest.TestCase):
    def setUp(self):
        self.real_run = subprocess.run
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.binary, self.gpu_binary, self.weights = [root / name for name in
                                                     ("tkc", "tkc-cuda", "model.tkw")]
        for path in (self.binary, self.gpu_binary, self.weights):
            path.touch(mode=0o755)
        gpu = {"available": True, "name": "Test GPU", "error": None, "device": "cuda",
               "backend": "native", "binary": self.gpu_binary, "weights": self.weights}
        self.http = server.PlaygroundServer(("127.0.0.1", 0), server.Handler,
                                            self.binary, self.weights, gpu)
        thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.http.shutdown)
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def transcribe(self, device, data=None, filename="sample.wav"):
        request = urllib.request.Request(self.url + "/api/transcribe", data=make_wave() if data is None else data,
                                         headers={"X-TKC-Device": device, "X-TKC-Threads": "8",
                                                  "X-Filename": urllib.parse.quote(filename)})
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.load(response)

    def test_status_identifies_native_cuda_and_eight_minute_limit(self):
        with urllib.request.urlopen(self.url + "/api/status", timeout=5) as response:
            status = json.load(response)
        self.assertEqual(status["default_device"], "gpu")
        self.assertEqual(status["devices"][1]["engine"], "c-cuda")
        self.assertEqual(status["max_audio_seconds"], 480)

    @mock.patch.object(server.subprocess, "run")
    def test_native_cpu_and_gpu_requests_use_selected_binary(self, run):
        def infer(command, **kwargs):
            Path(command[2]).write_bytes(make_midi())
            return subprocess.CompletedProcess(command, 0, "", "test inference")

        run.side_effect = infer
        for device, binary, cli_device, engine in (
                ("cpu", self.binary, "cpu", "c"),
                ("gpu", self.gpu_binary, "cuda", "c-cuda")):
            with self.subTest(device=device):
                result = self.transcribe(device)
                command = run.call_args.args[0]
                self.assertEqual(command[0], str(binary))
                self.assertEqual(command[command.index("--device") + 1], cli_device)
                self.assertEqual(command[command.index("--weights") + 1], str(self.weights))
                self.assertEqual(command[command.index("--threads") + 1], "8")
                self.assertEqual(result["engine"], engine)
                self.assertEqual(len(result["notes"]), 2)

    @mock.patch.object(server.subprocess, "run")
    def test_transcribe_returns_vp_sheet_with_wrapped_pitch_count(self, run):
        def infer(command, **kwargs):
            Path(command[2]).write_bytes(make_chord_midi((60, 64, 24)))
            return subprocess.CompletedProcess(command, 0, "", "test inference")

        run.side_effect = infer
        result = self.transcribe("cpu", filename="my piano.wav")
        self.assertEqual(result["filename"], "my-piano.mid")
        self.assertEqual(result["vp_filename"], "my-piano-vp.txt")
        self.assertEqual(result["vp_sheet"], "[1tu] |")
        self.assertEqual(result["vp_out_of_range"], 1)

    def test_serves_vp_controls_in_playground_ui(self):
        with urllib.request.urlopen(self.url + "/", timeout=5) as response:
            html = response.read().decode("utf-8")
        self.assertIn('data-format="vp"', html)
        self.assertIn('id="sheet-pane"', html)
        self.assertIn('id="vp-sheet"', html)
        self.assertIn('tối đa 8 phút', html)
        self.assertIn('/app.js', html)
        self.assertNotIn("onclick=", html)

    def test_persistent_gpu_worker_receives_cuda_device_name(self):
        worker = mock.Mock()

        def infer(device, threads, input_path, output_path):
            Path(output_path).write_bytes(make_midi())
            return "persistent CUDA worker"

        worker.run.side_effect = infer
        self.http.workers["gpu"] = worker
        result = self.transcribe("gpu")
        self.assertEqual(result["engine_log"], "persistent CUDA worker")
        self.assertEqual(worker.run.call_args.args[0], "cuda")
        self.assertEqual(worker.run.call_args.args[1], 8)

    @mock.patch.object(server.subprocess, "run")
    def test_unavailable_gpu_returns_error_instead_of_cpu_result(self, run):
        self.http.gpu.update(available=False, error="CUDA unavailable")
        with self.assertRaises(urllib.error.HTTPError) as raised:
            self.transcribe("gpu")
        self.assertEqual(raised.exception.code, 503)
        raised.exception.close()
        run.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is not installed")
    @mock.patch.object(server.subprocess, "run")
    def test_compressed_audio_is_decoded_for_cpu_and_native_gpu(self, run):
        encoded = self.real_run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "flac", "pipe:1"],
                                input=make_wave(), capture_output=True, check=True).stdout
        inferences = []

        def infer(command, **kwargs):
            if Path(command[0]).name == "ffmpeg":
                return self.real_run(command, **kwargs)
            wav = wav_io.parse_wav(Path(command[1]).read_bytes())
            self.assertEqual((wav.fmt, wav.bits, wav.rate), (3, 32, 44100))
            inferences.append(command)
            Path(command[2]).write_bytes(make_midi())
            return subprocess.CompletedProcess(command, 0, "", "test inference")

        run.side_effect = infer
        for device in ("cpu", "gpu"):
            with self.subTest(device=device):
                result = self.transcribe(device, data=encoded, filename="my piano.flac")
                self.assertEqual(result["filename"], "my-piano.mid")
                self.assertEqual(result["duration"], 0.1)
                self.assertEqual(result["sample_rate"], 44100)
        self.assertEqual([command[0] for command in inferences], [str(self.binary), str(self.gpu_binary)])

    @mock.patch.object(server, "prepare_audio", side_effect=ValueError("Tệp âm thanh bị hỏng."))
    @mock.patch.object(server.subprocess, "run")
    def test_invalid_audio_releases_lock_and_never_starts_inference(self, run, prepare):
        original_lock = server.inference_lock
        released = threading.Event()

        def release():
            original_lock.release()
            released.set()

        with mock.patch.object(server, "inference_lock", wraps=original_lock) as lock:
            lock.release.side_effect = release
            with self.assertRaises(urllib.error.HTTPError) as raised:
                self.transcribe("gpu", data=b"not audio")
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()
            self.assertTrue(released.wait(timeout=2))
            lock.release.assert_called_once()
        self.assertFalse(server.inference_lock.locked())
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
