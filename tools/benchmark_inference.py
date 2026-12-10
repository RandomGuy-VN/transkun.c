#!/usr/bin/env python3
"""Reproducible transkun.c versus official Python inference benchmark.

The benchmark intentionally keeps the two input contracts visible: Python passes
wave samples as [samples, channels] (the official model averages channel power
in its spectrogram), while old C libraries expose a mono-folding WAV reader.
Newer C libraries may provide tkc_wav_read_interleaved and are used when present.

Examples:
  python tools/benchmark_inference.py --backend c --library /abs/libtkc.so \
      --weights /abs/model.tkw --audio bench/audio/maestro-30s.wav \
      --threads 6 --output bench-c.json
  python tools/benchmark_inference.py --backend python --source /path/to/Transkun \
      --weights /abs/2.0.pt --conf /abs/2.0.conf --audio song.wav \
      --device cpu --threads 6 --output bench-python.json
  python tools/benchmark_inference.py --compare c.mid python.mid
  python tools/benchmark_inference.py --self-test

The Python backend uses a separately installed transkun package unless --source
points to an external official checkout. Weights and configuration default to
that package or checkout's pretrained directory.
"""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
import sys
import time
import wave

_PROCESS_START = time.perf_counter()
SCHEMA_VERSION = 1


def reference_source(source=None):
    if source is not None:
        return Path(source).resolve()
    spec = importlib.util.find_spec("transkun")
    if spec is None or spec.origin is None:
        raise FileNotFoundError(
            "Python reference backend requires transkun==2.0.1; install it with "
            "'python3 -m pip install transkun==2.0.1' or use --source /path/to/Transkun"
        )
    return Path(spec.origin).resolve().parents[1]


class TkcConfig(ctypes.Structure):
    _fields_ = [
        ("profile", ctypes.c_int),
        ("threads", ctypes.c_int),
        ("verbose", ctypes.c_int),
        ("segment_s", ctypes.c_double),
        ("segment_hop_s", ctypes.c_double),
    ]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git_revision(source):
    try:
        rev = subprocess.check_output(
            ["git", "-C", source, "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.call(
            ["git", "-C", source, "diff", "--quiet"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ))
        return {"revision": rev, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def artifact_dir(output):
    p = Path(output)
    return Path(str(p.with_suffix("")) + ".artifacts")


def safe_stem(path, index):
    stem = Path(path).stem or "audio"
    clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)
    return "%02d-%s" % (index, clean)


def _pcm_from_wave(raw, sample_width, channels):
    if sample_width == 1:
        # wave PCM8 is unsigned, matching pydub's normalized samples.
        data = (list(raw))
        import numpy as np
        arr = np.asarray(data, dtype=np.float32).reshape(-1, channels)
        return (arr - 128.0) / 128.0
    if sample_width == 2:
        import numpy as np
        arr = np.frombuffer(raw, dtype="<i2").copy().reshape(-1, channels)
        return arr.astype(np.float32) / 32768.0
    if sample_width == 3:
        import numpy as np
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, channels, 3)
        v = (b[:, :, 0].astype(np.int32) |
             (b[:, :, 1].astype(np.int32) << 8) |
             (b[:, :, 2].astype(np.int32) << 16))
        v = np.where((v & 0x800000) != 0, v - 0x1000000, v)
        return v.astype(np.float32) / 8388608.0
    if sample_width == 4:
        import numpy as np
        arr = np.frombuffer(raw, dtype="<i4").copy().reshape(-1, channels)
        return arr.astype(np.float32) / 2147483648.0
    raise ValueError("unsupported PCM sample width: %d" % sample_width)


def read_wave(path):
    """Return official-CLI-shaped float32 [samples, channels], never mono-fold."""
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        rate = w.getframerate()
        width = w.getsampwidth()
        frames = w.getnframes()
        raw = w.readframes(frames)
        if w.getcomptype() != "NONE":
            raise ValueError("compressed WAV is not supported: %s" % path)
    if channels < 1:
        raise ValueError("WAV has no channels: %s" % path)
    audio = _pcm_from_wave(raw, width, channels)
    return rate, audio


def _sync_torch(torch, device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _notes_json(notes):
    result = []
    for note in notes:
        result.append({
            "start": float(note.start),
            "end": float(note.end),
            "pitch": int(note.pitch),
            "velocity": int(note.velocity),
            "has_onset": bool(getattr(note, "has_onset", True)),
            "has_offset": bool(getattr(note, "has_offset", True)),
        })
    return result


class CRunner:
    def __init__(self, args):
        if args.device != "cpu":
            raise ValueError("the C backend is CPU-only; use --device cpu")
        self.library_path = os.path.abspath(args.library)
        self.weights_path = os.path.abspath(args.c_weights or args.weights or "")
        if not self.weights_path:
            raise ValueError("C backend requires --weights or --c-weights (.tkw)")
        if not os.path.isfile(self.library_path):
            raise FileNotFoundError(self.library_path)
        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(self.weights_path)
        t0 = time.perf_counter()
        self.lib = ctypes.CDLL(self.library_path)
        self.library_load_s = time.perf_counter() - t0
        self.lib.tkc_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(TkcConfig)]
        self.lib.tkc_create.restype = ctypes.c_int
        self.lib.tkc_load_weights.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.tkc_load_weights.restype = ctypes.c_int
        self.lib.tkc_transcribe_pcm.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
        ]
        self.lib.tkc_transcribe_pcm.restype = ctypes.c_int
        self.lib.tkc_free.argtypes = [ctypes.c_void_p]
        self.lib.tkc_free.restype = ctypes.c_int
        self.lib.tkc_strerror.argtypes = [ctypes.c_int]
        self.lib.tkc_strerror.restype = ctypes.c_char_p
        self.lib.tkc_wav_read.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.tkc_wav_read.restype = ctypes.c_int
        self.read_interleaved = getattr(self.lib, "tkc_wav_read_interleaved", None)
        if self.read_interleaved is not None:
            self.read_interleaved.argtypes = self.lib.tkc_wav_read.argtypes
            self.read_interleaved.restype = ctypes.c_int
        self._libc = ctypes.CDLL(None)
        self._libc.free.argtypes = [ctypes.c_void_p]
        self._libc.free.restype = None
        self.cfg = TkcConfig(
            int(args.profile), int(args.threads), 0,
            float(args.segment), float(args.hop),
        )
        self.ctx = ctypes.c_void_p()
        t0 = time.perf_counter()
        rc = self.lib.tkc_create(ctypes.byref(self.ctx), ctypes.byref(self.cfg))
        if rc != 0:
            raise RuntimeError("tkc_create: " + self.error(rc))
        rc = self.lib.tkc_load_weights(self.ctx, self.weights_path.encode())
        if rc != 0:
            self.lib.tkc_free(self.ctx)
            raise RuntimeError("tkc_load_weights: " + self.error(rc))
        self.model_load_s = time.perf_counter() - t0
        self.reader_contract = (
            "tkc_wav_read_interleaved (interleaved channels preserved)"
            if self.read_interleaved is not None else
            "tkc_wav_read (mono-folding compatibility reader)"
        )

    def error(self, rc):
        try:
            return self.lib.tkc_strerror(rc).decode("utf-8", "replace")
        except Exception:
            return "error %d" % rc

    def read_audio(self, path):
        ptr = ctypes.POINTER(ctypes.c_float)()
        n = ctypes.c_int64()
        sr = ctypes.c_int()
        ch = ctypes.c_int()
        reader = self.read_interleaved or self.lib.tkc_wav_read
        t0 = time.perf_counter()
        rc = reader(str(path).encode(), ctypes.byref(ptr), ctypes.byref(n),
                    ctypes.byref(sr), ctypes.byref(ch))
        elapsed = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError("%s: %s" % (path, self.error(rc)))
        return {"ptr": ptr, "n": int(n.value), "sample_rate": int(sr.value),
                "channels": int(ch.value), "read_s": elapsed}

    def infer(self, audio, midi_path):
        t0 = time.perf_counter()
        rc = self.lib.tkc_transcribe_pcm(
            self.ctx, audio["ptr"], audio["n"], audio["sample_rate"],
            audio["channels"], str(midi_path).encode(),
        )
        elapsed = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError("tkc_transcribe_pcm: " + self.error(rc))
        return elapsed

    def free_audio(self, audio):
        if audio and audio.get("ptr"):
            self._libc.free(audio["ptr"])
            audio["ptr"] = None

    def close(self):
        if self.ctx:
            self.lib.tkc_free(self.ctx)
            self.ctx = None


class PythonRunner:
    def __init__(self, args):
        self.source = str(reference_source(args.source))
        pretrained = Path(self.source) / "transkun" / "pretrained"
        self.weights_path = os.path.abspath(args.python_weights or args.weights or pretrained / "2.0.pt")
        self.conf_path = os.path.abspath(args.conf or pretrained / "2.0.conf")
        if not os.path.isdir(self.source):
            raise FileNotFoundError(self.source)
        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(self.weights_path)
        if not os.path.isfile(self.conf_path):
            raise FileNotFoundError(self.conf_path)
        sys.path.insert(0, self.source)
        t0 = time.perf_counter()
        import numpy  # noqa: F401
        import torch
        import moduleconf
        self.torch = torch
        try:
            torch.set_num_threads(int(args.threads))
        except RuntimeError:
            # A parent embedding process may already have initialized torch.
            pass
        try:
            torch.set_num_interop_threads(int(args.threads))
        except RuntimeError:
            pass
        self.device = torch.device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        conf_manager = moduleconf.parseFromFile(self.conf_path)
        TransKun = conf_manager["Model"].module.TransKun
        conf = conf_manager["Model"].config
        checkpoint = torch.load(self.weights_path, map_location=args.device)
        self.model = TransKun(conf=conf).to(self.device)
        state = checkpoint["best_state_dict"] if "best_state_dict" in checkpoint else checkpoint["state_dict"]
        self.model.load_state_dict(state, strict=False)
        self.model.eval()
        torch.set_grad_enabled(False)
        _sync_torch(torch, self.device)
        self.model_load_s = time.perf_counter() - t0
        self.transcribe = self.model.transcribe
        from transkun.Data import writeMidi
        self.write_midi = writeMidi
        self.model_fs = int(self.model.fs)
        self.actual_threads = int(torch.get_num_threads())
        self.actual_interop_threads = int(torch.get_num_interop_threads())

    def read_audio(self, path):
        t0 = time.perf_counter()
        source_rate, audio = read_wave(path)
        resampled = False
        if source_rate != self.model_fs:
            import soxr
            audio = soxr.resample(audio, source_rate, self.model_fs)
            resampled = True
        elapsed = time.perf_counter() - t0
        return {
            "audio": audio,
            "sample_rate": self.model_fs if resampled else source_rate,
            "source_sample_rate": source_rate,
            "channels": int(audio.shape[1]),
            "n": int(audio.shape[0]),
            "resampled": resampled,
            "read_s": elapsed,
        }

    def infer(self, audio, midi_path, args):
        _sync_torch(self.torch, self.device)
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            notes = self.transcribe(
                self.torch.from_numpy(audio["audio"]).to(self.device),
                stepInSecond=float(args.hop),
                segmentSizeInSecond=float(args.segment),
                discardSecondHalf=False,
            )
            output_midi = self.write_midi(notes, resolution=960)
            output_midi.write(str(midi_path))
        _sync_torch(self.torch, self.device)
        return time.perf_counter() - t0, notes

    def metadata(self, args):
        return {
            "reader_contract": "wave -> float32 [samples, channels]; official channel-power mean is retained",
            "source": self.source,
            "source_revision": git_revision(self.source),
            "device": str(self.device),
            "torch_threads": self.actual_threads,
            "torch_interop_threads": self.actual_interop_threads,
            "model_sample_rate": self.model_fs,
        }

    def close(self):
        pass


def _save_notes(path, notes):
    write_json(path, {"notes": _notes_json(notes)})


def _sample_record(path, index, runner, backend, args, artifacts):
    source = os.path.abspath(path)
    base = safe_stem(source, index)
    sample = {
        "audio": source,
        "audio_sha256": sha256_file(source),
        "backend": backend,
        "artifacts": [],
    }
    audio = runner.read_audio(source)
    sample["input"] = {k: v for k, v in audio.items() if k not in ("ptr", "audio")}
    sample["duration_s"] = float(audio["n"] / audio["sample_rate"]) if audio["sample_rate"] else 0.0
    warm = []
    measured = []
    try:
        for i in range(int(args.warmup)):
            midi = artifacts / backend / (base + "-warmup-%d.mid" % i)
            midi.parent.mkdir(parents=True, exist_ok=True)
            if backend == "c":
                elapsed = runner.infer(audio, midi)
                note_json = None
            else:
                elapsed, notes = runner.infer(audio, midi, args)
                note_json = midi.with_suffix(".notes.json")
                _save_notes(note_json, notes)
            warm.append(float(elapsed))
            sample["artifacts"].append(str(midi))
            if note_json:
                sample["artifacts"].append(str(note_json))
        for i in range(int(args.repeats)):
            midi = artifacts / backend / (base + "-repeat-%d.mid" % i)
            midi.parent.mkdir(parents=True, exist_ok=True)
            if backend == "c":
                elapsed = runner.infer(audio, midi)
                note_json = None
            else:
                elapsed, notes = runner.infer(audio, midi, args)
                note_json = midi.with_suffix(".notes.json")
                _save_notes(note_json, notes)
            measured.append(float(elapsed))
            sample["artifacts"].append(str(midi))
            if note_json:
                sample["artifacts"].append(str(note_json))
    finally:
        if backend == "c":
            runner.free_audio(audio)
    sample["timing_s"] = {
        "audio_read": float(audio["read_s"]),
        "warmup": warm,
        "measured_inference_and_midi": measured,
        "measured_median_inference_and_midi": statistics.median(measured) if measured else None,
        "measured_min_inference_and_midi": min(measured) if measured else None,
    }
    return sample


def _resolve_backend_weight(args, backend):
    explicit = args.c_weights if backend == "c" else args.python_weights
    if explicit:
        return explicit
    if args.weights:
        return args.weights
    if backend == "python":
        return str(reference_source(args.source) / "transkun" / "pretrained" / "2.0.pt")
    raise ValueError("C backend requires --weights or --c-weights")


def run_benchmark(args):
    output = os.path.abspath(args.output or "benchmark.json")
    artifacts = artifact_dir(output)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "started_utc": utc_now(),
        "benchmark": {
            "backend": args.backend,
            "device_requested": args.device,
            "threads_requested": int(args.threads),
            "profile": int(args.profile),
            "segment_s": float(args.segment),
            "segment_hop_s": float(args.hop),
            "warmup": int(args.warmup),
            "repeats": int(args.repeats),
            "official_midi_resolution": 960,
            "audio_contract_note": "Python preserves channels; legacy C WAV reader folds to mono; interleaved C reader is used when exported.",
        },
        "artifacts_dir": str(artifacts),
        "runs": [],
    }
    backends = ["c", "python"] if args.backend == "both" else [args.backend]
    for backend in backends:
        local = argparse.Namespace(**vars(args))
        local.weights = _resolve_backend_weight(args, backend)
        runner = CRunner(local) if backend == "c" else PythonRunner(local)
        run = {
            "backend": backend,
            "weights": os.path.abspath(local.weights),
            "weights_sha256": sha256_file(local.weights),
            "load_timing_s": {
                "library_load": getattr(runner, "library_load_s", None),
                "model_create_and_weights": float(runner.model_load_s),
            },
            "metadata": {},
            "samples": [],
        }
        if backend == "c":
            run["library"] = os.path.abspath(args.library)
            run["library_sha256"] = sha256_file(args.library)
            run["metadata"] = {
                "reader_contract": runner.reader_contract,
                "profile": int(args.profile),
                "threads_requested": int(args.threads),
                "segment_s": float(args.segment),
                "segment_hop_s": float(args.hop),
            }
        else:
            run["conf"] = os.path.abspath(runner.conf_path)
            run["conf_sha256"] = sha256_file(runner.conf_path)
            run["metadata"] = runner.metadata(args)
            run["metadata"]["weights_sha256"] = run["weights_sha256"]
        doc["runs"].append(run)
        write_json(output, doc)
        try:
            for i, audio in enumerate(args.audio):
                run["samples"].append(_sample_record(
                    audio, i, runner, backend, args, artifacts,
                ))
                # Keep a valid JSON checkpoint after every completed sample.
                doc["updated_utc"] = utc_now()
                write_json(output, doc)
        finally:
            runner.close()
    doc["finished_utc"] = utc_now()
    doc["process_total_s"] = time.perf_counter() - _PROCESS_START
    doc["host"] = {
        "platform": platform.platform(),
        "python": sys.version,
        "cpu": platform.processor(),
    }
    write_json(output, doc)
    print(json.dumps(doc, indent=2))
    return 0


# ---- Canonical MIDI comparison -------------------------------------------------

def _midi_events(path):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = []
    pedals = []
    for inst in pm.instruments:
        for n in inst.notes:
            notes.append({
                "pitch": int(n.pitch), "velocity": int(n.velocity),
                "start": float(n.start), "end": float(n.end),
            })
        for cc in inst.control_changes:
            if int(cc.number) in (64, 67):
                pedals.append({
                    "cc": int(cc.number), "value": int(cc.value), "time": float(cc.time),
                })
    notes.sort(key=lambda x: (x["start"], x["pitch"], x["velocity"], x["end"]))
    pedals.sort(key=lambda x: (x["time"], x["cc"], x["value"]))
    tempo_times, tempi = pm.get_tempo_changes()
    return {
        "path": os.path.abspath(path),
        "resolution": int(pm.resolution),
        "tempo_bpm": float(tempi[0]) if len(tempi) else 120.0,
        "notes": notes,
        "pedals": pedals,
    }


def _match_events(ref, est, key, time_key, tolerance):
    used = set()
    pairs = []
    for ri, r in enumerate(ref):
        candidates = []
        for ei, e in enumerate(est):
            if ei in used or key(r) != key(e):
                continue
            delta = abs(float(r[time_key]) - float(e[time_key]))
            if delta <= tolerance:
                candidates.append((delta, ei))
        if candidates:
            _, ei = min(candidates)
            used.add(ei)
            pairs.append((ri, ei))
    return pairs


def _stats(values):
    if not values:
        return {"count": 0, "mean_s": None, "p95_s": None, "max_s": None}
    values = sorted(float(abs(x)) for x in values)
    p95 = values[min(len(values) - 1, int(math.ceil(0.95 * len(values)) - 1))]
    return {
        "count": len(values),
        "mean_s": statistics.mean(values),
        "p95_s": p95,
        "max_s": values[-1],
    }


def compare_midi(reference_path, candidate_path, tolerance_ms=5.0):
    ref = _midi_events(reference_path)
    est = _midi_events(candidate_path)
    tolerance = float(tolerance_ms) / 1000.0
    ref_notes, est_notes = ref["notes"], est["notes"]
    onset_pairs = _match_events(
        ref_notes, est_notes, lambda n: n["pitch"], "start", tolerance,
    )
    exact_pairs = _match_events(
        ref_notes, est_notes,
        lambda n: (n["pitch"], n["velocity"]), "start", tolerance,
    )
    offset_deltas = []
    onset_deltas = []
    offset_within = 0
    for ri, ei in exact_pairs:
        onset_deltas.append(ref_notes[ri]["start"] - est_notes[ei]["start"])
        delta = ref_notes[ri]["end"] - est_notes[ei]["end"]
        offset_deltas.append(delta)
        if abs(delta) <= tolerance:
            offset_within += 1
    nearest_onset = []
    nearest_offset = []
    for r in ref_notes:
        same_pitch = [e for e in est_notes if e["pitch"] == r["pitch"]]
        if same_pitch:
            e = min(same_pitch, key=lambda x: abs(x["start"] - r["start"]))
            nearest_onset.append(r["start"] - e["start"])
            nearest_offset.append(r["end"] - e["end"])
    ref_pedals, est_pedals = ref["pedals"], est["pedals"]
    pedal_pairs = _match_events(
        ref_pedals, est_pedals, lambda e: (e["cc"], e["value"]), "time", tolerance,
    )
    from collections import Counter
    ref_pv = Counter((n["pitch"], n["velocity"]) for n in ref_notes)
    est_pv = Counter((n["pitch"], n["velocity"]) for n in est_notes)
    ref_ped = Counter((e["cc"], e["value"]) for e in ref_pedals)
    est_ped = Counter((e["cc"], e["value"]) for e in est_pedals)
    note_f1 = (2.0 * len(onset_pairs) / (len(ref_notes) + len(est_notes))) if (ref_notes or est_notes) else 1.0
    report = {
        "schema_version": SCHEMA_VERSION,
        "reference": ref,
        "candidate": est,
        "tolerance_ms": float(tolerance_ms),
        "time_units": "seconds from PrettyMIDI; no mido tick division",
        "notes": {
            "reference_count": len(ref_notes),
            "candidate_count": len(est_notes),
            "count_equal": len(ref_notes) == len(est_notes),
            "pitch_velocity_multiset_equal": ref_pv == est_pv,
            "onset_pitch_matches": len(onset_pairs),
            "exact_pitch_velocity_onset_matches": len(exact_pairs),
            "note_f1_onset_pitch": note_f1,
            "nearest_onset_timing": _stats(nearest_onset),
            "nearest_offset_timing": _stats(nearest_offset),
            "matched_offset_within_tolerance": offset_within,
            "exact_match_offset_count": len(exact_pairs),
            "onset_timing_within_tolerance": len(exact_pairs) == len(ref_notes) == len(est_notes),
            "offset_timing_within_tolerance": offset_within == len(ref_notes) == len(est_notes),
            "onset_deltas_s": _stats(onset_deltas),
            "offset_deltas_s": _stats(offset_deltas),
        },
        "pedals": {
            "reference_count": len(ref_pedals),
            "candidate_count": len(est_pedals),
            "count_equal": len(ref_pedals) == len(est_pedals),
            "cc_value_multiset_equal": ref_ped == est_ped,
            "matched_within_tolerance": len(pedal_pairs),
            "all_matched": len(pedal_pairs) == len(ref_pedals) == len(est_pedals),
        },
    }
    n = report["notes"]
    p = report["pedals"]
    report["gate_pass"] = bool(
        n["count_equal"] and n["pitch_velocity_multiset_equal"] and
        n["exact_pitch_velocity_onset_matches"] == len(ref_notes) and
        n["offset_timing_within_tolerance"] and
        p["count_equal"] and p["cc_value_multiset_equal"] and p["all_matched"]
    )
    return report


def run_self_test():
    import tempfile
    import pretty_midi
    with tempfile.TemporaryDirectory(prefix="transkun-bench-") as td:
        a = pretty_midi.PrettyMIDI(resolution=960)
        ia = pretty_midi.Instrument(program=0)
        ia.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=1.0, end=2.0))
        ia.control_changes.append(pretty_midi.ControlChange(64, 127, 1.5))
        a.instruments.append(ia)
        b = pretty_midi.PrettyMIDI(resolution=960)
        ib = pretty_midi.Instrument(program=0)
        ib.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=1.004, end=2.004))
        ib.control_changes.append(pretty_midi.ControlChange(64, 127, 1.504))
        b.instruments.append(ib)
        c = pretty_midi.PrettyMIDI(resolution=960)
        ic = pretty_midi.Instrument(program=0)
        ic.notes.append(pretty_midi.Note(velocity=91, pitch=61, start=1.02, end=2.02))
        c.instruments.append(ic)
        pa, pb, pc = (Path(td) / x for x in ("a.mid", "b.mid", "c.mid"))
        a.write(pa)
        b.write(pb)
        c.write(pc)
        close = compare_midi(pa, pb, 5.0)
        assert close["gate_pass"], close
        assert close["notes"]["nearest_onset_timing"]["max_s"] < 0.005
        assert close["time_units"].startswith("seconds")
        different = compare_midi(pa, pc, 5.0)
        assert not different["gate_pass"], different
        assert not different["notes"]["pitch_velocity_multiset_equal"]
    print("self-test: comparison timing units, 5ms tolerance, velocity/pitch and pedal gates passed")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="run comparison assertions and exit")
    p.add_argument("--compare", nargs=2, metavar=("REFERENCE_MIDI", "CANDIDATE_MIDI"),
                    help="compare canonical PrettyMIDI events and gate compatibility")
    p.add_argument("--allow-mismatch", action="store_true",
                   help="return success after printing a failed comparison gate")
    p.add_argument("--tolerance-ms", type=float, default=None,
                   help="onset/offset/pedal tolerance for --compare (default: 5)")
    p.add_argument("--compare-output", help="write --compare JSON report to this path")
    p.add_argument("--backend", choices=("c", "python", "both"), default="c")
    p.add_argument("--library", default="libtkc.so", help="absolute path to libtkc.so")
    p.add_argument("--source", help="external official Transkun checkout (default: installed package)")
    p.add_argument("--weights", help="backend weights path (.tkw for C, .pt for Python)")
    p.add_argument("--c-weights", help="C .tkw weights path (useful with --backend both)")
    p.add_argument("--python-weights", help="official Python .pt weights path")
    p.add_argument("--conf", help="official Python model .conf (default: package/checkout pretrained/2.0.conf)")
    p.add_argument("--audio", action="append", default=[], help="WAV input; repeat for samples")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--profile", type=int, default=0, help="C profile (0 is exact)")
    p.add_argument("--segment", type=float, default=16.0)
    p.add_argument("--hop", type=float, default=8.0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", help="incremental benchmark JSON path (default: benchmark.json)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.compare:
        tolerance = 5.0 if args.tolerance_ms is None else args.tolerance_ms
        if tolerance < 0:
            raise SystemExit("--tolerance-ms must be non-negative")
        report = compare_midi(args.compare[0], args.compare[1], tolerance)
        if args.compare_output:
            write_json(args.compare_output, report)
        print(json.dumps(report, indent=2))
        if not report["gate_pass"] and not args.allow_mismatch:
            print("MIDI comparison gate failed; use --allow-mismatch only when accepting the mismatch.", file=sys.stderr)
            return 2
        return 0
    if not args.audio:
        raise SystemExit("benchmark requires at least one --audio (or use --compare/--self-test)")
    if args.threads < 1 or args.warmup < 0 or args.repeats < 1:
        raise SystemExit("--threads must be >=1, --warmup >=0, and --repeats >=1")
    if args.segment <= 0 or args.hop <= 0 or args.hop >= args.segment:
        raise SystemExit("--hop must be positive and less than --segment")
    return run_benchmark(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print("benchmark_inference.py: %s" % exc, file=sys.stderr)
        raise SystemExit(1)
