#!/usr/bin/env python3
"""Local web UI for transkun.c; FFmpeg adds compressed audio input support."""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict, deque
import importlib.util
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from audio_io import AudioDecoderUnavailable, audio_info, available_formats, prepare_audio  # noqa: E402
from vp_sheet import notes_to_vp_sheet, out_of_range_count  # noqa: E402
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
MAX_AUDIO_SECONDS = 6 * 60
MAX_NOTES = 100_000
INFERENCE_TIMEOUT_S = 30 * 60
DEFAULT_THREADS = min(8, max(1, os.cpu_count() or 4))
inference_lock = threading.Lock()


class WorkerError(RuntimeError):
    """A persistent inference worker stopped before completing a request."""


class WorkerTimeout(WorkerError):
    """A persistent inference request exceeded the configured deadline."""


class RequestRejected(Exception):
    """A transcription request that should be answered with a JSON error."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class PersistentWorker:
    """Keep the native model process alive across HTTP requests.

    The worker protocol is deliberately tiny: one tab-separated request in and
    one status line out. Audio and MIDI stay in the request's temporary
    directory, so the long-lived process never owns user data.
    """

    START_TIMEOUT_S = 120

    def __init__(self, command: list[str], initial_device: str):
        self.command = [*command, "--worker", "--device", initial_device]
        self.process: subprocess.Popen[str] | None = None
        self.responses: Queue[str | None] = Queue()
        self.stderr_lines: deque[str] = deque(maxlen=32)
        self.lock = threading.Lock()
        self.reader_threads: list[threading.Thread] = []

    @staticmethod
    def _read_stdout(stream, responses: Queue[str | None]) -> None:
        try:
            for line in stream:
                responses.put(line.rstrip("\r\n"))
        finally:
            responses.put(None)

    def _read_stderr(self, stream) -> None:
        for line in stream:
            text = line.rstrip("\r\n")
            if text:
                self.stderr_lines.append(text)

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        try:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            raise WorkerError(f"Không khởi động được engine: {exc}") from exc
        self.responses = Queue()
        self.stderr_lines.clear()
        stdout_thread = threading.Thread(
            target=self._read_stdout, args=(self.process.stdout, self.responses), daemon=True)
        stderr_thread = threading.Thread(
            target=self._read_stderr, args=(self.process.stderr,), daemon=True)
        self.reader_threads = [stdout_thread, stderr_thread]
        stdout_thread.start()
        stderr_thread.start()
        try:
            ready = self.responses.get(timeout=self.START_TIMEOUT_S)
        except Empty as exc:
            self.close()
            raise WorkerError("Engine không sẵn sàng sau 120 giây.") from exc
        if ready != "READY":
            detail = " · ".join(self.stderr_lines)
            self.close()
            raise WorkerError(detail or f"Engine trả về trạng thái không hợp lệ: {ready!r}")

    def run(self, device: str, threads: int, input_path: Path, output_path: Path) -> str:
        with self.lock:
            self.start()
            assert self.process is not None and self.process.stdin is not None
            self.stderr_lines.clear()
            try:
                self.process.stdin.write(
                    f"{device}\t{threads}\t{input_path}\t{output_path}\n")
                self.process.stdin.flush()
                response = self.responses.get(timeout=INFERENCE_TIMEOUT_S)
            except (BrokenPipeError, OSError) as exc:
                self.close()
                raise WorkerError(f"Không gửi được yêu cầu cho engine: {exc}") from exc
            except Empty as exc:
                self.close()
                raise WorkerTimeout(
                    "Xử lý vượt quá 30 phút. Hãy thử tệp âm thanh ngắn hơn.") from exc
            if response is None:
                detail = " · ".join(self.stderr_lines)
                self.close()
                raise WorkerError(detail or "Engine đã dừng trong khi xử lý.")
            if response.startswith("OK\t"):
                return response[3:]
            if response.startswith("ERR "):
                detail = " · ".join(self.stderr_lines)
                raise WorkerError(detail or f"Engine lỗi ({response[4:]}).")
            raise WorkerError(f"Engine trả về phản hồi không hợp lệ: {response}")

    def close(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass


def worker_capable(binary: Path) -> bool:
    """Check for the worker protocol through the harmless CLI help option."""
    try:
        if not binary.is_file() or not os.access(binary, os.X_OK):
            return False
        result = subprocess.run([str(binary), "--help"], capture_output=True, text=True,
                                timeout=5, check=False)
        return result.returncode == 0 and "--worker" in result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def read_vlq(data: bytes, offset: int, end: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if offset >= end:
            raise ValueError("MIDI không hợp lệ: thiếu dữ liệu VLQ.")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset
    raise ValueError("MIDI không hợp lệ: VLQ vượt quá 4 byte.")


def midi_preview(data: bytes) -> list[dict[str, int | float]]:
    """Read note events from a format 0/1 MIDI file without extra packages."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Engine đã tạo tệp MIDI không hợp lệ.")
    header_len = int.from_bytes(data[4:8], "big")
    if header_len < 6 or 8 + header_len > len(data):
        raise ValueError("MIDI không hợp lệ: header bị thiếu.")
    fmt = int.from_bytes(data[8:10], "big")
    track_count = int.from_bytes(data[10:12], "big")
    division = int.from_bytes(data[12:14], "big")
    if fmt not in (0, 1) or division == 0 or division & 0x8000:
        raise ValueError("MIDI không hợp lệ: chỉ hỗ trợ định dạng nhịp PPQN 0/1.")

    notes_on: dict[tuple[int, int, int], deque[tuple[int, int]]] = defaultdict(deque)
    closed: list[tuple[int, int, int, int, int, int]] = []
    tempos: list[tuple[int, int, int, int]] = [(0, -1, -1, 500_000)]
    offset = 8 + header_len

    for track_index in range(track_count):
        if offset + 8 > len(data) or data[offset:offset + 4] != b"MTrk":
            raise ValueError("MIDI không hợp lệ: track bị thiếu hoặc bị cắt.")
        track_size = int.from_bytes(data[offset + 4:offset + 8], "big")
        pos = offset + 8
        end = pos + track_size
        if end > len(data):
            raise ValueError("MIDI không hợp lệ: dữ liệu track bị cắt.")
        tick = 0
        running_status = 0
        order = 0

        while pos < end:
            delta, pos = read_vlq(data, pos, end)
            tick += delta
            if pos >= end:
                raise ValueError("MIDI không hợp lệ: track kết thúc giữa sự kiện.")
            first = data[pos]
            if first & 0x80:
                status = first
                pos += 1
            else:
                if not running_status:
                    raise ValueError("MIDI không hợp lệ: thiếu running status.")
                status = running_status

            if status == 0xFF:
                running_status = 0
                if pos >= end:
                    raise ValueError("MIDI không hợp lệ: meta event bị thiếu.")
                meta_type = data[pos]
                pos += 1
                size, pos = read_vlq(data, pos, end)
                if pos + size > end:
                    raise ValueError("MIDI không hợp lệ: meta event bị cắt.")
                if meta_type == 0x51 and size == 3:
                    tempo = int.from_bytes(data[pos:pos + 3], "big")
                    if tempo:
                        tempos.append((tick, track_index, order, tempo))
                pos += size
            elif status in (0xF0, 0xF7):
                running_status = 0
                size, pos = read_vlq(data, pos, end)
                if pos + size > end:
                    raise ValueError("MIDI không hợp lệ: sysex event bị cắt.")
                pos += size
            elif status >= 0xF0:
                running_status = 0
                raise ValueError("MIDI không hợp lệ: system event không được hỗ trợ.")
            else:
                running_status = status
                command, channel = status & 0xF0, status & 0x0F
                count = 1 if command in (0xC0, 0xD0) else 2
                if pos + count > end:
                    raise ValueError("MIDI không hợp lệ: channel event bị cắt.")
                pitch_or_value = data[pos]
                velocity = data[pos + 1] if count == 2 else 0
                pos += count
                if command == 0x90 and velocity:
                    notes_on[(track_index, channel, pitch_or_value)].append((tick, velocity))
                elif command == 0x80 or (command == 0x90 and velocity == 0):
                    key = (track_index, channel, pitch_or_value)
                    if notes_on[key]:
                        start_tick, start_velocity = notes_on[key].popleft()
                        closed.append((start_tick, tick, pitch_or_value, start_velocity,
                                       track_index, channel))
            order += 1
        offset = end

    if not closed:
        return []

    tempos.sort(key=lambda item: item[:3])
    tempo_points: list[tuple[int, int, float]] = []
    current_tempo = 500_000
    last_tick = 0
    seconds = 0.0
    for tick, _track, _order, tempo in tempos:
        seconds += (tick - last_tick) * current_tempo / (division * 1_000_000)
        tempo_points.append((tick, tempo, seconds))
        current_tempo = tempo
        last_tick = tick

    def to_seconds(tick: int) -> float:
        chosen = tempo_points[0]
        for point in tempo_points[1:]:
            if point[0] > tick:
                break
            chosen = point
        return chosen[2] + (tick - chosen[0]) * chosen[1] / (division * 1_000_000)

    if len(closed) > MAX_NOTES:
        raise ValueError("Bản MIDI có quá nhiều nốt để hiển thị.")
    return [
        {"start": round(to_seconds(start), 4),
         "end": round(max(to_seconds(end), to_seconds(start) + 0.01), 4),
         "pitch": pitch, "velocity": velocity}
        for start, end, pitch, velocity, _track, _channel in sorted(closed)
    ]


def midi_to_vp_sheet(data: bytes) -> str:
    """Convert a format 0/1 MIDI file into a Virtual Piano sheet string."""
    return notes_to_vp_sheet(midi_preview(data))


def safe_stem(filename: str) -> str:
    decoded = urllib.parse.unquote(filename)
    stem = Path(decoded.replace("\\", "/")).name.rsplit(".", 1)[0]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip(".-_")
    return (stem[:64] or "transkun") + ".mid"


def vp_filename(filename: str) -> str:
    """Name of the downloadable Virtual Piano text sheet for an upload."""
    return safe_stem(filename)[:-4] + "-vp.txt"


def packaged_file(name: str) -> Path | None:
    spec = importlib.util.find_spec("transkun")
    if not spec or not spec.origin:
        return None
    path = Path(spec.origin).parent / "pretrained" / name
    return path if path.is_file() else None


def probe_gpu(device: str, weights: Path | None, conf: Path | None,
              source: Path | None) -> dict:
    """Check the PyTorch CUDA path once at startup (torch import is slow)."""
    info = {"available": False, "name": None, "error": None, "device": device,
            "backend": "pytorch",
            "weights": weights, "conf": conf, "source": source}
    if source is not None and not source.is_dir():
        info["error"] = f"Không tìm thấy mã nguồn transkun ở {source}."
        return info
    if packaged_file("2.0.pt") is None and weights is None:
        info["error"] = "Chưa cài gói transkun (PyTorch). GPU cần bản tham chiếu này."
        return info
    weights = weights or packaged_file("2.0.pt")
    conf = conf or packaged_file("2.0.conf")
    if weights is None or not weights.is_file():
        info["error"] = f"Không tìm thấy checkpoint PyTorch ở {weights}."
        return info
    if conf is None or not conf.is_file():
        info["error"] = f"Không tìm thấy file cấu hình PyTorch ở {conf}."
        return info
    info["weights"], info["conf"] = weights, conf
    env = os.environ.copy()
    if source is not None:
        env["PYTHONPATH"] = str(source) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    probe = (
        "import json, torch\n"
        "ok = torch.cuda.is_available()\n"
        "print(json.dumps({'available': ok, "
        "'name': torch.cuda.get_device_name(0) if ok else None}))\n"
    )
    try:
        result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                                text=True, timeout=120, env=env, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        info["error"] = f"Không chạy được kiểm tra CUDA: {exc}"
        return info
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()
        info["error"] = tail[-1] if tail else "PyTorch không khởi động được."
        return info
    try:
        answer = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        info["error"] = "Không đọc được kết quả kiểm tra CUDA."
        return info
    if not answer.get("available"):
        info["error"] = "PyTorch không thấy GPU CUDA khả dụng."
        return info
    info["available"] = True
    info["name"] = answer.get("name") or "CUDA GPU"
    return info


def probe_native_gpu(weights: Path, binary: Path | None = None) -> dict:
    """Build a separate native CUDA binary, then probe kernels/driver/cuBLAS."""
    repo = ROOT.parent
    binary = (binary or repo / "tkc-cuda").resolve()
    info = {"available": False, "name": None, "error": None, "device": "cuda",
            "backend": "native", "binary": binary, "weights": weights.resolve()}
    if not weights.is_file():
        info["error"] = f"Không tìm thấy model .tkw ở {weights}."
        return info
    sources = [repo / "Makefile", repo / "include/tkc.h",
               repo / "tools/cuda_config.py", repo / "tools/embed_cuda.py"]
    sources += list((repo / "src").glob("*.c")) + list((repo / "src").glob("*.cu"))
    needs_build = not binary.is_file() or not os.access(binary, os.X_OK)
    if not needs_build:
        needs_build = any(path.stat().st_mtime > binary.stat().st_mtime for path in sources)
    try:
        if needs_build:
            print("[playground] Đang tự build engine C/CUDA…", flush=True)
            built = subprocess.run(["make", "tkc-cuda", f"PYTHON={sys.executable}"],
                                   cwd=repo, capture_output=True, text=True,
                                   timeout=180, check=False)
            if built.returncode:
                info["error"] = "Build C/CUDA thất bại: " + (built.stderr or built.stdout)[-1800:].strip()
                return info
        checked = subprocess.run([str(binary), "--cuda-info"], capture_output=True,
                                 text=True, timeout=60, check=False)
        if checked.returncode:
            info["error"] = (checked.stderr or checked.stdout or "Không khởi động được CUDA.")[-1800:].strip()
            return info
        info["name"] = checked.stdout.strip().splitlines()[-1]
        info["available"] = True
    except (OSError, subprocess.TimeoutExpired, IndexError) as exc:
        info["error"] = f"Không khởi động được engine C/CUDA: {exc}"
    return info


class PlaygroundServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, binary: Path, weights: Path, gpu: dict | None = None):
        super().__init__(address, handler)
        self.binary = binary.resolve()
        self.weights = weights.resolve()
        self.gpu = gpu or {"available": False, "name": None,
                           "error": "GPU chưa được kiểm tra.", "device": "cuda",
                           "weights": None, "conf": None, "source": None}
        self.workers: dict[str, PersistentWorker] = {}
        if worker_capable(self.binary):
            self.workers["cpu"] = PersistentWorker(
                [str(self.binary), "--weights", str(self.weights),
                 "--threads", str(DEFAULT_THREADS)], "cpu")
        gpu_binary = self.gpu.get("binary")
        if (self.gpu.get("available") and self.gpu.get("backend") == "native"
                and gpu_binary and worker_capable(Path(gpu_binary))):
            self.workers["gpu"] = PersistentWorker(
                [str(gpu_binary), "--weights", str(self.weights),
                 "--threads", str(DEFAULT_THREADS)], "cuda")

    def warm_workers(self) -> None:
        """Load model weights and initialize CUDA before a user submits audio."""
        for device, worker in self.workers.items():
            try:
                worker.start()
                print(f"[playground] Engine {device.upper()} đã sẵn sàng.", flush=True)
            except WorkerError as exc:
                print(f"[playground] Không khởi động trước được engine {device.upper()}: {exc}",
                      flush=True)

    def server_close(self) -> None:
        for worker in self.workers.values():
            worker.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    server: PlaygroundServer

    def log_message(self, fmt: str, *args) -> None:
        print(f"[playground] {self.address_string()} — {fmt % args}")

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict, extra: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", extra)

    def _fail(self, status: int, message: str) -> None:
        print(f"[playground] từ chối ({status}): {message}")
        self._json(status, {"error": message})

    def _check_host(self) -> bool:
        host = self.headers.get("Host", "").lower()
        expected = {f"127.0.0.1:{self.server.server_port}",
                    f"localhost:{self.server.server_port}",
                    f"[::1]:{self.server.server_port}"}
        if host not in expected:
            self._json(403, {"error": "Chỉ cho phép truy cập playground qua localhost."})
            return False
        return True

    def do_GET(self) -> None:
        if not self._check_host():
            return
        if self.path == "/api/status":
            cpu_ready = (self.server.binary.is_file()
                         and os.access(self.server.binary, os.X_OK)
                         and self.server.weights.is_file())
            cpu_error = None
            if not (self.server.binary.is_file() and os.access(self.server.binary, os.X_OK)):
                cpu_error = "Chưa tìm thấy chương trình tkc. Hãy chạy make playground."
            elif not self.server.weights.is_file():
                cpu_error = f"Chưa tìm thấy model .tkw ở {self.server.weights}. Chạy make playground WEIGHTS=/đường/dẫn/model.tkw."
            gpu = self.server.gpu
            gpu_ready = bool(gpu["available"])
            devices = [
                {"id": "cpu", "label": "CPU", "available": cpu_ready,
                 "detail": "C engine · exact fp32" if cpu_ready else (cpu_error or "Không khả dụng")},
                {"id": "gpu", "label": "GPU", "available": gpu_ready,
                  "detail": gpu["name"] if gpu_ready else (gpu["error"] or "Không khả dụng"),
                  "engine": "c-cuda" if gpu.get("backend") == "native" else "pytorch-cuda"},
            ]
            self._json(200, {"ready": cpu_ready or gpu_ready,
                             "error": None if (cpu_ready or gpu_ready) else cpu_error,
                             "devices": devices,
                              "default_device": "gpu" if gpu_ready else "cpu",
                              "audio_formats": available_formats(),
                              "max_audio_seconds": MAX_AUDIO_SECONDS,
                             "max_upload_bytes": MAX_UPLOAD_BYTES})
            return

        files = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/index.html": ("index.html", "text/html; charset=utf-8"),
                 "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                 "/app.js": ("app.js", "text/javascript; charset=utf-8")}
        if self.path not in files:
            self._json(404, {"error": "Không tìm thấy trang."})
            return
        filename, content_type = files[self.path]
        try:
            body = (ROOT / filename).read_bytes()
        except OSError:
            self._json(500, {"error": "Không tải được giao diện playground."})
            return
        self._send(200, body, content_type)

    def do_POST(self) -> None:
        if not self._check_host():
            return
        if self.path != "/api/transcribe":
            self._json(404, {"error": "Không tìm thấy API."})
            return
        try:
            threads = int(self.headers.get("X-TKC-Threads", "1"))
        except ValueError:
            threads = 0
        if not 1 <= threads <= 64:
            self._fail(400, "Số luồng CPU không hợp lệ (chọn từ 1 đến 64).")
            return
        if self.headers.get("Transfer-Encoding"):
            self._fail(400, "Yêu cầu tải lên không hợp lệ.")
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._fail(413, "Tệp âm thanh trống hoặc vượt quá giới hạn 256 MB.")
            return
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Dữ liệu tải lên bị gián đoạn.")
        except ValueError as exc:
            self._fail(400, str(exc))
            return

        device = self.headers.get("X-TKC-Device", "cpu").strip().lower()
        if device not in ("cpu", "gpu"):
            self._fail(400, "Thiết bị không hợp lệ (chỉ hỗ trợ cpu hoặc gpu).")
            return

        if not inference_lock.acquire(blocking=False):
            self._fail(409, "Đang xử lý một tệp khác. Hãy thử lại sau ít phút.")
            return
        status, message, payload = 200, None, None
        try:
            gpu = self.server.gpu
            if device == "cpu":
                if not self.server.weights.is_file():
                    raise RequestRejected(503, f"Chưa tìm thấy model .tkw ở {self.server.weights}.")
                if not self.server.binary.is_file() or not os.access(self.server.binary, os.X_OK):
                    raise RequestRejected(503, "Không tìm thấy binary tkc. Hãy chạy make playground.")
                command = [str(self.server.binary)]
            else:
                if not gpu["available"]:
                    raise RequestRejected(503, gpu["error"] or "GPU CUDA không khả dụng.")
                if not gpu["weights"] or not Path(gpu["weights"]).is_file():
                    raise RequestRejected(503, "Không tìm thấy model cho GPU.")
                if gpu.get("backend") == "native":
                    command = [str(gpu["binary"])]
                else:
                    if not gpu["conf"] or not Path(gpu["conf"]).is_file():
                        raise RequestRejected(503, "Không tìm thấy cấu hình PyTorch cho GPU.")
                    command = [sys.executable, str(ROOT / "gpu_worker.py")]

            with tempfile.TemporaryDirectory(prefix="transkun-playground-") as temp_dir:
                temp = Path(temp_dir)
                input_path = temp / "input.wav"
                output_path = temp / "output.mid"
                try:
                    duration, sample_rate = prepare_audio(data, input_path, MAX_AUDIO_SECONDS)
                except AudioDecoderUnavailable as exc:
                    raise RequestRejected(503, str(exc)) from exc
                except ValueError as exc:
                    raise RequestRejected(400, str(exc)) from exc
                if device == "cpu" or gpu.get("backend") == "native":
                    command += [str(input_path), str(output_path),
                                "--weights", str(self.server.weights),
                                "--threads", str(threads),
                                "--profile", "0", "--device", "cpu" if device == "cpu" else "cuda"]
                else:
                    command += [str(input_path), str(output_path),
                                "--device", gpu["device"],
                                "--weights", str(gpu["weights"]),
                                "--conf", str(gpu["conf"])]
                    if gpu["source"]:
                        command += ["--source", str(gpu["source"])]
                engine_log = ""
                persistent = self.server.workers.get(device)
                if persistent is not None:
                    try:
                        worker_device = "cuda" if device == "gpu" else device
                        engine_log = persistent.run(worker_device, threads, input_path, output_path)
                    except WorkerTimeout as exc:
                        raise RequestRejected(504, str(exc)) from exc
                    except WorkerError as exc:
                        raise RequestRejected(422, str(exc)[-1200:]) from exc
                else:
                    try:
                        result = subprocess.run(
                            command, capture_output=True, text=True,
                            timeout=INFERENCE_TIMEOUT_S, check=False,
                        )
                    except subprocess.TimeoutExpired as exc:
                        raise RequestRejected(
                            504, "Xử lý vượt quá 30 phút. Hãy thử tệp âm thanh ngắn hơn.") from exc
                    if result.returncode or not output_path.is_file():
                        details = (result.stderr or result.stdout or "Engine không tạo được tệp MIDI.").strip()
                        raise RequestRejected(422, details[-1200:])
                    if device == "gpu" and gpu.get("backend") != "native":
                        engine_log = (result.stderr or "").strip()
                        try:
                            meta = json.loads(result.stdout.strip().splitlines()[-1])
                            engine_log = (f"GPU {meta.get('device_name', 'CUDA')} · "
                                          f"model {meta.get('model_load_s', 0):.1f}s · "
                                          f"inference {meta.get('infer_s', 0):.2f}s")
                        except (ValueError, IndexError):
                            engine_log = engine_log or "GPU CUDA"
                    else:
                        engine_log = (result.stderr or "").strip()
                if not output_path.is_file():
                    raise RequestRejected(422, "Engine không tạo được tệp MIDI.")
                midi = output_path.read_bytes()
                try:
                    notes = midi_preview(midi)
                except ValueError as exc:
                    raise RequestRejected(500, str(exc)) from exc
                upload_name = self.headers.get("X-Filename", "ban-thu.wav")
                payload = {
                    "filename": safe_stem(upload_name),
                    "midi_base64": base64.b64encode(midi).decode("ascii"),
                    "vp_sheet": notes_to_vp_sheet(notes),
                    "vp_filename": vp_filename(upload_name),
                    "vp_out_of_range": out_of_range_count(notes),
                    "notes": notes,
                    "duration": round(duration, 3),
                    "sample_rate": sample_rate,
                    "device": device,
                    "engine": "c" if device == "cpu" else (
                        "c-cuda" if gpu.get("backend") == "native" else "pytorch-cuda"),
                    "engine_log": engine_log[-500:],
                }
        except RequestRejected as exc:
            status, message = exc.status, exc.message
        finally:
            inference_lock.release()
        if message is not None:
            self._fail(status, message)
        else:
            self._json(status, payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./tkc", help="Path to the compiled tkc executable")
    parser.add_argument("--weights", default="transkun-v2.tkw", help="Path to a converted TransKun .tkw model")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (localhost only by default)")
    parser.add_argument("--port", type=int, default=8765, help="Local web port")
    parser.add_argument("--gpu", choices=("auto", "on", "off"), default="auto",
                        help="Detect and offer CUDA GPU inference (default: auto)")
    parser.add_argument("--gpu-backend", choices=("auto", "native", "pytorch"), default="auto",
                        help="Prefer auto-built C/CUDA; auto can fall back to existing PyTorch")
    parser.add_argument("--gpu-device", default="cuda", help="Torch device for the GPU backend")
    parser.add_argument("--python-weights", default=None,
                        help="TransKun 2.0.pt checkpoint for the GPU backend")
    parser.add_argument("--python-conf", default=None,
                        help="TransKun 2.0.conf for the GPU backend")
    parser.add_argument("--python-source", default=None,
                        help="Optional transkun Python source checkout for the GPU backend")
    args = parser.parse_args()
    gpu = {"available": False, "name": None, "error": "GPU đã tắt (--gpu off).",
           "device": args.gpu_device, "weights": None, "conf": None, "source": None}
    if args.gpu != "off":
        if args.gpu_backend != "pytorch":
            if args.gpu_device in ("cuda", "cuda:0"):
                gpu = probe_native_gpu(Path(args.weights))
            else:
                gpu["error"] = "Backend C/CUDA hiện hỗ trợ thiết bị cuda:0."
            if not gpu["available"]:
                print(f"[playground] Native CUDA: {gpu['error']}", flush=True)
        if args.gpu_backend == "pytorch" or (args.gpu_backend == "auto" and not gpu["available"]):
            source = Path(args.python_source).resolve() if args.python_source else None
            weights = Path(args.python_weights).resolve() if args.python_weights else None
            conf = Path(args.python_conf).resolve() if args.python_conf else None
            gpu = probe_gpu(args.gpu_device, weights, conf, source)
        if args.gpu == "on" and not gpu["available"]:
            raise SystemExit(f"Không bật được GPU: {gpu['error']}")
    server = PlaygroundServer((args.host, args.port), Handler,
                              Path(args.binary), Path(args.weights), gpu)
    server.warm_workers()
    print(f"transkun.c playground: http://127.0.0.1:{args.port}")
    if gpu["available"]:
        label = "C/CUDA FP32" if gpu.get("backend") == "native" else f"PyTorch {args.gpu_device}"
        print(f"GPU backend: {gpu['name']} ({label})")
    elif args.gpu != "off":
        print(f"GPU backend unavailable: {gpu['error']}")
    if not server.weights.is_file():
        print(f"Model not found: {server.weights}")
        print("Provide a converted .tkw file with --weights or make playground WEIGHTS=/path/to/model.tkw")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng playground.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
