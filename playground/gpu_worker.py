#!/usr/bin/env python3
"""Run the official TransKun model on CUDA and write a MIDI file.

This reference backend is an optional fallback for the native C/CUDA engine. The server
starts this worker as a subprocess and parses the single JSON line on stdout.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import warnings


def packaged_file(name: str) -> Path:
    spec = importlib.util.find_spec("transkun")
    if not spec or not spec.origin:
        raise FileNotFoundError("Không tìm thấy gói transkun. Hãy cài bản PyTorch của TransKun.")
    path = Path(spec.origin).parent / "pretrained" / name
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy {name} trong gói transkun: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--conf", default=None)
    parser.add_argument("--source", default=None, help="Optional checkout of the transkun Python package")
    parser.add_argument("--step", type=float, default=8.0)
    parser.add_argument("--segment", type=float, default=16.0)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    if args.source:
        sys.path.insert(0, str(Path(args.source).resolve()))
    from wav_io import decode_wav

    import numpy as np  # noqa: F401  (ensures a clear error if numpy is missing)
    import soxr
    import torch
    import moduleconf

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA không khả dụng trong PyTorch.")
    device = torch.device(args.device)
    weights = Path(args.weights) if args.weights else packaged_file("2.0.pt")
    conf_path = Path(args.conf) if args.conf else packaged_file("2.0.conf")

    started = time.perf_counter()
    conf_manager = moduleconf.parseFromFile(str(conf_path))
    TransKun = conf_manager["Model"].module.TransKun
    model = TransKun(conf=conf_manager["Model"].config).to(device)
    checkpoint = torch.load(str(weights), map_location=device)
    state = checkpoint.get("best_state_dict") or checkpoint.get("state_dict")
    if state is None:
        raise ValueError("Checkpoint không có state_dict/best_state_dict.")
    model.load_state_dict(state, strict=False)
    model.eval()
    torch.set_grad_enabled(False)
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - started

    audio, source_rate = decode_wav(Path(args.input).read_bytes())
    model_rate = int(model.fs)
    if source_rate != model_rate:
        audio = soxr.resample(audio, source_rate, model_rate)
    tensor = torch.from_numpy(audio).to(device)

    torch.cuda.synchronize(device)
    infer_started = time.perf_counter()
    with torch.inference_mode():
        notes = model.transcribe(
            tensor,
            stepInSecond=float(args.step),
            segmentSizeInSecond=float(args.segment),
            discardSecondHalf=False,
        )
    torch.cuda.synchronize(device)
    infer_s = time.perf_counter() - infer_started

    from transkun.Data import writeMidi
    writeMidi(notes, resolution=960).write(str(args.output))
    print(json.dumps({
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "model_load_s": round(load_s, 3),
        "infer_s": round(infer_s, 3),
        "notes": len(notes),
        "sample_rate": model_rate,
    }))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # the server forwards stderr to the browser
        import traceback
        traceback.print_exc()
        print(f"gpu worker: {exc}", file=sys.stderr)
        raise SystemExit(1)
