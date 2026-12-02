# transkun.c

A native C implementation of the TransKun 2.0.1 piano transcription pipeline, with a local web playground and optional native CUDA acceleration. CPU inference uses exact FP32; the C engine does not need Python at runtime.

![transkun.c audio-to-MIDI inference pipeline](assets/transkun-c-pipeline.svg)

## Build and run

```sh
make
./tkc input.wav output.mid --weights /path/to/model.tkw --threads 8
```

The repository does not add converted `.tkw` model files. Convert the official checkpoint with NumPy and PyTorch installed:

```sh
python3 -m pip install numpy torch
python3 tools/convert_weights.py transkun/pretrained/2.0.pt transkun-v2.tkw
```

Run the local playground with `make playground WEIGHTS=transkun-v2.tkw`, then open <http://127.0.0.1:8765>. The model is loaded once and reused between requests. The server binds to localhost and removes temporary audio/MIDI files after each request. FFmpeg enables compressed audio formats.

## CUDA

The separate `tkc-cuda` binary uses native C/CUDA FP32 for transformer attention/FFNs and scoring. An NVIDIA driver, CUDA driver development library, NVRTC and cuBLAS are required. Build it with `make tkc-cuda`; the playground probes native CUDA automatically when available and can fall back to the upstream PyTorch backend. See [`playground/README.md`](playground/README.md) for configuration details.

## Tests and design notes

```sh
make test
make test-playground
make e2e
```

- [`DESIGN.md`](DESIGN.md): modules and memory plan.
- [`SPEC.md`](SPEC.md): verified model and inference details.
- [`REPORT.md`](REPORT.md): correctness, validation and measured performance.
- [`README.upstream.md`](README.upstream.md): original TransKun project documentation.

This fork retains the upstream Python implementation in `transkun/`. The C implementation and upstream project are distributed under the MIT license; see [`LICENSE`](LICENSE).
