# transkun.c

A native C implementation of the TransKun 2.0.1 piano transcription pipeline, with a local web playground and optional native CUDA acceleration. CPU inference uses exact FP32; the C engine does not need Python at runtime.

![transkun.c audio-to-MIDI inference pipeline](assets/transkun-c-pipeline.svg)

## Build and run

```sh
make
./tkc input.wav output.mid --weights /path/to/model.tkw --threads 8
```

Model weights are downloaded separately. In a Python environment with NumPy and
PyTorch installed, download the official TransKun 2.0.1 checkpoint and convert it
to the C engine's `.tkw` format:

```sh
python3 -m pip install numpy torch
mkdir -p models
curl --fail --location \
  https://raw.githubusercontent.com/Yujia-Yan/Transkun/c5cb8370e17b4a1650b5971ba87ee4b0d208e5b6/transkun/pretrained/2.0.pt \
  --output models/2.0.pt
python3 tools/convert_weights.py models/2.0.pt transkun-v2.tkw
```

You can also convert an existing official checkpoint or use an existing `.tkw`
file. Downloads and converted weights are ignored by Git.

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

The playground's PyTorch fallback and the Python comparison tools use the
optional upstream package, installed separately with
`python3 -m pip install transkun==2.0.1`. For benchmarks, `--source /path/to/Transkun`
selects an external upstream checkout; otherwise the installed package and its
bundled checkpoint/configuration are used. CPU and native CUDA inference use
the C implementation and converted weights.

## Upstream and license

Based on [Yujia-Yan/Transkun](https://github.com/Yujia-Yan/Transkun), by Yujia Yan
and collaborators. The original project's training code, model cards and papers
are documented in the [upstream README](https://github.com/Yujia-Yan/Transkun#readme).
Distributed under the MITNC 1.0 license; see [`LICENSE`](LICENSE).
