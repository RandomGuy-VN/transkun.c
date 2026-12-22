# transkun.c Playground

A small, local-only web UI for converting an audio recording to MIDI and a
Virtual Piano (VP) keyboard sheet. The browser is just the interface, piano
roll and sheet preview; the audio is sent to a Python server bound to
`127.0.0.1` and processed on that machine.

Two inference backends are available:

- **CPU** — the repository's `tkc` C executable (exact FP32).
- **GPU** — native C/CUDA FP32 using the same `.tkw` weights as the CPU engine.
  The server builds `tkc-cuda` automatically when missing or out of date, probes
  the GPU and kernels, and selects GPU by default when available. Transformer
  attention/FFNs and the scorer run on the GPU; the front-end, convolutions,
  positional embeddings, upsampling, semi-CRF and attributes still run on CPU.
  CPU threads therefore remain configurable in native GPU mode.

The official TransKun PyTorch/CUDA model is available as an optional fallback
through the separately installed `transkun` package.
`GPU_BACKEND=auto` prefers native C/CUDA, then tries PyTorch, then leaves CPU
available if neither GPU backend can start. `GPU_BACKEND=native` or `pytorch`
selects one backend explicitly.

## Start

Build the executable and launch the playground. If `transkun-v2.tkw` exists in
the repository root (the CLI's default), no arguments are needed:

```sh
make playground
# point at a model elsewhere:
make playground WEIGHTS=/path/to/transkun-v2.tkw
# skip the CUDA probe and run CPU-only:
make playground GPU=off
# require the native GPU backend, with no PyTorch fallback:
make playground GPU=on GPU_BACKEND=native
```

Open <http://127.0.0.1:8765>. Stop the server with `Ctrl+C`.

The repository intentionally does not include model weights. Convert an
official TransKun 2.0.1 checkpoint to the `.tkw` format expected by the C engine
with the existing conversion tool:

```sh
python3 tools/convert_weights.py /path/to/2.0.pt /path/to/transkun-v2.tkw
```

See the [model setup instructions](../README.md#build-and-run) for the official
checkpoint download. Downloaded checkpoints and converted weights are ignored
by Git.

The conversion tool requires NumPy and PyTorch. You can also provide an existing
`.tkw` file. To use a different port, run
`python3 playground/server.py --binary ./tkc --weights /path/to/model.tkw --port 9000`.

GPU options:

```sh
# default: probe CUDA and offer GPU when available
make playground

# force a GPU probe failure to be fatal at startup
python3 playground/server.py --gpu on

# CPU-only server (skip GPU build/probes)
python3 playground/server.py --gpu off

# install the optional reference backend in your Python environment
python3 -m pip install transkun==2.0.1

# use the installed PyTorch backend explicitly
python3 playground/server.py --gpu-backend pytorch

# override the PyTorch checkpoint/conf/source
python3 playground/server.py --python-weights /path/2.0.pt \
    --python-conf /path/2.0.conf --python-source /path/transkun_src
```

If the `transkun` package is installed, its bundled `pretrained/2.0.pt` and
`2.0.conf` are used automatically by the PyTorch fallback only.

### Native CUDA build

```sh
make tkc-cuda
./tkc-cuda --cuda-info
./tkc-cuda input.wav output.mid --weights transkun-v2.tkw --device cuda --threads 8
make test-cuda
```

An NVIDIA driver, CUDA driver development library, NVRTC and cuBLAS are required.
`tools/cuda_config.py` searches `CUDA_HOME`/`CUDA_PATH`, installed CUDA Toolkits,
and NVIDIA Python wheels without importing PyTorch. For wheel installations it
can use Triton's compiler headers; missing CCCL headers are installed into
`build/cuda-deps` using pip. System Python packages are not modified. Kernel
source is embedded in the binary and compiled by NVRTC for the detected GPU at
startup; `nvcc` is not needed for this path. An incomplete CUDA setup produces a
build/probe error instead of advertising a working native GPU.

The separate `tkc-cuda` binary preserves the normal `tkc` CPU binary. The
existing `make CUDA=1` switch also builds the default `tkc` with CUDA enabled.
Native GPU mode currently uses the first CUDA device. CPU mode still works in
the CUDA-enabled binary using `--device cpu`.

## MIDI and Virtual Piano sheet output

Each transcription produces both a Standard MIDI file and a text sheet for
<https://virtualpiano.net> (select **Sheet VP** under *Định dạng kết quả* to
make it the default result view, or switch tabs in the results panel). Both
downloads remain available: `.mid` from the piano-roll view and `.txt` from the
sheet view. The JSON response of `/api/transcribe` includes the MIDI data plus
`vp_sheet`, `vp_filename` and `vp_out_of_range`.

The sheet maps the transcribed notes onto the 61-key Virtual Piano layout
(C2–C7). Notes that start together become simultaneous chords (`[tuo]`),
near-simultaneous notes form fast sequences (`tuo`), short gaps become spaces,
breath pauses become `|`, and longer gaps start a new line. Each line ends with
a `|` bar mark. Notes outside C2–C7 are folded by whole octaves into the
playable range; the sheet view reports how many notes were folded.

## Input and privacy

- **WAV**: uncompressed PCM 8/16/24/32-bit or float 32/64-bit (including
  `WAVE_FORMAT_EXTENSIBLE`), up to 64 channels. These files retain their original
  samples and work without FFmpeg.
- **MP3, FLAC, M4A, AAC, OGG/OGA, OPUS, AIFF/AIF/AIFC, WMA and WebM audio**:
  install `ffmpeg` and make sure it is on the server's `PATH`. Codec availability
  depends on that FFmpeg build. No extra Python package or `ffprobe` is needed.
  The picker advertises WAV only if FFmpeg is missing.
- The server detects content rather than trusting the extension or upload MIME
  type, and decodes the first audio stream locally to 44.1 kHz float32 WAV before
  invoking either CPU or GPU. Mono and stereo are preserved; wider channel
  layouts are downmixed to stereo. The result's sample rate is the rate of the
  prepared WAV. Native C CLI executables still take WAV input directly.
- Maximum upload size is 256 MB and maximum duration is 8 minutes (480 s).
  The limit is checked against decoded samples, so inaccurate container duration
  metadata cannot bypass it. Decoding is bounded to one second beyond the limit;
  longer audio is rejected rather than silently truncated. Audio decoding has
  its own two-minute timeout.
- Browser playback and waveform previews depend on browser codec support.
  A file can still be transcribed when the browser cannot preview it.
- CPU inference uses the exact FP32 profile; choose the number of threads in the
  UI. Native CUDA keeps full FP32 math (no TF32). Processing time depends on the
  recording and hardware; the server allows up to 30 minutes per request for
  either backend.
- The playground keeps the native C model process alive while the server runs.
  Weights (and native CUDA state when enabled) are initialized at startup and
  reused for later requests, avoiding a model reload on each transcription.
  Restart the server after replacing the model file.
- The server binds to localhost, saves temporary source/WAV/MIDI files only while an
  inference is running, then removes them. The generated MIDI and VP sheet are
  returned to the browser for download and in-page previews.

Run server, MIDI parser, Virtual Piano conversion, audio preparation and HTTP
routing tests with `make test-playground`. The real compressed-format tests run
when FFmpeg is installed.
