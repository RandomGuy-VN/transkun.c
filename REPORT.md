# REPORT.md — transkun.c status (measured, not claimed)

Hardware/compiler for ALL numbers below:
- AMD Ryzen 5 7535HS, 6 cores / 12 threads (AVX2+FMA, no AVX-512)
- Debian, gcc 16.2.1 20260810; clang 23.1.1 checked as a second compiler
- `-O3 -march=native -std=gnu11`; 8 worker threads unless noted
- Date: 2026-11-19

## 1. Result summary

The pure-C engine implements the full TransKun 2.0.1 pipeline (WAV -> log-mel ->
backbone -> scorer -> semi-CRF -> attributes -> stitched MIDI) with no Python or
torch at runtime. On the official checkpoint it reproduces the reference notes;
the hardening pass below found and fixed every crash, leak, and wrong-result bug
encountered, including malformed WAV/TKW inputs, allocation failures, integer
overflow, and thread-pool re-entrancy/concurrency hazards. The unit suite,
synthetic end-to-end suite, ASan, UBSan, and a no-threads build all pass.

## 2. Upstream conformance gate — PASSED

### 2.1 Checkpoint audit

- `tools/convert_weights.py` reads the official `2.0.pt` and verifies **184/184**
  tensor names and shapes before writing.
- Exact parameter count: **14,087,028 (14.087 M)**.
- Names use the real `state_dict` indices (`.mlp.3.*`, `fnnBlock*.module.3.*`,
  `velocityPredictor.3.*`, `refinedOFPredictor.3.*`) and include
  `framewiseFeatureExtractor.spectrogramExtractor.win [4096]`.
- Packed container: `TKW1` v2, 16-byte header, 120-byte entries, 64-byte-aligned
  blob; 54 MB for the real fp32 weights. v1/96-byte files are rejected with a
  clear error.

### 2.2 Golden comparison vs PyTorch 2.0.1

Intermediate tensors were dumped from the reference model with
`tools/dump_golden.py` and compared stage by stage on a 2 s WAV: mel, post-conv
features, `tgt`, `ctx`, `q`/`k`/`diag`, and the first-segment per-symbol
intervals all match the upstream Python output.

Final MIDI note comparison (pitch, velocity, start/end):

| Audio | Notes | Pitch/velocity | Max time diff |
|---|---|---|---|
| 2 s | 2 | identical | **0.000187 s** |
| 15 s (multi-segment stitching) | 18 | identical | **0.000259 s** |

The small time differences are fp32 accumulation order; note identities and
stitch boundaries are unchanged. MIDI is format 1, TPQ 960, tempo 500000 us/qn,
with sustain (CC64) / soft (CC67) events written as the upstream semantics
require.

## 3. Correctness fixes found during the stabilization pass

These were real defects, not cosmetic changes:

1. **Backbone upsampling processed only the first event track** — only symbol 0
   received upsampled features. `tkc_upconv_k8s8_n` now runs all 90 symbols;
   this was the root cause of unusable real-weight output.
2. **FFN GEMM leading dimension** — the second Linear used the wrong `ldb`,
   corrupting every transformer block (and crashing on some shapes).
3. **Front-end size overflow** — a `(long long)SIZE_MAX` expression could wrap
   on malformed/huge frame counts; replaced with explicit range checks.
4. **Arena base alignment** — the bump allocator rounds sizes but the base was
   only `malloc`-aligned, so its documented 64-byte contract was false. The base
   is now `posix_memalign`/`_aligned_malloc`.
5. **TKW name termination** — the loader forced `name[63] = 0` before checking
   for NUL, so an unterminated 64-byte name could silently alias. It now
   requires a NUL within the raw 64 bytes before any C-string use.
6. **posemb allocation failure and overflow** — failed tiles now zero their
   output instead of leaving uninitialized data; point counts are guarded
   against `INT_MAX` overflow.
7. **Huge-input guard** — `tkc_transcribe_segment` rejects `T > INT_MAX/2`
   instead of overflowing interval/DP arithmetic.
8. Earlier hotfixes retained: Makefile TAB recipes, WAV `data` double-free,
   config defaults not applied for zero-initialized `tkc_config` (infinite
   stitch loop), and warning cleanup.

## 4. Stability and validation

### 4.1 Test suite (`make test`, then `make e2e`)

`make test` covers:

- rfft(4096, ortho) vs naive DFT; GELU, RMSNorm, log-mel
- GEMM NN/NT/TN/TT with alpha/beta paths vs naive
- conv3x3 for all four stride combinations: serial vs threaded bit-match and
  naive-reference comparison
- GroupNorm NHWC/NCHW, serial and threaded, against naive references
- batched/tail ConvTranspose1d, serial/threaded/single
- BasicBlock F/T cross-attention: threaded bit-match and naive reference
- posemb input/grid/event variants (naive refs, tiled/threaded bit-match,
  missing-weight behavior)
- capped Viterbi, forced start, clamp handling; semi-CRF decode threaded
  bit-match + reference + interval caps
- `tkc_resolve_overlapping`
- arena/config clamps
- WAV u8/s16/s24/s32/f32, stereo fold, empty and malformed files
- resample identity/fold/DC/argument checks
- MIDI writer, event order, pedal CC, tempo, NaN/clamp rejection
- malformed TKW containers: empty, short, bad magic, v1, zero/truncated table,
  missing weights, wrong dtype, unterminated name, zero dim, bad ndim, count
  overflow, overlapping/out-of-range blobs
- thread pool synchronous completion, re-entrancy fallback, concurrent callers
- public API argument validation
- synthetic end-to-end pipeline (random weights, silence) including MIDI parse

Measured: `make test` **0.22 s**; `make e2e` **22.9 s**; both print
`ALL TESTS PASSED` and exit 0. The only stderr text in e2e comes from the
intentional malformed-container tests.

### 4.2 Sanitizers

- ASan + UBSan unit suite (`make asan`): **0.63 s**, clean, no leaks.
- ASan + UBSan full synthetic e2e (`make asan-e2e`, short segments): **108.4 s**,
  clean, exit 0. Short segments are used only under ASan so the sanitizer run is
  practical; the real 16 s/8 s tiling is covered by the CLI golden runs.

### 4.3 Build matrix

- gcc and clang: warning-free with `-Wall -Wextra`; unit suite passes on both.
- `-DTKC_NO_THREADS` with gcc and clang: warning-free; all applicable tests
  pass (thread-pool test reports `[skip]`). No pthread dependency is required.
- `make libtkc.a` builds a static library; `make bench` builds kernel benches.

### 4.4 Robustness behavior

- Library entry points return `TKC_ERR_*`; they never abort or exit on bad input.
- Config values are clamped (`threads` 1..64, segment 1..60 s, hop positive and
  below the segment, profiles fall back to exact).
- Failed weight load leaves the context clean and reusable.
- Thread pool is synchronous and serializes concurrent `tkc_pool_for` calls;
  re-entrant calls inside a worker fall back to serial execution.
- Semi-CRF decode is threaded per symbol with per-task scratch; capped interval
  output fails cleanly without partial state.
- Clang static analyzer (`scan-build make clean all`): **no bugs found**.

## 5. Performance (measured, real 2.0.1 weights)

Full CLI:

| Audio | Threads | Process | RTF | Arena peak |
|---|---|---|---|---|
| 2 s | 8 | **19.25 s** | 9.63 | 227.5 MB |
| 15 s | 8 | **25.97 s** | 1.73 | 227.5 MB |

The 2 s case still runs the upstream three padded segment passes, so fixed
per-segment cost dominates; longer audio amortizes it.

Single 16 s segment (`tkc_transcribe_segment`, including padding):

| Threads | Time | Segment RTF | Speedup |
|---|---|---|---|
| 1 | 23.46 s | 1.466 | 1.0x |
| 2 | 12.98 s | 0.811 | 1.81x |
| 4 | 7.64 s | 0.478 | 3.07x |
| 8 | 5.82 s | 0.364 | 4.03x |
| 12 | 4.91 s | 0.307 | 4.78x |

The arena reserves 384 MB up front; the observed exact-profile peak is
227.5 MB. GEMM benchmark: **16.8 GMAC/s (33.7 GFLOP/s)**, one thread. These are
single-run numbers on a laptop CPU and are meant as a sanity check, not a
tuned benchmark.

## 6. Known limits (honest)

- Only the exact fp32 profile is implemented; `TKC_PROFILE_FAST/TINY` currently
  clamp to exact.
- Resampling to 44.1 kHz uses a windowed-sinc implementation, not soxr HQ.
  Native 44.1 kHz input bypasses it; the ΔF1 for other rates is unmeasured.
- Golden audio comparison covers 2 s and 15 s; longer inputs use the same
  segment loop but are not exhaustively reference-compared.
- Multichannel input is folded to mono before inference (documented in
  `tkc_wav_read`).
- The arena is a single 384 MB reservation; embedded users may want a smaller
  configured budget.

## 7. Reproduction

```
make test                 # unit + integration suite
make e2e                  # synthetic checkpoint, full pipeline
make asan                 # ASan+UBSan unit suite
make asan-e2e             # ASan+UBSan full synthetic pipeline
python3 tools/convert_weights.py 2.0.pt 2.0.tkw
./tkc in.wav out.mid --weights 2.0.tkw --threads 8
```

For a PyTorch golden dump: `python3 tools/dump_golden.py 2.0.pt 2.0.conf in.wav <outdir>`.
