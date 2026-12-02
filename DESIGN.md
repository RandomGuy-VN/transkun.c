# DESIGN.md — module map, memory plan, kernel list, decision log

## 1. Module map

```
include/tkc.h          public API + verified constants + shared decls
src/wav.c              RIFF/WAVE reader (u8/s16/s24/s32/f32, any ch), hardened;
                       channels folded to mono, *ch always 1
src/resample.c         windowed-sinc -> 44.1k mono          [A1 approximation vs soxr HQ]
src/fft.c              rfft(4096, ortho): 2048-pt radix-2 complex + split trick
src/mel.c              hann + 5 learnable gaussians; torchaudio HTK fbanks (norm=None); lognorm
src/arena.c            one bump allocator, 64B allocated base and 64B rounding,
                       mark/restore lifetime, peak tracking
src/gemm_f32.c         blocked GEMM: AVX2 FMA 8x8 microkernel + packed panels + scalar ref
src/conv.c             Conv2d k3, NHWC, AVX2 output-channel vectorization with packed
                       weights, row-threaded; ConvTranspose1d k8s8 as batched per-phase
                       GEMM over all 90 symbols
src/attention.c        BasicBlock: RMSNorm -> MHA (SDPA 8x32) -> LayerScale -> FFN,
                       F then T axis, group-threaded with per-worker scratch
src/norm.c             GELU (A&S erf), RMSNorm, AVX2 GroupNorm(4) affine in NHWC/NCHW
src/posemb.c           cos-features + MLP, 3 instances (freq/TF-grid/TE-events),
                       tiled GEMM and pool-parallel over point tiles
src/model.c            front-end driver, backbone orchestration, scorer (q/k/diag split)
src/semicrf.c          S = GEMM(K,Q^T) with |e-b| scaling; viterbiBackward DP O(T)/track,
                       per-symbol threading with per-task scratch
src/attrs.c            velocity mode (argmax), CB mean OF refine, presence logits
src/stitch.c           segment loop (353280 step), merge/replace, resolveOverlapping
src/midi.c             SMF format 1, TPQ 960, tempo 120bpm; CC64/CC67 pedals
src/tkw.c              .tkw v2 container (mmap), context lifecycle, tensor lookup + validation
src/cpu.c              cpuid/getauxval dispatch (AVX2/FMA/F16C/AVX512F/NEON)
src/threadpool.c       minimal pthread pool, synchronous pool_for, compile-out -DTKC_NO_THREADS
tools/convert_weights.py   2.0.pt -> .tkw, asserts every name/shape (offline, torch)
tools/gen_random_weights.py synthetic .tkw for smoke tests (NOT the trained model)
tools/dump_golden.py       PyTorch golden tensor dump (offline)
tools/eval_f1.py           mir_eval note/onset+offsets50ms F1
tools/sweep_quant.py       per-layer quantization sensitivity harness
tests/test_all.c           unit + integration suite (see REPORT.md §4.1)
tests/bench_kernels.c      GEMM GMAC/s, full synthetic segment timing
```

## 2. Memory plan (fp32 exact, T=691)

| Buffer | Size | Lifetime |
|---|---|---|
| frames (T×4096) | 11.3 MB | front-end only (restored) |
| mel (T×229×6) | 3.8 MB | full segment |
| conv path (h,hp,c1..c4) | ~90 MB max | backbone only (restored) |
| hAll + scratch | ~55 MB | transformer only |
| ctx (90×691×256) | 63.7 MB | scorer+attrs |
| q, k (2×63.7 MB) | 127.4 MB | scorer+semicrf |
| S (T×T, reused per symbol) | 1.9 MB | semicrf |
| **arena total (measured CLI peak)** | **227.5 MB** | single 384 MB reservation, zero malloc in hot path |

Weights are mmap'd read-only (RSS counted separately; real `.tkw` fp32 = 54 MB,
184 tensors, 14.087 M parameters).

The arena base is allocated with `posix_memalign(..., 64, ...)` (or
`_aligned_malloc` on Windows) so `tkc_arena_alloc`'s 64-byte alignment contract
holds for every returned pointer. Allocation failure paths either propagate
`TKC_ERR_MEM` or leave the destination zeroed where the stage contract requires
finite output.

## 3. Kernel list & status

| Kernel | Status | Notes |
|---|---|---|
| GEMM AVX2 8×8 FMA + pack | done | NN/NT/TN/TT, alpha/beta, tested against naive |
| conv k3 | done | implicit NHWC loops, AVX2 output-channel vectors, packed weights, row threading |
| ConvTranspose1d k8s8 | done | per-phase GEMM, batched over all symbols, tail tested |
| rfft 4096 | done | radix-2 + split; fp64-generated twiddles stored fp32; rel err ~1.2e-7 |
| SDPA | done | per-head GEMM + fused softmax; F/T group threading |
| posemb MLP | done | point-tiled GEMM, pool-parallel, allocation-failure safe |
| GroupNorm | done | AVX2 NHWC (conv path) and NCHW, serial/threaded |
| Viterbi | done | scalar DP + GEMM-backed S, per-symbol threads, capped mode |
| MIDI/stitch/attrs | done | upstream constants, golden-matched note times |

## 4. Decision log (kept: rejected alternatives)

1. **Outcome-verified scorer orientation**: upstream computes
   `S[end,begin] = |end-begin| * <q_end, k_begin>`; C stores `S[begin][end]`
   (`K @ Q^T`) to match the row-major DP, with q pre-scaled by `1/sqrt(256)` and
   an exact-zero skip score.
2. **Axis transpose between F/T attention** (kept) vs strided access (rejected:
   correctness first; the copies are small relative to GEMM work).
3. **LayerScale vector init 1e-2** (verified) — NOT scalar ReZero.
4. **Skip score hard-zero** (verified from upstream `b = diag*0.0`).
5. **Resampler: windowed-sinc [A1]** (kept) vs soxr port (rejected: scope) —
   exact bypass at native 44.1 kHz; delta documented.
6. **TPQ 960 format-1 MIDI** (kept) — mirrors pretty_midi defaults;
   ticks = round(s·1920); tempo 500000 us/qn.
7. **Arena single 384 MB reservation** (kept) vs per-stage malloc (rejected:
   no malloc on the hot path; measured peak 227.5 MB). Base is explicitly
   64-byte aligned.
8. **Synthetic-weights e2e smoke test** (kept) — validates structure/shapes/
   NaN/leaks in CI without the checkpoint; musical output requires real `.tkw`.
9. **TKW v2 container** (kept) — 16-byte header, 120-byte entries, 64-byte
   aligned blob. v1 files are rejected because their 96-byte entries make the
   table ambiguous; regeneration is one command.
10. **Synchronous thread pool** (kept) — `tkc_pool_for` returns only after all
    tasks finish. Nested calls from a worker fall back to serial, and concurrent
    external calls are serialized, so stage code cannot observe partial work.
11. **Only the exact profile** (kept) — fast/tiny are reserved but clamp to
    exact rather than silently producing different weights/results.
12. **Input always folded to mono** (kept) — matches the upstream transcribe
    path, which averages channels before the model.

## 5. Risks

- R1: **resolved** — checkpoint names/shapes and golden notes verified on 2 s
  and 15 s audio (see REPORT.md §2).
- R2: GELU erf via A&S polynomial (|err| < 1.5e-7) — inside the 1e-4 gate.
- R3: resample delta vs soxr for non-44.1 kHz input remains unmeasured; native
  44.1 kHz bypasses the filter.
- R4: attention/DP tie-breaks verified (skip on tie); softmax exact.
- R5: threading is now used in conv, attention, posemb, upconv, and semi-CRF.
  Pool tasks write disjoint ranges; threaded output is bit-matched against the
  serial path in `tests/test_all.c`.
- R6: the arena is sized and reference-tested for the exact profile at the
  default 16 s segment. Much longer segments would need a larger reservation;
  that operating point has not been golden-tested.
