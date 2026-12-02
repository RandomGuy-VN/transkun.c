# SPEC.md — TransKun v2 spec VERIFIED from official source (Phase 0)

Source of truth: `github.com/Yujia-Yan/Transkun` (clone @ 2026-11-18), files
`transkun/pretrained/2.0.conf`, `ModelTransformer.py`, `LayersTransformer.py`,
`Util.py`, `CRF/NeuralSemiCRFInterval.py`, `Data.py`, `transcribe.py`.
Per prompt rule 0: source/checkpoint WINS over the paper summary in the prompt.
Every deviation below is listed.

**Verification status (2026-11-19):** the official 2.0.1 checkpoint was loaded
and converted (184 tensors, 14,087,028 params, names/shapes verified by
`tools/convert_weights.py`). Golden tensors and final notes were compared
against PyTorch on 2 s and 15 s audio; pitches/velocities match exactly and note
times differ by at most 0.000259 s (fp32 accumulation order). See REPORT.md §2.

## 1. Verified pipeline (checkpoint 2.0.conf overrides code defaults)

| Layer | Verified value | Source | Diff vs prompt |
|---|---|---|---|
| sr / hop / window | 44100 / 1024 / 4096 | 2.0.conf | same |
| mel bins / f_min / f_max | 229 / 30 / 8000 | 2.0.conf | same |
| sub-windows | **6 total** = 1 periodic Hann + **5 learnable Gaussian** (nExtraWins=5) | 2.0.conf + Util.GaussianWindows | prompt said "paper 5, export 6, must verify" → **6 channels**; Gaussians are *learnable* (sigma/center params) — NOT fixed |
| rfft normalization | `norm="ortho"` (1/sqrt(4096)) | Util.Spectrum | prompt listed as open question → verified |
| mel filterbank | torchaudio `melscale_fbanks` defaults: **HTK mel scale, norm=None (no slaney)**, `linspace(0, sr//2, 2049)` bin freqs | Util.MelSpectrum | verified |
| log-mel | `(log(m+1e-5) − log(1e-5)) / (−log(1e-5))` (eps=1e-5, log=True) | Util.MelSpectrum(log=True) | prompt flagged eps — verified 1e-5 |
| input gain norm | frames standardized **before** mel: (x−μ)/(σ+1e-8), σ = **unbiased** (N−1), over all T·4096 frame samples incl. pad zeros | ModelTransformer.processFramesBatch | prompt missed this stage entirely |
| makeFrame | nFrame = ceil(N/hop)+1, leftPad = win/2 = 2048 (centers at t·hop), rightPad = (nFrame−1)·hop+2048−N | Util.makeFrame | verified |
| conv stack | inputConv 6→64 k3 p1 (+freq posemb), then ConstantPad2d((2,1,4,3)) → conv 64→128 k3 s(2,1) → 128→256 k3 s(2,2) → 256→256 k3 s(2,2) → 256→256 k3 s(1,1); **GroupNorm(4) affine after each, GELU except last (GN only)** | LayersTransformer.Backbone (downsampleF=True) | same as prompt, padding values + GN affine now exact |
| T′/F′ for 16 s | **T = 691 frames** (ceil(705600/1024)+1) → conv path gives **T′ = 88, F′ = 58** | computed from verified shapes | prompt estimated 87×58 → exact 88×58 |
| aggregation tracks | zero-pad +1 time row and +1 freq col **before posemb**; then posemb added → they are content-free + posemb | Backbone.forward F.pad | verified |
| event tracks | **content-free**: hTarget = posembTE only (no conv features), coords (t, symbolValue) | Backbone.forward | prompt ambiguous — verified |
| posemb | `phi = coords·W^T + b` (Linear, bias init U[−π,π]); `z = cos(phi)/sqrt(coordDim/2)`; MLP E→4E (GELU)→E. Three instances: freq (dim1, E=64), TF grid (dim2, E=256), TE events (dim2, E=256) | LearnableSpatialPositionEmbedding | prompt said "Fourier features B=256, MLP hidden 1024" → actual: **cos-only**, B learnable per-dim via Linear, hidden = 4·E (256 or 1024) ✓ |
| transformer | 6 BasicBlocks; each = **F-attn (over 149) → FFN → T-attn (over 89) → FFN**; 8 heads × 32; standard SDPA (approx kernels = None, verified); **QKV: y=x@W (no bias); out_proj: Linear WITH bias**; FFN 256→1024 (GELU erf)→256; RMSNorm pre-norm eps 1e-6 **no weight**; residual = **LayerScale per-channel (init 1e-2)**, not scalar ReZero | 2.0.conf + LayersTransformer | prompt: "12 block luân phiên, ReZero scalar, RMSNorm có trọng số?" → corrected: 6 blocks × 2 attention, LayerScale vector, RMSNorm weight-free |
| upsample | ConvTranspose1d(256→256, k=8, s=8), upsampleProjOnly=True (the full upConv branch exists but is NOT used at inference) — equals GEMM+reshape, weight layout (in,out,k) | Backbone (upsampleProjOnly default True) | verified |
| ctx dim | 256 = baseSize(64) × scoringExpansionFactor(4) | 2.0.conf | prompt assumed 64-ch ctx → ctx is 256 |
| scorer | Linear(256→513): split q(256), k(256), diag(1); **q scaled by 1/sqrt(256)=1/16**; S[e,b] = \|e−b\| · ⟨q_e,k_b⟩ + diag_e·δ(e,b) (lengthScaling="linear"); **skip score = diag·0.0 = 0 EXACTLY** | ScaledInnerProductIntervalScorer | prompt: "kiểm tra D và scoreε" → D=256, no eps term (withScoreEps=False) |
| semi-CRF decode | viterbiBackward (used at inference, forward=False): q[T−1]=diag·1[diag>0]; q[e]=max(q[e+1]+0, max_{b>e} q[b]+S[e,b]) + diag·1[diag>0]; **ties → skip** (torch.max first index); backtrack from forcedStartPos, singleton emitted before step | CRF/NeuralSemiCRFInterval.py | verified; forcedStartPos supported ✓ |
| symbols | [-64, -67] + [21..108] = 90 (−64 sustain CC, −67 soft CC) | ModelTransformer.targetMIDIPitch | verified |
| attributes | input [ctx_a, ctx_b, ctx_a·ctx_b] (768); velocity: Linear768→512, GELU, Linear512→128 → **argmax softmax (mode, criterion "hamming")**; OF: Linear768→512, GELU, Linear512→**4** = (ofValue 2, presence 2); of = (ContinuousBernoulli.mean(logits)−0.5)/0.99 clamp ±0.5; presence = logits>0 | ModelTransformer.transcribeFrames | prompt said "MLP 2 lớp hidden 512" ✓, "velocity 128 lớp" ✓, CB point estimate = mean ✓ (stable region poly + cut formula) |
| note times | start=(b+of_on)·hop/fs, end=(e+of_off)·hop/fs; start=max(start,lastEnd) per track; end≥start+1e-8 | transcribeFrames | verified |
| segment loop | pad begin/end by **ceil(8·44100)=352800**; segmentSize=ceil(16·fs)=705600; **stepSize=ceil(8·44100/1024)·1024=353280 (=345 frames)**; first forcedStartPos=344; next = max(lastP−345, 0); lastFrameIdx=round(705600/1024)=689 | ModelTransformer.transcribe | prompt said "overlap 50% stride 8s" ✓ with exact sample counts now |
| merge rule | per pitch: if e.start < last.end → hasOnset? **replace** : merge(end=max, hasOffset=e.hasOffset); else if hasOnset → append | transcribe | verified |
| final | last event per type gets hasOffset=True; keep only hasOffset; `resolveOverlapping`: sort (start,end,pitch), per-pitch truncate prev end to cur start, drop start≥end | transcribe + Data.py | verified |
| MIDI write | pretty_midi, **TPQ 960**, program 0, tempo 120 bpm; pitch>0 → note on/off; pitch<0 → CC(−pitch, 127) on / CC(−pitch, 0) off | Data.writeMidi | verified |
| resample | soxr.resample (HQ) if input fs ≠ 44100; input read via pydub /2^15 | transcribe.py | C engine uses windowed-sinc [A1] — see DESIGN |
| total params | **14,087,028 (14.087 M)** across 184 tensors | computed from verified shapes + official checkpoint | replaced the earlier ~12.5M estimate |

## 2. Compute budget (recalculated from verified shapes, per 16 s segment)

| Stage | MAC | Notes |
|---|---|---|
| FFT+mel | ~1.9 G | 691 frames × 6 windows × (FFT 4096 + mel matmul 2049×229) |
| inputConv | 0.55 G | 691×232×64×54 |
| downConv ×4 | ~18.0 G | 5.97 + 5.98 + 3.01 + 3.01 |
| posemb TF+TE MLP | ~7.0 G | 13261 pts × 2×256×1024 (candidate for precompute table 13.6 MB fp32) |
| transformer 6 blocks | ~125 G | per block 2×(QKV+out 3.48 G) + 2×FFN 6.95 G; N=13261 tokens |
| upConv | 4.15 G | 88×90×(256×256×8) |
| scorer map | 8.2 G | 62190×256×513 |
| S + Viterbi | ~11 G (full GEMM) / 5.5 G (triangle-only) + DP 21.4 M | 90 symbols |
| **Total** | **~170–175 G** | prompt estimate ~150 G — corrected |

Peak RAM (fp32 exact, 16 s segment): see DESIGN.md. Measured CLI arena peak:
**227.5 MB** (single 384 MB reservation).

## 3. Verification record and remaining work

Verified against the real 2.0.1 checkpoint (2026-11-19):
- [x] exact parameter total and every tensor name/shape — 184 tensors with
      14,087,028 params; `tools/convert_weights.py` asserts all names/shapes
      before writing a v2 `.tkw`.
- [x] golden tensor regression (mel, post-conv, LL block outputs, `tgt`, `ctx`,
      `q`/`k`/`diag`, first-segment per-symbol intervals) — matches PyTorch.
- [x] final note regression: 2 s (2 notes) and 15 s across the
      multi-segment stitch (18 notes); pitch/velocity exact, max time delta
      0.000259 s.
- [x] ABI/format hardening: v2 16-byte header + 120-byte entries + 64-byte
      blob alignment; v1/truncated/overlapping tables rejected.
- [x] ASan+UBSan unit and synthetic end-to-end runs clean. ThreadSanitizer was
      not part of this run; threading is covered by serial-vs-threaded
      bit-match tests plus synchronous, re-entrant, and concurrent pool tests.

Still open (not required for the 2.0.1 exact path):
- ΔF1 for fast/tiny profiles: profiles currently clamp to exact, so there is
  nothing to measure until those kernels exist. `tools/eval_f1.py` is ready
  for a MAESTRO v3 subset when they do.
- Resampler delta vs soxr HQ for non-44.1 kHz input is unmeasured; native
  44.1 kHz is exact and bypasses the resampler.
- Reference-comparison coverage beyond 2 s / 15 s clips is not exhaustive;
  longer audio exercises the same segment loop and merge code.
