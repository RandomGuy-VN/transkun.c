#!/usr/bin/env python3
"""gen_random_weights.py - synthetic .tkw with the exact expected shapes.

Purpose: end-to-end smoke tests / benchmarks WITHOUT the trained checkpoint.
NOT the trained model; outputs are musically meaningless.

Usage: python gen_random_weights.py out.tkw [scale]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_weights import DIMS, pack_tkw  # noqa: E402


def synth_mel():
    """torchaudio.functional.melscale_fbanks(2049, 30, 8000, 229, 44100,
    norm=None, mel_scale='htk')."""
    f_min, f_max, n_mels, n_freqs = 30.0, 8000.0, 229, 2049
    hz2m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    m2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    f_pts = m2hz(np.linspace(hz2m(f_min), hz2m(f_max), n_mels + 2))
    f = np.linspace(0.0, 22050.0, n_freqs)
    lower = (f[:, None] - f_pts[None, :-2]) / np.diff(f_pts)[None, :-1]
    upper = (f_pts[None, 2:] - f[:, None]) / np.diff(f_pts)[None, 1:]
    fb = np.maximum(0.0, np.minimum(lower, upper))
    return fb.astype("<f4")


def main():
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("usage: python gen_random_weights.py out.tkw [scale]", file=sys.stderr)
        return 2
    scale = float(sys.argv[2]) if len(sys.argv) == 3 else 0.05
    if not np.isfinite(scale) or scale < 0:
        print("scale must be a finite non-negative number", file=sys.stderr)
        return 2

    rng = np.random.default_rng(42)
    items = []
    for name, dims in DIMS.items():
        if name == "framewiseFeatureExtractor.freq2mels":
            data = synth_mel()
        elif name == "framewiseFeatureExtractor.spectrogramExtractor.win":
            n = dims[0]
            data = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype("<f4")
        elif name.startswith("framewiseFeatureExtractor.spectrogramExtractor.winGen."):
            # logits; sigmoid keeps sigma/center in (0,1), so windows stay finite
            data = rng.normal(0.0, 0.5, dims).astype("<f4")
        else:
            data = rng.normal(0.0, scale, dims).astype("<f4")
        items.append((name, data))

    size = pack_tkw(items, sys.argv[1])
    print(f"wrote {sys.argv[1]} ({size / 1e6:.1f} MB, {len(items)} tensors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
