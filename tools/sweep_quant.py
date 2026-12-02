#!/usr/bin/env python3
"""sweep_quant.py - per-layer quantization sensitivity harness (Phase 3 prep).

Quantizes one tensor group at a time in the .tkw (int8 symmetric per output
channel, dequantized back to f32 in place), reruns the C engine, and reports
note P/R/F1 vs the fp32 baseline MIDI.

Usage: python sweep_quant.py <base.tkw> <input.wav> <ref.mid> [--tkc ./tkc]
"""
import argparse
import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_weights import ENTRY, HEADER, DIMS  # noqa: E402

GROUPS = {
    "inputConv": ["backbone.inputConv.weight"],
    "downConv": [f"backbone.downConv.{i}.weight" for i in (1, 5, 9, 13)],
    "posemb": [f"backbone.posEmbedBuilder{p}.mlp.0.weight" for p in ("", "AttnTF", "AttnTE")],
    "attn_qkv": [f"backbone.encoderLayers.{l}.mhaBlock{a}.module.{p}_proj_weight"
                 for l in range(6) for a in ("F", "T") for p in ("q", "k", "v")],
    "attn_out": [f"backbone.encoderLayers.{l}.mhaBlock{a}.module.out_proj.weight"
                 for l in range(6) for a in ("F", "T")],
    "ffn": [f"backbone.encoderLayers.{l}.fnnBlock{a}.module.{i}.weight"
            for l in range(6) for a in ("F", "T") for i in (0, 3)],
    "upconv": ["backbone.upConv1dSkip.weight"],
    "scorer": ["scorer.map.0.weight"],
    "attrs": ["velocityPredictor.0.weight", "velocityPredictor.3.weight",
              "refinedOFPredictor.0.weight", "refinedOFPredictor.3.weight"],
}


def notes_from_mid(path):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    return [(n.start, n.end, n.pitch) for inst in pm.instruments for n in inst.notes]


def parse_table(blob, n):
    table = {}
    pos = HEADER.size
    for _ in range(n):
        name, dtype, ndim = struct.unpack_from("<64sII", blob, pos)
        dims = struct.unpack_from("<8I", blob, pos + 72)
        off, nb = struct.unpack_from("<QQ", blob, pos + 104)
        table[name.rstrip(b"\0").decode()] = (dtype, ndim, list(dims[:ndim]), off, nb)
        pos += ENTRY.size
    return table


def quantize_tensor(blob, name, rec):
    """int8 symmetric per-output-channel, then dequantize to f32 in place."""
    dtype, ndim, dims, off, nb = rec
    arr = np.frombuffer(blob, dtype="<f4", count=nb // 4, offset=off).astype(np.float64)
    out_ch = dims[0] if ndim >= 2 else 1
    mat = arr.reshape(out_ch, -1)
    scale = np.abs(mat).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(mat / scale[:, None]), -127, 127)
    return (q * scale[:, None]).reshape(-1).astype("<f4").tobytes()


def prf(est, ref, onset_tol=0.05):
    """Greedy matching by (pitch, nearest onset) for a quick P/R/F1 readout."""
    ref_left = list(ref)
    used = [False] * len(ref_left)
    tp = 0
    for e in sorted(est):
        best, best_d = -1, onset_tol
        for i, r in enumerate(ref_left):
            if used[i] or r[2] != e[2]:
                continue
            d = abs(r[0] - e[0])
            if d <= best_d:
                best, best_d = i, d
        if best >= 0:
            used[best] = True
            tp += 1
    p = tp / len(est) if est else 0.0
    r = tp / len(ref_left) if ref_left else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_tkw")
    ap.add_argument("input_wav")
    ap.add_argument("ref_mid")
    ap.add_argument("--tkc", default="./tkc")
    args = ap.parse_args()

    with open(args.base_tkw, "rb") as f:
        blob = f.read()
    magic, version, n, _ = HEADER.unpack_from(blob, 0)
    if magic != b"TKW1" or version != 2:
        print("not a version-2 .tkw", file=sys.stderr)
        return 2
    table = parse_table(blob, n)
    missing = [k for k in DIMS if k not in table]
    if missing:
        print(f"base .tkw missing {len(missing)} tensor(s): {missing[:5]}", file=sys.stderr)
        return 2

    base = notes_from_mid(args.ref_mid)
    print(f"baseline notes: {len(base)}")

    out_tkw = "/tmp/sweep.tkw"
    out_mid = "/tmp/sweep.mid"
    for gname, names in GROUPS.items():
        present = [name for name in names if name in table]
        if not present:
            print(f"{gname:>10}: skipped (no tensors)")
            continue
        data = bytearray(blob)
        for name in present:
            off, nb = table[name][3], table[name][4]
            data[off:off + nb] = quantize_tensor(blob, name, table[name])
        with open(out_tkw, "wb") as f:
            f.write(data)
        try:
            proc = subprocess.run(
                [args.tkc, args.input_wav, out_mid, "--weights", out_tkw],
                capture_output=True, text=True)
        except OSError as exc:
            print(f"cannot run {args.tkc}: {exc}", file=sys.stderr)
            return 2
        if proc.returncode != 0:
            print(f"{gname:>10}: engine failed: {proc.stderr.strip()}", file=sys.stderr)
            continue
        est = notes_from_mid(out_mid)
        p, r, f1 = prf(est, base)
        print(f"{gname:>10}: {len(est)} notes  P={p:.3f} R={r:.3f} F1={f1:.3f}")
    print("[note] this is a quick nearest-onset P/R/F1; use tools/eval_f1.py/mir_eval "
          "for the official metrics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
