#!/usr/bin/env python3
"""convert_weights.py - TransKun 2.0.1 checkpoint (2.0.pt) -> .tkw.

Container (version 2, little-endian):
    [magic "TKW1" | u32 version=2 | u32 n_tensors | u32 reserved]   16 B
    [entry n_tensors x 120 B]   <64s II 8I Q Q>
    padding to 64 B
    [f32 blob, every tensor 64 B aligned]

Usage: python convert_weights.py <2.0.pt> <out.tkw>
Every tensor name/shape the C engine reads is verified before writing.
"""
import os
import struct
import sys

import numpy as np

VERSION = 2
HEADER = struct.Struct("<4sIII")
ENTRY = struct.Struct("<64sII8IQQ")     # 120 bytes
assert HEADER.size == 16 and ENTRY.size == 120


def _dims():
    d = {
        "framewiseFeatureExtractor.freq2mels": [2049, 229],
        "framewiseFeatureExtractor.spectrogramExtractor.win": [4096],
        "framewiseFeatureExtractor.spectrogramExtractor.winGen.sigma": [5],
        "framewiseFeatureExtractor.spectrogramExtractor.winGen.center": [5],
        "scorer.map.0.weight": [513, 256],
        "scorer.map.0.bias": [513],
        "velocityPredictor.0.weight": [512, 768],
        "velocityPredictor.0.bias": [512],
        "velocityPredictor.3.weight": [128, 512],
        "velocityPredictor.3.bias": [128],
        "refinedOFPredictor.0.weight": [512, 768],
        "refinedOFPredictor.0.bias": [512],
        "refinedOFPredictor.3.weight": [4, 512],
        "refinedOFPredictor.3.bias": [4],
        "backbone.posEmbedBuilder.proj.weight": [64, 1],
        "backbone.posEmbedBuilder.proj.bias": [64],
        "backbone.posEmbedBuilder.mlp.0.weight": [256, 64],
        "backbone.posEmbedBuilder.mlp.0.bias": [256],
        "backbone.posEmbedBuilder.mlp.3.weight": [64, 256],
        "backbone.posEmbedBuilder.mlp.3.bias": [64],
        "backbone.inputConv.weight": [64, 6, 3, 3],
        "backbone.inputConv.bias": [64],
        "backbone.upConv1dSkip.weight": [256, 256, 8],
        "backbone.upConv1dSkip.bias": [256],
    }
    # nn.Sequential: 0 ConstantPad2d, 1 Conv, 2 GroupNorm, 3 GELU, 4 Dropout,
    # 5 Conv, 6 GroupNorm, ... 13 Conv, 14 GroupNorm.
    conv_idx = [1, 5, 9, 13]
    gn_idx = [2, 6, 10, 14]
    cin = [64, 128, 256, 256]
    cout = [128, 256, 256, 256]
    for i in range(4):
        d[f"backbone.downConv.{conv_idx[i]}.weight"] = [cout[i], cin[i], 3, 3]
        d[f"backbone.downConv.{conv_idx[i]}.bias"] = [cout[i]]
        d[f"backbone.downConv.{gn_idx[i]}.weight"] = [cout[i]]
        d[f"backbone.downConv.{gn_idx[i]}.bias"] = [cout[i]]
    for base in ("backbone.posEmbedBuilderAttnTF", "backbone.posEmbedBuilderAttnTE"):
        d[f"{base}.proj.weight"] = [256, 2]
        d[f"{base}.proj.bias"] = [256]
        d[f"{base}.mlp.0.weight"] = [1024, 256]
        d[f"{base}.mlp.0.bias"] = [1024]
        d[f"{base}.mlp.3.weight"] = [256, 1024]
        d[f"{base}.mlp.3.bias"] = [256]
    for layer in range(6):
        for ax in ("F", "T"):
            mha = f"backbone.encoderLayers.{layer}.mhaBlock{ax}"
            d[f"{mha}.scale"] = [256]
            for p in ("q", "k", "v"):
                d[f"{mha}.module.{p}_proj_weight"] = [256, 256]
            d[f"{mha}.module.out_proj.weight"] = [256, 256]
            d[f"{mha}.module.out_proj.bias"] = [256]
            fnn = f"backbone.encoderLayers.{layer}.fnnBlock{ax}"
            d[f"{fnn}.scale"] = [256]
            d[f"{fnn}.module.0.weight"] = [1024, 256]
            d[f"{fnn}.module.0.bias"] = [1024]
            d[f"{fnn}.module.3.weight"] = [256, 1024]
            d[f"{fnn}.module.3.bias"] = [256]
    return d


DIMS = _dims()
assert len(DIMS) == 184, len(DIMS)


def _align64(x):
    return (x + 63) & ~63


def pack_tkw(items, out_path):
    """Write [(name, ndarray-like)] as a v2 .tkw (atomic replace)."""
    n = len(items)
    if n == 0:
        raise ValueError("no tensors")
    blob_off = _align64(HEADER.size + ENTRY.size * n)
    entries = bytearray()
    blob = bytearray()
    seen = set()
    for name, data in items:
        if name in seen:
            raise ValueError(f"duplicate tensor {name}")
        seen.add(name)
        name_b = name.encode("ascii")
        if len(name_b) >= 64:
            raise ValueError(f"tensor name too long: {name}")
        arr = np.ascontiguousarray(data, dtype="<f4")
        if arr.ndim < 1 or arr.ndim > 8:
            raise ValueError(f"bad ndim for {name}: {arr.ndim}")
        dims = list(arr.shape)
        off = blob_off + len(blob)
        entries += ENTRY.pack(name_b, 0, len(dims), *(dims + [0] * (8 - len(dims))),
                              off, arr.nbytes)
        blob += arr.tobytes()
        blob += b"\0" * ((-len(blob)) % 64)

    out = bytearray(HEADER.pack(b"TKW1", VERSION, n, 0))
    out += entries
    out += b"\0" * (blob_off - len(out))
    out += blob

    out_path = os.path.abspath(out_path)
    directory = os.path.dirname(out_path) or "."
    tmp = f"{out_path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(out)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return len(out)


def tensor_items(ckpt_path):
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict")
    if sd is None:
        sd = ckpt.get("best_state_dict")
    if sd is None:
        raise KeyError("checkpoint has neither 'state_dict' nor 'best_state_dict'")

    missing = [k for k in DIMS if k not in sd]
    if missing:
        raise KeyError(f"missing {len(missing)} tensor(s): {missing[:8]}")
    wrong = []
    for name, dims in DIMS.items():
        shape = list(sd[name].shape)
        if shape != dims:
            wrong.append((name, shape, dims))
    if wrong:
        for name, shape, dims in wrong[:8]:
            print(f"SHAPE MISMATCH {name}: ckpt {shape} vs expected {dims}", file=sys.stderr)
        raise ValueError(f"{len(wrong)} shape mismatch(es)")

    extra = sorted(set(sd) - set(DIMS))
    if extra:
        print(f"note: ignoring {len(extra)} unexpected checkpoint tensor(s)")

    items = []
    for name in DIMS:
        t = sd[name].detach().cpu().to(torch.float32).contiguous()
        items.append((name, t.numpy()))
    return items


def main():
    if len(sys.argv) != 3:
        print("usage: python convert_weights.py <2.0.pt> <out.tkw>", file=sys.stderr)
        return 2
    ckpt_path, out_path = sys.argv[1], sys.argv[2]
    items = tensor_items(ckpt_path)
    total = sum(np.asarray(a).size for _, a in items)
    nbytes = pack_tkw(items, out_path)
    print(f"checkpoint tensors: {len(items)}, params: {total / 1e6:.2f}M")
    print(f"wrote {out_path}: {nbytes / 1e6:.1f} MB (v{VERSION}, "
          f"{ENTRY.size}-byte entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
