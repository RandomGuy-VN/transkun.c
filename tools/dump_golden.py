#!/usr/bin/env python3
"""Dump official TransKun hook tensors and final notes for C-engine regression.
Usage: python dump_golden.py <2.0.pt> <2.0.conf> <audio.wav> <outdir>
Each hook invocation gets a separate file so overlapping segments are retained.
Requires torch and the official Transkun package; input is PCM16 WAV.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch


def main():
    import moduleconf
    from transkun.ModelTransformer import TransKun

    ckpt_path, conf_path, wav_path, outdir = sys.argv[1:5]
    Path(outdir).mkdir(parents=True, exist_ok=True)
    cm = moduleconf.parseFromFile(conf_path)
    conf = cm["Model"].config
    model = TransKun(conf=conf)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("best_state_dict", ckpt.get("state_dict"))
    n_params = sum(v.numel() for v in sd.values())
    print(f"checkpoint params: {n_params/1e6:.3f}M  ({len(sd)} tensors)")
    model.load_state_dict(sd, strict=True)
    model.eval()
    torch.set_grad_enabled(False)

    import wave
    w = wave.open(wav_path, "rb")
    sr = w.getframerate(); ch = w.getnchannels(); sw = w.getsampwidth()
    raw = w.readframes(w.getnframes()); w.close()
    assert sw == 2, "16-bit wav expected"
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, ch) / 2**15
    if sr != conf.fs:
        import soxr
        x = soxr.resample(x, sr, conf.fs)
    xt = torch.from_numpy(np.ascontiguousarray(x))

    caps = {}
    def hook_fn(name):
        def f(mod, inp, out):
            index = caps.get(name, 0)
            np.save(f"{outdir}/{name}_{index:03d}.npy",
                    out.detach().cpu().numpy().astype(np.float32))
            caps[name] = index + 1
        return f
    bb = model.backbone
    bb.inputConv.register_forward_hook(hook_fn("inputConv"))
    bb.downConv[0].register_forward_hook(hook_fn("downConv0"))
    bb.downConv[4].register_forward_hook(hook_fn("downConv4"))
    bb.downConv[8].register_forward_hook(hook_fn("downConv8"))
    bb.downConv[12].register_forward_hook(hook_fn("downConv12"))
    for i, layer in enumerate(bb.encoderLayers):
        layer.mhaBlockF.register_forward_hook(hook_fn(f"block{i}_attnF"))
        layer.mhaBlockT.register_forward_hook(hook_fn(f"block{i}_attnT"))

    notes = model.transcribe(xt, discardSecondHalf=False)
    notes_json = [dict(start=n.start, end=n.end, pitch=n.pitch,
                       velocity=n.velocity, hasOnset=n.hasOnset, hasOffset=n.hasOffset)
                  for n in notes]
    with open(f"{outdir}/notes.json", "w") as f:
        json.dump(notes_json, f, indent=1)
    with open(f"{outdir}/manifest.json", "w") as f:
        json.dump(caps, f, indent=2)
    from transkun.Data import writeMidi
    writeMidi(notes).write(f"{outdir}/output.mid")
    print(f"dumped {sum(caps.values())} hook tensors + notes.json ({len(notes_json)} events) to {outdir}")


if __name__ == "__main__":
    main()
