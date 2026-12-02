#!/usr/bin/env python3
"""Locate CUDA development files, including NVIDIA's pip wheels; no torch import."""

import argparse
import glob
import json
import os
from pathlib import Path
import shlex
import site
import subprocess
import sys


def configuration(validate=True):
    roots = []
    for name in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(name):
            roots.append(Path(os.environ[name]))
    roots += [Path(p) for p in sorted(glob.glob("/usr/local/cuda*"), reverse=True)]
    for base in [*site.getsitepackages(), site.getusersitepackages(),
                 str(Path(__file__).resolve().parents[1] / "build" / "cuda-deps")]:
        roots += sorted((Path(base) / "nvidia").glob("*"))
        # Triton distributes the compiler's crt/ headers omitted by some
        # CUDA runtime wheels. They are only a fallback after toolkit headers.
        roots.append(Path(base) / "triton" / "backends" / "nvidia")
    roots += [Path("/usr"), Path("/opt/cuda")]
    includes, libdirs = [], []
    for root in roots:
        for relative in ("include", "include/cccl", "targets/x86_64-linux/include"):
            path = root / relative
            if path.is_dir() and path not in includes:
                includes.append(path)
        for relative in ("lib64", "lib", "targets/x86_64-linux/lib", "lib/x86_64-linux-gnu"):
            path = root / relative
            if path.is_dir() and path not in libdirs:
                libdirs.append(path)
    for header in ("cuda.h", "nvrtc.h", "cublas_v2.h", "crt/host_defines.h", "nv/target"):
        if validate and not any((path / header).is_file() for path in includes):
            raise RuntimeError(f"Missing {header}. Set CUDA_HOME to a CUDA Toolkit, or install "
                               "NVIDIA's CUDA runtime, NVRTC and cuBLAS development wheels.")
    libraries = []
    for name in ("nvrtc", "cublas"):
        found = None
        for directory in libdirs:
            candidates = [directory / f"lib{name}.so"]
            candidates += sorted(directory.glob(f"lib{name}.so.*"), reverse=True)
            found = next((p.resolve() for p in candidates if p.is_file()), None)
            if found:
                break
        if found is None:
            raise RuntimeError(f"Missing lib{name}.so. Set CUDA_HOME to a complete CUDA Toolkit.")
        libraries.append(found)
    # Dependencies (cuBLASLt and NVRTC builtins) are alongside these libraries.
    runtime_dirs = list(dict.fromkeys(str(p.parent) for p in libraries))
    return {
        "cflags": [f"-I{p}" for p in includes],
        "libs": ["-Wl,--disable-new-dtags"] + [str(p) for p in libraries]
                + [f"-Wl,-rpath,{p}" for p in runtime_dirs] + ["-lcuda"],
    }


def prepare():
    # Runtime pip wheels sometimes omit CCCL headers required by cublas_v2.h.
    # Install only those small headers into the build directory, never globally.
    config = configuration(validate=False)
    includes = [Path(flag[2:]) for flag in config["cflags"]]
    if not any((path / "nv/target").is_file() for path in includes):
        destination = Path(__file__).resolve().parents[1] / "build" / "cuda-deps"
        subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(destination),
                        "--upgrade", "nvidia-cuda-cccl"], check=True)
    return configuration()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("--cflags", "--libs", "--check", "--prepare"))
    # The leading '--' modes are intentionally accepted as positional input.
    mode = sys.argv[1] if len(sys.argv) == 2 else "--check"
    if mode not in ("--cflags", "--libs", "--check", "--prepare"):
        parser.error("expected --cflags, --libs, --check or --prepare")
    try:
        config = prepare() if mode == "--prepare" else configuration()
    except (RuntimeError, subprocess.SubprocessError) as exc:
        print(f"CUDA: {exc}", file=sys.stderr)
        return 1
    if mode in ("--check", "--prepare"):
        print(json.dumps(config))
    else:
        print(shlex.join(config[mode[2:]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
