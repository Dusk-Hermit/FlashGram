"""Build CUDA components into build/, without installing or changing vLLM."""

import argparse
from pathlib import Path

from build_common import atomic_compile, snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "build" / "libengram_components.so"
    output.parent.mkdir(exist_ok=True)
    expected = snapshot(
        [
            *root.joinpath("native").glob("*.cu"),
            *root.joinpath("native").glob("*.cuh"),
            root / "native/components.h",
            Path(__file__),
            Path(__file__).with_name("build_common.py"),
        ]
    )
    command = [
        args.nvcc,
        "-std=c++17",
        "-O2",
        "-lineinfo",
        "--shared",
        "-Xcompiler=-fPIC",
        "-gencode",
        "arch=compute_80,code=sm_80",
        "-gencode",
        "arch=compute_89,code=sm_89",
        str(root / "native" / "components.cu"),
        str(root / "native" / "resources.cu"),
        "-ldl",
    ]
    atomic_compile(command, output, expected)
    print(output)


if __name__ == "__main__":
    main()
