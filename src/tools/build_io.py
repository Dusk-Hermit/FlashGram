"""Build GPU NVMe protocol engine and local RAM-controller test adapter."""

import argparse
import hashlib
from pathlib import Path

from build_common import atomic_compile, snapshot

PINNED_HEADERS = {
    "nvm_types.h": "e9dbc3e970a808f817911c5d6108e539e4af6c9a1c2e358adedb869c7e0c7345",
    "nvm_ctrl.h": "3faf111072b768c98a381798ffce2b236d2e8184796ffa00eecebd361889cb21",
    "nvm_dma.h": "73306dbafa5a9d00966cfb9159526e9b4f43bddca2015f266f61c9e4b56a831f",
    "nvm_aq.h": "b85c379cf1882227718f7763d21f4611164f792a8fcaa1d3993f3add67dae364",
    "nvm_admin.h": "6736142e98e7313cfec1898e4c76cb62543bb65e81d846de951ffce1927e7734",
    "nvm_rpc.h": "941efb8364938b31a62988b974eed95b50ee8b80f1e82d0d4e4be89b3874bee4",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    parser.add_argument("--cc", default="gcc")
    parser.add_argument(
        "--native",
        action="store_true",
        help="build native provider against bundled pinned ABI headers; never opens a controller",
    )
    parser.add_argument(
        "--gds",
        action="store_true",
        help="compile cuFile adapter when SDK headers/libraries are installed",
    )
    parser.add_argument(
        "--gds-test-stub",
        action="store_true",
        help="TEST ONLY cuFile API fixture, never direct DMA or fallback",
    )
    parser.add_argument(
        "--libnvm-include",
        type=Path,
        help="optional pinned original libnvm headers; never installs a driver",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.native and args.libnvm_include is None:
        args.libnvm_include = root / "third_party/libnvm/include"
    if args.libnvm_include:
        for name, expected in PINNED_HEADERS.items():
            path = args.libnvm_include / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                parser.error(
                    f"{name}: not the pinned original libnvm ABI; never substitute BaM headers"
                )
    output = root / "build/libengram_io.so"
    output.parent.mkdir(exist_ok=True)
    expected = snapshot(
        [
            *root.joinpath("native").glob("*.*"),
            Path(__file__),
            Path(__file__).with_name("build_common.py"),
        ]
    )
    if args.libnvm_include:
        expected.update(snapshot(args.libnvm_include / name for name in PINNED_HEADERS))
    if args.gds_test_stub:
        expected.update(snapshot([root / "tests/helpers/cufile_fixture.cu"]))
    obj = root / "build/io_uring_pool.o"
    atomic_compile(
        [
            args.cc,
            "-std=c11",
            "-O2",
            "-fPIC",
            "-c",
            str(root / "native/uring_reader.c"),
        ],
        obj,
        expected,
    )
    common = [
        args.nvcc,
        "-std=c++17",
        "-O2",
        "-lineinfo",
        "--shared",
        "-Xcompiler=-fPIC,-pthread",
        "-gencode",
        "arch=compute_80,code=sm_80",
        "-gencode",
        "arch=compute_89,code=sm_89",
    ]
    atomic_compile(
        [
            *common,
            str(root / "native/nvme_test.cu"),
            str(root / "native/relay_engine.cu"),
            str(root / "native/v2_relay.cu"),
            str(obj),
            "-lcuda",
        ],
        output,
        expected,
    )
    print(output)
    if args.libnvm_include:
        broker = root / "build/libengram_native_nvme.so"
        atomic_compile(
            [
                *common,
                str(root / "native/nvme_broker.cu"),
                "-I" + str(args.libnvm_include.resolve()),
                "-L" + str(output.parent),
                "-lengram_io",
                "-lcuda",
                "-ldl",
                "-Xlinker=-rpath",
                "-Xlinker=$ORIGIN",
            ],
            broker,
            expected,
        )
        print(broker)
    if args.gds:
        v2_gds = root / "build/libengram_v2_gds.so"
        atomic_compile(
            [
                *common,
                "-DEG_RELAY_GDS",
                str(root / "native/v2_relay.cu"),
                "-lcufile",
                "-lcuda",
            ],
            v2_gds,
            expected,
        )
        print(v2_gds)
        gds = root / "build/libengram_gds.so"
        atomic_compile(
            [*common, str(root / "native/gds_reader.cu"), "-lcufile"],
            gds,
            expected,
        )
        print(gds)
    if args.gds_test_stub:
        fixture = root / "build/libengram_v2_gds_fixture.so"
        atomic_compile(
            [
                *common,
                "-DEG_RELAY_GDS",
                "-DEG_RELAY_GDS_TEST",
                str(root / "native/v2_relay.cu"),
                str(root / "tests/helpers/cufile_fixture.cu"),
                "-lcuda",
                "-Xlinker=-Bsymbolic",
            ],
            fixture,
            expected,
        )
        print(fixture)


if __name__ == "__main__":
    main()
