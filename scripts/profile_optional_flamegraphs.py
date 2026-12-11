#!/usr/bin/env python3
"""CPU flame graphs for serial, OpenMP, CUDA-host and OpenCL-host RTA.

Pipeline (per implementation), as in Brendan Gregg's FlameGraph workflow:

    perf record -F 99 -g -o <data> -- build-prof/phase11_rta_profile ...
    perf script -i <data> > <name>.perf
    stackcollapse-perf.pl <name>.perf > <name>.folded
    flamegraph.pl <name>.folded > <name>.svg

`perf record -g` unwinds with frame pointers, which the -O3 Release build
omits (97% of stacks broke into [unknown] frames in a test). The script
therefore profiles a separate `build-prof/` tree compiled with
-fno-omit-frame-pointer; the benchmark build in `build/` is unchanged.
Leaf frames shown as [unknown] are mostly kernel-mode samples (page faults
under memset/malloc, driver ioctls), whose symbols perf cannot resolve while
kernel.kptr_restrict hides them, plus a few frames inside the closed NVIDIA
driver libraries. The flame graphs show CPU-side work only, never GPU kernel
execution. Frame shares are summarized by scripts/summarize_perf_folded.py
into results/profiling/perf_flamegraph_summary.csv.

Requirements: perf with sampling allowed (kernel.perf_event_paranoid <= 1
for a user), and the FlameGraph scripts, found via $FLAMEGRAPH_DIR or PATH.
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build-prof"
PROFILE_EXECUTABLE = BUILD / "phase11_rta_profile"
OUTPUT = ROOT / "results" / "profiling"
FREQUENCY = "99"
PROFILE_CONFIG = (
    ("serial", "Serial RTA", 10),
    ("openmp", "OpenMP RTA", 60),
    ("cuda", "CUDA RTA (host side)", 20),
    ("opencl", "OpenCL RTA (host side)", 30),
)
FRAME_POINTER_FLAGS = "-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer"


def find_flamegraph_tool(name):
    directory = os.environ.get("FLAMEGRAPH_DIR")
    if directory and (Path(directory) / name).is_file():
        return str(Path(directory) / name)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(
        f"{name} not found: set FLAMEGRAPH_DIR to a clone of "
        "https://github.com/brendangregg/FlameGraph or add it to PATH."
    )


def build_profile_binary():
    subprocess.run(
        ["cmake", "-S", str(ROOT), "-B", str(BUILD),
         "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CXX_FLAGS={FRAME_POINTER_FLAGS}",
         "-DCMAKE_CUDA_FLAGS=-Xcompiler="
         + FRAME_POINTER_FLAGS.replace(" ", ",")],
        check=True, stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        ["cmake", "--build", str(BUILD), "--target", "phase11_rta_profile",
         "-j"],
        check=True, stdout=subprocess.DEVNULL,
    )


def main():
    collapse = find_flamegraph_tool("stackcollapse-perf.pl")
    render = find_flamegraph_tool("flamegraph.pl")
    build_profile_binary()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    status_rows = ["implementation,perf_exit_status,perf_samples,"
                   "unique_stacks,folded_output,svg_output"]
    folded_files = []
    with tempfile.TemporaryDirectory(prefix="gpu-rta-perf-") as temp_dir:
        for implementation, title, repeats in PROFILE_CONFIG:
            data = Path(temp_dir) / f"{implementation}.data"
            perf_text = Path(temp_dir) / f"{implementation}.perf"
            folded = OUTPUT / f"phase11_{implementation}_perf.folded"
            svg = OUTPUT / f"phase11_{implementation}_flamegraph.svg"
            record = subprocess.run(
                ["perf", "record", "-F", FREQUENCY, "-g", "-o", str(data),
                 "--", str(PROFILE_EXECUTABLE),
                 "--implementation", implementation,
                 "--sets", "200000", "--tasks", "16",
                 "--repeats", str(repeats), "--utilization", "0.8"],
                cwd=ROOT, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, text=True,
            )
            match = re.search(r"\((\d+) samples\)", record.stderr)
            samples = match.group(1) if match else ""
            folded_files.append(
                f"phase11_{implementation}={folded.relative_to(ROOT)}")
            if record.returncode != 0:
                raise SystemExit(
                    f"perf record failed for {implementation} "
                    f"(exit {record.returncode}); check "
                    "kernel.perf_event_paranoid.\n" + record.stderr
                )
            with perf_text.open("w") as stream:
                subprocess.run(["perf", "script", "-i", str(data)],
                               stdout=stream, stderr=subprocess.DEVNULL,
                               check=True)
            with folded.open("w") as stream:
                subprocess.run([collapse, str(perf_text)], stdout=stream,
                               check=True)
            with svg.open("w") as stream:
                subprocess.run(
                    [render, "--title", f"{title}: CPU flame graph",
                     "--subtitle",
                     f"perf record -F {FREQUENCY} -g, frame-pointer build; "
                     "200,000 sets x 16 tasks, U=0.8, "
                     f"{repeats} repeats; CPU only, no GPU kernel time",
                     str(folded)],
                    stdout=stream, check=True,
                )
            lines = sum(1 for _ in folded.open())
            status_rows.append(
                f"{implementation},{record.returncode},{samples},{lines},"
                f"{folded.relative_to(ROOT)},{svg.relative_to(ROOT)}"
            )
            print(f"{implementation}: {svg.relative_to(ROOT)}")

    (OUTPUT / "phase11_flamegraph_status.csv").write_text(
        "\n".join(status_rows) + "\n")
    subprocess.run(
        ["python3", str(ROOT / "scripts" / "summarize_perf_folded.py"),
         str(OUTPUT / "perf_flamegraph_summary.csv"), *folded_files],
        cwd=ROOT, check=True,
    )
    print(f"perf flame graphs and folded stacks are in {OUTPUT}")


if __name__ == "__main__":
    main()
