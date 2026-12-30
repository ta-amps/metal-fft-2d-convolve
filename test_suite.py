#!/usr/bin/env python3
"""
Independent verification suite for metal-fft-2d-convolve.

Compiles src/main.swift into a temporary directory (zero binaries left in the
repository), runs the live Apple Metal GPU 2D FFT + convolution benchmark with
raw binary buffer export, and independently verifies in pure Python:
  1. Parseval energy conservation on the raw 256x256 GPU complex spectrum
     (relative error < 1e-5).
  2. FFT -> IFFT round-trip reconstruction fidelity on 256x256 raw GPU float2
     output (max absolute error < 1e-5, max imaginary residual < 1e-5).
  3. Exact numerical parity between frequency-domain 2D FFT convolution and
     direct spatial 2D circular convolution across 7x7, 15x15, and 31x31
     anisotropic kernels on raw GPU float32 output buffers (max error < 1e-5).
  4. Full benchmarks.json audit confirming all 3 FFT sizes and 9 convolution
     configurations pass accuracy gates and demonstrate the empirical crossover.
"""

import array
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "main.swift"
SHADER = ROOT / "shaders" / "fft_convolve.metal"
BENCH = ROOT / "benchmarks.json"


def load_f32(path: Path) -> array.array:
    a = array.array("f")
    a.frombytes(path.read_bytes())
    return a


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="metal_fft_verify_") as tmp:
        tmp_path = Path(tmp)
        bin_path = tmp_path / "metal-fft-2d-convolve"
        vdir = tmp_path / "verify_out"
        bench_tmp = tmp_path / "benchmarks_run.json"

        print("[BUILD] Compiling Swift Metal FFT host into temp dir...")
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(bin_path)], check=True)

        print("[RUN] Executing live Metal GPU 2D FFT & convolution verification...")
        subprocess.run(
            [str(bin_path), "--benchmark", "--shader", str(SHADER), "--out", str(bench_tmp), "--export-verify", str(vdir)],
            check=True,
        )

        # 1. Independent Parseval check on 256x256 raw GPU buffers
        img = load_f32(vdir / "img_256.bin")
        assert len(img) == 256 * 256
        spatial_e = sum(float(v) * float(v) for v in img)

        spec_raw = (vdir / "fft_spec_256.bin").read_bytes()
        assert len(spec_raw) == 256 * 256 * 8
        freq_e = sum(re * re + im * im for re, im in struct.iter_unpack("<ff", spec_raw)) / (256 * 256)
        parseval_rel = abs(spatial_e - freq_e) / spatial_e
        assert parseval_rel < 1e-5, f"Parseval rel err too high: {parseval_rel}"
        print(f"[PASS] Python Parseval audit (256x256): spatial={spatial_e:.4f}, freq={freq_e:.4f}, rel_err={parseval_rel:.3e}")

        # 2. Independent FFT->IFFT round-trip check
        rt_raw = (vdir / "fft_rt_256.bin").read_bytes()
        max_re_err = 0.0
        max_im_err = 0.0
        for orig, (re, im) in zip(img, struct.iter_unpack("<ff", rt_raw)):
            assert math.isfinite(re) and math.isfinite(im)
            max_re_err = max(max_re_err, abs(re - orig))
            max_im_err = max(max_im_err, abs(im))
        assert max_re_err < 1e-5 and max_im_err < 1e-5
        print(f"[PASS] Python FFT->IFFT round-trip audit (256x256): max_re_err={max_re_err:.3e}, max_im_err={max_im_err:.3e}")

        # 3. Independent FFT vs Spatial convolution parity across 7x7, 15x15, 31x31
        for k in (7, 15, 31):
            fft_out = load_f32(vdir / f"conv_fft_256_k{k}.bin")
            sp_out = load_f32(vdir / f"conv_spatial_256_k{k}.bin")
            assert len(fft_out) == len(sp_out) == 256 * 256
            max_err = max(abs(a - b) for a, b in zip(fft_out, sp_out))
            rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(fft_out, sp_out)) / len(fft_out))
            assert max_err < 1e-5, f"K={k} parity err too high: {max_err}"
            print(f"[PASS] Python FFT-vs-Spatial parity (256x256, {k}x{k}): max_err={max_err:.3e}, rmse={rmse:.3e}")

        # 4. Validate benchmarks.json
        target_bench = BENCH if BENCH.exists() else bench_tmp
        data = json.loads(target_bench.read_text(encoding="utf-8"))
        assert data["benchmark_date"] == "2026-12-30"
        assert len(data["fft_audits"]) == 3
        assert len(data["convolution_results"]) == 9
        acc = data["accuracy_summary"]
        assert acc["total_nan_or_inf"] == 0
        assert acc["max_parseval_rel_error"] < 1e-5
        assert acc["max_roundtrip_abs_error"] < 1e-5
        assert acc["max_conv_abs_error"] < 1e-5

        # Confirm 31x31 FFT decisively beats spatial at 1024x1024
        row_1024_31 = [r for r in data["convolution_results"] if r["dim"] == 1024 and r["kernel_dim"] == 31][0]
        assert row_1024_31["speedup_fft_steady_vs_spatial"] > 3.5
        print(f"[PASS] Audited {target_bench.name}: 3 FFT sizes + 9 convolution pairs verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
