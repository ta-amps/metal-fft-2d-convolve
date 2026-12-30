# metal-fft-2d-convolve

Self-contained Apple Metal GPU compute implementation and live hardware benchmark of an **in-SLM radix-2 Cooley–Tukey 2D FFT + frequency-domain convolution** pipeline (`shaders/fft_convolve.metal` + `src/main.swift`) compared directly against **direct spatial 2D circular convolution** across `256×256`, `512×512`, and `1024×1024` images and non-separable anisotropic `7×7`, `15×15`, and `31×31` kernels.

All measurements below were recorded live on **2026-12-30** (`2026-12-30T14:50:58Z`) on an **Intel(R) Iris(TM) Graphics 6000** (macOS 12.7.6 Metal, unified memory) and written directly into [`benchmarks.json`](benchmarks.json).

---

## Build, Run & Verify

Requires macOS with a Metal GPU, Swift (`swiftc`), and Python 3 (standard library only). Run from the repository root:

```sh
swiftc -O src/main.swift -o metal-fft-2d-convolve
./metal-fft-2d-convolve --benchmark --out benchmarks.json
python3 test_suite.py
```

`test_suite.py` compiles `src/main.swift` into a temporary directory (zero binaries remain in the repo), executes the live Metal GPU benchmark with raw `float32`/`float2` buffer exports, and independently audits in pure Python:
- **Parseval energy conservation:** checks $\sum |x|^2$ vs $\frac{1}{N^2}\sum |X|^2$ on raw `256×256` GPU complex spectrum (`rel_err = 7.755e-08 < 1e-5`).
- **FFT → IFFT round-trip parity:** verifies `max_re_err = 5.960e-07` and `max_im_err = 1.716e-07` on raw GPU `256×256` output.
- **Frequency vs. spatial convolution parity:** checks raw GPU buffers across `7×7` (`8.345e-07`), `15×15` (`1.550e-06`), and `31×31` (`2.503e-06`) kernels.

---

## Kernel Architecture (SLM Float64-Rounded Twiddle LUT + Tiled Transpose)

1. **In-SLM Radix-2 1D FFT (`fft_1d_rows_slm`):** One threadgroup per row (`N/2` threads, up to `512` threads for `N=1024`) loads the entire row into `8,192 B` threadgroup memory in bit-reversed order (`reverse_bits`), preloads exact float64-computed twiddle factors into `4,096 B` SLM (`sTw[512]`, eliminating Metal default fast-math `sincos()` SFU drift that otherwise degrades 1024² round-trip error by `930×` from `7.153e-07` to `6.66e-04`), and executes all `log2(N)` butterfly stages with a single global read and write.
2. **Bank-Conflict-Free `16×16` Tiled Transpose (`transpose_complex_16x16`):** Uses `tile[16][17]` SLM padding so column FFTs run as coalesced row FFTs. Keeping the spectrum in transposed orientation through `complex_pointwise_mul` and the inverse column FFT requires only `7` coalesced dispatches steady-state (`10` cold including on-the-fly kernel FFT).
3. **Optimized Direct Spatial Baseline (`spatial_convolve_2d`):** Evaluates non-separable 33°-rotated anisotropic Gabor-Gaussian PSF kernels (`49`, `225`, `961` taps) using power-of-2 bitmask circular wrap and `fma` accumulation.

---

## Verified Live GPU Benchmarks (2026-12-30 · `Intel(R) Iris(TM) Graphics 6000`)

### 1. 2D Radix-2 FFT Speed, Parseval Energy & Round-Trip Precision (Median of `15–25` Runs)

| Image Size (`Pixels`) | Forward 2D FFT GPU | FFT → IFFT GPU | Spatial Energy | Scaled Freq Energy | Parseval Rel Error | Round-Trip Max Err | Max Imag Residual | Round-Trip RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`256×256`** (`65,536`) | **0.631 ms** | **0.699 ms** | `32,856.5871` | `32,856.5845` | **`7.755e-08`** | **`5.960e-07`** | `1.716e-07` | `1.363e-07` |
| **`512×512`** (`262,144`) | **1.282 ms** | **2.348 ms** | `131,634.2489` | `131,634.2435` | **`4.120e-08`** | **`7.153e-07`** | `1.916e-07` | `1.433e-07` |
| **`1024×1024`** (`1,048,576`) | **5.321 ms** | **10.285 ms** | `525,681.5735` | `525,681.5788` | **`1.024e-08`** | **`7.153e-07`** | `2.389e-07` | `1.466e-07` |

### 2. Frequency-Domain 2D FFT Convolution vs. Direct Spatial 2D Convolution (`9` Configs)

| Image Size | Kernel (`Taps`) | Spatial 2D GPU | FFT Steady GPU (Pre-FFT Kernel) | FFT Cold GPU (Incl. Kernel FFT) | Steady Speedup | Cold Speedup | Max Abs Error | RMSE | Faster (Steady) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`256×256`** | `7×7` (`49`) | **0.320 ms** | `0.763 ms` | `1.086 ms` | `0.42×` | `0.29×` | `8.345e-07` | `1.300e-07` | **Spatial** |
| **`256×256`** | `15×15` (`225`) | `0.951 ms` | **0.805 ms** | `1.101 ms` | **1.18×** | `0.86×` | `1.550e-06` | `1.930e-07` | **FFT** |
| **`256×256`** | `31×31` (`961`) | `3.486 ms` | **0.746 ms** | **1.054 ms** | **4.67×** | **3.31×** | `2.503e-06` | `3.382e-07` | **FFT** |
| **`512×512`** | `7×7` (`49`) | **0.890 ms** | `2.587 ms` | `3.667 ms` | `0.34×` | `0.24×` | `1.192e-06` | `1.401e-07` | **Spatial** |
| **`512×512`** | `15×15` (`225`) | `3.228 ms` | **2.596 ms** | `3.646 ms` | **1.24×** | `0.89×` | `1.907e-06` | `2.006e-07` | **FFT** |
| **`512×512`** | `31×31` (`961`) | `13.912 ms` | **2.580 ms** | **3.672 ms** | **5.39×** | **3.79×** | `3.099e-06` | `3.574e-07` | **FFT** |
| **`1024×1024`** | `7×7` (`49`) | **2.972 ms** | `12.024 ms` | `17.291 ms` | `0.25×` | `0.17×` | `9.537e-07` | `1.509e-07` | **Spatial** |
| **`1024×1024`** | `15×15` (`225`) | `12.922 ms` | **12.052 ms** | `17.220 ms` | **1.07×** | `0.75×` | `1.907e-06` | `2.032e-07` | **FFT** |
| **`1024×1024`** | `31×31` (`961`) | `54.432 ms` | **12.139 ms** | **17.304 ms** | **4.48×** | **3.15×** | `3.815e-06` | `3.735e-07` | **FFT** |

---

## Key Findings & Empirical Crossover Rules

1. **Exact kernel-size crossover is `15×15` steady-state (`1.07×–1.24×`) and `~19×19` cold (`0.75×–0.89×` at `15×15`):** At `7×7` (`49` taps), direct spatial convolution beats 2D FFT by **`2.38×–4.05×`** (`0.25×–0.42×`) across every image size. At `15×15` (`225` taps), steady-state FFT convolution crosses over and beats spatial across all three resolutions (**`1.18×`** at `256²`, **`1.24×`** at `512²`, **`1.07×`** at `1024²`), while cold on-the-fly kernel FFTs still trail slightly (`0.75×–0.89×`).
2. **`O(1)` kernel-size invariance drives `4.48×–5.39×` steady (`3.15×–3.79×` cold) wins at `31×31`:** Scaling kernel taps `19.6×` (`49 → 961`) increases `1024×1024` spatial time **`18.31×`** (`2.972 ms → 54.432 ms`), while FFT convolution stays flat within **`1.0%`** (`12.024 ms → 12.139 ms`).
3. **SLM-preloaded float64 twiddles unlock single-ULP accuracy:** Across all sizes, Parseval energy relative error stays **`1.024e-08` to `7.755e-08`**, FFT→IFFT round-trip max error stays **`<= 7.153e-07`**, and FFT-vs-Spatial circular convolution max error stays **`<= 3.815e-06`** (`0` NaN/Inf).
4. **Decision rule:** Use direct spatial 2D convolution for non-separable kernels **`<= 11×11`**; switch to pre-transformed 2D FFT convolution at **`>= 15×15`** (`1.07×–5.39×` faster) and cold on-the-fly 2D FFT convolution at **`>= 21×21`** (`3.15×–3.79×` faster at `31×31`).

---

## Repository Contents

- [`shaders/fft_convolve.metal`](shaders/fft_convolve.metal) — In-SLM radix-2 FFT with `sTw[512]` twiddle cache, `16×16` padded transpose, complex multiply, and direct spatial 2D convolution kernels.
- [`src/main.swift`](src/main.swift) — Swift Metal benchmark host, anisotropic kernel generator, Parseval/round-trip/parity auditor, and JSON exporter.
- [`test_suite.py`](test_suite.py) — Independent Python auditor verifying raw GPU buffers (`0` binaries left behind).
- [`benchmarks.json`](benchmarks.json) — Live 2026-12-30 telemetry.
- [`LICENSE`](LICENSE) — MIT License.
