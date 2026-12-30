#include <metal_stdlib>
using namespace metal;

// ============================================================================
// metal-fft-2d-convolve
// 1. In-SLM Radix-2 Cooley-Tukey 1D FFT/IFFT per Row (N = 256, 512, 1024;
//    8 KB SLM max, N/2 threads/threadgroup, single global load & store)
// 2. Bank-Conflict-Free 16x16 SLM-Tiled Complex Transpose
// 3. Complex Frequency-Domain Pointwise Multiply
// 4. Optimized Direct Spatial 2D Circular Convolution (bitmask wrap)
// ============================================================================

struct FFTParams {
    uint  n;
    uint  logN;
    float sign;   // -1.0 for forward FFT, +1.0 for inverse FFT
    float scale;  // 1.0 for forward, 1.0/N for inverse
};

struct TransposeParams {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct SpatialParams {
    uint n;
    uint mask;
    int  radius;
    uint kernelDim;
};

// ----------------------------------------------------------------------------
// 1. In-SLM Radix-2 1D FFT along every row (N <= 1024, N/2 threads per TG)
// ----------------------------------------------------------------------------
kernel void fft_1d_rows_slm(
    device const float2* input    [[buffer(0)]],
    device float2*       output   [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant FFTParams&  p        [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float2 s[1024];    // 8,192 B max
    threadgroup float2 sTw[512];   // 4,096 B max (preloaded exact float64-rounded twiddles)

    uint n = p.n;
    uint halfN = n >> 1u;
    uint shift = 32u - p.logN;
    uint rowOff = row * n;

    uint i0 = tid;
    uint i1 = tid + halfN;
    s[reverse_bits(i0) >> shift] = input[rowOff + i0];
    s[reverse_bits(i1) >> shift] = input[rowOff + i1];
    sTw[tid] = twiddles[tid];

    for (uint stage = 0u; stage < p.logN; ++stage) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint halfM = 1u << stage;
        uint m = halfM << 1u;
        uint group = tid >> stage;
        uint k = tid & (halfM - 1u);
        uint idx0 = group * m + k;
        uint idx1 = idx0 + halfM;

        uint twIdx = k << (p.logN - 1u - stage);
        float2 tw = sTw[twIdx];
        float cs = tw.x;
        float sn = (p.sign < 0.0f) ? tw.y : -tw.y;

        float2 a = s[idx0];
        float2 b = s[idx1];
        float2 w = float2(b.x * cs - b.y * sn, b.x * sn + b.y * cs);
        s[idx0] = a + w;
        s[idx1] = a - w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    output[rowOff + i0] = s[i0] * p.scale;
    output[rowOff + i1] = s[i1] * p.scale;
}

// ----------------------------------------------------------------------------
// 2. Bank-Conflict-Free 16x16 SLM-Tiled Complex Transpose
// ----------------------------------------------------------------------------
kernel void transpose_complex_16x16(
    device const float2*     input  [[buffer(0)]],
    device float2*           output [[buffer(1)]],
    constant TransposeParams& p     [[buffer(2)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float2 tile[16][17]; // +1 padding eliminates 16-bank conflicts

    uint n = p.n;
    uint x = gid.x * 16u + tid.x;
    uint y = gid.y * 16u + tid.y;
    if (x < n && y < n) {
        tile[tid.y][tid.x] = input[y * n + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = gid.y * 16u + tid.x;
    uint oy = gid.x * 16u + tid.y;
    if (ox < n && oy < n) {
        output[oy * n + ox] = tile[tid.x][tid.y];
    }
}

// ----------------------------------------------------------------------------
// 3. Complex Pointwise Multiply (Spectrum * KernelSpectrum)
// ----------------------------------------------------------------------------
kernel void complex_pointwise_mul(
    device float2*       imgSpec [[buffer(0)]],
    device const float2* kerSpec [[buffer(1)]],
    constant uint&       count   [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float2 a = imgSpec[tid];
    float2 b = kerSpec[tid];
    imgSpec[tid] = float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// ----------------------------------------------------------------------------
// 4. Direct Spatial 2D Circular Convolution (Real-valued, Power-of-2 bitmask)
// ----------------------------------------------------------------------------
kernel void spatial_convolve_2d(
    device const float*   img    [[buffer(0)]],
    device const float*   ker    [[buffer(1)]],
    device float*         output [[buffer(2)]],
    constant SpatialParams& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint x = gid.x;
    uint y = gid.y;
    uint n = p.n;
    if (x >= n || y >= n) return;

    int r = p.radius;
    uint mask = p.mask;
    uint kDim = p.kernelDim;
    float acc = 0.0f;

    for (int ky = -r; ky <= r; ++ky) {
        uint sy = uint(int(y) - ky) & mask;
        uint rowBase = sy * n;
        uint kRowBase = uint(ky + r) * kDim;
        for (int kx = -r; kx <= r; ++kx) {
            uint sx = uint(int(x) - kx) & mask;
            acc = fma(img[rowBase + sx], ker[kRowBase + uint(kx + r)], acc);
        }
    }
    output[y * n + x] = acc;
}
