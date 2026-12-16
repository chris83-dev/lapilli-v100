// SM70 A3B INT8 KV: eight query heads per KV head fill one HMMA row tile. Preserve the reference's
// 32-cell online softmax order, separate high/low accumulators and four 64-dimension scale groups.
namespace q4_moe {
namespace {
struct A3bTile {
    __half qh[8][QS], ql[8][QS];
    uint4 kv[32][17];              // K and V lifetimes do not overlap
    float ks[32][4], vs[32][4];
    float part[4][8][36];          // part[0] becomes the probabilities
    float peak[4], alpha[8], denom[8], maximum[8];
    int resident[32];
};
static_assert(sizeof(A3bTile) <= 24 * 1024);

// With an unpermuted 272-byte pitch, a warp reading one word from each of 32 K rows has a four-way
// bank conflict. Rotate the four words within each vector so each octet of rows uses a different bank.
__device__ __forceinline__ uint4 rotate_k(uint4 v, int c) {
    if (c & 8) v = make_uint4(v.y, v.x, v.w, v.z);
    if (c & 16) v = make_uint4(v.z, v.w, v.x, v.y);
    return v;
}

__global__ void __launch_bounds__(128) a3b_attn(const float* q, QsaAttnPools p, const int32_t* ids,
                                                const int32_t* steps, int cap, int page_size, float scale, float* out) {
    __shared__ A3bTile s;
    const int t = threadIdx.x, lane = t & 31, w = t / 32;
    const int qp = (lane >> 2) & 3, j = (lane & 3) + 4 * (lane >> 4);
    const int cr = (lane & 1) + 4 * (lane >> 4), cc = lane & 2;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const size_t offset = ((size_t) qi * 2 + kvh) * 8 * HD;
    const int n = steps[(size_t) qi * kStepCount + kStepWidth];
    if (!n) return;
    float peak = 0;
#pragma unroll
    for (int i = t; i < 8 * HD; i += 128) peak = fmaxf(peak, fabsf(q[offset + i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!lane) s.peak[w] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(s.peak[0], s.peak[1]), fmaxf(s.peak[2], s.peak[3]));
    int exponent = 0;
    if (peak > 0) frexpf(peak, &exponent);
    const float qup = ldexpf(1.f, 14 - exponent), qdown = ldexpf(scale, exponent - 14);
#pragma unroll
    for (int i = t; i < 8 * HD; i += 128) {
        const float x = q[offset + i] * qup;
        const __half hi = __float2half_rn(x);
        s.qh[i / HD][i % HD] = hi;
        s.ql[i / HD][i % HD] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 8) { s.maximum[t] = -INFINITY; s.denom[t] = 0; }
    float acc[2][8] = {};
    for (int base = 0; base < n; base += 32) {
        __syncthreads();
        const int id = base + lane < n ? ids[(size_t) qi * cap + base + lane] : -1;
        const int page = id < 0 ? -1 : p.page_table[id / page_size];
        const long long row = page < 0 ? -1 : ((long long) page * 2 + kvh) * page_size + id % page_size;
        if (!w) s.resident[lane] = row >= 0;
        const float vs = row < 0 ? 0 : __half2float(__ushort_as_half(p.v_scale[row * 4 + w]));
        float vm = vs;
#pragma unroll
        for (int d = 16; d; d >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffff, vm, d));
        const float down = vm * (1.f / 16384.f);
        s.vs[lane][w] = vs * (vm > 0 ? 16384.f / vm : 0.f);
        s.ks[lane][w] = row < 0 ? 0 : __half2float(__ushort_as_half(p.k_scale[row * 4 + w]));
        // The lanes just resolved one row each. Two half-warps now read complete, aligned K/V rows.
        // Keep V in registers until K has been consumed so four CTAs' staging fits in 96 KiB.
        uint4 v[4], k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = t / 16 + i * 8;
            const long long r = __shfl_sync(0xffffffff, row, c);
            const long long at = r * 16 + (lane & 15);
            k[i] = r < 0 ? make_uint4(0,0,0,0) : __ldg(reinterpret_cast<const uint4*>(p.k_q) + at);
            v[i] = r < 0 ? make_uint4(0,0,0,0) : __ldg(reinterpret_cast<const uint4*>(p.v_q) + at);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = t / 16 + i * 8;
            s.kv[c][lane & 15] = rotate_k(k[i], c);
        }
        __syncthreads();
        const int c = qp * 8 + j;
        const uint32_t* keys = reinterpret_cast<const uint32_t*>(s.kv[c]);
        float hi[8] = {}, lo[8] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = w * 16 + i;
            const uint32_t x = keys[d ^ (c / 8)];
            const uint32_t b0 = i8x2_to_h2(x), b1 = i8x2_to_h2(x >> 16);
            const uint2 h = reinterpret_cast<const uint2*>(s.qh[j])[d];
            const uint2 l = reinterpret_cast<const uint2*>(s.ql[j])[d];
            mma884(hi, h.x, h.y, b0, b1);
            mma884(lo, l.x, l.y, b0, b1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = cr + 2 * ((i / 2) & 1), cell = qp * 8 + cc + 4 * (i / 4) + (i & 1);
            s.part[w][r][cell] = (hi[i] + lo[i]) * s.ks[cell][w];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) s.kv[t / 16 + i * 8][lane & 15] = v[i];
        if (t < 64) {
            const int r = t / 8, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int cell = sub * 4 + i;
                const float dot = ((s.part[0][r][cell] + s.part[1][r][cell]) + s.part[2][r][cell]) + s.part[3][r][cell];
                x[i] = s.resident[cell] ? dot * qdown : -INFINITY;
                mx = fmaxf(mx, x[i]);
            }
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
            const float old = s.maximum[r], now = fmaxf(old, mx);
            float sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float e = x[i] == -INFINITY ? 0.f : exp2f(x[i] - now);
                s.part[0][r][sub * 4 + i] = e;
                sum += e;
            }
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
            __syncwarp();
            if (!sub) {
                const float alpha = old == -INFINITY ? 0.f : exp2f(old - now);
                s.alpha[r] = alpha;
                s.denom[r] = fmaf(s.denom[r], alpha, sum);
                s.maximum[r] = now;
            }
        }
        __syncthreads();
        float ph[2][8] = {}, pl[2][8] = {};
#pragma unroll 2
        for (int a = 0; a < 32; a += 4) {
            __half h[4], l[4];
            const int8_t* values[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float prob = s.part[0][j][a+i] * s.vs[a+i][w];
                h[i] = __float2half_rn(prob);
                l[i] = __float2half_rn(prob - __half2float(h[i]));
                values[i] = reinterpret_cast<const int8_t*>(s.kv[a + i]);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int d = w * 64 + qp * 16 + nt * 8 + j;
                const uint32_t b0 = i8x2_to_h2((uint8_t) values[0][d] | ((uint32_t) (uint8_t) values[1][d] << 8));
                const uint32_t b1 = i8x2_to_h2((uint8_t) values[2][d] | ((uint32_t) (uint8_t) values[3][d] << 8));
                mma884(ph[nt], __half_as_ushort(h[0]) | ((unsigned) __half_as_ushort(h[1]) << 16),
                       __half_as_ushort(h[2]) | ((unsigned) __half_as_ushort(h[3]) << 16), b0, b1);
                mma884(pl[nt], __half_as_ushort(l[0]) | ((unsigned) __half_as_ushort(l[1]) << 16),
                       __half_as_ushort(l[2]) | ((unsigned) __half_as_ushort(l[3]) << 16), b0, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[nt][i] = fmaf(acc[nt][i], s.alpha[cr + 2 * ((i / 2) & 1)], (ph[nt][i] + pl[nt][i]) * down);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int h = cr + 2 * r;
        const float inv = s.denom[h] > 0 ? 1.f / s.denom[h] : 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int col = w * 64 + qp * 16 + nt * 8 + cc + i * 4;
                const float* a = acc[nt] + i * 4 + r * 2;
                *reinterpret_cast<float2*>(out + offset + h * HD + col) = make_float2(a[0] * inv, a[1] * inv);
            }
    }
}

void launch_a3b(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int cap,
                int page_size, float* out, int count, cudaStream_t st) {
    a3b_attn<<<dim3(count, 2), 128, 0, st>>>(q, pools, ids, steps, cap, page_size,
                                            1.4426950408889634f / sqrtf((float) HD), out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_prompt_attn_batch (A3B): %s", cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace
}  // namespace q4_moe
