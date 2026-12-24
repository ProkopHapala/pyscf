// VV10 non-local correlation: double sum over grid points, as VXC_vv10nlc in lib/dft/nr_numint.c.
// FP32 pairs; sums of BLK terms are accumulated in FP64, otherwise the ~1e5 positive terms per point lose digits.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define BLK 128

__kernel void vv10_pairs(
    __global const float4 *pi,  // [ni] = (x, y, z, W0)
    __global const float  *ki,  // [ni] = K
    __global const float4 *pj,  // [nj] = (x, y, z, W0), nj padded to a multiple of BLK with zero-weight points
    __global const float2 *kj,  // [nj] = (K, rho * weight)
    __global double4      *out, // [ni] = (F, U, W, 0) before the prefactor -1.5 of F
    int ni, int nj)
{
    const int i = get_global_id(0), lid = get_local_id(0);
    __local float4 l_p[BLK];
    __local float2 l_k[BLK];
    const float4 p = i < ni ? pi[i] : (float4)(0.0f, 0.0f, 0.0f, 1.0f);
    const float  k = i < ni ? ki[i] : 1.0f;
    double4 S = (double4)(0.0);
    for (int j0 = 0; j0 < nj; j0 += BLK) {
        for (int j = lid; j < BLK; j += get_local_size(0)) { l_p[j] = pj[j0 + j]; l_k[j] = kj[j0 + j]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        float F = 0.0f, U = 0.0f, W = 0.0f;
        for (int j = 0; j < BLK; j++) {
            const float4 q = l_p[j];
            const float2 c = l_k[j];
            const float3 d = q.xyz - p.xyz;
            const float r2 = dot(d, d), gp = fma(r2, q.w, c.x), g = fma(r2, p.w, k), gt = g + gp;
            const float ggt = g * gt, inv = 1.0f / (ggt * gp);
            const float T = c.y * inv, TU = T * (g + gt) * gp * inv;  // TU = T (1/g + 1/gt)
            F += T;
            U += TU;
            W = fma(TU, r2, W);
        }
        S += convert_double4((float4)(F, U, W, 0.0f));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < ni) out[i] = S;
}
