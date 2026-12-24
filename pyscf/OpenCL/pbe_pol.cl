// Spin-polarized PBE for UKS (hand-written; pbe.cl is auto-generated and unpolarized only).
// Exchange:    Ex[ra,rb] = (Ex[2ra] + Ex[2rb])/2. Not pbe_x_vxc_f32 of pbe.cl: its FP32 powers give NaN below rho ~ 4e-7.
// Correlation: PW92 e(rs,z) with libxc PW_MOD constants + PBE H(rs,z,t). Notation: n = ra+rb, z = (ra-rb)/n, T = t^2.
// 1+z = 2ra/n and 1-z = 2rb/n are formed directly, so there is no FP32 cancellation at full polarization.
// Parity with libxc spin=1: tests/test_uks_gpu.py

// Exchange of one spin channel (density r, squared gradient ss): energy per electron of that spin, dE/dr, dE/dss
inline float3 pbe_x_spin_f32(float r, float ss) {
    if (r <= 1e-12f) return (float3)(0.0f);  // empty channel, as libxc
    const float n = 2.0f * r, n13 = cbrt(n), ex = -0.7385587663820224f * n13;  // unpolarized gas of density 2r, |grad|^2 = 4 ss
    const float mu = 0.2195149727645171f, kappa = 0.804f;
    const float c = 0.0261211729852336f / (n13 * n13), s2 = c * (4.0f * ss / n / n);
    const float D = 1.0f + mu * s2 / kappa, F = 1.0f + kappa - kappa / D, dF = mu / (D * D);
    return (float3)(ex * F, ex * (4.0f / 3.0f * F - 8.0f / 3.0f * dF * s2), 2.0f * ex * dF * c / n);
}

// PW92 G(rs) and dG/drs
inline float2 pw92_G(float rs, float A, float a1, float b1, float b2, float b3, float b4) {
    const float s = sqrt(rs);
    const float Q0 = -2.0f * A * (1.0f + a1 * rs);
    const float Q1 = 2.0f * A * s * (b1 + s * (b2 + s * (b3 + s * b4)));
    const float dQ1 = A * (b1 / s + 2.0f * b2 + s * (3.0f * b3 + 4.0f * b4 * s));
    const float L = log1p(1.0f / Q1);
    return (float2)(Q0 * L, -2.0f * A * a1 * L - Q0 * dQ1 / (Q1 * (Q1 + 1.0f)));
}

// Correlation energy per particle, dE/dra, dE/drb, dE/d|grad n|^2
inline float4 pbe_c_pol_f32(float ra, float rb, float sigma) {
    const float gam = 0.031090690869654895f, beta = 0.06672455060314922f, fz20 = 1.7099209341613657f;
    const float n = ra + rb, op = 2.0f * ra / n, om = 2.0f * rb / n, z = (ra - rb) / n;  // caller keeps ra, rb >= 1e-12
    const float rs = 0.6203504908994f / cbrt(n);
    // --- PW92 e(rs,z)
    const float2 e0 = pw92_G(rs, 0.0310906908696549f, 0.21370f, 7.5957f, 3.5876f, 1.6382f, 0.49294f);
    const float2 e1 = pw92_G(rs, 0.01554534543482745f, 0.20548f, 14.1189f, 6.1977f, 3.3662f, 0.62517f);
    const float2 ac = -pw92_G(rs, 0.0168868639403896f, 0.11125f, 10.357f, 3.6231f, 0.88026f, 0.49671f);
    const float cp = cbrt(op), cm = cbrt(om), z3 = z * z * z, z4 = z3 * z;
    const float f = (op * cp + om * cm - 2.0f) / 0.5198420997897464f, df = (4.0f / 3.0f) * (cp - cm) / 0.5198420997897464f;
    const float2 e = e0 + ac * (f * (1.0f - z4) / fz20) + (e1 - e0) * (f * z4);
    const float e_z = ac.x / fz20 * (df * (1.0f - z4) - 4.0f * z3 * f) + (e1.x - e0.x) * (df * z4 + 4.0f * z3 * f);
    const float e_n = -rs * e.y / 3.0f;  // n de/dn
    // --- H = gam phi^3 ln(1+X), X = (beta/gam) T (1+q)/(1+q+q^2), q = A T
    const float phi = 0.5f * (cp * cp + cm * cm), dphi = (1.0f / cp - 1.0f / cm) / 3.0f, gp3 = gam * phi * phi * phi;
    const float kF = 3.0936677262801355f * cbrt(n), bg = beta / gam;
    const float T_s = M_PI_F / (16.0f * phi * phi * kF) / n / n, T = T_s * sigma;  // T = T_s sigma
    const float E = expm1(-e.x / gp3), q = bg / E * T, D = 1.0f + q + q * q;
    const float X = bg * T * (1.0f + q) / D, X_T = bg * (1.0f + 2.0f * q) / D / D;
    const float H = gp3 * log1p(X), KX = gp3 / (1.0f + X) * X_T;
    const float W = (E + 1.0f) / (1.0f + X) * (q * q / D) * (q * (2.0f + q) / D);  // response of A
    const float H_n = -(7.0f / 3.0f) * KX * T - W * e_n;
    const float H_z = dphi * (3.0f * H - 2.0f * KX * T + 3.0f * W * e.x) / phi - W * e_z;
    const float v = e.x + H + e_n + H_n, vz = e_z + H_z;
    return (float4)(e.x + H, v + om * vz, v - op * vz, n * KX * T_s);
}

// rho_a, rho_b: [4,ngrids] (value, gradient). Out: rho_a+rho_b [ngrids], exc per electron, wv_s [4,ngrids] = weighted
// potential of each spin (cx: fraction of PBE exchange, 0.75 for PBE0) in the convention of compute_wv_gga_f32 (value part halved, vmat kernel adds the transpose).
__kernel void pbe_xc_pol_f32(
    __global const float *rho_a, __global const float *rho_b, __global const float *weight,
    __global float *rho_tot, __global float *exc, __global float *wv_a, __global float *wv_b, int ngrids, float cx)
{
    const int g = get_global_id(0);
    if (g >= ngrids) return;
    const float4 a = (float4)(rho_a[ngrids + g], rho_a[2 * ngrids + g], rho_a[3 * ngrids + g], 0.0f);
    const float4 b = (float4)(rho_b[ngrids + g], rho_b[2 * ngrids + g], rho_b[3 * ngrids + g], 0.0f);
    const float ra = max(rho_a[g], 1e-12f), rb = max(rho_b[g], 1e-12f), n = ra + rb, w = weight[g];
    float e = 0.0f;
    float4 wa = 0.0f, wb = 0.0f;  // (d/dx, d/dy, d/dz, value)
    if (n >= 1e-10f) {
        const float4 c = pbe_c_pol_f32(ra, rb, dot(a + b, a + b));
        const float3 xa = cx * pbe_x_spin_f32(ra, dot(a, a)), xb = cx * pbe_x_spin_f32(rb, dot(b, b));
        e = c.x + (ra * xa.x + rb * xb.x) / n;
        wa = 2.0f * w * (xa.z * a + c.w * (a + b));
        wb = 2.0f * w * (xb.z * b + c.w * (a + b));
        wa.w = 0.5f * w * (xa.y + c.y);
        wb.w = 0.5f * w * (xb.y + c.z);
    }
    rho_tot[g] = rho_a[g] + rho_b[g];
    exc[g] = e;
    wv_a[g] = wa.w; wv_a[ngrids + g] = wa.x; wv_a[2 * ngrids + g] = wa.y; wv_a[3 * ngrids + g] = wa.z;
    wv_b[g] = wb.w; wv_b[ngrids + g] = wb.x; wv_b[2 * ngrids + g] = wb.y; wv_b[3 * ngrids + g] = wb.z;
}

// Unpolarized PBE from the formulas above (ra = rb = rho/2), same arguments as pbe_xc_f32 of pbe.cl, which gives NaN below rho ~ 4e-7.
// Those points matter for diffuse basis functions: Vxc of water/def2-TZVPD was off by 8e-4 Ha when they were zeroed.
__kernel void pbe_xc_unpol_f32(
    __global const float *rho_in, __global float *exc, __global float *vrho, __global float *vsigma, int ngrids, float cx)
{
    const int g = get_global_id(0);
    if (g >= ngrids) return;
    const float n = rho_in[g], r = 0.5f * n;
    const float3 d = (float3)(rho_in[ngrids + g], rho_in[2 * ngrids + g], rho_in[3 * ngrids + g]);
    float4 c = 0.0f;
    float3 x = 0.0f;
    if (n >= 1e-10f) { const float s = dot(d, d); c = pbe_c_pol_f32(r, r, s); x = cx * pbe_x_spin_f32(r, 0.25f * s); }
    exc[g] = x.x + c.x;
    vrho[g] = x.y + c.y;
    vsigma[g] = 0.5f * x.z + c.w;
}
