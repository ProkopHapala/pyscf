// wB97, wB97X, wB97X-D, -D3, -V (GGA part) in FP64, same formulas as libxc (hyb_gga_xc_wb97.mpl, b97.mpl, lda_c_pw.mpl, attenuation.mpl).
// Derivatives by forward differentiation: a D holds a value and its ND partial derivatives.
//   E = sum_s [ex(rho_s) gx(x_s^2) + ec(rho_s,0) gss(x_s^2)] + [ec(rho_a,rho_b) - ec(rho_a,0) - ec(0,rho_b)] gab((x_a^2+x_b^2)/2),   x_s^2 = sigma_ss / rho_s^(8/3)
// SPIN 0: variables rho, sigma; SPIN 1: rho_a, rho_b, sigma_aa, sigma_bb.  CX, CSS, CAB, OMEGA, SPIN are build options.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define ND (SPIN ? 4 : 2)
#define THR 1e-14   // spin densities below are skipped
typedef struct { double v, d[ND]; } D;
#define EACH for (int i = 0; i < ND; i++)
D con(double a) { D r; r.v = a; EACH r.d[i] = 0; return r; }
D var(double a, int k, double s) { D r = con(a); r.d[k] = s; return r; }
D fun(D a, double f, double df) { D r; r.v = f; EACH r.d[i] = df * a.d[i]; return r; }  // f(a), df = f'(a)
D add(D a, D b) { a.v += b.v; EACH a.d[i] += b.d[i]; return a; }
D sub(D a, D b) { a.v -= b.v; EACH a.d[i] -= b.d[i]; return a; }
D mul(D a, D b) { D r; r.v = a.v * b.v; EACH r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r; }
D sca(D a, double s) { a.v *= s; EACH a.d[i] *= s; return a; }
D inv(D a) { return fun(a, 1 / a.v, -1 / (a.v * a.v)); }

// sum_k c_k u^k, u = gamma x2 / (1 + gamma x2)
D series(double gamma, __constant double *c, D x2) {
    const double w = 1 / (1 + gamma * x2.v), u = gamma * x2.v * w;
    const double f = c[0] + u*(c[1] + u*(c[2] + u*(c[3] + u*c[4]))), df = c[1] + u*(2*c[2] + u*(3*c[3] + u*4*c[4]));
    return fun(x2, f, df * gamma * w * w);
}

// short-range attenuation of the exchange of a uniform gas, a = omega / (2 kF)
D attenuation(D a) {
    if (a.v < 1.35) {
        const double x = a.v, q = 1 / (4*x*x), e = exp(-q), er = sqrt(M_PI) * erf(1 / (2*x)), e1 = e - 1;
        const double g = er + 2*x*e1 - 2*x*(2*x*x*e1 + .5);                               // F = 1 - 8/3 x g
        const double dg = 2*e1 - 12*x*x*e1 - 1 - 2*e;
        return fun(a, 1 - 8./3 * x * g, -8./3 * (g + x * dg));
    }
    const double y2 = 1 / (4*a.v*a.v); double f = 0, df = 0, p = 1, fac = 1;                // series in y = 1/(2a), the formula above cancels
    for (int m = 1; m <= 14; m++) {
        fac *= m; p *= -y2;
        const double t = -4./3 * p * (2 / (fac*(2*m+1)) - 1 / (fac*(m+1)) - .5 / (fac*(m+1)*(m+2)));
        f += t; df += 2*m*t;
    }
    return fun(a, f, -df / a.v);
}

// PW92: G(rs)
D pw(D rs, double A, double a1, double b1, double b2, double b3, double b4) {
    const double r = rs.v, s = sqrt(r), q = 2*A*(b1*s + b2*r + b3*r*s + b4*r*r), dq = 2*A*(.5*b1/s + b2 + 1.5*b3*s + 2*b4*r), l = log1p(1 / q);
    return fun(rs, -2*A*(1 + a1*r)*l, -2*A*a1*l + 2*A*(1 + a1*r) * dq / (q*(q + 1)));
}
D pw1(D rs) { return pw(rs, 0.031091, .21370, 7.5957, 3.5876, 1.6382, .49294); }
D pw2(D rs) { return pw(rs, 0.015545, .20548, 14.1189, 6.1977, 3.3662, .62517); }
D pw3(D rs) { return pw(rs, 0.016887, .11125, 10.357, 3.6231, .88026, .49671); }
D rs_of(D n) { const double r = cbrt(3 / (4*M_PI*n.v)); return fun(n, r, -r / (3*n.v)); }
D p43(D x) { const double c = cbrt(x.v); return fun(x, x.v * c, 4./3 * c); }

__constant double cx[5] = {CX}, css[5] = {CSS}, cab[5] = {CAB};

// one spin: exchange + same-spin correlation; *ec1 = ec(rho_s,0), *x2 = x_s^2
D one_spin(D n, D sg, D *ec1, D *x2) {
    const double c = cbrt(n.v), kf = cbrt(6*M_PI*M_PI) * c, i83 = 1 / (n.v*n.v*c*c);
    *x2 = mul(sg, fun(n, i83, -8./3 * i83 / n.v));
    const D ex = mul(sca(p43(n), -1.5 * cbrt(3 / (4*M_PI))), attenuation(fun(n, OMEGA / (2*kf), -OMEGA / (6*kf*n.v))));
    *ec1 = mul(n, pw2(rs_of(n)));
    return add(mul(ex, series(.004, cx, *x2)), mul(*ec1, series(.2, css, *x2)));
}

// r: density and gradient per spin (SPIN 0: total), v: derivative of the energy density with respect to r; returns the energy density
double point(double r[SPIN+1][4], double v[SPIN+1][4]) {
    D e = con(0);
#if SPIN
    D e1[2], x2[2]; int on[2];
    for (int k = 0; k < 2; k++) {
        on[k] = r[k][0] > THR; e1[k] = x2[k] = con(0);
        if (on[k]) e = add(e, one_spin(var(r[k][0], k, 1), var(r[k][1]*r[k][1] + r[k][2]*r[k][2] + r[k][3]*r[k][3], 2+k, 1), &e1[k], &x2[k]));
    }
    if (on[0] && on[1]) {
        const D a = var(r[0][0], 0, 1), b = var(r[1][0], 1, 1), t = add(a, b), it = inv(t), rs = rs_of(t);
        const D za = sca(mul(a, it), 2), zb = sca(mul(b, it), 2), z = mul(sub(a, b), it);   // 1 + zeta, 1 - zeta, zeta
        const D fz = sca(sub(add(p43(za), p43(zb)), con(2)), 1 / (2*cbrt(2.) - 2));
        const D g1 = pw1(rs), g3 = sca(pw3(rs), 1 / 1.709921), z2 = mul(z, z);
        const D ec = add(g1, mul(fz, sub(mul(mul(z2, z2), add(sub(pw2(rs), g1), g3)), g3)));
        e = add(e, mul(sub(sub(mul(t, ec), e1[0]), e1[1]), series(.006, cab, sca(add(x2[0], x2[1]), .5))));
    }
#else
    if (r[0][0] > 2*THR) {
        D e1, x2;
        const D s = one_spin(var(.5*r[0][0], 0, .5), var(.25*(r[0][1]*r[0][1] + r[0][2]*r[0][2] + r[0][3]*r[0][3]), 1, .25), &e1, &x2), t = var(r[0][0], 0, 1);
        e = add(sca(s, 2), mul(sub(mul(t, pw1(rs_of(t))), sca(e1, 2)), series(.006, cab, x2)));
    }
#endif
    for (int k = 0; k <= SPIN; k++) { v[k][0] = e.d[k]; for (int c = 1; c < 4; c++) v[k][c] = 2 * e.d[SPIN+1+k] * r[k][c]; }
    return e.v;
}

// host arrays in FP64. rho, v: (SPIN+1, 4, ng); exc: per electron
__kernel void wb97(__global const double *rho, __global double *exc, __global double *v, const int ng) {
    const int g = get_global_id(0); double r[SPIN+1][4], w[SPIN+1][4], n = 0;
    if (g >= ng) return;
    for (int k = 0; k <= SPIN; k++) { for (int c = 0; c < 4; c++) r[k][c] = rho[(size_t)(4*k + c)*ng + g]; n += max(r[k][0], 0.); }
    const double e = point(r, w);
    exc[g] = n > (SPIN+1)*THR ? e / n : 0;
    for (int k = 0; k <= SPIN; k++) for (int c = 0; c < 4; c++) v[(size_t)(4*k + c)*ng + g] = w[k][c];
}

// FP32 buffers of XCGridPlan: densities -> weighted potentials (value halved). sums: electrons and energy of each work group. n_tot: total density, written if SPIN.
__kernel void wb97_buf(__global const float *rho0, __global const float *rho1, __global const double *weight, __global float *wv0, __global float *wv1, __global float *n_tot, __global double2 *sums, __local double2 *part, const int ng) {
    const int g = get_global_id(0); double n = 0, e = 0;
    if (g < ng) {
        double r[SPIN+1][4], v[SPIN+1][4]; const double w = weight[g];
        for (int c = 0; c < 4; c++) {
            r[0][c] = rho0[(size_t)c*ng + g];
#if SPIN
            r[1][c] = rho1[(size_t)c*ng + g];
#endif
        }
        e = point(r, v) * w; n = r[0][0];
        for (int c = 0; c < 4; c++) {
            const double f = c ? w : .5*w;
            wv0[(size_t)c*ng + g] = f * v[0][c];
#if SPIN
            wv1[(size_t)c*ng + g] = f * v[1][c];
#endif
        }
#if SPIN
        n += r[1][0]; n_tot[g] = n;
#endif
        n *= w;
    }
    const int l = get_local_id(0); part[l] = (double2)(n, e);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0) { double2 t = 0; for (int i = 0; i < (int)get_local_size(0); i++) t += part[i]; sums[get_group_id(0)] = t; }
}
