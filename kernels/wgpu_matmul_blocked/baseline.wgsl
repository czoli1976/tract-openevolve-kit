//WG: 192
//BLOCK: 4 4

struct Params {
    m: u32,
    k: u32,
    n: u32,
    off_a: u32,
    off_b: u32,
    off_out: u32,
    _p0: u32,
    _p1: u32,
    off_extra: vec4<u32>,
    mode_extra: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> a4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> extra0: array<f32>;
@group(0) @binding(3) var<storage, read_write> c4: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: Params;
fn approx_erf(x: f32) -> f32 {
    let a1 = 0.0705230784;
    let a2 = 0.0422820123;
    let a3 = 0.0092705272;
    let a4 = 0.0001520143;
    let a5 = 0.0002765672;
    let a6 = 0.0000430638;
    let ax = abs(x);
    var y = a6 * ax;
    y = (a5 + y) * ax;
    y = (a4 + y) * ax;
    y = (a3 + y) * ax;
    y = (a2 + y) * ax;
    y = (a1 + y) * ax;
    y = 1.0 - (1.0 / pow(y + 1.0, 16.0));
    return sign(x) * y;
}

fn op_abs(x: f32) -> f32 { return abs(x); }
fn op_exp(x: f32) -> f32 { return f32(exp(f32(x))); }
fn op_ln(x: f32) -> f32 { return f32(log(f32(x))); }
fn op_sqrt(x: f32) -> f32 { return f32(sqrt(f32(x))); }
fn op_rsqrt(x: f32) -> f32 { return f32(inverseSqrt(f32(x))); }
fn op_sigmoid(x: f32) -> f32 {
    let e = exp(-abs(f32(x)));
    return f32(select(1.0, e, x < f32(0.0)) / (1.0 + e));
}
fn op_square(x: f32) -> f32 { return x * x; }
fn op_recip(x: f32) -> f32 { return f32(1.0) / x; }
fn op_ceil(x: f32) -> f32 { return ceil(x); }
fn op_floor(x: f32) -> f32 { return floor(x); }
fn op_round(x: f32) -> f32 { return sign(x) * floor(abs(x) + f32(0.5)); }
fn op_roundhalftoeven(x: f32) -> f32 { return round(x); }
fn op_cos(x: f32) -> f32 { return f32(cos(f32(x))); }
fn op_sin(x: f32) -> f32 { return f32(sin(f32(x))); }
fn op_tan(x: f32) -> f32 { return f32(tan(f32(x))); }
fn op_acos(x: f32) -> f32 { return f32(acos(f32(x))); }
fn op_asin(x: f32) -> f32 { return f32(asin(f32(x))); }
fn op_atan(x: f32) -> f32 { return f32(atan(f32(x))); }
fn op_cosh(x: f32) -> f32 { return f32(cosh(f32(x))); }
fn op_sinh(x: f32) -> f32 { return f32(sinh(f32(x))); }
fn op_tanh(x: f32) -> f32 { return f32(tanh(clamp(f32(x), -15.0, 15.0))); }
fn op_acosh(x: f32) -> f32 { return f32(acosh(f32(x))); }
fn op_asinh(x: f32) -> f32 { return f32(asinh(f32(x))); }
fn op_atanh(x: f32) -> f32 { return f32(atanh(f32(x))); }
fn op_erf(x: f32) -> f32 { return f32(approx_erf(f32(x))); }
fn op_neg(x: f32) -> f32 { return -x; }
fn op_sign(x: f32) -> f32 { return sign(x); }
fn op_hardswish(x: f32) -> f32 {
    let h = max(f32(0.0), min(f32(1.0), x / f32(6.0) + f32(0.5)));
    return x * h;
}
fn op_silu(x: f32) -> f32 {
    let xf = f32(x);
    return f32(xf / (1.0 + exp(-xf)));
}
fn op_geluexact(x: f32) -> f32 {
    let xf = f32(x);
    return f32(0.5 * xf * (1.0 + approx_erf(xf * 0.70710678)));
}
fn op_add(a: f32, b: f32) -> f32 { return a + b; }
fn op_sub(a: f32, b: f32) -> f32 { return a - b; }
fn op_mul(a: f32, b: f32) -> f32 { return a * b; }
fn op_div(a: f32, b: f32) -> f32 { return a / b; }
fn op_min(a: f32, b: f32) -> f32 { return min(a, b); }
fn op_max(a: f32, b: f32) -> f32 { return max(a, b); }
fn op_pow(a: f32, b: f32) -> f32 { return f32(pow(f32(a), f32(b))); }


fn epi(v_in: f32, col: u32, oe: u32) -> f32 {
    var v = v_in;
    let e0 = extra0[params.off_extra[0u] + select(select(0u, col, params.mode_extra[0u] == 1u), oe, params.mode_extra[0u] == 2u)];
    v = op_add(v, e0);
    v = op_hardswish(v);

    return v;
}

@compute @workgroup_size(192)
fn matmul_blocked_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m4 = params.m / 4u;
    let n4 = params.n / 4u;
    let tile = gid.x;
    let row_tile = tile % m4;
    let col_tile = tile / m4;
    if (col_tile >= n4) { return; }
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var kk = 0u;
    for (; kk + 8u <= params.k; kk += 8u) {
        let ab = params.off_a + kk * m4 + row_tile;
        let bb = params.off_b + kk * n4 + col_tile;
        let a0 = a4[ab];
        let a1 = a4[ab + m4];
        let a2 = a4[ab + 2u * m4];
        let a3 = a4[ab + 3u * m4];
        let a4v = a4[ab + 4u * m4];
        let a5 = a4[ab + 5u * m4];
        let a6 = a4[ab + 6u * m4];
        let a7 = a4[ab + 7u * m4];
        let b0 = b4[bb];
        let b1 = b4[bb + n4];
        let b2 = b4[bb + 2u * n4];
        let b3 = b4[bb + 3u * n4];
        let b4v = b4[bb + 4u * n4];
        let b5 = b4[bb + 5u * n4];
        let b6 = b4[bb + 6u * n4];
        let b7 = b4[bb + 7u * n4];
        acc0 += a0 * b0.x + a1 * b1.x + a2 * b2.x + a3 * b3.x
              + a4v * b4v.x + a5 * b5.x + a6 * b6.x + a7 * b7.x;
        acc1 += a0 * b0.y + a1 * b1.y + a2 * b2.y + a3 * b3.y
              + a4v * b4v.y + a5 * b5.y + a6 * b6.y + a7 * b7.y;
        acc2 += a0 * b0.z + a1 * b1.z + a2 * b2.z + a3 * b3.z
              + a4v * b4v.z + a5 * b5.z + a6 * b6.z + a7 * b7.z;
        acc3 += a0 * b0.w + a1 * b1.w + a2 * b2.w + a3 * b3.w
              + a4v * b4v.w + a5 * b5.w + a6 * b6.w + a7 * b7.w;
    }
    for (; kk < params.k; kk += 4u) {
        let ab = params.off_a + kk * m4 + row_tile;
        let bb = params.off_b + kk * n4 + col_tile;
        let a0 = a4[ab];
        let a1 = a4[ab + m4];
        let a2 = a4[ab + 2u * m4];
        let a3 = a4[ab + 3u * m4];
        let b0 = b4[bb];
        let b1 = b4[bb + n4];
        let b2 = b4[bb + 2u * n4];
        let b3 = b4[bb + 3u * n4];
        acc0 += a0 * b0.x + a1 * b1.x + a2 * b2.x + a3 * b3.x;
        acc1 += a0 * b0.y + a1 * b1.y + a2 * b2.y + a3 * b3.y;
        acc2 += a0 * b0.z + a1 * b1.z + a2 * b2.z + a3 * b3.z;
        acc3 += a0 * b0.w + a1 * b1.w + a2 * b2.w + a3 * b3.w;
    }
    let col0 = col_tile * 4u;
    let cc = params.off_out + col0 * m4 + row_tile;
    let e0 = (col0 * m4 + row_tile) * 4u;
    let e1 = e0 + m4 * 4u;
    let e2 = e1 + m4 * 4u;
    let e3 = e2 + m4 * 4u;
    c4[cc] = vec4<f32>(
        epi(acc0.x, col0, e0), epi(acc0.y, col0, e0 + 1u),
        epi(acc0.z, col0, e0 + 2u), epi(acc0.w, col0, e0 + 3u));
    c4[cc + m4] = vec4<f32>(
        epi(acc1.x, col0 + 1u, e1), epi(acc1.y, col0 + 1u, e1 + 1u),
        epi(acc1.z, col0 + 1u, e1 + 2u), epi(acc1.w, col0 + 1u, e1 + 3u));
    c4[cc + 2u * m4] = vec4<f32>(
        epi(acc2.x, col0 + 2u, e2), epi(acc2.y, col0 + 2u, e2 + 1u),
        epi(acc2.z, col0 + 2u, e2 + 2u), epi(acc2.w, col0 + 2u, e2 + 3u));
    c4[cc + 3u * m4] = vec4<f32>(
        epi(acc3.x, col0 + 3u, e3), epi(acc3.y, col0 + 3u, e3 + 1u),
        epi(acc3.z, col0 + 3u, e3 + 2u), epi(acc3.w, col0 + 3u, e3 + 3u));
}
