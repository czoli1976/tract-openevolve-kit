
struct Params {
    off_x: u32,
    off_w1: u32,
    off_w2: u32,
    off_out: u32,
    k: u32,
    r: u32,
    n: u32,
    x_s: u32,
    w1_row_s: u32,
    w1_col_s: u32,
    w2_row_s: u32,
    w2_col_s: u32,
    out_s: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    off_extra: vec4<u32>,
    mode_extra: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w1: array<f32>;
@group(0) @binding(2) var<storage, read> w2: array<f32>;
@group(0) @binding(3) var<storage, read> extra0: array<f32>;
@group(0) @binding(4) var<storage, read> extra1: array<f32>;
@group(0) @binding(5) var<storage, read> extra2: array<f32>;
@group(0) @binding(6) var<storage, read> extra3: array<f32>;
@group(0) @binding(7) var<storage, read_write> outp: array<f32>;
@group(0) @binding(8) var<uniform> params: Params;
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


fn x_at(kk: u32) -> f32 { return f32(x[params.off_x + kk * params.x_s]); }
fn w1_at(kk: u32, j: u32) -> f32 {
    return f32(w1[params.off_w1 + kk * params.w1_row_s + j * params.w1_col_s]);
}
fn w2_at(j: u32, c: u32) -> f32 {
    return f32(w2[params.off_w2 + j * params.w2_row_s + c * params.w2_col_s]);
}

var<workgroup> hidden: array<f32, 256>;

@compute @workgroup_size(256)
fn gemv_pair_f32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let x_scale = f32(extra3[params.off_extra[3u]]);
    for (var j = tid; j < params.r; j += 256u) {
        var sum = 0.0;
        var kk = 0u;
        while (kk + 9u < params.k) {
            sum += x_at(kk + 0u) * x_scale * w1_at(kk + 0u, j);
            sum += x_at(kk + 1u) * x_scale * w1_at(kk + 1u, j);
            sum += x_at(kk + 2u) * x_scale * w1_at(kk + 2u, j);
            sum += x_at(kk + 3u) * x_scale * w1_at(kk + 3u, j);
            sum += x_at(kk + 4u) * x_scale * w1_at(kk + 4u, j);
            sum += x_at(kk + 5u) * x_scale * w1_at(kk + 5u, j);
            sum += x_at(kk + 6u) * x_scale * w1_at(kk + 6u, j);
            sum += x_at(kk + 7u) * x_scale * w1_at(kk + 7u, j);
            sum += x_at(kk + 8u) * x_scale * w1_at(kk + 8u, j);
            sum += x_at(kk + 9u) * x_scale * w1_at(kk + 9u, j);
            kk += 10u;
        }
        for (; kk < params.k; kk++) {
            sum += x_at(kk) * x_scale * w1_at(kk, j);
        }
        var v = f32(sum);
    let e0 = extra0[params.off_extra[0u] + select(select(0u, j, params.mode_extra[0u] == 1u), 0u, params.mode_extra[0u] == 2u)];
    v = op_add(v, e0);
    let e1 = extra1[params.off_extra[1u] + select(select(0u, j, params.mode_extra[1u] == 1u), 0u, params.mode_extra[1u] == 2u)];
    v = op_max(v, e1);

        hidden[j] = f32(v);
    }
    workgroupBarrier();
    for (var c = tid; c < params.n; c += 256u) {
        var acc0 = 0.0;
        var acc1 = 0.0;
        var acc2 = 0.0;
        var acc3 = 0.0;
        var acc4 = 0.0;
        var acc5 = 0.0;
        var acc6 = 0.0;
        var acc7 = 0.0;
        var acc8 = 0.0;
        var acc9 = 0.0;
        var j = 0u;
        while (j + 9u < params.r) {
            acc0 += hidden[j + 0u] * w2_at(j + 0u, c);
            acc1 += hidden[j + 1u] * w2_at(j + 1u, c);
            acc2 += hidden[j + 2u] * w2_at(j + 2u, c);
            acc3 += hidden[j + 3u] * w2_at(j + 3u, c);
            acc4 += hidden[j + 4u] * w2_at(j + 4u, c);
            acc5 += hidden[j + 5u] * w2_at(j + 5u, c);
            acc6 += hidden[j + 6u] * w2_at(j + 6u, c);
            acc7 += hidden[j + 7u] * w2_at(j + 7u, c);
            acc8 += hidden[j + 8u] * w2_at(j + 8u, c);
            acc9 += hidden[j + 9u] * w2_at(j + 9u, c);
            j += 10u;
        }
        for (; j < params.r; j++) {
            acc0 += hidden[j] * w2_at(j, c);
        }
        var v = f32(acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7 + acc8 + acc9);
    let e2 = extra2[params.off_extra[2u] + select(select(0u, c, params.mode_extra[2u] == 1u), 0u, params.mode_extra[2u] == 2u)];
    v = op_add(v, e2);
    v = op_sigmoid(v);

        outp[params.off_out + c * params.out_s] = v;
    }
}
