//! `gemv_pair_f32` under tract-wgpu's binding and uniform contract.
//! Usage: gemv_pair <candidate.wgsl> <baseline.wgsl> <k> <r> <n> [check]
//! `check` moves every operand off zero, spreads or transposes its strides, and times nothing.

use wgpu_host::{compare, fail, place, ramp, Buffer, Side};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, candidate, baseline, k, r, n, rest @ ..] = args.as_slice() else {
        fail("usage: gemv_pair <candidate.wgsl> <baseline.wgsl> <k> <r> <n> [check]")
    };
    let check = !rest.is_empty();
    let [k, r, n] = [k, r, n].map(|s| s.parse::<usize>().expect("a dimension"));

    let x = ramp(k, 2.0, 0.3, 1);
    let w1 = ramp(r * k, 0.4, 0.0, 2); // [r][k]
    let w2 = ramp(n * r, 0.6, 0.0, 3); // [n][r]
    let bias1 = ramp(r, 0.5, 0.0, 4);
    let relu_low = vec![0.0f32];
    let bias2 = ramp(n, 0.5, 0.0, 5);
    // tract's use divides by the pixel count, which would also hide a wrong first sum.
    let scale = vec![if check { 1.0f32 } else { 1.0 / 144.0 }];

    let hidden: Vec<f64> = (0..r)
        .map(|j| {
            let dot: f64 =
                (0..k).map(|i| x[i] as f64 * scale[0] as f64 * w1[j * k + i] as f64).sum();
            (dot + bias1[j] as f64).max(relu_low[0] as f64)
        })
        .collect();
    let reference: Vec<f64> = (0..n)
        .map(|c| {
            let dot: f64 = (0..r).map(|j| hidden[j] * w2[c * r + j] as f64).sum();
            1.0 / (1.0 + (-(dot + bias2[c] as f64)).exp())
        })
        .collect();

    // Strides of (k, r) in w1 and (r, n) in w2: weights are [r][k] and [n][r], or transposed.
    let [off_x, off_w1, off_w2, off_out] = if check { [3, 5, 7, 2] } else { [0; 4] };
    let (x_s, out_s) = if check { (2, 3) } else { (1, 1) };
    let (w1_k, w1_r) = if check { (r, 1) } else { (1, k) };
    let (w2_r, w2_n) = if check { (n, 1) } else { (1, r) };
    let off_extra = if check { [1, 2, 3, 4] } else { [0; 4] };
    let extra = |v: &[f32], at: usize| Buffer::Input(place(v, 1, v.len(), off_extra[at], 1, 1));
    let mut expected = vec![f64::NAN; off_out + (n - 1) * out_s + 1 + off_out];
    for (c, v) in reference.iter().enumerate() {
        expected[off_out + c * out_s] = *v;
    }

    let mut params: Vec<u32> = [off_x, off_w1, off_w2, off_out, k, r, n, x_s, w1_k, w1_r, w2_r, w2_n, out_s, 0, 0, 0]
        .map(|v| v as u32)
        .to_vec();
    params.extend(off_extra.map(|v| v as u32));
    params.extend([1, 0, 1, 0]); // mode_extra: per-r bias, scalar, per-n bias, scalar
    let buffers = [
        Buffer::Input(place(&x, 1, k, off_x, 1, x_s)),
        Buffer::Input(place(&w1, r, k, off_w1, w1_r, w1_k)),
        Buffer::Input(place(&w2, n, r, off_w2, w2_n, w2_r)),
        extra(&bias1, 0),
        extra(&relu_low, 1),
        extra(&bias2, 2),
        extra(&scale, 3),
        Buffer::Output(expected.len()),
        Buffer::Uniform(params),
    ];
    let side = |path: &String| Side { path: path.clone(), groups: 1 };
    compare("gemv_pair_f32", &buffers, &side(candidate), &side(baseline), &expected, 1e-4, check);
}
