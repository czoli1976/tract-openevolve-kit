//! `matmul_blocked_f32` under tract-wgpu's contract.
//!
//! Layout, as tract feeds it: A is (k, m) with m contiguous and read as vec4 over four rows; B is
//! the weights already repacked to (k, n) with n contiguous; C is (n, m) with m contiguous. The
//! epilogue adds a per-column bias and applies hardswish.
//!
//! Usage: matmul_blocked <candidate.wgsl> <baseline.wgsl> <m> <k> <n>
//!            <candidate's wg> <block_m> <block_n> <baseline's wg> <block_m> <block_n> [check]
//! `check` moves every operand off zero and times nothing.

use wgpu_host::{compare, fail, place, ramp, Buffer, Side};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 12 {
        fail("usage: matmul_blocked <candidate> <baseline> <m> <k> <n> <wg bm bn> <wg bm bn> [check]");
    }
    let num = |i: usize| args[i].parse::<usize>().expect("a number");
    let (m, k, n) = (num(3), num(4), num(5));
    let check = args.len() > 12;

    let a = ramp(k * m, 0.4, 0.0, 1); // (k, m)
    let b = ramp(k * n, 0.4, 0.0, 2); // (k, n), already repacked
    let bias = ramp(n, 0.5, 0.0, 3);
    let mut reference = vec![0f64; n * m];
    for col in 0..n {
        for row in 0..m {
            let dot: f64 = (0..k).map(|i| a[i * m + row] as f64 * b[i * n + col] as f64).sum();
            let v = dot + bias[col] as f64;
            reference[col * m + row] = v * (v / 6.0 + 0.5).clamp(0.0, 1.0);
        }
    }

    // Offsets of A, B and C count vec4, the bias's counts f32.
    let [off_a, off_b, off_out, off_bias] = if check { [1, 2, 3, 5] } else { [0; 4] };
    let mut expected = vec![f64::NAN; off_out * 4];
    expected.extend(reference);
    expected.extend(vec![f64::NAN; off_out * 4]);
    let head = [m, k, n, off_a, off_b, off_out, 0, 0, off_bias, 0, 0, 0];
    let mut params = head.map(|v| v as u32).to_vec();
    params.extend([1, 0, 0, 0]); // mode_extra: one bias per column
    let shift = |v: &[f32], by: usize| Buffer::Input(place(v, 1, v.len(), by, 1, 1));
    let buffers = [
        shift(&a, off_a * 4),
        shift(&b, off_b * 4),
        shift(&bias, off_bias),
        Buffer::Output(expected.len()),
        Buffer::Uniform(params),
    ];
    let side = |path: usize, at: usize| {
        let threads = m.div_ceil(num(at + 1)) * n.div_ceil(num(at + 2));
        Side { path: args[path].clone(), groups: threads.div_ceil(num(at)) as u32 }
    };
    compare("matmul_blocked_f32", &buffers, &side(1, 6), &side(2, 9), &expected, 1e-4, check);
}
