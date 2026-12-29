//! Prints the WGSL tract-wgpu generates for one kernel, with the epilogue the matching harness
//! in `adapter/wgpu-host` binds. Usage: dump-shader <matmul_blocked | gemv_pair>
use tract_wgpu::kernels::gemv_pair::gemv_pair_module;
use tract_wgpu::kernels::matmul::{MATMUL_BLOCKED_WG, matmul_blocked_module};
use tract_wgpu::kernels::shaders::{ChainStep, ShaderDtype};

fn binary(op: &str, rhs: usize) -> ChainStep {
    ChainStep::Binary { op: op.into(), rhs, swapped: false }
}

fn unary(op: &str) -> ChainStep {
    ChainStep::Unary(op.into())
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("matmul_blocked") => {
            let epilogue = [binary("add", 1), unary("hardswish")];
            println!("//WG: {MATMUL_BLOCKED_WG}\n//BLOCK: 4 4");
            print!("{}", matmul_blocked_module(ShaderDtype::F32, false, &epilogue, 1));
        }
        Some("gemv_pair") => {
            let act = [binary("add", 1), binary("max", 2)];
            let post = [binary("add", 3), unary("sigmoid")];
            print!("{}", gemv_pair_module(ShaderDtype::F32, &act, &post, 4, true));
        }
        other => panic!("no such kernel: {other:?}"),
    }
}
