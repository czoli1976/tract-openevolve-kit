//! Lists what tract's routine registry answers on this host, one tab-separated line per routine:
//! name, element type, whether the kernel is portable Rust, the kernel, tract's own verdict on
//! the cell, and why it is settled when it is.
use tract_linalg::routines::{kinds, settled_why, standing};

fn main() {
    let isa = tract_linalg::isa::native();
    for k in kinds() {
        let code = match k.best_for(&isa) {
            None => "none",
            Some(c) if c.arch.is_none() => "portable",
            Some(_) => "arch",
        };
        println!(
            "{}\t{:?}\t{code}\t{}\t{:?}\t{}",
            k.name(),
            k.dt(),
            k.best_here().unwrap_or("-"),
            standing(k, &isa),
            settled_why(k, &isa).unwrap_or("")
        );
    }
}
