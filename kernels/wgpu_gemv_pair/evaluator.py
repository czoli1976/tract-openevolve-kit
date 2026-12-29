"""OpenEvolve fitness: speedup over the kernel tract ships. See adapter/tract_adapter.py."""
from tract_adapter import evaluate_kernel


def evaluate(program_path):
    return evaluate_kernel(__file__, program_path)
