"""Run workbook exercises 26–28 as one verified, capacity-limited MoE layer."""

import argparse

import numpy as np

from workbook.cuda import Device
from workbook.experts import combine_slots, expert_values, route_case, small_values
from workbook.judge import CudaKernel, TritonKernel, compare, run_case
from workbook.problems import Case, PROBLEMS


def direct_reference(ids, gates, x, weights, bias, residual, capacity):
    """Evaluate routes in token order, independent of any generated slot addresses."""
    used = [0] * len(weights)
    result = residual.copy()
    for t, b in np.ndindex(ids.shape):
        e = ids[t, b]
        if used[e] < capacity:
            result[t] += gates[t, b] * np.maximum(x[t] @ weights[e] + bias[e], 0)
            used[e] += 1
    return result


def demo(device, backend):
    rng = np.random.default_rng(343)
    tokens, experts, capacity, k, width = 65, 5, 23, 19, 33
    dims = tokens, experts, capacity
    inputs, expected = route_case(rng, *dims)

    def stage(key, case):
        problem = PROBLEMS[key]
        compiler, filename = ((CudaKernel, "cuda.cu") if backend == "cuda" else (TritonKernel, "triton_answer.py"))
        kernel = compiler(device, problem, problem.path / filename)
        actual = run_case(device, kernel, problem, case)
        compare(problem, case, actual)
        return actual

    slots, owners = stage("26", Case(dims, inputs, expected))
    x = small_values(rng, (tokens, k))
    w = small_values(rng, (experts, k, width))
    bias = small_values(rng, (experts, width))
    bank, = stage("27", Case((*dims, k, width), (owners, x, w, bias), (expert_values(owners, x, w, bias),)))
    bank = bank.reshape(experts * capacity, width)
    gates = rng.integers(1, 8, slots.shape).astype(np.float32) / 8
    residual = small_values(rng, (tokens, width))
    result, = stage("28", Case((*dims, width), (slots, gates, bank, residual),
                               (combine_slots(slots, gates, bank, residual),)))
    np.testing.assert_array_equal(result, direct_reference(inputs[0], gates, x, w, bias, residual, capacity))
    print(f"{backend}: {np.count_nonzero(slots >= 0)}/{slots.size} routes accepted; {result.shape} output verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "triton", "both"), default="both")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    with Device(args.device) as device:
        for backend in (("cuda", "triton") if args.backend == "both" else (args.backend,)):
            demo(device, backend)


if __name__ == "__main__":
    main()
