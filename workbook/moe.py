"""Run exercises 26–28 as one capacity-limited mixture-of-experts layer."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from math import prod

import numpy as np

from workbook.cuda import Device, GpuError
from workbook.experts import assign_routes, combine_slots, expert_values, small_values
from workbook.judge import CudaKernel, TritonKernel
from workbook.problems import PROBLEMS
from workbook.timing import timed_graph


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


def make_inputs(layout):
    rng = np.random.default_rng(343)
    if layout == "demo":
        tokens, experts, k, width = 65, 5, 19, 33
        ids = rng.integers(0, experts, (tokens, 2), dtype=np.int32)
        ids[::2, 0] = 0
    else:
        tokens, experts, k, width = 256, 8, 32, 64
        order = np.arange(tokens, dtype=np.int32)
        ids = np.column_stack((order % experts, (order + 1) % experts))
        if layout == "hot":
            ids[:, 0] = 0
        elif layout != "balanced":
            raise ValueError(f"Unknown layout {layout}")
    x = small_values(rng, (tokens, k))
    weights = small_values(rng, (experts, k, width))
    bias = small_values(rng, (experts, width))
    gates = rng.integers(1, 8, ids.shape).astype(np.float32) / 8
    residual = small_values(rng, (tokens, width))
    return dict(ids=ids, gates=gates, x=x, weights=weights, bias=bias, residual=residual)


@dataclass
class LayerCase:
    inputs: dict
    expected: dict
    stages: tuple


def layer_case(inputs, capacity):
    tokens, k = inputs["x"].shape
    experts, width = inputs["bias"].shape
    dims = tokens, experts, capacity
    slots, owners = assign_routes(inputs["ids"], experts, capacity)
    bank = expert_values(owners, inputs["x"], inputs["weights"], inputs["bias"])
    out = direct_reference(**inputs, capacity=capacity)
    combined = combine_slots(slots, inputs["gates"], bank.reshape(experts * capacity, width), inputs["residual"])
    np.testing.assert_array_equal(combined, out)
    expected = dict(slots=slots, owners=owners, bank=bank, out=out)
    stages = (
        ("26", dims, ("ids", "slots", "owners")),
        ("27", (*dims, k, width), ("owners", "x", "weights", "bias", "bank")),
        ("28", (*dims, width), ("slots", "gates", "bank", "residual", "out")),
    )
    return LayerCase(inputs, expected, stages)


def run_layer(device, kernels, case, samples):
    outputs = {name: np.empty_like(expected) for name, expected in case.expected.items()}
    arrays = {**case.inputs, **outputs}
    with ExitStack() as resources:
        buffers = {name: resources.enter_context(device.buffer(array, upload=name in case.inputs))
                   for name, array in arrays.items()}
        launches = []
        for key, dims, names in case.stages:
            grid, constants = PROBLEMS[key].launch_config(dims)
            if prod(grid):
                launches.append(kernels[key].prepare(resources, grid, [buffers[n] for n in names],
                                                     dims, constants, [arrays[n] for n in names]))

        def verify():
            for name, actual in outputs.items():
                device.read(buffers[name], actual)
                np.testing.assert_array_equal(actual, case.expected[name], err_msg=name)

        # Exercise the regular launch path before capturing a benchmark replay.
        for launch in launches:
            device.launch(*launch)
        device.synchronize()
        verify()
        if not samples:
            return None
        # Device buffers and Triton scratch space outlive the captured graph.
        with timed_graph(device, *launches) as replay:
            for _ in range(5):
                replay()
            times = [replay() for _ in range(samples)]
            verify()
        if min(times) <= 0 or not np.isfinite(times).all():
            raise GpuError("Invalid GPU event timestamps")
        return np.percentile(times, [10, 50, 90])


def run(backend, device, sweep, samples):
    kernels = {}
    if device is not None:
        compiler, filename = ((CudaKernel, "cuda.cu") if backend == "cuda" else (TritonKernel, "triton_answer.py"))
        for key in ("26", "27", "28"):
            problem = PROBLEMS[key]
            kernels[key] = compiler(device, problem, problem.path / filename)
    for layout in (("balanced", "hot") if sweep else ("demo",)):
        inputs = make_inputs(layout)
        for capacity in ((32, 64, 128) if sweep else (23,)):
            case = layer_case(inputs, capacity)
            times = run_layer(device, kernels, case, samples if sweep else 0) if device is not None else None
            slots = case.expected["slots"]
            accepted = np.count_nonzero(slots >= 0)
            total_slots = case.expected["owners"].size
            line = (f"{backend:6} {layout:8} cap={capacity:<3} accepted={accepted}/{slots.size} "
                    f"dropped={slots.size - accepted} unused={total_slots - accepted}")
            if times is not None:
                line += f"  p10/median/p90={times[0]:.2f}/{times[1]:.2f}/{times[2]:.2f} us"
            print(line + "  verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "triton", "both", "cpu"), default="both")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--sweep", action="store_true", help="compare balanced and hot routing at three capacities")
    parser.add_argument("--samples", type=int, default=25, help="timed graph replays per GPU sweep case")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if args.backend == "cpu":
        run("cpu", None, args.sweep, args.samples)
        return
    with Device(args.device) as device:
        print(device.name)
        for backend in (("cuda", "triton") if args.backend == "both" else (args.backend,)):
            run(backend, device, args.sweep, args.samples)


if __name__ == "__main__":
    main()
