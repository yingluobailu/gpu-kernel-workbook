"""Compile and run reference kernels or learner submissions against the same cases."""

import argparse
from contextlib import ExitStack
import importlib.util
from math import prod
import os
from pathlib import Path
import sys

import numpy as np

from workbook.cuda import Device, GpuError, Int, Nvrtc, Ptr
from workbook.practice import command_line, start
from workbook.problems import DEFAULT_SEED, HISTOGRAM_BINS, PROBLEMS, ROOT, compaction_counts, partial_histogram


TRITON_TYPES = {np.dtype("float32"): "*fp32", np.dtype("int32"): "*i32"}


class Kernel:
    def launch(self, grid, pointers, dims, constants, arrays, *, entry="solve"):
        with ExitStack() as resources:
            launch = self.prepare(resources, grid, pointers, dims, constants, arrays, entry=entry)
            self.device.launch(*launch)


class CudaKernel(Kernel):
    def __init__(self, device, problem, path):
        self.device = device
        self.block = problem.cuda_block
        self.module = device.load(Nvrtc(device.capability).compile(path))
        self.functions = {}

    def prepare(self, resources, grid, pointers, dims, constants, arrays, *, entry="solve"):
        if entry not in self.functions:
            self.functions[entry] = self.device.function(self.module, entry)
        return self.functions[entry], grid, self.block, 0, [*pointers, *map(Int, dims)]


class TritonKernel(Kernel):
    def __init__(self, device, problem, path):
        try:
            import triton
            from triton.backends.compiler import GPUTarget
            from triton.compiler import ASTSource
        except ImportError as error:
            raise GpuError("Install the Triton dependencies from requirements-triton.txt.") from error
        if triton.__version__.split(".")[:2] != ["3", "3"]:
            raise GpuError("The offline launcher uses the Triton 3.3 compiler ABI. Install requirements-triton.txt.")
        if device.capability < 80:
            raise GpuError("The Triton track requires an NVIDIA GPU with compute capability 8.0 or newer.")
        os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".triton-cache"))
        spec = importlib.util.spec_from_file_location(f"submission_{problem.key}", path)
        if spec is None or spec.loader is None:
            raise GpuError("The Triton submission must be a Python source file.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.submission = module
        self.compile = triton.compile
        self.source = ASTSource
        self.target = GPUTarget("cuda", device.capability, 32)
        self.device = device
        self.warps = problem.triton_warps
        self.binaries = {}

    def prepare(self, resources, grid, pointers, dims, constants, arrays, *, entry="solve"):
        types = tuple(TRITON_TYPES[array.dtype] for array in arrays) + ("i32",) * len(dims)
        key = entry, types, tuple(constants.items())
        if key not in self.binaries:
            kernel = getattr(self.submission, entry)
            parameters = (*types, *("constexpr",) * len(constants))
            if len(parameters) != len(kernel.arg_names):
                raise GpuError(f"Triton {entry}() does not match the problem signature.")
            signature = dict(zip(kernel.arg_names, parameters))
            source = self.source(kernel, signature, constexprs=constants)
            try:
                binary = self.compile(source, target=self.target, options={"num_warps": self.warps})
            except Exception as error:
                raise GpuError(f"Triton compilation failed: {error}") from error
            module = self.device.load(binary.asm["cubin"])
            function = self.device.function(module, binary.name)
            self.binaries[key] = function, binary.metadata
        function, metadata = self.binaries[key]
        memory = Ptr(0)
        if metadata.global_scratch_size:
            count = metadata.global_scratch_size * prod(grid)
            memory = resources.enter_context(self.device.buffer(np.empty(count, dtype=np.uint8)))
            resources.callback(self.device.synchronize)
        # The NVIDIA Triton 3.3 launcher appends an optional global-scratch pointer.
        return function, grid, (metadata.num_warps * 32, 1, 1), metadata.shared, [*pointers, *map(Int, dims), memory]


def run_case(device, kernel, problem, case):
    if problem.key == "07":
        return (run_sum(device, kernel, problem, case.inputs[0]),)
    if problem.key == "09":
        return (run_histogram(device, kernel, problem, case.inputs[0]),)
    if problem.key == "13":
        return run_compaction(device, kernel, problem, case.inputs[0])
    outputs = tuple(np.empty_like(array) for array in case.expected)
    grid, constants = problem.launch_config(case.dims)
    if not prod(grid):
        return outputs
    all_arrays = case.inputs + outputs
    with ExitStack() as resources:
        pointers = [
            resources.enter_context(device.buffer(array, upload=index < len(case.inputs)))
            for index, array in enumerate(all_arrays)
        ]
        kernel.launch(grid, pointers, case.dims, constants, all_arrays)
        device.synchronize()
        for output, pointer in zip(outputs, pointers[len(case.inputs):]):
            device.read(pointer, output)
    return outputs


def run_sum(device, kernel, problem, source):
    if not source.size:
        return np.zeros(1, dtype=np.float32)
    with ExitStack() as resources:
        previous = resources.enter_context(device.buffer(source, upload=True))
        reference = source
        while True:
            dims = (source.size,)
            grid, constants = problem.launch_config(dims)
            output = np.empty(grid[0], dtype=np.float32)
            current = resources.enter_context(device.buffer(output))
            kernel.launch(grid, [previous, current], dims, constants, (source, output))
            device.synchronize()
            device.read(current, output)
            # Check the per-block contract. A correct final sum can hide misplaced partials.
            reference = np.add.reduceat(reference.astype(np.float64), np.arange(0, source.size, 512)).astype(np.float32)
            np.testing.assert_allclose(output, reference, atol=1e-4, rtol=1e-6)
            if output.size == 1:
                return output
            previous, source = current, output


def run_histogram(device, kernel, problem, labels):
    if not labels.size:
        return np.zeros(HISTOGRAM_BINS, dtype=np.int32)
    grid, constants = problem.launch_config((labels.size,))
    tiles = grid[0]
    partials = np.empty((HISTOGRAM_BINS, tiles), dtype=np.int32)
    histogram = np.empty(HISTOGRAM_BINS, dtype=np.int32)
    with (
        device.buffer(labels, upload=True) as source,
        device.buffer(partials) as intermediate,
        device.buffer(histogram) as output,
    ):
        kernel.launch(grid, [source, intermediate], (labels.size, tiles), constants, (labels, partials))
        kernel.launch((HISTOGRAM_BINS, 1, 1), [intermediate, output], (tiles,),
                      {"TILE_COUNT": 1 << (tiles - 1).bit_length()}, (partials, histogram), entry="merge")
        device.synchronize()
        device.read(intermediate, partials)
        device.read(output, histogram)
    np.testing.assert_array_equal(partials, partial_histogram(labels), err_msg="Incorrect per-tile histogram")
    return histogram


def run_compaction(device, kernel, problem, source):
    values = np.empty_like(source)
    indices = np.empty_like(source)
    total = np.zeros(1, dtype=np.int32)
    if not source.size:
        return values, indices, total

    grid, constants = problem.launch_config((source.size,))
    tiles = grid[0]
    counts = np.empty(tiles, dtype=np.int32)
    offsets = np.empty_like(counts)
    arrays = (source, counts, offsets, total, values, indices)
    with ExitStack() as resources:
        data, d_counts, d_offsets, d_total, d_values, d_indices = [
            resources.enter_context(device.buffer(array, upload=index == 0))
            for index, array in enumerate(arrays)
        ]
        kernel.launch(grid, [data, d_counts], (source.size,), constants, (source, counts))
        kernel.launch((1, 1, 1), [d_counts, d_offsets, d_total], (tiles,),
                      {"TILE_COUNT": 1 << (tiles - 1).bit_length()}, (counts, offsets, total), entry="scan")
        device.synchronize()
        device.read(d_counts, counts)
        device.read(d_offsets, offsets)
        device.read(d_total, total)
        expected_counts = compaction_counts(source)
        expected_offsets = np.cumsum(expected_counts, dtype=np.int32) - expected_counts
        np.testing.assert_array_equal(counts, expected_counts, err_msg="Incorrect compaction tile counts")
        np.testing.assert_array_equal(offsets, expected_offsets, err_msg="Incorrect compaction offsets")
        np.testing.assert_array_equal(total, [expected_counts.sum()], err_msg="Incorrect compaction total")

        # Validate the plan before allowing it to determine output addresses.
        kernel.launch(grid, [data, d_offsets, d_total, d_values, d_indices], (source.size,), constants,
                      (source, offsets, total, values, indices), entry="scatter")
        device.synchronize()
        device.read(d_values, values)
        device.read(d_indices, indices)
    return values, indices, total


def compare(problem, case, actual):
    if len(actual) != len(case.expected):
        raise AssertionError(f"Expected {len(case.expected)} outputs, got {len(actual)}.")
    for output_index, (result, expected) in enumerate(zip(actual, case.expected)):
        if result.shape != expected.shape or result.dtype != expected.dtype:
            raise AssertionError(f"Expected output {expected.shape} {expected.dtype}, got {result.shape} {result.dtype}.")
        if problem.key in {"08", "10", "23"}:
            # Masked outputs are part of the exact contract, not a tolerance test.
            lengths = case.inputs[-1]
            inactive = np.arange(result.shape[1])[None, :] >= lengths[:, None]
            np.testing.assert_array_equal(result[inactive], 0)
            np.testing.assert_allclose(result, expected, atol=1e-6, rtol=4e-5)
        elif problem.key == "16":
            np.testing.assert_array_equal(result[case.inputs[-1] == 0], 0)
            np.testing.assert_allclose(result, expected, atol=3e-5, rtol=1e-4)
        elif problem.key == "07":
            np.testing.assert_allclose(result, expected, atol=1e-4, rtol=1e-6)
        elif problem.key == "30":
            np.testing.assert_allclose(result, expected, atol=5e-5, rtol=2e-5)
        elif problem.key == "31" and output_index == 0:
            np.testing.assert_array_equal(result[case.expected[1] == 0], 0)
            np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-6)
        else:
            np.testing.assert_array_equal(result, expected)


def check(device, problems, backends, submission=None, *, seed=DEFAULT_SEED, case_number=None):
    total = failures = 0
    print(f"GPU: {device.name} (sm_{device.capability})", flush=True)
    for problem in problems:
        for backend in backends:
            filename, compiler = (
                ("cuda.cu", CudaKernel) if backend == "cuda" else ("triton_answer.py", TritonKernel)
            )
            kernel = compiler(device, problem, submission or problem.path / filename)
            count = errors = 0
            numbers = (case_number,) if case_number is not None else range(1, len(problem.shapes) + 1)
            for number in numbers:
                case = problem.case(number, seed)
                count += 1
                try:
                    compare(problem, case, run_case(device, kernel, problem, case))
                except AssertionError as error:
                    errors += 1
                    replay = ["python", "-m", "workbook.judge", "check", problem.key, "--backend", backend,
                              "--case", str(number), "--seed", str(seed), "--device", str(device.ordinal)]
                    if submission:
                        replay.extend(["--submission", str(submission)])
                    print(f"FAIL {problem.key} {backend} case {number} [{case.label}]\n{error}", file=sys.stderr)
                    print("Replay:", command_line(replay), file=sys.stderr)
            total += count
            failures += errors
            print(f"{problem.key} {backend:<6} {count - errors:2}/{count:<2}  {problem.title}", flush=True)
    print(f"{total - failures}/{total} GPU checks passed.")
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show all exercises")
    setup = commands.add_parser("start", help="create a starter file with all required entry points")
    setup.add_argument("problem", choices=PROBLEMS)
    setup.add_argument("--backend", choices=("cuda", "triton"), required=True)
    setup.add_argument("--dir", type=Path, default=Path("submissions"))
    cases = commands.add_parser("cases", help="list numbered cases and their dimensions")
    cases.add_argument("problem", choices=PROBLEMS)
    test = commands.add_parser("check", help="run cases on a real GPU")
    test.add_argument("problem", choices=("all", *PROBLEMS))
    test.add_argument("--backend", choices=("cuda", "triton", "both"), default="both")
    test.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    test.add_argument("--submission", type=Path, help="a trusted CUDA or Triton source file")
    test.add_argument("--case", type=int, help="run one numbered case for a single exercise")
    test.add_argument("--seed", type=int, default=DEFAULT_SEED, help="base seed for test data (default 343)")
    args = parser.parse_args()
    if args.command == "list":
        for problem in PROBLEMS.values():
            print(f"{problem.key}  {problem.title} ({len(problem.shapes)} cases)")
        return 0
    if args.command == "cases":
        for number, dims in enumerate(PROBLEMS[args.problem].shapes, 1):
            print(f"{number:2}  " + " x ".join(map(str, dims)))
        return 0
    if args.command == "start":
        problem = PROBLEMS[args.problem]
        try:
            path = start(problem, args.backend, args.dir)
        except FileExistsError:
            parser.error("Starter already exists. Continue editing it or choose a different --dir.")
        except OSError as error:
            parser.error(str(error))
        print(f"Exercise: {problem.path / 'README.md'}\nStarter: {path}")
        print(command_line(["python", "-m", "workbook.judge", "check", problem.key,
                            "--backend", args.backend, "--submission", str(path)]))
        return 0
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.case is not None and (args.problem == "all" or not 1 <= args.case <= len(PROBLEMS[args.problem].shapes)):
        parser.error("--case needs one exercise and a number shown by the cases command.")
    if args.submission and (args.problem == "all" or args.backend == "both"):
        parser.error("--submission needs one problem and either --backend cuda or --backend triton.")
    problems = list(PROBLEMS.values()) if args.problem == "all" else [PROBLEMS[args.problem]]
    backends = ("cuda", "triton") if args.backend == "both" else (args.backend,)
    try:
        with Device(args.device) as device:
            return check(device, problems, backends, args.submission, seed=args.seed, case_number=args.case)
    except (GpuError, OSError, AttributeError) as error:
        print(f"GPU judge: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
