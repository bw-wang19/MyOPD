"""Evaluation callback for the published C-MOPD math, code, and IF benchmarks."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import errno
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import sysconfig


ROOT = Path(__file__).resolve().parent
CODE_BENCHMARKS = {
    "drproduck/livecodebench-v6",
    "livecodebench",
    "livecodebench/code_generation_lite",
    "openai/openai_humaneval",
    "google-research-datasets/mbpp",
}


def judge_directory() -> Path:
    work = Path(os.environ.get("KL_FREE_WORK_DIR", ROOT / "work"))
    return Path(os.environ.get("CMOPD_JUDGE_DIR", work / "cmopd-judge")).expanduser().resolve()


class _SeccompComparison(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("value", ctypes.c_uint64),
        ("mask_value", ctypes.c_uint64),
    ]


@lru_cache(maxsize=1)
def _seccomp_filter() -> bytes:
    """Block network sockets and further namespace creation inside Bubblewrap."""
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.restype = None
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32,
        ctypes.POINTER(_SeccompComparison),
    ]
    seccomp.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]

    allow = 0x7FFF0000
    errno_action = 0x00050000
    cmp_ne = 1
    cmp_masked_eq = 7
    clone_newuser = 0x10000000
    context = seccomp.seccomp_init(allow)
    if not context:
        raise RuntimeError("Could not initialize the code judge seccomp filter")

    def deny(name, error=errno.EPERM, comparison=None):
        syscall = seccomp.seccomp_syscall_resolve_name(name.encode())
        if syscall < 0 or seccomp.seccomp_rule_add_array(
            context, errno_action | error, syscall, int(comparison is not None), comparison
        ) != 0:
            raise RuntimeError(f"Could not restrict syscall {name} for the code judge")

    try:
        for name in ("unshare", "setns", "mount", "umount2", "pivot_root", "ptrace",
                     "process_vm_readv", "process_vm_writev", "bpf", "perf_event_open",
                     "io_uring_setup"):
            deny(name)
        # glibc uses clone when clone3 is unavailable. Fork/threads and local
        # Unix sockets are needed by the upstream grading subprocesses.
        deny("clone3", errno.ENOSYS)
        deny("clone", comparison=_SeccompComparison(0, cmp_masked_eq, clone_newuser, clone_newuser))
        for name in ("socket", "socketpair"):
            deny(name, comparison=_SeccompComparison(0, cmp_ne, socket.AF_UNIX, 0))
        with tempfile.TemporaryFile() as binary_filter:
            if seccomp.seccomp_export_bpf(context, binary_filter.fileno()) != 0:
                raise RuntimeError("Could not export the code judge seccomp filter")
            binary_filter.seek(0)
            return binary_filter.read()
    finally:
        seccomp.seccomp_release(context)


@lru_cache(maxsize=1)
def _sandbox_mounts() -> tuple[str, ...]:
    bwrap = os.environ.get("CMOPD_BWRAP") or shutil.which("bwrap") or str(
        judge_directory() / "bubblewrap/usr/bin/bwrap"
    )
    if not os.access(bwrap, os.X_OK):
        raise RuntimeError("Bubblewrap is required for code scoring. Run setup_cmopd_judges.sh.")
    python_base = Path(sys.base_prefix)
    site_packages = Path(sysconfig.get_path("purelib"))
    reward_dir = ROOT / "upstream/verl/verl/utils/reward_score"
    mounts = {
        Path("/lib/x86_64-linux-gnu"): "/lib/x86_64-linux-gnu",
        Path("/lib64/ld-linux-x86-64.so.2"): "/lib64/ld-linux-x86-64.so.2",
        python_base: "/python",
        Path(__file__).resolve(): "/judge/cmopd_eval_reward.py",
        reward_dir / "code_gen.py": "/judge/bench_reward/code_gen.py",
        reward_dir / "code_eval_v2": "/judge/bench_reward/code_eval_v2",
    }
    for package in ("numpy", "numpy.libs", "pandas", "pandas.libs", "dateutil", "pytz", "tzdata", "six.py"):
        host = site_packages / package
        if host.exists():
            mounts[host] = f"/site-packages/{package}"
    command = [
        bwrap, "--unshare-all", "--unshare-user", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        "--clearenv", "--dev", "/dev", "--dir", "/dev/shm", "--tmpfs", "/tmp",
        "--setenv", "HOME", "/tmp", "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PATH", "/python/bin", "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "PYTHONPATH", "/judge:/site-packages",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
    ]
    for host, target in mounts.items():
        command.extend(["--ro-bind", str(host), target])
    command.extend(["--remount-ro", "/", "--chdir", "/tmp"])
    return tuple(command)


def _sandbox_score(payload: dict) -> float:
    timeout = float(os.environ.get("CMOPD_JUDGE_TIMEOUT", "120"))
    if not 0 < timeout < float("inf"):
        raise ValueError("CMOPD_JUDGE_TIMEOUT must be finite and positive")
    with tempfile.TemporaryFile() as seccomp_file, tempfile.TemporaryFile() as stdout, \
            tempfile.TemporaryFile() as stderr:
        seccomp_file.write(_seccomp_filter())
        seccomp_file.seek(0)
        fd = seccomp_file.fileno()
        command = [
            *_sandbox_mounts(), "--seccomp", str(fd), "--",
            "/python/bin/python3", "/judge/cmopd_eval_reward.py", "--worker",
        ]
        try:
            result = subprocess.run(
                command, input=json.dumps(payload).encode("utf-8"),
                stdout=stdout, stderr=stderr, pass_fds=(fd,), timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            return 0.0
        stdout.seek(0)
        response = stdout.read().decode("utf-8", errors="replace").splitlines()
        if result.returncode or not response or response[-1] not in {"CMOPD_SCORE=0.0", "CMOPD_SCORE=1.0"}:
            stderr.seek(0)
            details = stderr.read(2000).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Sandbox code grader failed (exit {result.returncode}): {details}")
        return float(response[-1].split("=")[1])


@lru_cache(maxsize=1)
def _ifbench():
    directory = judge_directory()
    module_path = directory / "IFBench/evaluation_lib.py"
    if not module_path.is_file() or not (directory / "ifbench-deps").is_dir():
        raise RuntimeError("The official IFBench grader is missing. Run setup_cmopd_judges.sh.")
    os.environ.setdefault("NLTK_DATA", str(directory / "nltk_data"))
    sys.path[:0] = [str(directory / "IFBench"), str(directory / "ifbench-deps")]
    spec = importlib.util.spec_from_file_location("cmopd_official_ifbench_evaluation", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def score_ifbench(solution: str, ground_truth: str | dict, *, mode: str) -> float:
    if mode not in {"strict", "loose"}:
        raise ValueError("CMOPD_IFBENCH_MODE must be strict or loose")
    reference = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    benchmark = _ifbench()
    instructions = reference["instruction_id_list"]
    kwargs = [{k: v for k, v in (args or {}).items() if v is not None} for args in reference["kwargs"]]
    if not instructions or len(instructions) != len(kwargs):
        raise ValueError("IFBench needs matching nonempty instruction IDs and argument sets")
    example = benchmark.InputExample(
        key=int(reference["key"]), prompt=reference["prompt"],
        instruction_id_list=instructions, kwargs=kwargs,
    )
    evaluate = getattr(benchmark, f"test_instruction_following_{mode}")
    return float(evaluate(example, {example.prompt: solution}).follow_all_instructions)


def default_compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source in CODE_BENCHMARKS:
        return _sandbox_score({
            "data_source": data_source, "solution_str": solution_str,
            "ground_truth": ground_truth, "extra_info": extra_info,
        })
    if data_source == "ifbench":
        return score_ifbench(solution_str, ground_truth, mode=os.environ.get("CMOPD_IFBENCH_MODE", "loose"))

    from verl.utils.reward_score import MATH_DATA_SOURCES
    from verl.utils.reward_score import default_compute_score as score_math

    if data_source not in MATH_DATA_SOURCES:
        raise ValueError(f"Unsupported C-MOPD evaluation dataset: {data_source}")
    return score_math(data_source, solution_str, ground_truth, extra_info, **kwargs)


def batch_compute_score(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    workers = int(os.environ.get("CMOPD_CODE_WORKERS", "8"))
    if workers < 1:
        raise ValueError("CMOPD_CODE_WORKERS must be positive")
    scores = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for source, solution, target, extra in zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True):
            if source in CODE_BENCHMARKS:
                scores.append(executor.submit(default_compute_score, source, solution, target, extra, **kwargs))
            else:
                # The vendored math grader requires the main thread for signal timers.
                scores.append(default_compute_score(source, solution, target, extra, **kwargs))
        return [score.result() if isinstance(score, Future) else score for score in scores]


def _worker() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024**2, 8 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    from bench_reward.code_eval_v2 import _get_judge_ctx
    from bench_reward.code_gen import STDIN_SOURCES, compute_score

    payload = json.load(sys.stdin)
    if payload["data_source"] not in CODE_BENCHMARKS:
        raise ValueError("Only the released code evaluation benchmark sources are supported")
    if payload["data_source"] in STDIN_SOURCES:
        # The vendored Python guard disables os.putenv before loading a
        # solution. NumPy uses it on its first import, even for simple solutions.
        _get_judge_ctx().set_forkserver_preload(["numpy", "pandas", "bench_reward.code_eval_v2"])
    print(f"CMOPD_SCORE={compute_score(**payload)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("This module is loaded through EVAL_REWARD_PATH.")
    _worker()
