"""Own local server process groups and leave user-provided endpoints untouched."""

import os
import shutil
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen


def _available_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


@contextmanager
def _server(command, port, env, log, *, http, timeout):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        proc = subprocess.Popen(
            command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    if http:
                        with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                            pass
                    else:
                        with socket.create_connection(("127.0.0.1", port), timeout=1):
                            pass
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"Service failed to start. Check {log}")
            yield
        finally:
            _stop_group(proc)


def add_model_options(parser):
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--model", help="Checkpoint directory or model ID to serve locally")
    backend.add_argument("--base-url", help="Existing vLLM URL including /v1")
    parser.add_argument("--model-name", default="groundingvln", help="Model alias served by vLLM")
    parser.add_argument("--vllm", default="vllm", help="Executable in the inference environment")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=0)
    return backend


@contextmanager
def model_server(args):
    if args.base_url:
        yield args.base_url.rstrip("/")
        return
    exe = shutil.which(args.vllm)
    if not exe:
        raise FileNotFoundError("Install vLLM or use --vllm /path/to/bin/vllm")
    exe = Path(exe).absolute()
    port = _available_port()
    env = os.environ.copy()
    env["PATH"] = str(exe.parent) + os.pathsep + env["PATH"]
    env["LD_LIBRARY_PATH"] = (
        str(exe.parent.parent / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    )
    env.pop("PYTHONPATH", None)
    command = [
        str(exe),
        "serve",
        args.model,
        "--served-model-name",
        args.model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "18432",
        "--max-num-seqs",
        "16",
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--mm-processor-cache-gb",
        "2",
        "--limit-mm-per-prompt",
        '{"image":8}',
        "--enable-prefix-caching",
    ]
    log = args.output / "vllm.log"
    print(f"Starting vLLM on port {port}. Logs in {log}", flush=True)
    with _server(command, port, env, log, http=True, timeout=600):
        yield f"http://127.0.0.1:{port}/v1"


@contextmanager
def odometry_server(args):
    if args.executor == "spf":
        yield None
        return
    if args.rtabmap_endpoint:
        yield args.rtabmap_endpoint
        return
    port = _available_port()
    env = os.environ.copy()
    if args.rtabmap_lib:
        env["LD_LIBRARY_PATH"] = args.rtabmap_lib
    command = [
        args.rtabmap_bin,
        "--bind",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-sessions",
        str(max(4, args.workers * 2)),
    ]
    log = args.output / "rtabmap.log"
    print(f"Starting RTAB-Map on port {port}. Logs in {log}", flush=True)
    with _server(command, port, env, log, http=False, timeout=45):
        yield f"127.0.0.1:{port}"
