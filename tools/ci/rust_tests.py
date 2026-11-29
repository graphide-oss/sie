"""Run functional Rust tests with mandatory local JetStream coverage."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for_jetstream(url: str, process: subprocess.Popen, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("NATS exited before JetStream became ready")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if "streams" in json.load(response):
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError("Mandatory JetStream broker did not become ready")


def _clean_env(
    base_env: dict[str, str], *, nats_port: int | None = None, target_dir: str | None = None
) -> dict[str, str]:
    env = {**base_env, "SIE_RUN_NATS_PUBLISHER_TEST": "1"}
    if nats_port is not None:
        env["NATS_URL"] = f"nats://127.0.0.1:{nats_port}"
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = target_dir
    for key in tuple(env):
        if "BENCHMARK" in key:
            env.pop(key)
    return env


def _run_with_nats(label: str, args: list[str], logs: Path, *, target_dir: str | None = None) -> None:
    port, monitor = free_port(), free_port()
    with (
        tempfile.TemporaryDirectory(prefix=f"sie-ci-nats-{label}-") as storage,
        (logs / f"nats-{label}.log").open("w") as log,
    ):
        process = subprocess.Popen(
            ["nats-server", "-js", "-a", "127.0.0.1", "-p", str(port), "-m", str(monitor), "-sd", storage],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_jetstream(f"http://127.0.0.1:{monitor}/jsz", process)
            env = _clean_env(os.environ, nats_port=port, target_dir=target_dir)
            subprocess.run(["cargo", *args], env=env, check=True, timeout=2700)
            wait_for_jetstream(f"http://127.0.0.1:{monitor}/jsz", process)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def _run_parallel(logs: Path) -> None:
    cloud_target = str((Path.cwd() / "target-cloud").resolve())
    compile_env = _clean_env(os.environ)
    cloud_env = _clean_env(os.environ, target_dir=cloud_target)
    compile_jobs: list[tuple[list[str], dict[str, str]]] = [
        (["cargo", "test", "--locked", "--workspace", "--no-run"], compile_env),
        (
            ["cargo", "test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage", "--no-run"],
            cloud_env,
        ),
        (
            ["cargo", "test", "--locked", "--manifest-path", "packages/sie_server_rust/Cargo.toml", "--no-run"],
            compile_env,
        ),
    ]
    with ThreadPoolExecutor(max_workers=len(compile_jobs)) as pool:
        compile_futures = [
            pool.submit(subprocess.run, cmd, env=env, check=True, timeout=2700) for cmd, env in compile_jobs
        ]
        for fut in compile_futures:
            fut.result()

    sidecar_tests = sorted(p.stem for p in Path("packages/sie_server_sidecar/tests").glob("*.rs"))
    sidecar_rest = [t for t in sidecar_tests if t not in {"integration_smoke", "nats_auth"}]
    sidecar_rest_args = [arg for t in sidecar_rest for arg in ("--test", t)]
    gateway_tests = sorted(p.stem for p in Path("packages/sie_gateway/tests").glob("*.rs"))
    gateway_rest = [t for t in gateway_tests if t != "nats_auth"]
    gateway_rest_args = [arg for t in gateway_rest for arg in ("--test", t)]

    test_jobs: list[tuple[str, list[str], str | None]] = [
        ("audio-prep", ["test", "--locked", "-p", "sie-audio-prep"], None),
        ("telemetry", ["test", "--locked", "-p", "sie-telemetry"], None),
        ("gateway-unit", ["test", "--locked", "-p", "sie-gateway", "--lib", "--bins", *gateway_rest_args], None),
        ("gateway-doc", ["test", "--locked", "-p", "sie-gateway", "--doc"], None),
        ("gateway-nats-auth", ["test", "--locked", "-p", "sie-gateway", "--test", "nats_auth"], None),
        (
            "sidecar-unit",
            ["test", "--locked", "-p", "sie-server-sidecar", "--lib", "--bins", *sidecar_rest_args],
            None,
        ),
        ("sidecar-doc", ["test", "--locked", "-p", "sie-server-sidecar", "--doc"], None),
        ("sidecar-smoke", ["test", "--locked", "-p", "sie-server-sidecar", "--test", "integration_smoke"], None),
        ("sidecar-nats-auth", ["test", "--locked", "-p", "sie-server-sidecar", "--test", "nats_auth"], None),
        (
            "sidecar-cloud-unit",
            [
                "test",
                "--locked",
                "-p",
                "sie-server-sidecar",
                "--features",
                "cloud-storage",
                "--lib",
                "--bins",
                *sidecar_rest_args,
            ],
            cloud_target,
        ),
        (
            "sidecar-cloud-doc",
            ["test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage", "--doc"],
            cloud_target,
        ),
        (
            "sidecar-cloud-smoke",
            [
                "test",
                "--locked",
                "-p",
                "sie-server-sidecar",
                "--features",
                "cloud-storage",
                "--test",
                "integration_smoke",
            ],
            cloud_target,
        ),
        (
            "sidecar-cloud-nats-auth",
            ["test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage", "--test", "nats_auth"],
            cloud_target,
        ),
        ("server-rust", ["test", "--locked", "--manifest-path", "packages/sie_server_rust/Cargo.toml"], None),
    ]
    with ThreadPoolExecutor(max_workers=len(test_jobs)) as pool:
        test_futures = [
            pool.submit(_run_with_nats, label, args, logs, target_dir=target_dir)
            for label, args, target_dir in test_jobs
        ]
        for fut in test_futures:
            fut.result()


def main() -> None:
    if shutil.which("nats-server") is None:
        raise RuntimeError("nats-server is required; run mise install")
    if shutil.which("mise") is None:
        raise RuntimeError("mise is required by the sidecar integration harness")
    logs = Path(".cache/ci-logs")
    logs.mkdir(parents=True, exist_ok=True)
    if os.environ.get("SIE_RUST_TESTS_PARALLEL") == "1":
        _run_parallel(logs)
        return
    port, monitor = free_port(), free_port()
    with tempfile.TemporaryDirectory(prefix="sie-ci-nats-") as storage, (logs / "nats.log").open("w") as log:
        process = subprocess.Popen(
            ["nats-server", "-js", "-a", "127.0.0.1", "-p", str(port), "-m", str(monitor), "-sd", storage],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_jetstream(f"http://127.0.0.1:{monitor}/jsz", process)
            env = {**os.environ, "NATS_URL": f"nats://127.0.0.1:{port}", "SIE_RUN_NATS_PUBLISHER_TEST": "1"}
            for key in tuple(env):
                if "BENCHMARK" in key:
                    env.pop(key)
            for args in (
                ["test", "--locked", "--workspace"],
                ["test", "--locked", "-p", "sie-server-sidecar", "--features", "cloud-storage"],
                ["test", "--locked", "--manifest-path", "packages/sie_server_rust/Cargo.toml"],
            ):
                subprocess.run(["cargo", *args], env=env, check=True, timeout=2700)
                wait_for_jetstream(f"http://127.0.0.1:{monitor}/jsz", process)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
