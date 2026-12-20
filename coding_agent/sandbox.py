"""Runs untrusted, model-written code away from this machine's files and network."""
import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass

TIMEOUT_SECONDS = 30
MAX_OUTPUT_BYTES = 100_000
DOCKER_IMAGE = "python:3.12-slim"


class SandboxError(Exception):
    """The sandbox itself failed, as opposed to the code running in it."""


@dataclass
class Result:
    stdout: str
    stderr: str
    exit_code: int | None  # None when the code was stopped for running too long

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def timed_out(self) -> bool:
        return self.exit_code is None

    def summary(self) -> str:
        status = f"stopped after {TIMEOUT_SECONDS} seconds" if self.timed_out else f"exit code {self.exit_code}"
        return f"[{status}]\n[stdout]\n{self.stdout}\n[stderr]\n{self.stderr}".strip()


class DockerSandbox:
    name = "Docker (local)"

    def __init__(self, timeout: float = TIMEOUT_SECONDS):
        self.timeout = timeout

    @staticmethod
    def available() -> bool:
        if not shutil.which("docker"):
            return False
        try:
            return subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def run(self, code: str) -> Result:
        self._ensure_image()
        name = f"coding-agent-{uuid.uuid4().hex[:12]}"
        process = subprocess.Popen(
            ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--memory", "256m",
             "--memory-swap", "256m", "--cpus", "1", "--pids-limit", "64", "--read-only", "--tmpfs", "/tmp:size=32m",
             "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
             DOCKER_IMAGE, "python", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        out, err = bytearray(), bytearray()
        readers = [threading.Thread(target=_drain, args=(stream, buffer), daemon=True)
                   for stream, buffer in ((process.stdout, out), (process.stderr, err))]
        for reader in readers:
            reader.start()
        exit_code = None
        try:
            try:
                process.stdin.write(code.encode())
                process.stdin.close()
            except BrokenPipeError:
                pass  # the container failed to start; its exit code says so below
            exit_code = process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            pass
        finally:
            if process.poll() is None:
                subprocess.run(["docker", "kill", name], capture_output=True)
                process.kill()
                process.wait()
        for reader in readers:
            reader.join(timeout=5)
        if exit_code == 125:
            raise SandboxError("Docker could not start the container: " + err.decode(errors="replace").strip())
        return Result(out.decode(errors="replace"), err.decode(errors="replace"), exit_code)

    @staticmethod
    def _ensure_image() -> None:
        if subprocess.run(["docker", "image", "inspect", DOCKER_IMAGE], capture_output=True).returncode == 0:
            return
        pull = subprocess.run(["docker", "pull", DOCKER_IMAGE], capture_output=True, text=True)
        if pull.returncode:
            raise SandboxError("Docker could not download the Python image. Is Docker running and online?")


def _drain(stream, buffer: bytearray) -> None:
    """Read everything so the process never blocks, but keep only the first part."""
    while chunk := stream.read1(65536):
        buffer.extend(chunk[: max(0, MAX_OUTPUT_BYTES - len(buffer))])


class E2BSandbox:
    name = "E2B (cloud)"

    def __init__(self, api_key: str, timeout: float = TIMEOUT_SECONDS):
        self.api_key, self.timeout = api_key, timeout

    def run(self, code: str) -> Result:
        from e2b import TimeoutException
        from e2b_code_interpreter import Sandbox

        sandbox = None
        try:
            # The sandbox outlives the code's time limit, so output can still be read after a timeout.
            sandbox = Sandbox.create(api_key=self.api_key, timeout=int(self.timeout) + 60, allow_internet_access=False)
            sandbox.files.write("/tmp/main.py", code)
            try:
                done = sandbox.commands.run(
                    "python /tmp/main.py >/tmp/out 2>/tmp/err </dev/null; echo $?", timeout=self.timeout)
                exit_code = int(done.stdout.strip())
            except TimeoutException:
                exit_code = None
            out, err = (sandbox.commands.run(f"head -c {MAX_OUTPUT_BYTES} {f}").stdout for f in ("/tmp/out", "/tmp/err"))
            return Result(out, err, exit_code)
        except Exception as e:
            raise SandboxError(f"E2B failed ({type(e).__name__}). Check your E2B API key and credit.") from e
        finally:
            if sandbox:
                try:
                    sandbox.kill()
                except Exception:
                    pass  # it expires on its own shortly after


def traced_run(run, sandbox, code: str, step: str = "Run code") -> Result:
    """Run code in the sandbox and record it as a traced step."""
    with run.span(step, "sandbox", sandbox.name) as span:
        span.input = code
        result = sandbox.run(code)
        span.output = result.summary()
        if not result.ok:
            span.status = "failed"
        return result
