"""Linux process ownership and bounded, loopback OpenAI protocol checks."""

import ctypes
import hashlib
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path

from .lab_config import ConfigError
from .lab_report import write_json

MAX_RESPONSE = 2 * 1024**2


def pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # Some conda Python builds omit the wrappers despite a capable Linux kernel.
    if platform.machine() not in ("x86_64", "aarch64"):
        raise ConfigError("pidfd fallback supports x86_64/aarch64 Linux only")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def pidfd_signal(fd, sig):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(fd, sig)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(
        ctypes.c_long(424),
        ctypes.c_int(fd),
        ctypes.c_int(sig),
        ctypes.c_void_p(),
        ctypes.c_uint(0),
    )
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def process_identity(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        fields = raw[raw.rindex(")") + 2 :].split()
        if fields[0] in ("Z", "X"):
            return None
        return {
            "start_ticks": fields[19],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        }
    except (FileNotFoundError, ProcessLookupError):
        return None


def request(host, port, path, payload=None, *, timeout=5, stream=False, max_response_bytes=MAX_RESPONSE):
    if host != "127.0.0.1":
        raise ConfigError("service controller currently requires loopback 127.0.0.1")
    if type(max_response_bytes) is not int or not 0 < max_response_bytes <= 64 * 1024**2:
        raise ValueError("invalid service response limit")
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        f"http://{host}:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    # A proxy must never turn a local readiness probe into an external request.
    deadline = time.monotonic() + timeout
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=timeout
        ) as response:
            if stream and response.headers.get_content_type() != "text/event-stream":
                raise ValueError("expected text/event-stream")
            chunks, size = [], 0
            while size <= max_response_bytes:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("HTTP response deadline exceeded")
                if response.fp is not None:
                    response.fp.raw._sock.settimeout(left)
                part = response.read1(min(65536, max_response_bytes + 1 - size))
                if not part:
                    break
                chunks.append(part)
                size += len(part)
            body = b"".join(chunks)
    except urllib.error.HTTPError as error:
        detail = error.read(2048).decode(errors="replace")
        error.msg = f"{error.reason}: {detail}"
        error.close()
        raise
    except HTTPException as error:
        raise OSError(f"invalid HTTP response: {error}") from error
    if len(body) > max_response_bytes:
        raise ValueError(f"service response exceeds limit: path={path} limit={max_response_bytes} bytes")
    if stream:
        return body.decode()
    return json.loads(body) if body else {}


def completion_payload(model, *, stream=False):
    return {
        "model": model,
        "prompt": "Hello",
        "max_tokens": 16,
        "temperature": 0,
        "seed": 19,
        "stream": stream,
    }


def readiness_evidence(response):
    """Bounded response evidence; validation still examines the original object."""
    if not isinstance(response, dict):
        return {'response_type': type(response).__name__}
    choices = response.get('choices')
    return {'model': str(response.get('model'))[:256],
            'usage': {k:response['usage'].get(k) if type(response['usage'].get(k)) is int else None
                      for k in ('prompt_tokens','completion_tokens','total_tokens')}
                     if isinstance(response.get('usage'),dict) else None,
            'choices': [{'text': str(c.get('text'))[:1024],
                         'text_type': type(c.get('text')).__name__,
                         'finish_reason': str(c.get('finish_reason'))[:128]}
                        for c in choices[:2] if isinstance(c,dict)] if isinstance(choices,list) else None}


def validate_completion(response, model, *, chat=False, expected_ids=None):
    if not isinstance(response, dict):
        raise ValueError("expected a completion object")
    if response.get("model") != model:
        raise ValueError("response model identity mismatch")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("expected one completion choice")
    choice = choices[0]
    if not isinstance(choice, dict) or (
        chat and not isinstance(choice.get("message"), dict)
    ):
        raise ValueError("invalid completion choice")
    text = choice.get("message", {}).get("content") if chat else choice.get("text")
    if expected_ids is not None:
        if choice.get("token_ids") != expected_ids or choice.get("finish_reason") != "length":
            raise ValueError("readiness completion differs from the forced token sequence")
    elif not isinstance(text, str) or not text.strip():
        raise ValueError("empty completion text")
    if not choice.get("finish_reason"):
        raise ValueError("missing completion finish reason")
    usage = response.get("usage", {})
    if not isinstance(usage, dict):
        raise ValueError("invalid usage object")
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise ValueError("missing or invalid token usage")
    if (
        usage["completion_tokens"] < 1
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        raise ValueError("inconsistent token usage")


def validate_stream(body, model):
    texts, finished, done = [], False, False
    for line in body.splitlines():
        if not line.startswith("data:"):
            continue
        value = line[5:].strip()
        if done:
            raise ValueError("data after stream terminator")
        if value == "[DONE]":
            done = True
            continue
        item = json.loads(value)
        if not isinstance(item, dict) or not isinstance(item.get("choices"), list):
            raise ValueError("invalid stream object")
        if item.get("model") != model:
            raise ValueError("stream model identity mismatch")
        for choice in item.get("choices", []):
            if not isinstance(choice, dict):
                raise ValueError("invalid stream choice")
            if choice.get("index") != 0 or not isinstance(choice.get("text"), str):
                raise ValueError("invalid stream choice")
            texts.append(choice["text"])
            finished |= bool(choice.get("finish_reason"))
    if not done or not finished or not "".join(texts).strip():
        raise ValueError("incomplete or empty stream")


@dataclass
class LaunchSpec:
    command: list[str]
    env: dict[str, str]
    model: str
    port: int
    timeout: float
    fingerprint: str
    host: str = "127.0.0.1"
    profile: str = "baseline"
    configuration_sha256: str | None = None
    model_config_sha256: str | None = None
    shutdown_timeout: int = 0
    worker_shutdown_timeout: int = 0
    token_replay_probe: bool = False


class ServiceManager:
    """One owned service per project. Callers serialize mutations with operation_lock."""

    def __init__(self, root, owner):
        self.root = Path(root)
        self.owner = str(owner)
        self.path = self.root / ".lab/state/service.json"
        self.child = None

    def state(self):
        if not self.path.exists():
            return None
        state = json.loads(self.path.read_text())
        fields = {
            "owner",
            "pid",
            "identity",
            "token",
            "fingerprint",
            "phase",
            "host",
            "port",
            "model",
            "log",
        }
        if (
            not isinstance(state, dict)
            or state.get("schema_version") != 1
            or not fields <= state.keys()
        ):
            raise ConfigError(
                "invalid service state; refusing to adopt or signal a process"
            )
        if (
            not isinstance(state["identity"], dict)
            or not {"boot_id", "start_ticks"} <= state["identity"].keys()
        ):
            raise ConfigError("invalid process identity in service state")
        timeout = state.get("shutdown_timeout_seconds", 0)
        if type(timeout) is not int or not 0 <= timeout <= 600:
            raise ConfigError("invalid shutdown timeout in service state")
        worker_timeout = state.get("worker_shutdown_timeout_seconds", 0)
        if type(worker_timeout) is not int or not 0 <= worker_timeout <= 300:
            raise ConfigError("invalid worker shutdown timeout in service state")
        return state

    @staticmethod
    def alive(state):
        if not state or type(state.get("pid")) is not int or state["pid"] <= 1:
            return False
        return process_identity(state["pid"]) == state.get("identity")

    def status(self):
        state = self.state()
        return {"running": self.alive(state), "state": state}

    def _assert_owner(self, state):
        if state["owner"] != self.owner:
            raise ConfigError(
                "service belongs to another config; use its original --config path"
            )

    @staticmethod
    def _owned_members(state):
        """Find inherited-token workers even after a launcher exits or changes PGID."""
        if (
            state["identity"]["boot_id"]
            != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        ):
            return []
        token = f"ENGRAM_SERVICE_TOKEN={state['token']}".encode()
        known = {int(item["pid"]): item["identity"]
                 for item in state.get("known_members", [])}
        known.setdefault(state["pid"], state["identity"])
        members, unreadable = [], []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            pid = int(entry.name)
            try:
                before = process_identity(pid)
                if before is None:
                    continue
                environment = (entry / "environ").read_bytes().split(b"\0")
                after = process_identity(pid)
                # Bind the token read to one process incarnation, not a recycled PID.
                if before != after:
                    continue
                if token in environment:
                    members.append((pid, before))
                    known[pid] = before
                elif known.get(pid) == before:
                    unreadable.append({"pid": pid, "identity": before,
                                       "error": "known live member lost ownership token"})
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as error:
                if pid in known:
                    try:
                        current = process_identity(pid)
                    except OSError:
                        current = known[pid]
                    if current == known[pid]:
                        unreadable.append({"pid": pid, "identity": current,
                                           "error": str(error)})
        state["known_members"] = [{"pid": pid, "identity": identity}
                                  for pid, identity in known.items()]
        state["ownership_unresolved"] = unreadable
        state["last_owned_members"] = [{"pid": pid, "identity": identity}
                                      for pid, identity in members]
        if unreadable:
            raise ConfigError("known process ownership unavailable; cleanup not confirmed")
        return members

    @staticmethod
    def _pending_members(state):
        """Wait through transient exit-time /proc loss without authorizing signals.

        Only _owned_members can authorize escalation. Unknown live identities
        remain pending, never count as exited, and are rechecked until deadline.
        """
        try:
            return ServiceManager._owned_members(state)
        except ConfigError:
            unresolved = state.get('ownership_unresolved', [])
            if not unresolved:
                raise
            rows = state.get('last_owned_members', []) + unresolved
            return [(r['pid'], r['identity']) for r in rows]

    @staticmethod
    def _signal_members(members, sig):
        # pidfd pins the process identity; a recycled PID must never receive a signal.
        for pid, identity in members:
            try:
                fd = pidfd_open(pid)
                try:
                    if process_identity(pid) == identity:
                        pidfd_signal(fd, sig)
                finally:
                    os.close(fd)
            except ProcessLookupError:
                continue

    @staticmethod
    def _listener_owned(state):
        inodes = set()
        for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
            row = line.split()
            address, port = row[1].split(":")
            if (
                row[3] == "0A"
                and address == "0100007F"
                and int(port, 16) == state["port"]
            ):
                inodes.add(row[9])
        if not inodes:
            return False
        for pid, _ in ServiceManager._owned_members(state):
            try:
                for fd in Path(f"/proc/{pid}/fd").iterdir():
                    try:
                        if os.readlink(fd) in {f"socket:[{inode}]" for inode in inodes}:
                            return True
                    except OSError:
                        continue
            except OSError:
                continue
        return False

    def start(self, spec, directory):
        if (
            type(spec.shutdown_timeout) is not int
            or not 0 <= spec.shutdown_timeout <= 600
        ):
            raise ConfigError("shutdown timeout must be 0..600 seconds")
        if (
            type(spec.worker_shutdown_timeout) is not int
            or not 0 <= spec.worker_shutdown_timeout <= 300
        ):
            raise ConfigError("worker shutdown timeout must be 0..300 seconds")
        fd = pidfd_open(os.getpid())
        try:
            pidfd_signal(fd, 0)
        finally:
            os.close(fd)
        if spec.host != "127.0.0.1" or spec.profile not in (
            "baseline",
            "ssd_first_engram",
        ):
            raise ConfigError("only loopback baseline/relay SSD serving is supported")
        old = self.state()
        if self.alive(old):
            self._assert_owner(old)
            if old["fingerprint"] != spec.fingerprint or old["phase"] != "ready":
                raise ConfigError(
                    "an owned service is already active with different or unready configuration"
                )
            self._ready_checks(old, timeout=min(5, spec.timeout))
            return False
        if old and self._owned_members(old):
            raise ConfigError(
                "previous owned workers remain; stop them using the original config"
            )
        # Do not adopt a pre-existing HTTP server, even if it reports the right model.
        with socket.socket() as port_probe:
            port_probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            port_probe.bind((spec.host, spec.port))
        log_path = Path(directory) / "logs/service.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(24)
        env = spec.env | {"ENGRAM_SERVICE_TOKEN": token, "PYTHONUNBUFFERED": "1"}
        with log_path.open("w") as output:
            self.child = subprocess.Popen(
                spec.command,
                env=env,
                cwd=self.root,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        identity = process_identity(self.child.pid)
        if identity is None:
            identity = {
                "start_ticks": "exited",
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            }
        state = {
            "schema_version": 1,
            "owner": self.owner,
            "profile": spec.profile,
            "backend": "gpu_nvme"
            if "engram_ssd.native_service" in spec.command or spec.env.get("ENGRAM_ATTACH_OWNER")
            else "relay_host"
            if spec.profile == "ssd_first_engram"
            else "baseline",
            "pid": self.child.pid,
            "identity": identity,
            "token": token,
            "fingerprint": spec.fingerprint,
            "configuration_sha256": spec.configuration_sha256,
            "model_config_sha256": spec.model_config_sha256,
            "profile_run_id": spec.env.get("ENGRAM_PROFILE_RUN_ID"),
            "phase": "starting",
            "command": spec.command,
            "host": spec.host,
            "port": spec.port,
            "model": spec.model,
            "log": str(log_path),
            "started": time.time(),
            "shutdown_timeout_seconds": spec.shutdown_timeout,
            "worker_shutdown_timeout_seconds": spec.worker_shutdown_timeout,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.path, state)
            deadline = time.monotonic() + spec.timeout
            while True:
                if self.child.poll() is not None:
                    raise RuntimeError(
                        f"service exited {self.child.returncode}; see service.log"
                    )
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("service readiness deadline exceeded")
                try:
                    self._ready_checks(state, timeout=min(2, left))
                    break
                except (OSError, ValueError):
                    time.sleep(min(0.1, max(0, deadline - time.monotonic())))
            # Generation is not retried: a failed/ambiguous request is not a ready model.
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("service readiness deadline exceeded")
            payload = completion_payload(spec.model)
            # Startup is a protocol probe, not a semantic/performance sample.
            # Preserve special tokens and do not stop on the first EOS.
            payload.update(ignore_eos=True, skip_special_tokens=False)
            expected_ids = [31, 32, 33, 34] if spec.token_replay_probe else None
            if expected_ids is not None:
                payload.update(prompt=[11, 12, 13], max_tokens=len(expected_ids), return_token_ids=True,
                               vllm_xargs={"recorded_trace": expected_ids})
            response = request(spec.host, spec.port, "/v1/completions", payload, timeout=left)
            state['readiness_response'] = readiness_evidence(response)
            write_json(self.path, state)
            validate_completion(response, spec.model, expected_ids=expected_ids)
            if not self.alive(state):
                raise RuntimeError("service exited during readiness")
            state["phase"] = "ready"
            write_json(self.path, state)
            return True
        except BaseException as operation_error:
            self.last_start_failure = {'operation_error': f'{type(operation_error).__name__}: {operation_error}',
                                       'cleanup_status': 'retained',
                                       'readiness_response': state.get('readiness_response')}
            try:
                self._failed_start(state)
                self.last_start_failure['cleanup_status'] = 'retained' if state.get('backend') == 'gpu_nvme' else 'stopped'
            except Exception as cleanup_error:
                self.last_start_failure['cleanup_error'] = f'{type(cleanup_error).__name__}: {cleanup_error}'
            state['start_failure'] = self.last_start_failure
            try:
                write_json(self.path, state)
            except Exception as persistence_error:
                self.last_start_failure['receipt_error'] = str(persistence_error)
            raise

    def _failed_start(self, state):
        # Native initialization can fail after publishing GPU DMA addresses.
        # Keep the owner and contexts alive until their actual state is inspected.
        if state.get("backend") == "gpu_nvme":
            state["phase"] = "failed_retained"
            if self.path.exists():
                write_json(self.path, state)
            print("RETAIN_NATIVE_MAPPINGS: native model startup incomplete; inspect service and owner", flush=True)
            return
        self._stop_state(state, grace=2)
        state["phase"] = "failed"
        if self.path.exists():
            write_json(self.path, state)

    @staticmethod
    def _ready_checks(state, timeout):
        started = time.monotonic()
        if not ServiceManager._listener_owned(state):
            raise ValueError("listening socket is not owned by this service")
        request(state["host"], state["port"], "/health", timeout=timeout)
        left = max(0.01, timeout - (time.monotonic() - started))
        data = request(state["host"], state["port"], "/v1/models", timeout=left)
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("data"), list)
            or any(not isinstance(m, dict) for m in data["data"])
        ):
            raise ValueError("invalid model list")
        if state["model"] not in [m.get("id") for m in data.get("data", [])]:
            raise ValueError("served model identity mismatch")

    def stop(self, *, grace=5):
        state = self.state()
        if not state:
            return "not started"
        self._assert_owner(state)
        try:
            receipt = self._stop_state(state, grace)
        except BaseException as cleanup_error:
            receipt = {
                "status": "cleanup_incomplete",
                "backend": state.get("backend", "baseline"),
                "error": f"{type(cleanup_error).__name__}: {cleanup_error}",
                "remaining_members": state.get("last_owned_members", []),
                "ownership_unresolved": state.get("ownership_unresolved", []),
                "shutdown_stage": state.get("shutdown_stage", "ownership_check"),
            }
            self.last_shutdown = receipt
            state["shutdown_receipt"] = receipt
            state["phase"] = "cleanup_incomplete"
            try:
                write_json(self.path, state)
            except Exception as persistence_error:
                receipt["receipt_error"] = str(persistence_error)
            raise
        self.last_shutdown = receipt
        state["shutdown_receipt"] = receipt
        state["phase"] = "stopped"
        write_json(self.path, state)
        return (
            "stopped (only token/identity-matching owned processes signaled via pidfd)"
        )

    def _stop_state(self, state, grace):
        if type(grace) not in (int, float) or not 0 <= grace <= 600:
            raise ValueError("shutdown grace must be 0..600 seconds")
        state["shutdown_stage"] = "ownership_check"
        members = self._owned_members(state)
        if self.alive(state) and state["pid"] not in [p for p, _ in members]:
            raise ConfigError("process ownership proof failed; refusing signal")
        if state.get("backend") == "gpu_nvme":
            state["shutdown_stage"] = "native_supervisor_drain"
            # Signal only the supervisor. Broadcasting TERM to GPU workers can
            # destroy their contexts before the framework's shutdown RPC drains
            # native queues. The admin owner has no service token and survives.
            if self.alive(state):
                self._signal_members(
                    [(state["pid"], state["identity"])], signal.SIGTERM
                )
            deadline = time.monotonic() + max(
                60, grace, state.get("shutdown_timeout_seconds", 0) + 10
            )
            while self._pending_members(state):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "native shutdown did not drain; workers retained, no SIGKILL; inspect owner log"
                    )
                time.sleep(0.05)
            if self.child is not None:
                self.child.wait(timeout=5)
            return {
                "supervisor_only": True,
                "escalated": False,
                "remaining_owned_processes": 0,
                "backend": "gpu_nvme",
                "launcher_returncode": self.child.returncode
                if self.child is not None
                else None,
            }
        # Let the launcher ask EngineCore/workers to drain and release shared
        # memory. TERM broadcasts race that protocol and destroy worker contexts.
        state["shutdown_stage"] = "supervisor_term"
        root_alive = self.alive(state)
        if root_alive:
            self._signal_members([(state["pid"], state["identity"])], signal.SIGTERM)
        else:
            self._signal_members(members, signal.SIGTERM)
        timeout = state.get("shutdown_timeout_seconds", 0)
        budget = max(grace, timeout + 10 if timeout > 0 else grace)
        deadline = time.monotonic() + budget
        while self._pending_members(state) and time.monotonic() < deadline:
            time.sleep(0.05)
        remaining = self._owned_members(state)
        escalated = bool(remaining)
        if remaining:
            state["shutdown_stage"] = "members_term"
            self._signal_members(remaining, signal.SIGTERM)
            deadline = time.monotonic() + min(grace, 5)
            while self._pending_members(state) and time.monotonic() < deadline:
                time.sleep(0.05)
            state["shutdown_stage"] = "members_kill"
            self._signal_members(self._owned_members(state), signal.SIGKILL)
        if self.child is not None:
            self.child.wait(timeout=5)
        deadline = time.monotonic() + 2
        while self._pending_members(state):
            if time.monotonic() >= deadline:
                raise RuntimeError("owned workers did not exit after SIGKILL")
            time.sleep(0.05)
        return {
            "supervisor_only": root_alive and not escalated,
            "escalated": escalated,
            "remaining_owned_processes": 0,
            "drain_budget_seconds": budget,
            "backend": state.get("backend", "baseline"),
            "launcher_returncode": self.child.returncode
            if self.child is not None
            else None,
        }

    def logs(self, limit=65536):
        state = self.state()
        if not state:
            return "not started"
        self._assert_owner(state)
        with Path(state["log"]).open("rb") as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - limit))
            return source.read().decode(errors="replace")
