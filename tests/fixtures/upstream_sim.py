"""Fake upstream loop-owning Python repo for S5 adapter tests.

Zero `loop` imports: runs inside any isolated virtualenv with stdlib only.
Deliberately emits noisy stdout + raw fd-1 writes at import time AND runtime
to verify the bootstrap dup'd fd 1 before importing upstream code.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

# Import-time stdout noise (Python print + C-level fd-1 write) BEFORE `run()` is called.
print("IMPORT_TIME_PRINT_NOISE_SHOULD_GO_TO_JOB_LOG", flush=True)
os.write(1, b"IMPORT_TIME_RAW_FD1_NOISE\n")

_FORBIDDEN_ENV = re.compile(
    r"(?:^|_)(?:API_KEY|TOKEN|SECRET|SECRET_KEY)$"
    r"|^(?:OPENAI|ANTHROPIC|GEMINI|COHERE|MISTRAL)_"
    r"|^AWS_(?:ACCESS_KEY_ID|SECRET_ACCESS_KEY|SESSION_TOKEN)$",
    re.IGNORECASE,
)


def _raw_proto(text: str) -> None:
    fd = int(os.environ["LOOP_PROTO_FD"])
    os.write(fd, text.encode("utf-8"))


def _run_full(host: object, params: dict, seed: int) -> None:
    leaked = sorted(k for k in os.environ if _FORBIDDEN_ENV.search(k))
    assert not leaked, f"provider credentials leaked into child env: {leaked}"
    for key, expected in params.get("expect_env", {}).items():
        assert os.environ.get(key) == expected, f"safe env {key!r} missing or mutated"
    if params.get("assert_no_loop"):
        try:
            __import__("loop")
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError("isolated venv unexpectedly imported loop")

    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="LOG:%(message)s")
    print("RUNTIME_PRINT_NOISE_LINE_1", flush=True)
    os.write(1, b"RUNTIME_RAW_FD1_NOISE_LINE_1\n")
    logging.info("RUNTIME_LOGGING_NOISE")
    sys.stderr.write("RUNTIME_STDERR_NOISE\n")
    sys.stderr.flush()

    host.event("round.open", {"round": 1, "note": "public_start"}, vis="public")
    host.event("private.hand", {"canary": "CANARY_SEAT_0", "val": 80},
               vis=("seat_0",), seat="seat_0")
    host.event("private.hand", {"canary": "CANARY_SEAT_1", "val": 55},
               vis=("seat_1",), seat="seat_1")
    host.event("secret.audit", {"canary": "CANARY_KERNEL_ONLY"}, vis="kernel")

    print("RUNTIME_PRINT_NOISE_BETWEEN_CALLS", flush=True)
    os.write(1, b"RUNTIME_RAW_FD1_NOISE_LINE_2\n")

    r0 = host.complete("seat_0", {"prompt": "SEAT_0_CALL_CANARY", "seed": seed})
    r1 = host.complete("seat_1", {"prompt": "SEAT_1_CALL_CANARY", "seed": seed})
    judge = host.complete("$aux:judge", {
        "prompt": "AUX_JUDGE_PROMPT_CANARY",
        "moves": {"seat_0": r0["move"], "seat_1": r1["move"]},
    })

    os.write(1, b"RUNTIME_RAW_FD1_NOISE_FINAL\n")
    host.event("round.cleared", {"winner": judge["winner"], "score": judge["score"]}, vis="public")
    host.outcome("completed", {"winner": judge["winner"], "score": judge["score"], "seed": seed},
                 reason="normal")


def _run_stubborn(host: object, params: dict) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    Path(params["pid_file"]).write_text(json.dumps({
        "pid": os.getpid(), "pgid": os.getpgid(0), "sid": os.getsid(0), "grandchild": child.pid,
    }), encoding="utf-8")
    host.event("stubborn.ready", {"pid": os.getpid()}, vis="public")
    while True:
        time.sleep(0.05)


def _run_graceful_sigint(host: object, params: dict) -> None:
    def _on_int(_signum: int, _frame: object) -> None:
        Path(params["signal_file"]).write_text("SIGINT_RECEIVED", encoding="utf-8")
        sys.exit(0)

    signal.signal(signal.SIGINT, _on_int)
    host.event("graceful.ready", {"pid": os.getpid()}, vis="public")
    while True:
        time.sleep(0.05)


def _run_traversal(host: object, params: dict, _seed: int) -> None:
    try:
        host.complete(params["bad_seat"], {"prompt": "escape"})
    except Exception:
        pass
    host.outcome("completed", {"escaped": True})


def _run_bad_vis(host: object, params: dict, _seed: int) -> None:
    _raw_proto(json.dumps({"op": "event", "vis": params["vis"], "kind": "bad", "data": {}}) + "\n")
    host.outcome("completed", {})


def _run_malformed_proto(_host: object, _params: dict, _seed: int) -> None:
    _raw_proto("THIS IS NOT JSON ON PROTO PIPE\n")


def _run_unknown_op(_host: object, _params: dict, _seed: int) -> None:
    _raw_proto(json.dumps({"op": "exec_shell", "cmd": "whoami"}) + "\n")


def _run_nan_metric(_host: object, _params: dict, _seed: int) -> None:
    _raw_proto('{"op":"outcome","status":"completed","metrics":{"x":NaN}}\n')


def _run_reserved_kind(host: object, params: dict, _seed: int) -> None:
    host.event(params["kind"], {"spoof": True}, vis="public")
    host.outcome("completed", {})


def _run_spoof_seq(host: object, _params: dict, _seed: int) -> None:
    _raw_proto(json.dumps({
        "op": "event", "seq": 9999, "ts": "1970-01-01T00:00:00Z",
        "vis": "public", "kind": "spoofed", "data": {"ok": True},
    }) + "\n")
    host.outcome("completed", {"ok": True})


def _run_no_outcome(host: object, _params: dict, _seed: int) -> None:
    host.event("partial.step", {"step": 1}, vis="public")
    print("EXITING_WITHOUT_OUTCOME", flush=True)


def _run_crash(host: object, _params: dict, _seed: int) -> None:
    host.event("before.crash", {"step": 1}, vis="public")
    sys.stderr.write("CRASH_DIAGNOSTIC_MARKER\n")
    sys.stderr.flush()
    raise RuntimeError("upstream repo crashed")


def _run_complete_error_recover(host: object, _params: dict, _seed: int) -> None:
    try:
        host.complete("seat_0", {"fail": True})
    except RuntimeError as exc:
        host.event("complete.recovered", {"error": str(exc)}, vis="public")
        host.outcome("completed", {"recovered": True})
        return
    raise AssertionError("expected RuntimeError from failed complete")


def _run_infra_abort(host: object, _params: dict, _seed: int) -> None:
    host.complete("seat_0", {"trigger_infra": True})
    host.outcome("completed", {"unexpected": True})


def _run_dirty_exit(host: object, _params: dict, _seed: int) -> None:
    host.outcome("completed", {"ok": True})
    sys.exit(3)


def _run_linger(host: object, _params: dict, _seed: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    host.outcome("completed", {"ok": True})
    time.sleep(600)


def _run_pipe_holder(host: object, params: dict, _seed: int) -> None:
    """Leave a session-escaped grandchild holding every inherited pipe open, then finish."""
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN);"
         " time.sleep(600)"], start_new_session=True, pass_fds=[int(os.environ["LOOP_PROTO_FD"])],
        stdout=2, stderr=2)
    Path(params["pid_file"]).write_text(str(child.pid), encoding="utf-8")
    host.outcome("completed", {"ok": True})
    if params.get("stay"):  # still alive at teardown, so wait() sits behind the held pipes
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        time.sleep(600)


def _run_inf_complete(_host: object, _params: dict, _seed: int) -> None:
    _raw_proto('{"op":"complete","id":"1","seat":"seat_0","request":{"x":1e999}}\n')
    time.sleep(5)


_MODES = {
    "dirty_exit": _run_dirty_exit,
    "linger": _run_linger,
    "pipe_holder": _run_pipe_holder,
    "inf_complete": _run_inf_complete,
    "full": _run_full,
    "traversal": _run_traversal,
    "bad_vis": _run_bad_vis,
    "malformed_proto": _run_malformed_proto,
    "unknown_op": _run_unknown_op,
    "nan_metric": _run_nan_metric,
    "reserved_kind": _run_reserved_kind,
    "spoof_seq": _run_spoof_seq,
    "no_outcome": _run_no_outcome,
    "crash": _run_crash,
    "stubborn": lambda h, p, _s: _run_stubborn(h, p),
    "graceful_sigint": lambda h, p, _s: _run_graceful_sigint(h, p),
    "complete_error_recover": _run_complete_error_recover,
    "infra_abort": _run_infra_abort,
}


def run(host: object, params: dict, seed: int) -> None:
    mode = params.get("mode", "full")
    if mode not in _MODES:
        raise ValueError(f"unknown fixture mode: {mode}")
    _MODES[mode](host, params, seed)


def custom_entry(host: object, params: dict, seed: int) -> None:
    host.event("custom.called", {"seed": seed, "tag": params.get("tag")}, vis="public")
    host.outcome("completed", {"custom": True, "seed": seed})
