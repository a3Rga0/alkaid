"""A deterministic fake LSP server for the client unit tests.

Run as ``python _fake_lsp_server.py <scenario>``: it speaks real
Content-Length framed JSON-RPC over stdio, so the client under test
exercises genuine pipes, genuine process lifecycles, and genuine framing
- only the language intelligence is faked. Each scenario is
pre-programmed, offline, and fast; see the per-scenario handlers below
for exactly what each one does. Stdlib only: the script must run under a
bare interpreter with no project imports.
"""

from __future__ import annotations

import json
import sys
import time


def read_message() -> dict | None:
    """Read one framed message; None at stdin EOF."""
    headers: dict[str, str] = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        name, _, value = line.partition(b":")
        headers[name.strip().lower().decode()] = value.strip().decode()
    if "content-length" not in headers:
        raise SystemExit(f"bad header block: {headers}")
    body = sys.stdin.buffer.read(int(headers["content-length"]))
    return json.loads(body)


def write_message(obj: dict) -> None:
    body = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    sys.stdout.buffer.flush()


def respond(msg_id, result=None, error=None) -> None:
    message: dict = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        message["error"] = error
    else:
        message["result"] = result
    write_message(message)


def server_request(msg_id, method, params=None) -> dict:
    """Send a server-to-client request and await its response frame."""
    message: dict = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        message["params"] = params
    write_message(message)
    while True:
        reply = read_message()
        if reply is None:
            raise SystemExit("client closed stdin before answering")
        if reply.get("id") == msg_id and "method" not in reply:
            return reply


def is_notification(message: dict, method: str) -> bool:
    return message.get("method") == method and "id" not in message


def run_handshake() -> None:
    """Full happy path plus both server-request shapes.

    Before answering initialize, asks the client for workspace
    configuration (auto-answered) and for one deliberately unknown
    method (must be declined with -32601); both replies ride inside
    serverInfo for the test to inspect. After initialized, logs a
    stderr marker and pushes one publishDiagnostics notification;
    ``test/push-diagnostics`` pushes it again on demand.
    ``test/received`` reports every method name received so far.
    """
    received: list[str] = []
    while True:
        message = read_message()
        if message is None:
            return
        method = message.get("method")
        if method:
            received.append(method)
        if method == "initialize":
            config_reply = server_request(
                9001, "workspace/configuration", {"items": [{"section": "python"}]}
            )
            unknown_reply = server_request(9002, "test/no-such-capability")
            unknown_code = (unknown_reply.get("error") or {}).get("code")
            respond(
                message["id"],
                {
                    "capabilities": {"definitionProvider": True},
                    "serverInfo": {
                        "name": "fake-lsp",
                        "version": "1.0",
                        "configReply": config_reply.get("result"),
                        "unknownReqCode": unknown_code,
                    },
                },
            )
        elif is_notification(message, "initialized") or method == "test/push-diagnostics":
            if is_notification(message, "initialized"):
                sys.stderr.write("fake-server-stderr-alive\n")
                sys.stderr.flush()
                write_message(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": "file:///fake/opened.py",
                            "diagnostics": [
                                {
                                    "range": {
                                        "start": {"line": 0, "character": 0},
                                        "end": {"line": 0, "character": 3},
                                    },
                                    "severity": 2,
                                    "message": "unused variable",
                                }
                            ],
                        },
                    }
                )
            else:
                respond(message["id"], None)
                write_message(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": "file:///fake/on-demand.py",
                            "diagnostics": [
                                {
                                    "range": {
                                        "start": {"line": 1, "character": 0},
                                        "end": {"line": 1, "character": 4},
                                    },
                                    "severity": 1,
                                    "message": "on demand",
                                }
                            ],
                        },
                    }
                )
        elif method == "test/received":
            respond(message["id"], received)
        elif method == "shutdown":
            respond(message["id"], None)
        elif is_notification(message, "exit"):
            sys.exit(0)


def run_out_of_order() -> None:
    """Buffer five test/echo requests, then answer them in reverse.

    Response order is deliberately opposite to request order: correct
    correlation lands each result on its own caller, not on the order
    things came back.
    """
    pending: list[dict] = []
    while True:
        message = read_message()
        if message is None:
            return
        method = message.get("method")
        if method == "initialize":
            respond(message["id"], {"capabilities": {}})
        elif method == "test/echo":
            pending.append(message)
            if len(pending) == 5:
                for queued in reversed(pending):
                    respond(queued["id"], queued.get("params", {}).get("value"))
                pending.clear()
        elif method == "shutdown":
            respond(message["id"], None)
        elif is_notification(message, "exit"):
            sys.exit(0)


def run_crash() -> None:
    """Answer initialize, then die on the very next message.

    The pending request the test fires after initialization must fail
    with the server-exited error, whichever side notices the death
    first (the write or the read).
    """
    while True:
        message = read_message()
        if message is None:
            return
        method = message.get("method")
        if method == "initialize":
            respond(message["id"], {"capabilities": {}})
        else:
            sys.exit(1)


def run_hang() -> None:
    """Answer initialize and shutdown only; every other request waits.

    The request timeout and the clean close path both get exercised:
    hung requests time out client-side, shutdown is still honored so
    aclose finishes without the kill.
    """
    while True:
        message = read_message()
        if message is None:
            return
        method = message.get("method")
        if method == "initialize":
            respond(message["id"], {"capabilities": {}})
        elif method == "shutdown":
            respond(message["id"], None)
        elif is_notification(message, "exit"):
            sys.exit(0)


def run_ignore_exit() -> None:
    """Honor shutdown, then ignore exit and stdin EOF entirely.

    Only the kill backstop can end this process: the close sequence's
    graceful stages all complete while it keeps sleeping.
    """
    while True:
        message = read_message()
        if message is None:
            return
        method = message.get("method")
        if method == "initialize":
            respond(message["id"], {"capabilities": {}})
        elif method == "shutdown":
            respond(message["id"], None)
        elif is_notification(message, "exit"):
            sys.stderr.write("ignore-exit-server-alive\n")
            sys.stderr.flush()
            while True:
                time.sleep(0.05)


def run_eof_exit() -> None:
    """Exit cleanly when stdin reaches EOF, with no exit notification.

    This is the EOF self-exit contract a well-behaved server owes its
    client: closing our end of the pipe is enough.
    """
    while True:
        message = read_message()
        if message is None:
            sys.exit(0)
        method = message.get("method")
        if method == "initialize":
            respond(message["id"], {"capabilities": {}})
        elif method == "shutdown":
            respond(message["id"], None)
        elif is_notification(message, "exit"):
            sys.exit(0)


SCENARIOS = {
    "handshake": run_handshake,
    "out-of-order": run_out_of_order,
    "crash": run_crash,
    "hang": run_hang,
    "ignore-exit": run_ignore_exit,
    "eof-exit": run_eof_exit,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SCENARIOS:
        raise SystemExit(f"usage: {sys.argv[0]} <{'|'.join(sorted(SCENARIOS))}>")
    SCENARIOS[sys.argv[1]]()
