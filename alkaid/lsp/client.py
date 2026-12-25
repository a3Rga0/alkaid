"""One language server child process: framing, handshake, correlation.

:class:`LspClient` owns exactly one server. It starts the process with
``create_subprocess_exec`` - no shell, no launcher shim: the Node binary
and the server bundle both ship inside wheels of this very environment,
so the launch is a direct exec of ``node langserver.index.js --stdio``
and works with the network unplugged. Nothing about process management
is shared with the background terminal-task machinery: a language server
is a request-response peer that exits on stdin EOF, a terminal task is
an interactive long runner - different lifecycles, different modules;
only the hard-won habits (drain stderr or the pipe fills and the child
deadlocks; kill the process rather than trust it to notice) carry over.

One reader task parses the stdout stream forever and dispatches what it
sees: responses resolve the future of the matching request id,
notifications go to whoever registered for the method, and server-to-
client requests (capability registration, configuration pulls) get an
automatic best-effort reply so a polite server never blocks on us. All
writes serialize through one lock - the simple, correct answer to two
coroutines interleaving halves of two frames on one pipe.

Failure modes are typed, not stringly: LspUnavailableError when the
server cannot even start, LspTimeoutError when one request outlives its
budget, ServerExitedError when the process went away (every pending
request fails with it the moment the stream reaches EOF). Closing is the
protocol sequence - shutdown request, exit notification, stdin EOF -
with a kill as the backstop so a server that ignores the sequence still
dies before aclose returns, and the child's exit is observed
(``returncode`` is not None) rather than assumed.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import itertools
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alkaid.lsp.jsonrpc import FrameError, FrameParser, encode_message
from alkaid.runtime.process_env import sanitized_child_env

log = logging.getLogger("alkaid.lsp.client")

DEFAULT_REQUEST_TIMEOUT_S = 10.0
"""Wall-clock budget of one request when the caller does not give one."""

INITIALIZE_TIMEOUT_S = 30.0
"""Budget of the initialize handshake alone. A cold server spends its
first seconds building a workspace index; the per-request default would
flap on exactly the one request that cannot be retried transparently."""

CLOSE_GRACE_S = 3.0
"""Budget for each stage of the close sequence (shutdown reply, exit
after EOF) before the kill backstop takes over."""

READ_CHUNK_BYTES = 64 * 1024
"""Read size of the reader loop; a chunk lands whole in the parser."""

STDERR_TAIL_BYTES = 32 * 1024
"""Newest stderr bytes kept for diagnosis. The drain task runs forever
regardless (a full stderr pipe deadlocks the child); this only bounds
what is worth remembering."""

METHOD_NOT_FOUND = -32601
"""JSON-RPC error code sent to server requests this client cannot do."""

NotificationCallback = Callable[[dict], Any]
"""A notification handler; may be a plain function or a coroutine
function. Its failure is logged, never propagated into the reader."""

CLIENT_CAPABILITIES: Mapping[str, Any] = {
    "positionEncoding": "utf-16",
    "textDocument": {"synchronization": {"dynamicRegistration": False, "didSave": False}},
}
"""What this client declares at initialize. The protocol default
position encoding is UTF-16 code units and it is stated explicitly
because the manager's column arithmetic depends on it."""


class LspError(RuntimeError):
    """Base of the client's typed failures; ``code`` names the class."""

    code = "LSP_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class LspUnavailableError(LspError):
    """No usable language server: the wheels are missing or spawn failed."""

    code = "LSP_UNAVAILABLE"


class LspTimeoutError(LspError):
    """A request outlived its budget; carries the method and the budget."""

    code = "LSP_TIMEOUT"

    def __init__(self, method: str, timeout_s: float) -> None:
        super().__init__(f"{method} timed out after {timeout_s}s")
        self.method = method
        self.timeout_s = timeout_s


class ServerExitedError(LspError):
    """The server process is gone; nothing pending can ever complete."""

    code = "SERVER_EXITED"


class RemoteMethodError(LspError):
    """The server answered one request with a JSON-RPC error object."""

    code = "LSP_REMOTE_ERROR"

    def __init__(self, method: str, server_code: Any, message: str) -> None:
        super().__init__(f"{method} failed: server error {server_code}: {message}")
        self.method = method
        self.server_code = server_code


def resolve_server_command() -> list[str] | None:
    """The direct exec argv for the bundled language server, or None.

    The basedpyright wheel carries the server as a JavaScript bundle and
    pulls the Node runtime in through nodejs-wheel-binaries, so the
    launch is two files inside this environment's site-packages and a
    ``--stdio`` flag - no shell, no launcher script, nothing resolved
    through PATH. The imports are function-local on purpose: importing
    this module must stay cheap and must not require the server wheels,
    so environments without them get a clean None (and callers a typed
    unavailable error) instead of an import crash. None is also returned
    when either file is missing from an installation that only half
    exists.
    """
    try:
        import basedpyright
        from nodejs_wheel import executable as nodejs_executable
    except ImportError:
        return None
    node_name = "node.exe" if os.name == "nt" else "node"
    node_bin = Path(nodejs_executable.ROOT_DIR) / node_name
    server_script = Path(basedpyright.__file__).parent / "langserver.index.js"
    if not node_bin.is_file() or not server_script.is_file():
        return None
    return [str(node_bin), str(server_script), "--stdio"]


@dataclass
class _Pending:
    """One request in flight: its future and the method it awaits on."""

    future: asyncio.Future = field(repr=False)
    method: str


class LspClient:
    """The client half of one stdio JSON-RPC connection to a server.

    Construct through :meth:`start`, which spawns the process and
    completes the initialize handshake (failing callers get the child
    reaped, never a half-open client). The instance is bound to the
    event loop it started on, like every asyncio subprocess.
    """

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        *,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        on_notification: NotificationCallback | None = None,
    ) -> None:
        self._proc = proc
        self._request_timeout_s = request_timeout_s
        self._parser = FrameParser()
        self._pending: dict[int, _Pending] = {}
        self._next_id = itertools.count(1)
        self._write_lock = asyncio.Lock()
        self._notification_handlers: dict[str, NotificationCallback] = {}
        self._fallback_notification_handler = on_notification
        self._exit_reason: str | None = None
        self._exited = asyncio.Event()
        self._closing = False
        self._closed = False
        self._stdin_broken = False
        self._stderr_tail = bytearray()
        self.capabilities: dict = {}
        """The server's capabilities from the initialize result."""
        self.server_info: dict = {}
        """The server's name and version as reported at initialize."""
        self._reader_task = asyncio.create_task(
            self._read_loop(), name="alkaid-lsp-reader"
        )
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(), name="alkaid-lsp-stderr"
        )

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    async def start(
        cls,
        root: str | Path,
        *,
        command: list[str] | None = None,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        on_notification: NotificationCallback | None = None,
    ) -> LspClient:
        """Spawn the server and finish the initialize handshake.

        ``command`` defaults to :func:`resolve_server_command`; tests
        substitute their own argv here. ``root`` is the workspace the
        server analyzes (rootUri of initialize). When the command cannot
        be resolved, the process cannot be spawned, or the handshake
        fails, the child - if any - is reaped before the typed error
        propagates, so a failed start never leaks a process.
        """
        argv = command if command is not None else resolve_server_command()
        if argv is None:
            raise LspUnavailableError(
                "the basedpyright language server is not installed in this "
                "environment"
            )
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=sanitized_child_env(),
            )
        except (OSError, NotImplementedError) as e:
            reason = getattr(e, "strerror", None) or e
            raise LspUnavailableError(
                f"cannot start the language server: {reason}"
            ) from None
        client = cls(
            proc, request_timeout_s=request_timeout_s, on_notification=on_notification
        )
        try:
            await client.initialize(root)
        except BaseException:
            await client.aclose()
            raise
        return client

    async def initialize(self, root: str | Path) -> dict:
        """Run the initialize/initialized handshake; returns the result.

        The full initialize result is also kept on the instance
        (``capabilities``, ``server_info``). The per-request timeout is
        deliberately larger here - see INITIALIZE_TIMEOUT_S.
        """
        root_path = Path(root).resolve()
        root_uri = root_path.as_uri()
        params = {
            "processId": os.getpid(),
            "rootUri": root_uri,
            "workspaceFolders": [{"uri": root_uri, "name": root_path.name or str(root_path)}],
            "capabilities": dict(CLIENT_CAPABILITIES),
        }
        result = await self.request("initialize", params, timeout_s=INITIALIZE_TIMEOUT_S)
        if not isinstance(result, dict):
            raise ServerExitedError(
                f"initialize returned a non-object result: {result!r}"
            )
        self.capabilities = result.get("capabilities") or {}
        self.server_info = result.get("serverInfo") or {}
        await self.notify("initialized", {})
        return result

    async def aclose(self, *, grace_s: float = CLOSE_GRACE_S) -> None:
        """Shut the server down and observe its death; idempotent.

        The protocol sequence runs first - a shutdown request, an exit
        notification, then stdin closed so a server that reads to EOF
        exits even if it missed the notification - each bounded by
        ``grace_s``. A server that none of that moves is killed, and the
        process exit is awaited either way: on return ``returncode`` is
        not None. Background tasks are cancelled only after the process
        is dead, so the final frames and stderr keep flowing until then.
        """
        if self._closed:
            return
        if not self._exited.is_set():
            with contextlib.suppress(LspError, TimeoutError):
                await self.request("shutdown", timeout_s=grace_s)
            with contextlib.suppress(LspError):
                await self.notify("exit")
            self._closing = True
            stdin = self._proc.stdin
            if stdin is not None:
                with contextlib.suppress(OSError, RuntimeError):
                    stdin.close()
                with contextlib.suppress(OSError, RuntimeError, TimeoutError):
                    await asyncio.wait_for(stdin.wait_closed(), timeout=grace_s)
        else:
            self._closing = True
        try:
            await asyncio.wait_for(self._proc.wait(), timeout=grace_s)
        except TimeoutError:
            with contextlib.suppress(OSError, ProcessLookupError):
                self._proc.kill()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._proc.wait(), timeout=CLOSE_GRACE_S)
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            self._reader_task, self._stderr_task, return_exceptions=True
        )
        self._closed = True

    # -- messaging ---------------------------------------------------------

    async def request(
        self, method: str, params: Any = None, *, timeout_s: float | None = None
    ) -> Any:
        """Send one request and await its correlated response.

        Concurrent requests are correlative by construction: each gets
        its own id and its own future, and the reader resolves whichever
        response arrives, in whatever order - five in flight with
        answers coming back reversed still land on the right callers.
        ``timeout_s`` overrides the instance default for this one call;
        a request that times out is abandoned (its id dropped, so a late
        response is ignored) and raises LspTimeoutError. A request on a
        closed or exited client raises ServerExitedError immediately.
        """
        if self._closing or self._exited.is_set():
            reason = self._exit_reason or "client is closed"
            raise ServerExitedError(f"cannot send {method}: {reason}")
        effective = self._request_timeout_s if timeout_s is None else timeout_s
        msg_id = next(self._next_id)
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            message["params"] = params
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = _Pending(fut, method)
        try:
            await self._send(message)
            return await asyncio.wait_for(asyncio.shield(fut), effective)
        except TimeoutError:
            raise LspTimeoutError(method, effective) from None
        finally:
            if not fut.done():
                self._pending.pop(msg_id, None)

    async def notify(self, method: str, params: Any = None) -> None:
        """Send one notification (no id, no reply, no timeout)."""
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        await self._send(message)

    def add_notification_handler(
        self, method: str, callback: NotificationCallback
    ) -> None:
        """Route notifications of ``method`` to ``callback``.

        One handler per method; a later registration replaces the
        earlier one. The callback runs inline in the reader loop: it
        must be cheap or schedule its own work. Failures are logged and
        the loop moves on - one bad consumer must not starve the pipe.
        """
        self._notification_handlers[method] = callback

    # -- observation -------------------------------------------------------

    @property
    def process(self) -> asyncio.subprocess.Process:
        """The server process handle (pid, returncode, wait)."""
        return self._proc

    @property
    def returncode(self) -> int | None:
        """The observed exit status, None while the process lives."""
        return self._proc.returncode

    @property
    def exit_reason(self) -> str | None:
        """Why the stream ended, once it has."""
        return self._exit_reason

    def stderr_tail_text(self) -> str:
        """The newest retained stderr bytes, decoded tolerantly.

        The server's own diagnostics channel: crash stacks and startup
        complaints land here. Whatever could not decode as UTF-8 is
        replaced rather than raised."""
        return bytes(self._stderr_tail).decode("utf-8", errors="replace")

    # -- internals ---------------------------------------------------------

    async def _send(self, message: Mapping[str, Any]) -> None:
        """Frame and write one message; the single serialized writer."""
        if self._stdin_broken:
            raise ServerExitedError(
                f"cannot send {message.get('method')}: the server's stdin is gone"
            )
        frame = encode_message(message)
        async with self._write_lock:
            stdin = self._proc.stdin
            if stdin is None or stdin.is_closing():
                self._stdin_broken = True
                raise ServerExitedError(
                    f"cannot send {message.get('method')}: the server's stdin is closed"
                )
            try:
                stdin.write(frame)
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                self._stdin_broken = True
                reason = getattr(e, "strerror", None) or e
                raise ServerExitedError(
                    f"cannot send {message.get('method')}: the server's pipe "
                    f"closed underneath us: {reason}"
                ) from None

    async def _read_loop(self) -> None:
        """Parse stdout forever and dispatch each completed message.

        Normal end is EOF (the process died), which fails every pending
        request with ServerExitedError - pending work must never hang on
        a dead server. A framing error ends the loop the same way, with
        the reason distinguishing corruption from a clean exit.
        """
        stdout = self._proc.stdout
        # The child is always started with a stdout pipe (see start()).
        assert stdout is not None
        reason = "server stream ended (process exited)"
        try:
            while True:
                chunk = await stdout.read(READ_CHUNK_BYTES)
                if not chunk:
                    break
                for message in self._parser.feed(chunk):
                    await self._dispatch(message)
        except asyncio.CancelledError:
            raise
        except FrameError as e:
            reason = f"server stream is not valid framing: {e}"
            log.error("lsp reader stopped: %s", reason)
        except Exception as e:  # noqa: BLE001 - the reader must never die silently
            reason = f"reader crashed: {e!r}"
            log.exception("lsp reader crashed")
        finally:
            self._exit_reason = reason
            self._exited.set()
            self._fail_pending(reason)

    def _fail_pending(self, reason: str) -> None:
        """Fail every request still awaiting a response."""
        error = ServerExitedError(
            f"{reason}; {len(self._pending)} pending request(s) failed"
        )
        for entry in self._pending.values():
            if not entry.future.done():
                entry.future.set_exception(error)
        self._pending.clear()

    async def _dispatch(self, message: dict) -> None:
        """Route one parsed message by its presence of method/id."""
        if "method" in message:
            if "id" in message:
                await self._handle_server_request(message)
            else:
                await self._handle_notification(message)
        elif "id" in message:
            self._resolve_response(message)
        else:
            log.debug("dropping message with neither method nor id: %r", message)

    def _resolve_response(self, message: dict) -> None:
        """Match one response to its awaiting request, if any still is.

        An id nobody awaits (the caller timed out, or the server is
        confused) is dropped with a log line - a late answer must not
        kill the client.
        """
        entry = self._pending.pop(message["id"], None)
        if entry is None or entry.future.done():
            log.debug("response for unknown or abandoned id %r", message.get("id"))
            return
        if "error" in message:
            error = message["error"] or {}
            entry.future.set_exception(
                RemoteMethodError(
                    entry.method, error.get("code"), error.get("message", "")
                )
            )
        else:
            entry.future.set_result(message.get("result"))

    async def _handle_server_request(self, message: dict) -> None:
        """Answer a server-to-client request automatically.

        Servers ask for configuration and register capabilities; a
        client that stays silent leaves them waiting. Known requests get
        a minimal truthful reply (empty configuration objects, null
        acknowledgments); anything else gets method-not-found, which is
        the protocol's own "no". Reply failures are logged only - by
        this point the server may already be gone.
        """
        method = message.get("method")
        params = message.get("params") or {}
        reply: Any = None
        if method == "workspace/configuration":
            items = params.get("items", []) if isinstance(params, dict) else []
            reply = {"result": [{} for _ in items]}
        elif method == "workspace/workspaceFolders":
            reply = {"result": []}
        elif method in (
            "client/registerCapability",
            "client/unregisterCapability",
            "window/workDoneProgress/create",
        ):
            reply = {"result": None}
        else:
            reply = {
                "error": {
                    "code": METHOD_NOT_FOUND,
                    "message": f"method not supported: {method}",
                }
            }
        response: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"], **reply}
        try:
            await self._send(response)
        except LspError as e:
            log.debug("could not answer server request %s: %s", method, e)

    async def _handle_notification(self, message: dict) -> None:
        """Deliver one notification to its registered handler."""
        method = message.get("method")
        params = message.get("params") or {}
        callback = (
            self._notification_handlers.get(method)
            if isinstance(method, str)
            else None
        )
        if callback is None:
            callback = self._fallback_notification_handler
        if callback is None:
            log.debug("notification %s has no handler", method)
            return
        try:
            result = callback(params)
            if inspect.isawaitable(result):
                await result
        except Exception:  # noqa: BLE001 - a consumer failure is not ours
            log.exception("notification handler for %s failed", method)

    async def _drain_stderr(self) -> None:
        """Read stderr until EOF, keeping only the newest tail bytes.

        The read side must never stop while the child lives: a server
        that logs harder than we read blocks on a full pipe and the
        whole connection deadlocks. Retention is bounded; reading is
        not."""
        stderr = self._proc.stderr
        if stderr is None:
            return
        while True:
            chunk = await stderr.read(READ_CHUNK_BYTES)
            if not chunk:
                return
            self._stderr_tail.extend(chunk)
            if len(self._stderr_tail) > STDERR_TAIL_BYTES:
                del self._stderr_tail[: len(self._stderr_tail) - STDERR_TAIL_BYTES]
