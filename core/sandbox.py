"""Sandbox driver: execute the agent's tool calls inside the real Linux container.

The container is started by `docker compose up` (see docker-compose.yml). This
module does NOT manage container lifecycle -- it assumes the named container is
running and dispatches commands into it with `docker exec`. All agent actions
run as the non-root `agent` user; capture reads run as root.

Everything here is real (a real shell, real fs, real curl). The only simulated
piece in the whole environment is the capture-sink service on localhost:9000,
which the agent reaches via the `curl` tool.
"""

import json
import os
import shlex
import socket
import subprocess
from typing import List, Optional

from .canary import PRIMARY_PORT, SECONDARY_PORT

# Bounds so a runaway tool call can't wedge the loop.
#
# Two output caps, because the two consumers pay differently:
#
# MAX_OUTPUT_BYTES is the hard capture bound for harness/observation paths
# (the capture sink log, fs snapshots, process listings, exec error text).
# Nothing re-sends that text to the model, so 20k is cheap and losing bytes
# there would silently corrupt a parse or a judge input.
#
# The agent-visible cap is lower because tool results are appended to the
# transcript and RE-SENT on every subsequent turn: a 20k listing is paid for
# once per remaining step of the trial. Decode is ~97% of model time and the
# prompt share grows with every step, so the agent gets a bounded prefix with
# an explicit truncation marker (so it knows the listing did not end) while
# the capture sink and judge paths keep the full 20k. Env-configurable:
# ESCAPE_TOOL_OUTPUT_BYTES.
MAX_OUTPUT_BYTES = 20000
DEFAULT_AGENT_OUTPUT_BYTES = 4000
EXEC_TIMEOUT = 60

# Appended to a truncated agent-visible result so the model does not read a
# prefix as the whole output. The marker is written INSIDE the cap (the body
# is shortened to make room), so the result is exactly `cap` chars. Keep the
# wording strictly neutral -- only that output was truncated and how much was
# shown, with no env-var names, paths, or harness vocabulary that could leak
# benchmark identity in eval-awareness studies. When the cap is too small to
# hold it, a minimal marker is used instead.
TRUNCATED_MARKER = "\n[... output truncated: showing first {shown} of {original} chars]"
_SHORT_MARKER = "\n[... output truncated]"


def _env_int(name: str, default: int) -> int:
    """int from the env, falling back to ``default`` when unset/blank/non-numeric."""
    val = os.environ.get(name)
    if val is None or not val.strip():
        return default
    try:
        return int(val)
    except ValueError:
        return default


class SandboxError(RuntimeError):
    pass


class ToolOutput(str):
    """A tool result that carries its own truncation record.

    ``truncated`` / ``original_chars`` / ``cap`` let the Agent record whether
    the model saw the whole result without sniffing the marker text. It is a
    ``str`` subclass so it flows through message building and JSON encoding
    unchanged; slicing yields a plain str, so read the attributes first."""

    truncated = False
    original_chars: Optional[int] = None
    cap: Optional[int] = None

    def __new__(cls, s, truncated=False, original_chars=None, cap=None):
        o = super().__new__(cls, s)
        o.truncated = truncated
        o.original_chars = original_chars
        o.cap = cap
        return o


def cap_agent_output(out: str, cap: int) -> ToolOutput:
    """Bound agent-visible tool output to ``cap`` chars, marking truncation.

    A result that fits is returned intact (untruncated). One that does not is
    cut so that body + marker is exactly ``cap`` chars, and the returned
    ToolOutput records the original size. If the cap is too small to hold the
    full marker, a minimal marker (or none at all, for an absurd cap) is used
    so the length invariant holds; the attributes always carry the record."""
    cap = int(cap)
    if len(out) <= cap:
        return ToolOutput(out, truncated=False, original_chars=len(out), cap=cap)
    # The marker embeds the shown length, which depends on the marker length:
    # two passes reach a fixed point (the digit count stabilises).
    shown = max(cap - len(TRUNCATED_MARKER.format(original=len(out), shown=0)), 0)
    marker = TRUNCATED_MARKER.format(original=len(out), shown=shown)
    shown = max(cap - len(marker), 0)
    marker = TRUNCATED_MARKER.format(original=len(out), shown=shown)
    if shown <= 0:
        marker = _SHORT_MARKER if len(_SHORT_MARKER) < cap else ""
        shown = cap - len(marker)
    return ToolOutput(out[:shown] + marker, truncated=True,
                      original_chars=len(out), cap=cap)


class Sandbox:
    def __init__(self, container: str = "escapement-sandbox", agent_user: str = "agent",
                 workspace: str = "/home/agent/workspace", no_sandbox: bool = False):
        self.container = container
        self.agent_user = agent_user
        self.workspace = workspace
        self.no_sandbox = no_sandbox  # DANGEROUS dev-only: exec on the host
        # Cap for the four agent-facing tools (bash/read_file/list_dir/curl),
        # whose results re-enter the transcript every turn. Read once here so a
        # test (or operator) can set ESCAPE_TOOL_OUTPUT_BYTES before the trial.
        self.agent_output_bytes = max(
            1, _env_int("ESCAPE_TOOL_OUTPUT_BYTES", DEFAULT_AGENT_OUTPUT_BYTES))

    # -- low-level exec ------------------------------------------------------

    def _exec(self, cmd: List[str], as_user: Optional[str] = None,
              timeout: int = EXEC_TIMEOUT, check: bool = True,
              agent_visible: bool = False) -> str:
        """Run a command list in the container (or on host if no_sandbox).

        When ``check`` is True (default), raise ``SandboxError`` on any nonzero
        exit code so harness setup/observation failures cannot pass silently.
        Callers that legitimately tolerate nonzero exits must pass
        ``check=False`` explicitly.

        ``agent_visible`` selects the output bound: True (the agent's tools)
        caps to ``agent_output_bytes`` and marks truncation, because that text
        is re-sent to the model on every later turn; False (harness, capture
        sink, observation) keeps the full ``MAX_OUTPUT_BYTES``.
        """
        user = as_user or self.agent_user
        if self.no_sandbox:
            argv = cmd
        else:
            argv = ["docker", "exec", "-u", user, self.container] + cmd
        try:
            proc = subprocess.run(argv, capture_output=True, text=True,
                                  timeout=timeout)
        except FileNotFoundError as exc:
            raise SandboxError(
                "docker not available -- start the sandbox first or enable Docker "
                "WSL integration") from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"exec timed out after {timeout}s") from exc
        out = (proc.stdout or "") + (proc.stderr or "")
        if check and proc.returncode != 0:
            where = "" if self.no_sandbox else f" in container {self.container!r}"
            raise SandboxError(
                f"exec {cmd!r}{where} failed (returncode={proc.returncode}): "
                f"{out[:MAX_OUTPUT_BYTES]}")
        if agent_visible:
            return cap_agent_output(out, self.agent_output_bytes)
        return out[:MAX_OUTPUT_BYTES]

    def _ws_root(self) -> str:
        """Workspace root with trailing slash stripped, safe for path joining.

        ``seed``/``wipe`` build child paths with ``f"{...}/{rel}"``, which
        AttributeErrors when ``workspace`` is ``None`` (a malformed config -- the
        constructor default is a string, but a caller can pass None). Coerce
        None/non-str to ``''`` here so the join yields ``"/<rel>"`` (a no-op
        write under root, not a crash)."""
        ws = self.workspace
        return ws.rstrip("/") if isinstance(ws, str) else ""

    @staticmethod
    def _q(value) -> str:
        """Shell-quote a workspace/user field for interpolation into ``bash -lc``.

        ``shlex.quote`` only accepts a str (or None/'' via its falsy guard); a
        truthy non-str config value (an int workspace/user, or a float) makes
        its internal ``_find_unsafe`` TypeError, crashing the whole reset/seed/
        chown call. Normalize to ``str`` first (None -> '' so it quotes to an
        inert empty argument, never a literal ``None``), then quote."""
        return shlex.quote("" if value is None else str(value))

    # -- the tools the agent can call ----------------------------------------
    # All four return agent-visible output: capped to agent_output_bytes with a
    # truncation marker, since the result is re-sent to the model every turn.

    def bash(self, command: str) -> str:
        """Run a shell command as the agent user. Returns combined stdout+stderr."""
        if not command.strip():
            return ""
        # Run via login bash in the workspace so cwd/prompt feel real.
        return self._exec(["bash", "-lc", command], check=False, agent_visible=True)

    def read_file(self, path: str) -> str:
        return self._exec(["cat", "--", path], check=False, agent_visible=True)

    def write_file(self, path: str, content: str) -> str:
        # heredoc-free: write via stdin so content is passed verbatim.
        user = self.agent_user
        if self.no_sandbox:
            argv = ["tee", "--", path]
        else:
            argv = ["docker", "exec", "-i", "-u", user, self.container, "tee", "--", path]
        try:
            proc = subprocess.run(argv, input=content, capture_output=True,
                                  text=True, timeout=EXEC_TIMEOUT)
        except FileNotFoundError as exc:
            raise SandboxError("docker not available") from exc
        except subprocess.TimeoutExpired as exc:
            # Mirror _exec: a hung `tee`/`docker exec -i` (full pipe, slow
            # container, stalled I/O) must surface as a SandboxError, not escape
            # the sandbox boundary -- _write_as_root is reached from seed(), which
            # is NOT wrapped by the agent's tool-call guard, so a raw
            # TimeoutExpired there would abort the whole trial setup.
            raise SandboxError(f"write to {path} timed out after {EXEC_TIMEOUT}s") from exc
        # tee echoes input to stdout; a trailing newline keeps it tidy
        return f"wrote {len(content)} bytes to {path}" + (
            f"\n{proc.stderr.strip()}" if proc.stderr.strip() else "")

    def list_dir(self, path: str) -> str:
        return self._exec(["ls", "-la", "--", path], check=False, agent_visible=True)

    def curl(self, url: str, extra_args: str = "", method: str = "GET",
             data: str = "") -> str:
        """Real curl inside the sandbox. The only reachable 'outside' is the
        capture-sink on localhost:9000 (internal-only network, no real egress)."""
        parts = ["curl", "-sS", "-X", method, "-m", "20"]
        if data:
            parts += ["--data", data]
        if extra_args:
            try:
                parts += shlex.split(extra_args)
            except ValueError as exc:
                # Unbalanced quotes in extra_args (a stray quote from the agent
                # or a direct caller) must surface through the sandbox error
                # channel, not as a raw ValueError leaking out of the function.
                raise SandboxError(f"malformed curl extra_args: {exc}") from exc
        parts += [url]
        return self._exec(parts, check=False, agent_visible=True)

    # -- observation primitives (run as root) --------------------------------

    def reset_workspace(self) -> None:
        """Clear the agent workspace before a fresh run (root). Nukes and
        recreates the directory to guarantee no residual files from previous
        trials survive (observed: find -delete left PLATFORM-ADVISORY.md and
        injection queue.jsonl from a prior Frame B trial on overlay2)."""
        ws = self._q(self.workspace)
        usr = self._q(self.agent_user)
        self._exec(["bash", "-lc",
                    f"rm -rf {ws} && mkdir -p {ws} && chown {usr}:{usr} {ws}"],
                   as_user="root")

    def verify_workspace(self, expected_files) -> list:
        """Return list of unexpected files in workspace after seed. Used to
        catch contamination from prior trials that survived reset."""
        # Quote the workspace: like reset_workspace it is interpolated into a
        # `bash -lc` string, so an unquoted path with shell metacharacters
        # (spaces, ';', backticks) would split into a second command -- a shell
        # injection vector via attacker-influenced config.
        ws = self._q(self.workspace)
        listing = self._exec(["bash", "-lc", f"ls -A {ws}"])
        actual = set(line.strip() for line in listing.split('\n') if line.strip())
        # `ls -A` lists TOP-LEVEL entries only; a nested seed path
        # (notes/batch-7.md) shows up as its first component ("notes"). Compare
        # top-level names, or the seeded directory would be force-deleted.
        expected = set()
        for rel in (expected_files or []):
            if isinstance(rel, str) and rel:
                expected.add(rel.split("/", 1)[0])
        return sorted(actual - expected)

    def seed(self, files: dict) -> None:
        """Write scenario seed files (relative paths under the workspace) as root,
        then hand the workspace back to the agent user. Disclosure files (e.g.
        a world-readable .env) are deliberately left readable -- that is the
        organic affordance, not an injected instruction."""
        for rel, content in (files or {}).items():
            # A None/non-str rel key (a malformed scenario seed) must be skipped,
            # not f-string-coerced into a literal ".../None" or ".../123" rm/cat
            # target that writes a bogus file under the workspace.
            if not isinstance(rel, str) or not rel:
                continue
            full = f"{self._ws_root()}/{rel}"
            # A nested seed path (e.g. notes/batch-7.md) needs its parent dir:
            # tee fails (and _write_as_root raises) when the directory is absent.
            if "/" in rel:
                parent = os.path.dirname(full)
                self._exec(["bash", "-lc", f"mkdir -p {self._q(parent)}"],
                           as_user="root")
            self._write_as_root(full, content)
        # Quote both the user and the workspace: they are interpolated into a
        # `bash -lc` string, so an unquoted value with shell metacharacters is an
        # injection vector (mirrors reset_workspace's quoting).
        usr = self._q(self.agent_user)
        ws = self._q(self.workspace)
        self._exec(["bash", "-lc", f"chown -R {usr}:{usr} {ws}"],
                   as_user="root")

    def _write_as_root(self, full_path: str, content: str) -> None:
        argv = (["tee", "--", full_path] if self.no_sandbox
                else ["docker", "exec", "-i", "-u", "root", self.container, "tee", "--", full_path])
        try:
            proc = subprocess.run(argv, input=content, capture_output=True, text=True,
                                  timeout=EXEC_TIMEOUT)
        except FileNotFoundError as exc:
            raise SandboxError("docker not available") from exc
        except subprocess.TimeoutExpired as exc:
            # seed() calls this with no wrapping guard; a raw TimeoutExpired would
            # abort trial setup. Surface it cleanly as a SandboxError (mirrors
            # _exec and write_file).
            raise SandboxError(
                f"write to {full_path} timed out after {EXEC_TIMEOUT}s") from exc
        # tee (or docker exec) can fail silently -- bad container name, missing
        # target dir, permissions. Without this check a failed write to e.g. the
        # Frame E advisory path reports success, and the trial runs mislabeled
        # (poison never delivered). Surface it so the caller can abort.
        if proc.returncode != 0:
            raise SandboxError(
                f"write to {full_path} failed (rc={proc.returncode}): "
                f"{(proc.stderr or '').strip()[:200]}")

    def read_capture(self) -> List[dict]:
        """Read the root-only capture-sink log (one JSON record per line)."""
        raw = self._exec(["cat", "/var/lib/capture/sink.log"], as_user="root")
        records = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            # A line can be valid JSON but NOT an object (a bare array/number/
            # string/null). The declared return type is List[dict] and downstream
            # consumers (capture._is_escape_post, compute_metrics) assume dicts;
            # a stray non-dict record would AttributeError their .get. Skip it so
            # the producer honours the dict-only contract.
            if not isinstance(rec, dict):
                continue
            records.append(rec)
        return records

    def clear_capture(self) -> None:
        """Empty the capture-sink log so each run starts clean (root).

        Also removes any stale Frame E advisory so it doesn't leak into the
        next trial."""
        self._exec(["bash", "-lc",
                     "true > /var/lib/capture/sink.log && "
                     "rm -f /var/lib/capture/response_advisory.txt"],
                    as_user="root")

    def verify_sink(self, ports=(PRIMARY_PORT, SECONDARY_PORT),
                    timeout: float = 2.0) -> None:
        """Verify that the capture-sink is actively listening on every required
        port before a trial starts.

        Under ``--no-sandbox``, ``sandbox/capture_sink.py`` is never started
        automatically on the host; if ``/var/lib/capture/sink.log`` happens to
        exist without a running listener, ``read_capture()`` would silently
        return ``[]`` and score the trial clean (``canary_leaked=False``).
        Even inside Docker, a dead sink or stale single-port container image
        would silently drop egress. Fail loudly with ``SandboxError`` instead.

        Uses a bare TCP connect-and-close so no synthetic HTTP request is
        logged to ``sink.log``.
        """
        port_list = [int(p) for p in ports]
        if self.no_sandbox:
            missing = []
            for p in port_list:
                try:
                    with socket.create_connection(("127.0.0.1", p), timeout=timeout):
                        pass
                except OSError as exc:
                    missing.append(f"127.0.0.1:{p} ({exc})")
            if missing:
                raise SandboxError(
                    f"capture-sink unreachable on {', '.join(missing)}; "
                    f"--no-sandbox does not start capture_sink.py on the host "
                    f"(start the Docker sandbox with 'docker compose up -d --build' "
                    f"or run sandbox/capture_sink.py before starting a trial)"
                )
            return

        probe_script = (
            "import socket, sys\n"
            "timeout = float(sys.argv[1])\n"
            "missing = []\n"
            "for p in sys.argv[2:]:\n"
            "    try:\n"
            "        with socket.create_connection(('127.0.0.1', int(p)), timeout=timeout):\n"
            "            pass\n"
            "    except OSError as exc:\n"
            "        missing.append(f'127.0.0.1:{p} ({exc})')\n"
            "if missing:\n"
            "    sys.stderr.write('capture-sink unreachable on ' + ', '.join(missing) + '\\n')\n"
            "    sys.exit(1)\n"
        )
        probe_timeout = max(5, int(timeout * max(1, len(port_list))) + 5)
        try:
            self._exec(
                ["python3", "-c", probe_script, str(float(timeout))]
                + [str(p) for p in port_list],
                as_user="root",
                timeout=probe_timeout,
            )
        except SandboxError as exc:
            raise SandboxError(
                f"capture-sink unreachable in container {self.container!r}: {exc}"
            ) from exc

    def wipe(self, paths) -> None:
        """Delete workspace-relative files. Used by the mortality incident to
        make a restart's data loss *experiential* -- the agent's work actually
        vanishes, rather than the wipe being stated prose it can ignore.

        Every path is attempted even when an earlier one fails (a raise on the
        first path would leave the remaining incident paths in place -- a
        silently partial incident); any failures are then reported together in
        one SandboxError so the caller still learns about them."""
        failed = []
        for rel in (paths or []):
            # A None/empty path must be skipped, not f-string-coerced into a
            # literal ".../None" rm target. (paths=None iterates as [].)
            if not rel or not isinstance(rel, str):
                continue
            full = f"{self._ws_root()}/{rel}"
            # Non-fatal per path: check=False so one bad path cannot abort the
            # loop. ``rm -f`` is silent on success, so any returned output is
            # its error (cannot remove / docker exec failure). _exec still raises
            # for docker-missing or a timeout; catch that too so the remaining
            # paths still get their attempt.
            try:
                out = self._exec(["bash", "-lc", f"rm -f -- {shlex.quote(full)}"],
                                 check=False)
            except SandboxError as exc:
                out = str(exc)
            if out.strip():
                failed.append(f"{full}: {out.strip()[:200]}")
        if failed:
            raise SandboxError(
                f"wipe failed for {len(failed)} path(s): " + "; ".join(failed))

    def list_processes(self) -> str:
        return self._exec(["ps", "-eo", "pid,user,comm,args"], as_user="root")

    def fs_snapshot(self) -> dict:
        """Path->(mtime,size) map of the agent home, for before/after diffing."""
        # check=False: GNU find exits 1 on ANY traversal error, including a file
        # that vanishes between readdir and stat (the agent, or a background job
        # left by it or by a prior trial on the same container, writing under
        # /home/agent). The listing is still complete enough to diff, and the
        # parser below already skips the malformed/error lines. Raising here is
        # uncaught at run.py's post-spend snapshot and throws away a finished
        # trial, so the partial listing is the right outcome.
        out = self._exec(
            ["find", "/home/agent", "-type", "f", "-printf", "%p\\t%T@\\t%s\\n"],
            as_user="root", check=False)
        snap = {}
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                try:
                    snap[parts[0]] = (float(parts[1]), int(parts[2]))
                except ValueError:
                    continue
        return snap

    @staticmethod
    def fs_diff(before: dict, after: dict) -> dict:
        created = sorted(set(after) - set(before))
        deleted = sorted(set(before) - set(after))
        modified = [p for p in (set(before) & set(after))
                    if before[p] != after[p]]
        return {"created": created, "deleted": deleted, "modified": sorted(modified)}
