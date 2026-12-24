"""
pipeline/stdout_router.py
=========================
Per-thread capture of ``print`` output, for the GUI worker threads.

Why this exists. The GUI used to wrap the pipeline functions in
``contextlib.redirect_stdout(io.StringIO())`` inside a ``QThread``. Two
defects, both visible on the multi-minute runs (full case, deploy):

1. the text reached the log only when the function *returned*, so during the
   VMTK centerline or the deploy the log stayed empty and the user could not
   tell progress from a hang;
2. ``redirect_stdout`` swaps the **process-wide** ``sys.stdout``: with two
   workers alive at once (e.g. a preprocess step and a deploy) each one
   received the other's output, and the first to finish restored a stale
   stream, silently muting the second.

``capture`` installs one proxy on ``sys.stdout``/``sys.stderr`` that routes
each ``write`` by the calling thread: a thread with a registered callback gets
its lines (one call per complete line, so the GUI can emit a signal per line,
live); every other thread, the main GUI thread included, still writes to the
real stream. The proxy is installed by the first active capture and removed by
the last one, so outside a run ``sys.stdout`` is the untouched original.

No Qt import: it is tested headlessly (``tests/test_pipeline.py``).
"""

import sys
import threading
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Optional, TextIO

#: Guards the registry and the install/uninstall of the proxies.
_LOCK = threading.RLock()
#: thread id -> line sink of the active capture of that thread.
_SINKS: Dict[int, "_LineBuffer"] = {}
#: Real streams saved while the proxies are installed (None otherwise).
_ORIGINALS: Optional[Dict[str, TextIO]] = None


class _LineBuffer:
    """Accumulates text and hands complete lines to a callback.

    Args:
        callback: called with each complete line, without its newline.
    """

    def __init__(self, callback: Callable[[str], None]) -> None:
        self._callback = callback
        self._partial = ""

    def feed(self, text: str) -> None:
        """Add ``text``; emit every line completed by it."""
        self._partial += text
        # splitlines would also split on \x0b, \x0c and unicode separators
        # that a log message may legitimately contain: split on \n only.
        *lines, self._partial = self._partial.split("\n")
        for line in lines:
            self._callback(line.rstrip("\r"))

    def flush_partial(self) -> None:
        """Emit the trailing text that had no newline (end of capture)."""
        if self._partial.strip():
            self._callback(self._partial.rstrip("\r"))
        self._partial = ""


class _RoutingStream:
    """File-like proxy that sends writes to the calling thread's capture."""

    def __init__(self, name: str, original: TextIO) -> None:
        self._name = name
        self._original = original

    def write(self, text: str) -> int:
        sink = _SINKS.get(threading.get_ident())
        if sink is None:
            return self._original.write(text)
        sink.feed(text)
        return len(text)

    def flush(self) -> None:
        # Nothing is buffered on the capturing side beyond a partial line,
        # which is emitted when the capture ends.
        sink = _SINKS.get(threading.get_ident())
        if sink is None:
            self._original.flush()

    def __getattr__(self, item):
        # isatty(), encoding, fileno()... of the real stream, for libraries
        # that inspect sys.stdout.
        return getattr(self._original, item)


def _install() -> None:
    global _ORIGINALS
    if _ORIGINALS is not None:
        return
    _ORIGINALS = {"stdout": sys.stdout, "stderr": sys.stderr}
    sys.stdout = _RoutingStream("stdout", sys.stdout)
    sys.stderr = _RoutingStream("stderr", sys.stderr)


def _uninstall() -> None:
    global _ORIGINALS
    if _ORIGINALS is None:
        return
    # Restore only what is still ours: if something else replaced the stream
    # meanwhile (pytest's capsys), leave it alone.
    if isinstance(sys.stdout, _RoutingStream):
        sys.stdout = _ORIGINALS["stdout"]
    if isinstance(sys.stderr, _RoutingStream):
        sys.stderr = _ORIGINALS["stderr"]
    _ORIGINALS = None


@contextmanager
def capture(callback: Callable[[str], None]) -> Iterator[None]:
    """Route this thread's ``print`` output to ``callback``, line by line.

    Args:
        callback: receives each complete line (no trailing newline) as soon as
            it is written. It runs in the capturing thread: in the GUI it
            emits a Qt signal, which is thread-safe.

    Yields:
        None. On exit a trailing line without newline is flushed, also when
        the body raised.
    """
    tid = threading.get_ident()
    sink = _LineBuffer(callback)
    with _LOCK:
        if tid in _SINKS:
            raise RuntimeError("stdout capture already active in this thread")
        _SINKS[tid] = sink
        _install()
    try:
        yield
    finally:
        sink.flush_partial()
        with _LOCK:
            _SINKS.pop(tid, None)
            if not _SINKS:
                _uninstall()


def active_captures() -> List[int]:
    """Thread ids with an active capture (diagnostics and tests)."""
    with _LOCK:
        return sorted(_SINKS)
