"""Run pure file/array work on Qt's thread pool while keeping the UI responsive."""

import functools

from PySide6.QtCore import (
    QCoreApplication, QEventLoop, QObject, QRunnable, Qt, QThreadPool, Signal,
)


class _FinishedEmitter(QObject):
    finished = Signal()


def run_off_ui(fn, *args, **kwargs):
    """Execute ``fn(*args, **kwargs)`` on ``QThreadPool.globalInstance()``.

    Pumps a local ``QEventLoop`` until the worker finishes, then returns the
    result or re-raises any worker exception on the calling thread.
    ``fn`` must not touch VTK objects or Qt widgets.
    """
    if QCoreApplication.instance() is None:
        return fn(*args, **kwargs)

    state = {"done": False}
    emitter = _FinishedEmitter()
    loop = QEventLoop()
    emitter.finished.connect(loop.quit, Qt.QueuedConnection)

    def _work():
        try:
            state["result"] = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 — re-raised on caller thread
            state["error"] = exc
        emitter.finished.emit()
        state["done"] = True  # set after emit so emitter stays alive during emit

    runnable = QRunnable.create(_work)
    runnable.setAutoDelete(False)
    QThreadPool.globalInstance().start(runnable)
    if not state["done"]:
        loop.exec()
    if "error" in state:
        raise state["error"]
    return state["result"]


def busy(text):
    """Bracket a loader with ``_set_busy(text)`` and refuse re-entrant loads."""
    def _decorate(method):
        @functools.wraps(method)
        def _wrapped(self, *args, **kwargs):
            if getattr(self, "busy", False):
                return None
            self._set_busy(text)
            try:
                return method(self, *args, **kwargs)
            finally:
                self._set_busy(None)

        _wrapped._is_busy_wrapped = True
        return _wrapped

    return _decorate
