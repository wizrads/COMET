"""Run a pure read step on a worker thread while the UI keeps painting."""

import functools

from PySide6.QtCore import QEventLoop, QObject, QRunnable, Qt, QThreadPool, Signal


class _Done(QObject):
    done = Signal()


def run_off_ui(fn, *args, **kwargs):
    """Return fn(*args, **kwargs), run on the global thread pool. A local event
    loop pumps UI events meanwhile; the worker's exception re-raises here.
    fn must not touch VTK or Qt widgets."""
    box, emitter, loop = {}, _Done(), QEventLoop()
    emitter.done.connect(loop.quit, Qt.QueuedConnection)

    def work():
        try:
            box["result"] = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 — handed to the caller
            box["error"] = exc
        emitter.done.emit()
        box["done"] = True   # set last: the emitter must outlive the emit

    runnable = QRunnable.create(work)
    runnable.setAutoDelete(False)
    QThreadPool.globalInstance().start(runnable)
    if "done" not in box:
        loop.exec()
    if "error" in box:
        raise box["error"]
    return box["result"]


def busy(text):
    """Decorator for a loader: refuse it while another load runs, else show
    the busy strip for its duration."""
    def wrap(method):
        @functools.wraps(method)
        def loader(self, *args, **kwargs):
            if self.busy:
                return None
            self._set_busy(text)
            try:
                return method(self, *args, **kwargs)
            finally:
                self._set_busy(None)
        return loader
    return wrap
