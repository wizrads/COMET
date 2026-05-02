"""Panels for the FLASH TPS app.

Each panel is a QWidget subclass of :class:`BasePanel` and is added as a tab
in the main window. To add a new panel:

    from panels.base import BasePanel
    class MyPanel(BasePanel):
        title = "My Panel"
        def _build(self):
            ...

Then register it in :mod:`main_window` alongside the existing panels.
"""

from panels.base import BasePanel
from panels.home import HomePanel
from panels.ct_viewer import CTViewerPanel
from panels.collimator import CollimatorPanel
from panels.monte_carlo import MonteCarloPanel
from panels.dvh import DVHPanel
from panels.ai import AIPanel

__all__ = [
    "BasePanel",
    "HomePanel",
    "CTViewerPanel",
    "CollimatorPanel",
    "MonteCarloPanel",
    "DVHPanel",
    "AIPanel",
]
