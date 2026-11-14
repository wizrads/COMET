"""Panels and workspace interface for FLASH TPS.

Drop a ``.py`` file subclassing :class:`BasePanel` into ``extensions/`` to add
a new tab automatically at startup, or register a panel directly with
``window.register_panel(MyPanel)``. Every panel accesses the loaded CT, dose,
structures, and UHDR settings through ``self.workspace`` (:class:`WorkspaceAPI`).
"""

from panels.base import BasePanel
from panels.collimator import CollimatorPanel
from panels.ct_viewer import CTViewerPanel
from panels.dvh import DVHPanel
from panels.home import HomePanel
from panels.monte_carlo import MonteCarloPanel
from panels.workspace import WorkspaceAPI

__all__ = [
    "BasePanel",
    "WorkspaceAPI",
    "HomePanel",
    "CTViewerPanel",
    "CollimatorPanel",
    "MonteCarloPanel",
    "DVHPanel",
]
