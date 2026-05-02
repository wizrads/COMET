"""Panels for the CT Viewer app.

Each panel is a QWidget subclass of BasePanel and is added as a tab in the
main window. To add a new panel:

    from panels.base import BasePanel
    class MyPanel(BasePanel):
        title = "My Panel"
        def _build(self):
            ...

Then in gui_pyside.py register it alongside HomePanel/CTViewerPanel/MonteCarloPanel.
"""

from panels.base import BasePanel
from panels.home import HomePanel
from panels.ct_viewer import CTViewerPanel
from panels.monte_carlo import MonteCarloPanel

__all__ = ["BasePanel", "HomePanel", "CTViewerPanel", "MonteCarloPanel"]
