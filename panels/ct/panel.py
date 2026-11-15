"""CT panel: VTK 2x2 MPR + 3D viewer with a collapsible clinical sidebar.

CTViewerPanel combines focused mixins for loading, views, interaction,
structures, contouring, dose, normalization, and RCF film registration.
"""

import contextlib

import vtk
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

import theme
from panels.base import BasePanel, NoScrollSpinBox, SIDEBAR_MIN_WIDTH, stabilize_sidebar_scroll
from panels.ct.contouring import ContouringMixin
from panels.ct.dose import DoseMixin
from panels.ct.film import FilmMixin
from panels.ct.interaction import InteractionMixin
from panels.ct.loading import LoadingMixin
from panels.ct.normalization import NormalizationMixin
from panels.ct.structures import StructuresMixin
from panels.ct.views import PRESET_KEYS, WINDOWING_PRESETS, ViewsMixin  # noqa: F401

# Height in logical pixels reserved above each 2D MPR viewport for its slice bar.
_BAR_H = 26

VIEWPORTS = {
    "Axial":    (0.0, 0.5, 0.5, 1.0),
    "Coronal":  (0.5, 0.5, 1.0, 1.0),
    "Sagittal": (0.0, 0.0, 0.5, 0.5),
    "3D":       (0.5, 0.0, 1.0, 0.5),
}

# Radiology viewports stay dark in both themes to preserve diagnostic HU contrast:
# #0a0c0f in dark mode, #0b0d10 in light mode.
_VIEWPORT_BG = {
    "dark":  (10 / 255.0, 12 / 255.0, 15 / 255.0),
    "light": (11 / 255.0, 13 / 255.0, 16 / 255.0),
}

_BAR_ACCENTS = {
    "dark":  {"Axial": "#60a5fa", "Coronal": "#34d399", "Sagittal": "#f87171"},
    "light": {"Axial": "#2563eb", "Coronal": "#059669", "Sagittal": "#dc2626"},
}


class _VtkArea(QWidget):
    """Container holding the VTK widget and per-MPR slice-bar strips."""

    def __init__(self, reposition_fn):
        super().__init__()
        self._reposition_fn = reposition_fn
        self.setMinimumSize(200, 200)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_fn()


class CTViewerPanel(
    LoadingMixin,
    ViewsMixin,
    InteractionMixin,
    StructuresMixin,
    ContouringMixin,
    DoseMixin,
    NormalizationMixin,
    FilmMixin,
    BasePanel,
):
    title = "CT"
    busy_changed = Signal(bool)

    def _build(self):
        # ---- Render batching & lifecycle ----
        self._render_depth = 0
        self._render_pending = False
        self._render_queued = False
        self._cleaned_up = False
        self._last_emitted_busy = False
        self._active_slice_planes = []

        # ---- Volume / MPR / 3D state ----
        self.image = None
        self.reader = None
        self.F = [1, 0, 0]
        self.G = [0, 1, 0]
        self.N = [0, 0, 1]
        self.views = {}
        self.slice_planes = {}
        self.image_style = None
        self.trackball_style = None
        self.show_rulers = True
        self._surface_iso_dirty = False

        # ---- Structures & dose ----
        self.structures = {}
        self.ptv_name = None
        self.rtstruct_path = None
        self._rtdose_path = None
        self._nifti_seg_path = None
        self._dose_rate_Ttotal = None
        self._rtstruct_ds = None
        self._dose_ds = None
        self.dose_image = None
        self.dose_reslices = {}
        self.dose_actors = {}
        self.dose_volume_actor = None
        self._dose_3d_opacity_tf = None
        self._dose_3d_color_tf = None
        self.isodose_actors = {}
        self.isodose_legend_actors = {}
        self._max_dose = 1.0
        self._isodose_levels = list(self._ISODOSE_LEVELS)
        self._isodose_dr_levels = list(self._ISODOSE_DR_DEFAULTS)
        self._isodose_body_name: str | None = None
        self._isodose_body_reslices: dict = {}

        # ---- Reference point / normalization ----
        self.ref_anchor_mode = "centroid"
        self.ref_structure_name = None
        self.ref_dvh_stat = "D95"
        self.ref_target_pct = 100.0
        self.ref_point_world = None
        self.ref_point_voxel = None
        self.ref_point_actor = None
        self.ref_dose_scale_factor = 1.0
        self.ref_point_radius_mm = 2.0
        self.ref_point_anchor_value = None
        self.prescription_dose = 2.0

        # ---- RCF film overlay ----
        self.rcf_image_path = None
        self.rcf_image = None
        self.rcf_actor = None
        self.rcf_image_dims = (0, 0)
        self.rcf_film_coronal_index = None
        self.rcf_direction_cosines = None

        self.dicom_series_path = None
        self.ct_path = None

        # ---- Interactive contouring ----
        self.contour_volumes = {}
        self.contour_axis_hint = {}
        self._contour_active = None
        self._contour_stroke = None
        self._contour_undo = []
        self._contour_last_slice = None

        # ---- Main layout ----
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self._main_splitter = None

        # ---- Sidebar ----
        sidebar_inner = QWidget()
        sb = QVBoxLayout(sidebar_inner)
        sb.setContentsMargins(6, 6, 6, 6)
        sb.setSpacing(4)
        self._restoring = False
        self.busy = False
        self.sections, lay, group = {}, {}, []
        for key in ("data", "view", "structures", "dose", "more"):
            self.sections[key], lay[key] = self._collapsible_section(
                key.title(), sb, expanded=key == "data", group=group
            )
        self._build_loading_section(lay["data"])
        self._build_views_section(lay["view"])
        self._build_structures_section(lay["structures"])
        self._build_contouring_section(lay["structures"])
        self._build_dose_section(lay["dose"])
        self._build_normalization_section(lay["dose"])
        for build in (
            self._build_film_section,
            self._build_trim_section,
            self._build_flip_section,
            self._build_export_section,
        ):
            build(lay["more"])
        sb.addStretch()

        # ---- VTK column: compact preset/camera strip + 2x2 viewports ----
        outer_vtk = QWidget()
        outer_vtk_vbox = QVBoxLayout(outer_vtk)
        outer_vtk_vbox.setContentsMargins(0, 0, 0, 0)
        outer_vtk_vbox.setSpacing(0)

        self._ct_toolbar = QFrame()
        self._ct_toolbar.setObjectName("ctToolbar")
        tb_layout = QHBoxLayout(self._ct_toolbar)
        tb_layout.setContentsMargins(6, 2, 6, 2)
        tb_layout.setSpacing(3)

        preset_lbl = QLabel("Window")
        preset_lbl.setObjectName("mutedLabel")
        preset_lbl.setToolTip("CT window/level presets (keys 1–4)")
        tb_layout.addWidget(preset_lbl)
        for preset_name in ("Soft Tissue", "Lung", "Bone", "Brain"):
            wl, ww = WINDOWING_PRESETS[preset_name]
            btn_p = QPushButton(preset_name)
            btn_p.setCursor(Qt.PointingHandCursor)
            btn_p.setToolTip(f"{preset_name} — WL {wl} HU, WW {ww} HU")
            btn_p.clicked.connect(
                lambda _checked=False, n=preset_name: self._apply_preset(
                    *WINDOWING_PRESETS[n]
                )
            )
            tb_layout.addWidget(btn_p)

        vsep = QFrame()
        vsep.setObjectName("toolbarSep")
        vsep.setFrameShape(QFrame.VLine)
        vsep.setFrameShadow(QFrame.Plain)
        vsep.setFixedSize(1, 14)
        tb_layout.addWidget(vsep)

        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setObjectName("compactButton")
        btn_zoom_in.setFixedWidth(28)
        btn_zoom_in.setCursor(Qt.PointingHandCursor)
        btn_zoom_in.setToolTip("Zoom in MPR views (Shift+scroll or right-drag)")
        btn_zoom_in.clicked.connect(self._on_zoom_in)
        tb_layout.addWidget(btn_zoom_in)

        btn_zoom_out = QPushButton("−")
        btn_zoom_out.setObjectName("compactButton")
        btn_zoom_out.setFixedWidth(28)
        btn_zoom_out.setCursor(Qt.PointingHandCursor)
        btn_zoom_out.setToolTip("Zoom out MPR views")
        btn_zoom_out.clicked.connect(self._on_zoom_out)
        tb_layout.addWidget(btn_zoom_out)

        btn_reset_cam = QPushButton("Fit")
        btn_reset_cam.setCursor(Qt.PointingHandCursor)
        btn_reset_cam.setToolTip("Fit image to viewport in all views")
        btn_reset_cam.clicked.connect(self._on_reset_camera_all)
        tb_layout.addWidget(btn_reset_cam)
        tb_layout.addStretch()
        outer_vtk_vbox.addWidget(self._ct_toolbar)

        # ---- _VtkArea + slice bars ----
        self._vtk_area = _VtkArea(self._reposition_overlay_bars)
        outer_vtk_vbox.addWidget(self._vtk_area, 1)

        self._slice_bar_widgets = {}
        self._slice_bar_labels = {}
        self._ovl_sliders = {}
        self._ovl_spinboxes = {}

        for view_name in ("Axial", "Coronal", "Sagittal"):
            bar, lbl, sl, sp = self._make_slice_bar(view_name)
            self._slice_bar_widgets[view_name] = bar
            self._slice_bar_labels[view_name] = lbl
            self._ovl_sliders[view_name] = sl
            self._ovl_spinboxes[view_name] = sp
            sl.valueChanged.connect(
                lambda v, n=view_name: self._on_ovl_slice_slider(n, v)
            )
            sp.valueChanged.connect(
                lambda v, n=view_name: self._on_ovl_slice_spinbox(n, v)
            )

        # ---- VTK render window & interactor ----
        self.vtk_widget = QVTKRenderWindowInteractor(self._vtk_area)
        self.render_window = self.vtk_widget.GetRenderWindow()
        self.iren = self.render_window.GetInteractor()
        self.iren.SetDesiredUpdateRate(30.0)
        self.iren.SetStillUpdateRate(0.001)

        bg = self._viewport_bg()
        self.ren_axial = self._make_renderer(VIEWPORTS["Axial"], bg=bg)
        self.ren_coronal = self._make_renderer(VIEWPORTS["Coronal"], bg=bg)
        self.ren_sagittal = self._make_renderer(VIEWPORTS["Sagittal"], bg=bg)
        self.ren_3d = self._make_renderer(VIEWPORTS["3D"], bg=bg)

        self.image_style = vtk.vtkInteractorStyleImage()
        self.image_style.SetInteractionModeToImage2D()

        self._drag_renderer = None
        self._drag_left = False
        self._drag_right = False
        self._drag_middle = False
        self._last_xy = (0, 0)

        self.iren.SetInteractorStyle(self.image_style)
        self.iren.RemoveObservers("CharEvent")
        self.iren.RemoveObservers("KeyPressEvent")
        self._obs_tags = {}
        observers = [
            ("MouseWheelForwardEvent", self._on_scroll_forward, 100.0),
            ("MouseWheelBackwardEvent", self._on_scroll_backward, 100.0),
            ("MouseMoveEvent", self._on_mouse_move, 100.0),
            ("LeftButtonPressEvent", self._on_button_press, 100.0),
            ("RightButtonPressEvent", self._on_button_press, 100.0),
            ("MiddleButtonPressEvent", self._on_button_press, 100.0),
            ("LeftButtonReleaseEvent", self._on_button_release, 100.0),
            ("RightButtonReleaseEvent", self._on_button_release, 100.0),
            ("MiddleButtonReleaseEvent", self._on_button_release, 100.0),
            ("EndInteractionEvent", self._on_interaction_end, 100.0),
            ("KeyPressEvent", self._on_key_press, 0.0),
        ]
        for event_name, callback, priority in observers:
            self._obs_tags[event_name] = self.iren.AddObserver(
                event_name, callback, priority
            )

        # ---- Sidebar scroll + pinned busy strip ----
        scroll = QScrollArea()
        scroll.setWidget(sidebar_inner)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(SIDEBAR_MIN_WIDTH)
        stabilize_sidebar_scroll(scroll)

        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)

        self._busy_strip = QWidget()
        strip = QVBoxLayout(self._busy_strip)
        strip.setContentsMargins(8, 4, 8, 4)
        strip.setSpacing(3)
        self._busy_label = QLabel()
        self._busy_label.setObjectName("mutedLabel")
        bar = QProgressBar()
        bar.setRange(0, 0)
        bar.setFixedHeight(4)
        bar.setTextVisible(False)
        strip.addWidget(self._busy_label)
        strip.addWidget(bar)
        self._busy_strip.hide()
        side.addWidget(self._busy_strip)
        side.addWidget(scroll, 1)

        self._main_splitter = self._make_sidebar_splitter(outer_vtk, sidebar)
        main_layout.addWidget(self._main_splitter)

        self._apply_chrome_theme()
        self.app.statusBar().showMessage("Ready — Load CT to begin")

    def _make_slice_bar(self, view_name):
        bar = QWidget(self._vtk_area)
        bar.setAttribute(Qt.WA_TranslucentBackground, False)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(8, 1, 6, 1)
        bl.setSpacing(6)

        lbl = QLabel(view_name)
        font = lbl.font()
        font.setPointSize(11)
        font.setWeight(QFont.DemiBold)
        lbl.setFont(font)
        lbl.setFixedWidth(52)
        bl.addWidget(lbl)

        sl = self._make_slider(0, 0, 0)
        sl.setEnabled(False)
        sl.setFixedHeight(16)
        bl.addWidget(sl, 1)

        sp = NoScrollSpinBox()
        sp.setRange(1, 1)
        sp.setValue(1)
        sp.setEnabled(False)
        sp.setToolTip("Current slice (1-indexed)")
        sp.setFixedWidth(56)
        bl.addWidget(sp)

        bar.setFixedHeight(_BAR_H)
        bar.hide()
        return bar, lbl, sl, sp

    # ------------------------------------------------------------------
    # Busy & section helpers
    # ------------------------------------------------------------------

    def _on_busy_changed(self, busy, text=None):
        """Optional hook notified by ``LoadingMixin._set_busy``."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and isinstance(obj, QMessageBox):
            self._set_busy(None)
        return super().eventFilter(obj, event)

    def open_section(self, key):
        if not self._restoring:
            self.sections[key]._section_btn.setChecked(True)

    def open_section_for_loaded(self):
        if self.dose_image is not None:
            self.open_section("dose")
        elif self.structures:
            self.open_section("structures")
        elif self.image is not None:
            self.open_section("view")

    def _subheading(self, layout, text, tip):
        layout.addWidget(self._separator())
        lbl = QLabel(text)
        font = lbl.font()
        font.setWeight(QFont.DemiBold)
        lbl.setFont(font)
        lbl.setToolTip(tip)
        layout.addWidget(lbl)

    # ------------------------------------------------------------------
    # Render batching & theme
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _batch_render(self):
        """Coalesce nested _render() calls into a single OpenGL Render()."""
        self._render_depth = getattr(self, "_render_depth", 0) + 1
        try:
            yield
        except BaseException:
            if self._render_depth <= 1:
                self._render_pending = False
            raise
        finally:
            self._render_depth = max(0, self._render_depth - 1)
        if self._render_depth == 0 and getattr(self, "_render_pending", False):
            self._render_pending = False
            self._render()

    def _render(self):
        """Render immediately, or defer until the active _batch_render() exits."""
        if getattr(self, "_cleaned_up", False) or not hasattr(self, "render_window"):
            return
        if getattr(self, "_render_depth", 0) > 0:
            self._render_pending = True
            return
        self._render_pending = False
        self.render_window.Render()

    def _render_soon(self):
        """Coalesce deferred resize/show redraws onto the next event-loop turn."""
        if getattr(self, "_cleaned_up", False) or not hasattr(self, "render_window"):
            return
        if getattr(self, "_render_queued", False):
            return
        self._render_queued = True

        def _flush():
            self._render_queued = False
            self._render()

        QTimer.singleShot(0, _flush)

    @staticmethod
    def _viewport_bg():
        mode = theme.current_mode() if hasattr(theme, "current_mode") else "dark"
        return _VIEWPORT_BG.get(mode, _VIEWPORT_BG["dark"])

    def _apply_chrome_theme(self):
        c = theme.current_colors()
        mode = theme.current_mode()
        accents = _BAR_ACCENTS.get(mode, _BAR_ACCENTS["dark"])

        if hasattr(self, "_busy_strip"):
            self._busy_strip.setStyleSheet(
                f"background: {c['bg_alt']}; border-bottom: 1px solid {c['border']};"
            )
        for name, bar in getattr(self, "_slice_bar_widgets", {}).items():
            right_border = (
                f" border-right: 1px solid {c['border']};"
                if name in ("Axial", "Sagittal") else ""
            )
            bar.setStyleSheet(
                f"QWidget {{ background: {c['bg_alt']};"
                f" border-bottom: 1px solid {c['border']};{right_border} }}"
                f" QLabel {{ border: none; background: transparent; }}"
                f" QSlider {{ border: none; background: transparent; }}"
            )
            lbl = self._slice_bar_labels.get(name)
            if lbl is not None:
                lbl.setStyleSheet(
                    f"color: {accents[name]}; background: transparent; border: none;"
                )

    def on_theme_changed(self):
        """Refresh toolbar/slice-bar palette and radiology viewport backgrounds."""
        self._apply_chrome_theme()
        bg = self._viewport_bg()
        for attr in ("ren_axial", "ren_coronal", "ren_sagittal", "ren_3d"):
            ren = getattr(self, attr, None)
            if ren is not None:
                ren.SetBackground(*bg)
        if self.isVisible():
            self._render()

    # ------------------------------------------------------------------
    # Renderer & overlay slice-bar geometry
    # ------------------------------------------------------------------

    def _make_renderer(self, viewport, bg=None):
        if bg is None:
            bg = self._viewport_bg()
        ren = vtk.vtkRenderer()
        ren.SetViewport(*(float(v) for v in viewport))
        ren.SetBackground(*(float(v) for v in bg))
        self.render_window.AddRenderer(ren)
        return ren

    def _reposition_overlay_bars(self):
        """Sync VTK widget geometry, inset MPR viewports, and place slice bars."""
        if getattr(self, "_cleaned_up", False):
            return
        if not hasattr(self, "_vtk_area") or not hasattr(self, "vtk_widget"):
            return
        W = self._vtk_area.width()
        H = self._vtk_area.height()
        if W <= 0 or H <= 0:
            return

        self.vtk_widget.setGeometry(0, 0, W, H)

        half_W = W // 2
        half_H = H // 2
        bars_shown = any(
            not b.isHidden() for b in self._slice_bar_widgets.values()
        )
        bar_px = _BAR_H if bars_shown else 0

        # Exact pixel-aligned VTK normalized coordinates (VTK y=0 is bottom).
        x_mid = half_W / W
        y_mid = (H - half_H) / H
        y_top_max = max(y_mid, (H - bar_px) / H)
        y_sag_max = max(0.0, (H - half_H - bar_px) / H)

        if hasattr(self, "ren_axial"):
            self.ren_axial.SetViewport(0.0, y_mid, x_mid, y_top_max)
            self.ren_coronal.SetViewport(x_mid, y_mid, 1.0, y_top_max)
            self.ren_sagittal.SetViewport(0.0, 0.0, x_mid, y_sag_max)
            self.ren_3d.SetViewport(x_mid, 0.0, 1.0, y_mid)

        bar_positions = {
            "Axial":    (0, 0, half_W, _BAR_H),
            "Coronal":  (half_W, 0, W - half_W, _BAR_H),
            "Sagittal": (0, half_H, half_W, _BAR_H),
        }
        for name, (x, y, w, h) in bar_positions.items():
            bar = self._slice_bar_widgets.get(name)
            if bar is not None:
                bar.setGeometry(x, y, w, h)
                if bars_shown:
                    bar.raise_()

        self._render()
        self._render_soon()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render_soon()

    def showEvent(self, event):
        super().showEvent(event)
        self._render_soon()

    def cleanup(self):
        """Detach VTK observers/widgets/props cleanly and finalize OpenGL."""
        if getattr(self, "_cleaned_up", False):
            return
        self._cleaned_up = True

        iso_timer = getattr(self, "_iso_timer", None)
        if iso_timer is not None:
            iso_timer.stop()

        self._detach_slice_planes()

        sf = getattr(self, "surface_filter", None)
        if sf is not None:
            sf.SetInputData(None)

        if hasattr(self, "iren") and self.iren is not None:
            for tag in list(getattr(self, "_obs_tags", {}).values()):
                self.iren.RemoveObserver(tag)
            self._obs_tags.clear()

        for attr in ("ren_axial", "ren_coronal", "ren_sagittal", "ren_3d"):
            ren = getattr(self, attr, None)
            if ren is not None:
                ren.RemoveAllViewProps()

        if hasattr(self, "vtk_widget"):
            self.vtk_widget.Finalize()
