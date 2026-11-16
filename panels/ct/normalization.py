"""Normalization: reference point and dose normalization to Rx."""

import numpy as np
import vtk
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import utils
from panels.base import NoScrollDoubleSpinBox
from panels.ct.structures import _render_panel
from panels.uncertainty import compute_anchor_uncertainty_line

_INCOMPLETE_NUMERIC_SUFFIXES = (".", ",", "e", "E", "+", "-")


def defer_spinbox_typing(spinbox, idle_ms: int = 550):
    """Defer ``valueChanged`` while typing; auto-commit after ``idle_ms`` idle."""
    spinbox.setKeyboardTracking(False)
    timer = QTimer(spinbox)
    timer.setSingleShot(True)
    timer.setInterval(int(idle_ms))

    def _commit_if_complete():
        if not spinbox.isEnabled() or spinbox.isReadOnly():
            return
        raw = spinbox.cleanText().strip()
        if (
            raw
            and spinbox.hasAcceptableInput()
            and not raw.endswith(_INCOMPLETE_NUMERIC_SUFFIXES)
        ):
            spinbox.interpretText()

    timer.timeout.connect(_commit_if_complete)
    line_edit = spinbox.lineEdit()
    if line_edit is not None:
        line_edit.textEdited.connect(lambda _text: timer.start())
    spinbox.editingFinished.connect(timer.stop)
    spinbox.valueChanged.connect(timer.stop)
    spinbox._typing_idle_timer = timer
    return timer


def _fmt_radius_mm(r):
    txt = f"{float(r):.2f}".rstrip("0")
    return txt + "0" if txt.endswith(".") else txt


def _world_to_reslice_xy(axes, wx, wy, wz):
    inv = vtk.vtkMatrix4x4()
    vtk.vtkMatrix4x4.Invert(axes, inv)
    out_h = [0.0, 0.0, 0.0, 1.0]
    inv.MultiplyPoint([float(wx), float(wy), float(wz), 1.0], out_h)
    return float(out_h[0]), float(out_h[1])


class NormalizationMixin:
    def _build_normalization_section(self, dn):
        self._subheading(dn, "Dose Normalization", (
            "Relative prescription scaling (D_anchor = Target% × Rx). "
            "Rescales display and DVH only (not an absolute Gy/history calibration)."
        ))

        dn.addWidget(QLabel("Prescription (Rx)"))
        self.prescription_dose_spin = NoScrollDoubleSpinBox()
        self.prescription_dose_spin.setRange(0.0, 1.0e6)
        self.prescription_dose_spin.setDecimals(3)
        self.prescription_dose_spin.setSingleStep(0.5)
        self.prescription_dose_spin.setSuffix(" Gy")
        self.prescription_dose_spin.setValue(self.prescription_dose)
        self.prescription_dose_spin.setMaximumWidth(130)
        defer_spinbox_typing(self.prescription_dose_spin)
        self.prescription_dose_spin.valueChanged.connect(
            self._on_prescription_dose_changed
        )
        dn.addWidget(self.prescription_dose_spin)

        dn.addWidget(QLabel("Target (% of Rx)"))
        self.ref_target_spin = NoScrollDoubleSpinBox()
        self.ref_target_spin.setRange(0.0, 1000.0)
        self.ref_target_spin.setDecimals(1)
        self.ref_target_spin.setSingleStep(1.0)
        self.ref_target_spin.setSuffix(" %")
        self.ref_target_spin.setValue(self.ref_target_pct)
        self.ref_target_spin.setMaximumWidth(130)
        self.ref_target_spin.setToolTip(
            "Target dose at the anchor as a percentage of Rx (e.g. 95% sets D95 = 95% of Rx)."
        )
        defer_spinbox_typing(self.ref_target_spin)
        self.ref_target_spin.valueChanged.connect(self._on_ref_target_changed)
        dn.addWidget(self.ref_target_spin)

        dn.addWidget(QLabel("Normalization Anchor"))
        self.ref_anchor_combo = QComboBox()
        self.ref_anchor_combo.addItems([
            "Click point",
            "Structure centroid",
            "Structure DVH stat",
        ])
        self.ref_anchor_combo.setCurrentIndex(
            ("click", "centroid", "dvh_stat").index(self.ref_anchor_mode)
        )
        self.ref_anchor_combo.currentIndexChanged.connect(
            self._on_ref_anchor_mode_changed
        )
        dn.addWidget(self.ref_anchor_combo)

        self._ref_structure_row = QWidget()
        sr = QVBoxLayout(self._ref_structure_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(2)
        sr.addWidget(QLabel("Structure"))
        self.ref_structure_combo = QComboBox()
        self.ref_structure_combo.addItem("(None)")
        self.ref_structure_combo.currentIndexChanged.connect(
            self._on_ref_structure_changed
        )
        sr.addWidget(self.ref_structure_combo)
        dn.addWidget(self._ref_structure_row)

        self._ref_dvh_row = QWidget()
        dr = QVBoxLayout(self._ref_dvh_row)
        dr.setContentsMargins(0, 0, 0, 0)
        dr.setSpacing(2)
        dr.addWidget(QLabel("DVH Metric"))
        self.ref_dvh_stat_combo = QComboBox()
        self.ref_dvh_stat_combo.addItems([
            "D5", "D10", "D25", "D50", "D75", "D90", "D95", "D98", "D99", "Mean"
        ])
        self.ref_dvh_stat_combo.setCurrentText(self.ref_dvh_stat)
        self.ref_dvh_stat_combo.currentIndexChanged.connect(
            self._on_ref_dvh_stat_changed
        )
        dr.addWidget(self.ref_dvh_stat_combo)
        dn.addWidget(self._ref_dvh_row)

        self._ref_click_row_widget = QWidget()
        cwl = QVBoxLayout(self._ref_click_row_widget)
        cwl.setContentsMargins(0, 0, 0, 0)
        cwl.setSpacing(4)
        self.ref_point_btn = QPushButton("Place Reference Point")
        self.ref_point_btn.setCheckable(True)
        self.ref_point_btn.setToolTip(
            "Toggle on in 'Click point' mode, then click any MPR view "
            "to place or move the reference point."
        )
        self.ref_point_btn.toggled.connect(self._on_ref_point_toggle)
        cwl.addWidget(self.ref_point_btn)
        cwl.addWidget(QLabel("ROI Radius"))
        self.ref_point_radius_spin = NoScrollDoubleSpinBox()
        self.ref_point_radius_spin.setRange(0.1, 20.0)
        self.ref_point_radius_spin.setDecimals(2)
        self.ref_point_radius_spin.setSingleStep(0.1)
        self.ref_point_radius_spin.setSuffix(" mm")
        self.ref_point_radius_spin.setMaximumWidth(130)
        self.ref_point_radius_spin.setValue(self.ref_point_radius_mm)
        self.ref_point_radius_spin.setToolTip(
            "Spherical ROI radius for point and centroid averaging "
            "(use 0.2–0.5 mm for small-animal targets)."
        )
        defer_spinbox_typing(self.ref_point_radius_spin)
        self.ref_point_radius_spin.valueChanged.connect(
            self._on_ref_point_radius_changed
        )
        cwl.addWidget(self.ref_point_radius_spin)
        dn.addWidget(self._ref_click_row_widget)

        self.ref_point_lbl = QLabel("Click: not set")
        self.ref_point_lbl.setWordWrap(True)
        self.ref_point_lbl.setObjectName("mutedLabel")
        dn.addWidget(self.ref_point_lbl)

        self._btn_normalize = QPushButton("Normalize")
        self._btn_normalize.setObjectName("primaryButton")
        self._btn_normalize.setEnabled(False)
        self._btn_normalize.setToolTip(
            "Scale dose so the selected anchor equals Target % of Rx across MPR, 3D, and DVH."
        )
        self._btn_normalize.clicked.connect(self._on_normalize_clicked)
        dn.addWidget(self._btn_normalize)

        self._apply_ref_anchor_visibility()

    # ------------------------------------------------------------------
    # Reference Point / Dose Normalization
    # ------------------------------------------------------------------

    def _refresh_ref_structure_combo(self):
        if not hasattr(self, "ref_structure_combo"):
            return
        current = self.ref_structure_combo.currentText()
        self.ref_structure_combo.blockSignals(True)
        self.ref_structure_combo.clear()
        self.ref_structure_combo.addItem("(None)")
        for name in self.structures:
            self.ref_structure_combo.addItem(name)
        idx = self.ref_structure_combo.findText(current)
        self.ref_structure_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ref_structure_combo.blockSignals(False)
        selected = self.ref_structure_combo.currentText()
        self.ref_structure_name = (
            None if not selected or selected.startswith("(") else selected
        )

    def _apply_ref_anchor_visibility(self):
        if not hasattr(self, "ref_anchor_combo"):
            return
        mode = self.ref_anchor_mode
        self._ref_structure_row.setVisible(mode in ("centroid", "dvh_stat"))
        self._ref_dvh_row.setVisible(mode == "dvh_stat")
        self._ref_click_row_widget.setVisible(mode in ("click", "centroid"))

        is_click = mode == "click"
        if self.ref_point_btn.isChecked() and not is_click:
            self.ref_point_btn.setChecked(False)
        self.ref_point_btn.setEnabled(is_click)

    def _is_dose_normalized(self):
        return (
            getattr(self, "ref_point_anchor_value", None) is not None
            and getattr(self, "prescription_dose", 0.0) > 0.0
        )

    # ------------------------------------------------------------------
    # Click capture & VTK sphere / ring markers
    # ------------------------------------------------------------------

    def _on_ref_point_toggle(self, checked):
        if checked and getattr(self, "contour_draw_btn", None) is not None:
            if self.contour_draw_btn.isChecked():
                self.contour_draw_btn.setChecked(False)
        self.ref_point_btn.setText(
            "Click MPR View" if checked else "Place Reference Point"
        )

    def _capture_ref_point(self, x_pixel, y_pixel, renderer):
        view_name = next(
            (n for n, d in self.views.items() if d.get("renderer") is renderer),
            None,
        )
        if view_name is None:
            return
        d = self.views[view_name]

        px, py = float(x_pixel), float(y_pixel)
        picker = vtk.vtkPropPicker()
        if picker.Pick(px, py, 0.0, renderer):
            out_pt = picker.GetPickPosition()
        else:
            wp = vtk.vtkWorldPointPicker()
            wp.Pick(px, py, 0.0, renderer)
            out_pt = wp.GetPickPosition()

        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            self.ref_point_world = tuple(float(v) for v in out_pt)
        else:
            in_h = [float(out_pt[0]), float(out_pt[1]), float(out_pt[2]), 1.0]
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint(in_h, lps_h)
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            axis = int(d.get("axis", 2))
            lps_world = [float(lps_h[0]), float(lps_h[1]), float(lps_h[2])]
            lps_world[axis] = float(plane_origin[axis])
            self.ref_point_world = tuple(lps_world)

        self._compute_ref_point_voxel()
        self._place_ref_point_marker()
        _render_panel(self)

    def _compute_ref_point_voxel(self):
        if self.ref_point_world is None or getattr(self, "_dose_raw", None) is None:
            self.ref_point_voxel = None
            return
        wx, wy, wz = (float(v) for v in self.ref_point_world)
        ox, oy, oz = (float(v) for v in self._dose_origin_lps)
        sx, sy, sz = (float(v) for v in self._dose_spacing)
        nx, ny, nz = (int(v) for v in self._dose_dims)
        ix = max(0, min(nx - 1, int(round((wx - ox) / sx))))
        iy = max(0, min(ny - 1, int(round((wy - oy) / sy))))
        iz = max(0, min(nz - 1, int(round((wz - oz) / sz))))
        self.ref_point_voxel = (ix, iy, iz)

    def _ref_point_mean_dose(self):
        """Mean of self._dose_raw inside the spherical ROI centered on ref_point_world."""
        if self.ref_point_world is None or getattr(self, "_dose_raw", None) is None:
            return None
        wx, wy, wz = self.ref_point_world
        ox, oy, oz = self._dose_origin_lps
        sx, sy, sz = self._dose_spacing
        nx, ny, nz = self._dose_dims
        r = float(self.ref_point_radius_mm)
        ix0 = max(0, int(np.floor((wx - r - ox) / sx)))
        ix1 = min(nx, int(np.ceil((wx + r - ox) / sx)) + 1)
        iy0 = max(0, int(np.floor((wy - r - oy) / sy)))
        iy1 = min(ny, int(np.ceil((wy + r - oy) / sy)) + 1)
        iz0 = max(0, int(np.floor((wz - r - oz) / sz)))
        iz1 = min(nz, int(np.ceil((wz + r - oz) / sz)) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            return None
        zs = np.arange(iz0, iz1) * sz + oz
        ys = np.arange(iy0, iy1) * sy + oy
        xs = np.arange(ix0, ix1) * sx + ox
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        mask = (X - wx) ** 2 + (Y - wy) ** 2 + (Z - wz) ** 2 <= r * r
        if not mask.any():
            if self.ref_point_voxel is None:
                return None
            ix, iy, iz = self.ref_point_voxel
            return float(self._dose_raw[iz, iy, ix]), 1
        sub = self._dose_raw[iz0:iz1, iy0:iy1, ix0:ix1]
        return float(sub[mask].mean()), int(mask.sum())

    def _clear_ref_point_markers(self):
        if self.ref_point_actor is not None:
            if hasattr(self, "ren_3d") and self.ren_3d is not None:
                self.ren_3d.RemoveViewProp(self.ref_point_actor)
            self.ref_point_actor = None
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name) if hasattr(self, "views") else None
            if d:
                if d.get("ref_point_actor_2d") is not None:
                    d["renderer"].RemoveViewProp(d["ref_point_actor_2d"])
                    d["ref_point_actor_2d"] = None
                d.pop("ref_point_disk_2d", None)

    def _sync_ref_point_ring(self, view_name):
        if self.ref_point_world is None:
            return
        d = self.views.get(view_name)
        if d is None or d.get("ref_point_disk_2d") is None:
            return
        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            return
        out_x, out_y = _world_to_reslice_xy(axes, *self.ref_point_world)
        disk = d["ref_point_disk_2d"]
        disk.SetRadius(float(self.ref_point_radius_mm))
        disk.SetCenter(out_x, out_y, 0.12)
        d["renderer"].ResetCameraClippingRange()

    def _place_ref_point_marker(self):
        """Render a translucent yellow sphere in 3D and per-slice rings in MPR views."""
        self._clear_ref_point_markers()
        if self.ref_point_world is None:
            return

        wx, wy, wz = (float(v) for v in self.ref_point_world)
        self.ref_point_world = (wx, wy, wz)
        r = float(self.ref_point_radius_mm)

        src = vtk.vtkSphereSource()
        src.SetRadius(r)
        src.SetCenter(wx, wy, wz)
        src.SetThetaResolution(24)
        src.SetPhiResolution(24)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(src.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 1.0, 0.0)
        actor.GetProperty().SetOpacity(0.55)
        actor.PickableOff()
        self.ref_point_actor = actor
        self.ren_3d.AddActor(actor)
        self.ren_3d.ResetCameraClippingRange()

        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d is None:
                continue
            axes = d["reslice"].GetResliceAxes()
            if axes is None:
                continue
            out_x, out_y = _world_to_reslice_xy(axes, wx, wy, wz)

            disk = vtk.vtkRegularPolygonSource()
            disk.SetNumberOfSides(48)
            disk.SetRadius(r)
            disk.SetCenter(out_x, out_y, 0.12)
            disk.GeneratePolygonOff()
            m = vtk.vtkPolyDataMapper()
            m.SetInputConnection(disk.GetOutputPort())
            a = vtk.vtkActor()
            a.SetMapper(m)
            prop = a.GetProperty()
            prop.SetColor(1.0, 1.0, 0.0)
            prop.SetLineWidth(1.8)
            prop.SetOpacity(0.9)
            prop.LightingOff()
            a.PickableOff()
            d["ref_point_disk_2d"] = disk
            d["ref_point_actor_2d"] = a
            d["renderer"].AddActor(a)
            d["renderer"].ResetCameraClippingRange()

        self._update_ref_point_marker_visibility()

    def _update_ref_point_marker_visibility(self):
        if self.ref_point_world is None:
            return
        wx, wy, wz = (float(v) for v in self.ref_point_world)
        world = (wx, wy, wz)
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d is None or d.get("ref_point_actor_2d") is None:
                continue
            axis = int(d.get("axis", 2))
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            sp = float(d["spacing"]) if d.get("spacing") else 1.0
            visible = bool(abs(world[axis] - float(plane_origin[axis])) <= abs(sp) * 0.5)
            d["ref_point_actor_2d"].SetVisibility(visible)
            if visible:
                d["renderer"].ResetCameraClippingRange()

    # ------------------------------------------------------------------
    # Mode dispatch & parameter handlers
    # ------------------------------------------------------------------

    def _on_normalize_clicked(self):
        self._update_ref_point_dose(interactive=True)

    def _normalize_failed(self, interactive, reason):
        self._refresh_ref_point_label()
        if interactive:
            QMessageBox.warning(self, "Cannot Normalize", reason)
        return None

    def _update_ref_point_dose(self, interactive=False):
        for spin in (
            self.prescription_dose_spin,
            self.ref_target_spin,
            self.ref_point_radius_spin,
        ):
            if spin.cleanText().strip() and spin.hasAcceptableInput():
                spin.interpretText()
        mode_index = self.ref_anchor_combo.currentIndex()
        self.ref_anchor_mode = ("click", "centroid", "dvh_stat")[mode_index]
        selected = self.ref_structure_combo.currentText()
        self.ref_structure_name = (
            None if not selected or selected.startswith("(") else selected
        )
        self.ref_dvh_stat = self.ref_dvh_stat_combo.currentText()
        self.ref_target_pct = float(self.ref_target_spin.value())
        self.prescription_dose = float(self.prescription_dose_spin.value())

        self._ref_coverage = None
        if getattr(self, "_dose_raw", None) is None:
            self.ref_dose_scale_factor = 1.0
            self.ref_point_anchor_value = None
            return self._normalize_failed(
                interactive, "Load an RT Dose grid first."
            )

        anchor_value, n_voxels, summary = None, None, ""
        mode = self.ref_anchor_mode

        if mode in ("centroid", "dvh_stat") and not self.ref_structure_name:
            ptv = getattr(self, "ptv_name", None)
            if ptv and ptv in self.structures:
                self.ref_structure_name = ptv
                if hasattr(self, "ref_structure_combo"):
                    idx = self.ref_structure_combo.findText(ptv)
                    if idx >= 0:
                        self.ref_structure_combo.blockSignals(True)
                        self.ref_structure_combo.setCurrentIndex(idx)
                        self.ref_structure_combo.blockSignals(False)

        if mode == "click":
            if self.ref_point_world is None:
                return self._normalize_failed(
                    interactive,
                    "No reference point placed yet.\n\nToggle "
                    "'Place Reference Point' on and click an MPR view, "
                    "then click Normalize.",
                )
            result = self._ref_point_mean_dose()
            if result is None:
                return self._normalize_failed(
                    interactive,
                    "The reference point lies outside the dose grid.",
                )
            anchor_value, n_voxels = result
            summary = f"ROI mean (r={_fmt_radius_mm(self.ref_point_radius_mm)} mm, n={n_voxels})"

        elif mode == "centroid":
            if not self.ref_structure_name:
                return self._normalize_failed(
                    interactive,
                    "Pick a structure for the centroid anchor (or select a PTV).",
                )
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is None:
                return self._normalize_failed(
                    interactive,
                    f"Could not compute a centroid for '{self.ref_structure_name}' "
                    "— the mask is empty.",
                )
            self.ref_point_world = centroid
            self._compute_ref_point_voxel()
            self._place_ref_point_marker()
            result = self._ref_point_mean_dose()
            if result is None:
                return self._normalize_failed(
                    interactive,
                    f"'{self.ref_structure_name}' centroid falls outside the dose grid.",
                )
            anchor_value, n_voxels = result
            summary = (
                f"Centroid of '{self.ref_structure_name}' "
                f"(r={_fmt_radius_mm(self.ref_point_radius_mm)} mm, n={n_voxels})"
            )

        elif mode == "dvh_stat":
            if not self.ref_structure_name:
                return self._normalize_failed(
                    interactive, "Pick a structure for the DVH-stat anchor."
                )
            anchor_value, n_voxels, coverage = self._compute_dvh_stat(
                self.ref_structure_name, self.ref_dvh_stat
            )
            self._ref_coverage = float(coverage) if coverage is not None else None
            if anchor_value is None:
                return self._normalize_failed(
                    interactive,
                    f"Could not compute {self.ref_dvh_stat} for "
                    f"'{self.ref_structure_name}' — no overlap with the dose grid.",
                )
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is not None:
                self.ref_point_world = centroid
                self._place_ref_point_marker()
            summary = (
                f"{self.ref_dvh_stat} of '{self.ref_structure_name}' (n={n_voxels})"
            )
            if coverage < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                summary += (
                    f"\nOnly {100.0 * coverage:.1f}% of "
                    f"'{self.ref_structure_name}' is inside the dose grid"
                )

        self.ref_point_anchor_value = float(anchor_value) if anchor_value is not None else None
        if self.ref_point_anchor_value is None or self.ref_point_anchor_value <= 0.0:
            self.ref_dose_scale_factor = 1.0
            self._refresh_ref_point_label(summary=summary, zero=True)
            if interactive:
                QMessageBox.warning(
                    self, "Cannot Normalize",
                    "The anchor dose is 0 Gy, so no scale factor exists.\n\n"
                    f"Move the anchor into the irradiated volume ({summary}).",
                )
            return

        if self.prescription_dose <= 0.0:
            return self._normalize_failed(
                interactive,
                "Prescription dose is 0 Gy — enter the prescription above first.",
            )

        target_dose = self.prescription_dose * (self.ref_target_pct / 100.0)
        new_scale = target_dose / self.ref_point_anchor_value
        self.ref_dose_scale_factor = 1.0
        if hasattr(self, "dose_scale_spin"):
            idle_timer = getattr(self.dose_scale_spin, "_typing_idle_timer", None)
            if idle_timer is not None:
                idle_timer.stop()
            self.dose_scale_spin.blockSignals(True)
            self.dose_scale_spin.setValue(new_scale)
            self.dose_scale_spin.blockSignals(False)
        self._refresh_ref_point_label(summary=summary)
        self._rebuild_dose_vtk()
        if hasattr(self, "_batch_render"):
            with self._batch_render():
                self._setup_dose_overlays()
                if self._dose_display_mode() in ("iso", "dose_rate_iso"):
                    for view_name in self.isodose_actors:
                        self._update_isodose_overlay(view_name)
                self._update_dose_3d()
                _render_panel(self)
        else:
            self._setup_dose_overlays()
            if self._dose_display_mode() in ("iso", "dose_rate_iso"):
                for view_name in self.isodose_actors:
                    self._update_isodose_overlay(view_name)
            self._update_dose_3d()
            _render_panel(self)

        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()
        self._sync_dvh_panel()
        if hasattr(self, "_refresh_rcf_gamma_window"):
            self._refresh_rcf_gamma_window()
        self.app.statusBar().showMessage(
            f"Normalized: anchor = {target_dose:.2f} Gy (×{new_scale:.3f})",
            4000,
        )
        if interactive:
            QMessageBox.information(
                self, "Dose Normalized",
                f"{summary}\n\n"
                f"Anchor (raw):  {self.ref_point_anchor_value:.6g} Gy\n"
                f"Target:        {target_dose:.3f} Gy "
                f"({self.ref_target_pct:.1f} % × {self.prescription_dose:.3f} Gy)\n"
                f"Scale factor:  ×{new_scale:.4f}\n\n"
                "MPR wash, isodose contours, 3D dose, and DVH now show the normalized dose.\n"
                "Relative Rx scaling applied to display/DVH "
                "(does not replace independent Gy/history beam calibration).",
            )

    def _format_anchor_unc_line(self):
        unc_line = compute_anchor_uncertainty_line(self)
        if not unc_line:
            return None
        if unc_line.startswith("MC uncertainty: "):
            tail = unc_line[len("MC uncertainty: "):]
            return f"ROI {tail}" if self.ref_anchor_mode in ("click", "centroid") else tail
        return unc_line

    def _refresh_ref_point_label(self, summary="", zero=False):
        if hasattr(self, "_refresh_isodose_label"):
            self._refresh_isodose_label()
        if self.ref_point_world is None:
            self._clear_ref_point_markers()
        if not hasattr(self, "ref_point_lbl"):
            return
        head = {"click": "Click", "centroid": "Centroid", "dvh_stat": "DVH"}[
            self.ref_anchor_mode
        ]
        unc_line = self._format_anchor_unc_line()
        if self.ref_point_anchor_value is None:
            txt = f"{head}: not set"
            if unc_line:
                txt += f"\n{unc_line}"
            self.ref_point_lbl.setText(txt)
            return

        if self.ref_anchor_mode == "dvh_stat":
            struct_lbl = self.ref_structure_name or "(none)"
            lines = [f"{self.ref_dvh_stat} ({struct_lbl}): Raw {self.ref_point_anchor_value:.6g} Gy"]
            cov = getattr(self, "_ref_coverage", None)
            if cov is not None and cov < utils.DOSE_COVERAGE_WARN_THRESHOLD:
                lines.append(f"Coverage: {100.0 * cov:.1f}%")
        elif self.ref_point_world is not None:
            wx, wy, wz = self.ref_point_world
            lines = [f"[{wx:.1f}, {wy:.1f}, {wz:.1f}] mm · Raw {self.ref_point_anchor_value:.6g} Gy"]
        else:
            lines = [f"Raw {self.ref_point_anchor_value:.6g} Gy"]

        if zero:
            lines[0] += " (cannot normalize)"
        elif unc_line:
            lines.append(unc_line)
        self.ref_point_lbl.setText("\n".join(lines))

    def _on_prescription_dose_changed(self, value):
        self.prescription_dose = float(value)
        if hasattr(self, "_refresh_isodose_label"):
            self._refresh_isodose_label()

    def _on_ref_point_radius_changed(self, value):
        self.ref_point_radius_mm = float(value)
        self._place_ref_point_marker()
        if self.ref_point_world is not None:
            _render_panel(self)

    def _on_ref_anchor_mode_changed(self, idx):
        self.ref_anchor_mode = ("click", "centroid", "dvh_stat")[idx]
        self._apply_ref_anchor_visibility()

    def _on_ref_structure_changed(self, _idx):
        name = self.ref_structure_combo.currentText()
        self.ref_structure_name = (
            None if not name or name.startswith("(") else name
        )

    def _on_ref_dvh_stat_changed(self, _idx):
        self.ref_dvh_stat = self.ref_dvh_stat_combo.currentText()

    def _on_ref_target_changed(self, value):
        self.ref_target_pct = float(value)

    # ------------------------------------------------------------------
    # Structure helpers
    # ------------------------------------------------------------------

    def _compute_structure_centroid_mm(self, name):
        """Center-of-mass of the structure mask in world (mm), or None."""
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None
        dims = mask_vtk.GetDimensions()
        spacing = mask_vtk.GetSpacing()
        origin = mask_vtk.GetOrigin()
        scalars = mask_vtk.GetPointData().GetScalars()
        arr = np.asarray(memoryview(scalars)).reshape((dims[2], dims[1], dims[0]))
        idx = np.argwhere(arr > 0)
        if idx.size == 0:
            return None
        cz, cy, cx = idx.mean(axis=0)
        return (
            float(origin[0] + cx * spacing[0]),
            float(origin[1] + cy * spacing[1]),
            float(origin[2] + cz * spacing[2]),
        )

    def _compute_dvh_stat(self, name, stat):
        """Resample structure mask onto dose grid and return (value_gy, n_voxels, coverage)."""
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None or getattr(self, "_dose_raw", None) is None:
            return None, None, None

        mask_arr, coverage = utils.resample_mask_to_dose(
            mask_vtk, self._dose_origin_lps, self._dose_spacing, self._dose_dims
        )
        if not mask_arr.any():
            return None, 0, 0.0
        values = self._dose_raw[mask_arr]
        n = int(values.size)
        if stat == "Mean":
            return float(values.mean()), n, float(coverage)
        if not stat.startswith("D"):
            return None, n, float(coverage)
        pct = float(stat[1:])
        return float(np.percentile(values, 100.0 - pct)), n, float(coverage)
