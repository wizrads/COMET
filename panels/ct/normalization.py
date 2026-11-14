"""Normalization: reference point and dose normalization to Rx."""

import numpy as np
import vtk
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


class NormalizationMixin:
    def _build_normalization_section(self, sb):
        # ── 5 · Dose Normalization / Planning ───────────────────────────────
        self._dn_section_body, dn = self._collapsible_section(
            "5 · Dose Normalization", sb
        )

        dn.addWidget(QLabel(
            "Set a reference point and prescription dose to rescale\n"
            "the display so D_anchor = Target% × Rx."
        ))
        dn.addWidget(self._separator())

        dn.addWidget(QLabel("Prescription Dose (Gy)"))
        self.prescription_dose_spin = NoScrollDoubleSpinBox()
        self.prescription_dose_spin.setRange(0.0, 1.0e6)
        self.prescription_dose_spin.setDecimals(3)
        self.prescription_dose_spin.setSingleStep(0.5)
        self.prescription_dose_spin.setValue(self.prescription_dose)
        self.prescription_dose_spin.setMaximumWidth(130)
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
            "Anchor value as a percentage of Rx (e.g. 95 → D95 = 95 % of Rx)"
        )
        self.ref_target_spin.valueChanged.connect(self._on_ref_target_changed)
        dn.addWidget(self.ref_target_spin)

        dn.addWidget(QLabel("Anchor method"))
        self.ref_anchor_combo = QComboBox()
        self.ref_anchor_combo.addItems([
            "Click point",
            "Structure centroid",
            "Structure DVH stat",
        ])
        # Centroid is the default (see ref_anchor_mode above) — set the index
        # before connecting so the handler doesn't fire during construction.
        self.ref_anchor_combo.setCurrentIndex(
            ("click", "centroid", "dvh_stat").index(self.ref_anchor_mode)
        )
        self.ref_anchor_combo.currentIndexChanged.connect(
            self._on_ref_anchor_mode_changed
        )
        dn.addWidget(self.ref_anchor_combo)

        # Structure picker (centroid + DVH-stat modes)
        self._ref_structure_row = QWidget()
        sr = QVBoxLayout(self._ref_structure_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(2)
        sr.addWidget(QLabel("Structure"))
        self.ref_structure_combo = QComboBox()
        self.ref_structure_combo.addItem("(none)")
        self.ref_structure_combo.currentIndexChanged.connect(
            self._on_ref_structure_changed
        )
        sr.addWidget(self.ref_structure_combo)
        dn.addWidget(self._ref_structure_row)

        # DVH stat picker (DVH-stat mode only)
        self._ref_dvh_row = QWidget()
        dr = QVBoxLayout(self._ref_dvh_row)
        dr.setContentsMargins(0, 0, 0, 0)
        dr.setSpacing(2)
        dr.addWidget(QLabel("DVH stat"))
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

        # Click toggle + ROI radius (click + centroid modes)
        self._ref_click_row_widget = QWidget()
        cwl = QVBoxLayout(self._ref_click_row_widget)
        cwl.setContentsMargins(0, 0, 0, 0)
        cwl.setSpacing(4)
        self.ref_point_btn = QPushButton("Set / Move Ref Point")
        self.ref_point_btn.setCheckable(True)
        self.ref_point_btn.setToolTip(
            "Only available with the 'Click point' anchor method. Toggle ON, "
            "then click any MPR view to place or move the reference point. "
            "Toggle OFF when finished."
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
            "Sphere radius for ROI averaging (modes: Click, Centroid)"
        )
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
            "Apply normalization: compute scale factor from the current "
            "anchor value and update the dose display (MPR wash, isodose "
            "contours, 3D dose and the DVH tab)."
        )
        self._btn_normalize.clicked.connect(self._on_normalize_clicked)
        dn.addWidget(self._btn_normalize)

        self._apply_ref_anchor_visibility()

    # ------------------------------------------------------------------
    # Reference Point / Dose Normalization
    # ------------------------------------------------------------------

    def _refresh_ref_structure_combo(self):
        """Repopulate the ref-point structure dropdown, preserving selection."""
        if not hasattr(self, "ref_structure_combo"):
            return
        current = self.ref_structure_combo.currentText()
        self.ref_structure_combo.blockSignals(True)
        self.ref_structure_combo.clear()
        self.ref_structure_combo.addItem("(none)")
        for name in self.structures:
            self.ref_structure_combo.addItem(name)
        idx = self.ref_structure_combo.findText(current)
        self.ref_structure_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ref_structure_combo.blockSignals(False)
        # Signals are deliberately blocked while the combo is rebuilt, so
        # keep the cached selection in sync explicitly.  Otherwise the UI can
        # show a structure while normalization still sees the previous value.
        selected = self.ref_structure_combo.currentText()
        self.ref_structure_name = None if selected == "(none)" else selected

    def _apply_ref_anchor_visibility(self):
        """Show/hide ref-point widgets based on the current anchor mode.

        The "Set / Move Ref Point" toggle stays visible but is greyed out
        unless the anchor method is "Click point" — in centroid mode the
        point is derived from the structure, so placing it by hand would be
        overwritten on the next Normalize.
        """
        if not hasattr(self, "ref_anchor_combo"):
            return
        mode = self.ref_anchor_mode
        self._ref_structure_row.setVisible(mode in ("centroid", "dvh_stat"))
        self._ref_dvh_row.setVisible(mode == "dvh_stat")
        self._ref_click_row_widget.setVisible(mode in ("click", "centroid"))

        is_click = mode == "click"
        if self.ref_point_btn.isChecked() and not is_click:
            # Leaving click mode — drop the pending click capture.
            self.ref_point_btn.setChecked(False)
        self.ref_point_btn.setEnabled(is_click)

    def _is_dose_normalized(self):
        """True when a reference point has been set and produced a valid
        anchor value. Drives prescription-relative LUT range and isodose
        thresholds so the rescale is visible in the wash AND the contours."""
        return (
            getattr(self, "ref_point_anchor_value", None) is not None
            and getattr(self, "prescription_dose", 0.0) > 0.0
        )

    # ── Click capture ────────────────────────────────────────────────────

    def _on_ref_point_toggle(self, checked):
        # Sticky: while checked, every click on an MPR captures a new point.
        # User explicitly clicks the button again (or presses Esc) to stop.
        self.ref_point_btn.setText(
            "Click MPR, Toggle"
            if checked else "Set / Move Ref Point"
        )

    def _capture_ref_point(self, x_pixel, y_pixel, renderer):
        """Convert click pixel coords → world LPS (mm), drop a sphere, normalize.

        vtkPropPicker on a 2D vtkImageReslice → vtkImageActor pipeline
        returns the position in the *reslicer's output frame* (out_x, out_y, 0)
        — NOT in world LPS. We must transform back through the reslice axes
        matrix to recover the actual slice-axis component (otherwise axial
        clicks come out at world Z=0, the marker floats in space in the 3D
        view, and the dose ROI bbox falls outside the dose grid).
        """
        # 1) Identify which view was clicked.
        view_name = None
        for name, d in self.views.items():
            if d.get("renderer") is renderer:
                view_name = name
                break
        if view_name is None:
            return
        d = self.views[view_name]

        # 2) Pick on the actor to get position in the output (reslice) frame.
        picker = vtk.vtkPropPicker()
        if picker.Pick(x_pixel, y_pixel, 0, renderer):
            out_pt = picker.GetPickPosition()
        else:
            wp = vtk.vtkWorldPointPicker()
            wp.Pick(x_pixel, y_pixel, 0, renderer)
            out_pt = wp.GetPickPosition()

        # 3) Transform output-frame → world LPS via the reslice axes matrix.
        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            self.ref_point_world = tuple(out_pt)
        else:
            in_h = [out_pt[0], out_pt[1], out_pt[2], 1.0]
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint(in_h, lps_h)
            # 4) Snap the slice-axis component to the actual slice plane —
            #    the picker's "0" along the slice normal means "on the focal
            #    plane", which equals the slice plane's world position along
            #    that axis.
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            axis = d.get("axis", 2)
            lps_world = [lps_h[0], lps_h[1], lps_h[2]]
            lps_world[axis] = plane_origin[axis]
            self.ref_point_world = tuple(lps_world)

        self._compute_ref_point_voxel()
        self._place_ref_point_marker()
        # Toggle stays ON so the user can keep clicking to refine the
        # position. They turn it off explicitly when satisfied.
        self.render_window.Render()

    def _compute_ref_point_voxel(self):
        """Map ref_point_world (mm) → center voxel index into _dose_raw, clamped."""
        if self.ref_point_world is None or not hasattr(self, "_dose_raw"):
            self.ref_point_voxel = None
            return
        wx, wy, wz = self.ref_point_world
        ox, oy, oz = self._dose_origin_lps
        sx, sy, sz = self._dose_spacing
        nx, ny, nz = self._dose_dims                        # VTK order (X, Y, Z)
        ix = int(round((wx - ox) / sx)); ix = max(0, min(nx - 1, ix))
        iy = int(round((wy - oy) / sy)); iy = max(0, min(ny - 1, iy))
        iz = int(round((wz - oz) / sz)); iz = max(0, min(nz - 1, iz))
        self.ref_point_voxel = (ix, iy, iz)

    def _ref_point_mean_dose(self):
        """Mean of self._dose_raw inside the spherical ROI centered on
        self.ref_point_world. Returns (mean_dose_gy, n_voxels) or None."""
        if self.ref_point_world is None or not hasattr(self, "_dose_raw"):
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

    def _place_ref_point_marker(self):
        """Render a yellow sphere at ref_point_world in the 3D view, and
        per-slice ring markers in each MPR view using reslice-output coords."""
        # Clear old 3D sphere
        if self.ref_point_actor is not None:
            self.ren_3d.RemoveActor(self.ref_point_actor)
            self.ref_point_actor = None
        # Clear old per-MPR ring actors
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d and d.get("ref_point_actor_2d") is not None:
                d["renderer"].RemoveActor(d["ref_point_actor_2d"])
                d["ref_point_actor_2d"] = None
        if self.ref_point_world is None:
            return

        # 3D world-space sphere
        src = vtk.vtkSphereSource()
        src.SetRadius(self.ref_point_radius_mm)
        src.SetCenter(*self.ref_point_world)
        src.SetThetaResolution(24)
        src.SetPhiResolution(24)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(src.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 1.0, 0.0)
        actor.GetProperty().SetOpacity(0.55)
        self.ref_point_actor = actor
        self.ren_3d.AddActor(actor)

        # Per-MPR ring markers in reslice-output coords so they render
        # correctly regardless of view orientation or flip.
        wx, wy, wz = self.ref_point_world
        r = self.ref_point_radius_mm
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d is None:
                continue
            reslice = d["reslice"]
            axes = reslice.GetResliceAxes()
            if axes is None:
                continue
            inv = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(axes, inv)
            out_h = [0.0, 0.0, 0.0, 1.0]
            inv.MultiplyPoint([wx, wy, wz, 1.0], out_h)
            out_x, out_y = out_h[0], out_h[1]

            disk = vtk.vtkRegularPolygonSource()
            disk.SetNumberOfSides(40)
            disk.SetRadius(r)
            disk.SetCenter(out_x, out_y, 0.0)
            disk.GeneratePolygonOff()
            m = vtk.vtkPolyDataMapper()
            m.SetInputConnection(disk.GetOutputPort())
            a = vtk.vtkActor()
            a.SetMapper(m)
            a.GetProperty().SetColor(1.0, 1.0, 0.0)
            a.GetProperty().SetLineWidth(2.0)
            a.GetProperty().SetOpacity(0.9)
            d["ref_point_actor_2d"] = a
            d["renderer"].AddActor(a)

        self._update_ref_point_marker_visibility()

    def _update_ref_point_marker_visibility(self):
        """Show/hide per-MPR ref-point rings based on whether the ref point
        falls within ±½ voxel of the current slice plane."""
        if self.ref_point_world is None:
            return
        wx, wy, wz = self.ref_point_world
        world = (wx, wy, wz)
        for name in ("Axial", "Coronal", "Sagittal"):
            d = self.views.get(name)
            if d is None or d.get("ref_point_actor_2d") is None:
                continue
            axis = d.get("axis", 2)
            plane_origin = d["reslice"].GetResliceAxesOrigin()
            sp = d["spacing"] if d.get("spacing") else 1.0
            visible = abs(world[axis] - plane_origin[axis]) <= abs(sp) * 0.5
            # bool() is required: a centroid anchor gives numpy floats, so the
            # comparison yields numpy.bool_, which VTK's SetVisibility rejects.
            d["ref_point_actor_2d"].SetVisibility(bool(visible))

    # ── Mode-dispatch & param-change handlers ────────────────────────────

    def _on_normalize_clicked(self):
        """Normalize button — same work as `_update_ref_point_dose` but it
        reports what happened instead of failing silently."""
        self._update_ref_point_dose(interactive=True)

    def _normalize_failed(self, interactive, reason):
        """Explain why normalization can't run (button path only)."""
        self._refresh_ref_point_label()
        if interactive:
            QMessageBox.warning(self, "Cannot Normalize", reason)
        return None

    def _update_ref_point_dose(self, interactive=False):
        """Compute the anchor value for the active mode, set scale factor,
        rebuild dose pipeline.

        ``interactive=True`` (the Normalize button) reports the result in a
        dialog — a confirmation on success, an explanation on failure.
        Programmatic callers (dose load, parameter tweaks) stay quiet.
        """
        # Treat the controls as the source of truth at the moment Normalize is
        # clicked.  Combo boxes can be repopulated with signals blocked, and a
        # stale cached value previously made this action return silently even
        # though the requested mode and structure were visible in the UI.
        mode_index = self.ref_anchor_combo.currentIndex()
        self.ref_anchor_mode = ("click", "centroid", "dvh_stat")[mode_index]
        selected = self.ref_structure_combo.currentText()
        self.ref_structure_name = None if selected == "(none)" else selected
        self.ref_dvh_stat = self.ref_dvh_stat_combo.currentText()
        self.ref_target_pct = float(self.ref_target_spin.value())
        self.prescription_dose = float(self.prescription_dose_spin.value())

        if getattr(self, "_dose_raw", None) is None:
            self.ref_dose_scale_factor = 1.0
            self.ref_point_anchor_value = None
            return self._normalize_failed(
                interactive, "Load a dose distribution (RTDose) first."
            )

        anchor_value, n_voxels, summary = None, None, ""
        mode = self.ref_anchor_mode

        # Centroid / DVH-stat modes need a structure — fall back to the PTV
        # chosen in the Contours section so the common case needs no picking.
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
                    "'Set / Move Ref Point' on and click one of the MPR "
                    "views, then press Normalize.",
                )
            result = self._ref_point_mean_dose()
            if result is None:
                return self._normalize_failed(
                    interactive,
                    "The reference point lies outside the dose grid — move "
                    "it inside the irradiated volume and try again.",
                )
            anchor_value, n_voxels = result
            summary = f"ROI mean (r={self.ref_point_radius_mm:.1f} mm, n={n_voxels})"

        elif mode == "centroid":
            if not self.ref_structure_name:
                return self._normalize_failed(
                    interactive,
                    "Pick a structure for the centroid anchor (or select a "
                    "PTV in the Contours section).",
                )
            centroid = self._compute_structure_centroid_mm(self.ref_structure_name)
            if centroid is None:
                return self._normalize_failed(
                    interactive,
                    f"Could not compute a centroid for "
                    f"'{self.ref_structure_name}' — the mask looks empty.",
                )
            self.ref_point_world = centroid
            self._compute_ref_point_voxel()
            self._place_ref_point_marker()
            result = self._ref_point_mean_dose()
            if result is None:
                return self._normalize_failed(
                    interactive,
                    f"'{self.ref_structure_name}' centroid falls outside the "
                    "dose grid — try a larger ROI radius or another "
                    "structure.",
                )
            anchor_value, n_voxels = result
            summary = (
                f"Centroid of '{self.ref_structure_name}' "
                f"(r={self.ref_point_radius_mm:.1f} mm, n={n_voxels})"
            )

        elif mode == "dvh_stat":
            if not self.ref_structure_name:
                return self._normalize_failed(
                    interactive, "Pick a structure for the DVH-stat anchor."
                )
            anchor_value, n_voxels, coverage = self._compute_dvh_stat(
                self.ref_structure_name, self.ref_dvh_stat
            )
            if anchor_value is None:
                return self._normalize_failed(
                    interactive,
                    f"Could not compute {self.ref_dvh_stat} for "
                    f"'{self.ref_structure_name}' — no overlap with the "
                    "dose grid.",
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
                    f"\n⚠ only {100.0 * coverage:.1f}% of "
                    f"'{self.ref_structure_name}' is inside the dose grid"
                )

        self.ref_point_anchor_value = anchor_value
        if anchor_value is None or anchor_value <= 0.0:
            self.ref_dose_scale_factor = 1.0
            self._refresh_ref_point_label(summary=summary, zero=True)
            if interactive:
                QMessageBox.warning(
                    self, "Cannot Normalize",
                    "The anchor dose is 0 Gy, so no scale factor exists.\n\n"
                    "Move the anchor into the irradiated volume "
                    f"({summary}).",
                )
            return

        if self.prescription_dose <= 0.0:
            return self._normalize_failed(
                interactive,
                "Prescription dose is 0 Gy — enter the prescription above "
                "before normalizing.",
            )

        target_dose = self.prescription_dose * (self.ref_target_pct / 100.0)
        new_scale = target_dose / anchor_value
        # Fold the normalization into the Dose Scale spinner so the user
        # sees the actual effective scale and there's a single source of
        # truth. ref_dose_scale_factor stays at 1.0 (no-op multiplier).
        self.ref_dose_scale_factor = 1.0
        if hasattr(self, "dose_scale_spin"):
            self.dose_scale_spin.blockSignals(True)
            self.dose_scale_spin.setValue(new_scale)
            self.dose_scale_spin.blockSignals(False)
        self._refresh_ref_point_label(summary=summary)
        self._rebuild_dose_vtk()
        self._setup_dose_overlays()
        # _setup_dose_overlays recreates the actors with new levels but
        # doesn't build the contour pipeline — that's per-view.
        if self._dose_display_mode() in ("iso", "dose_rate_iso"):
            for view_name in self.isodose_actors:
                self._update_isodose_overlay(view_name)
        # 3D dose volume shares _dose_raw but has its own transfer functions —
        # re-range them so the bottom-right view tracks the new scale live.
        self._update_dose_3d()
        self.render_window.Render()
        # Normalization applied — advance the workflow stepper, refresh the
        # DVH tab (it reads the scale we just wrote) and hint at the last step.
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        self._sync_dvh_panel()
        self.app.statusBar().showMessage(
            f"Dose normalized: {summary} — ×{new_scale:.3f} so anchor = "
            f"{target_dose:.2f} Gy. Open the DVH tab to evaluate the plan."
        )
        if interactive:
            QMessageBox.information(
                self, "Dose Normalized",
                f"{summary}\n\n"
                f"Anchor (raw):  {anchor_value:.3f} Gy\n"
                f"Target:        {target_dose:.3f} Gy "
                f"({self.ref_target_pct:.1f} % × {self.prescription_dose:.3f} Gy)\n"
                f"Scale factor:  ×{new_scale:.4f}\n\n"
                "The MPR wash, isodose contours, 3D dose view and the DVH "
                "tab now show the normalized dose.",
            )

    def _refresh_ref_point_label(self, summary="", zero=False):
        if not hasattr(self, "ref_point_lbl"):
            return
        head = {"click": "Click", "centroid": "Centroid", "dvh_stat": "DVH"}[
            self.ref_anchor_mode
        ]
        if self.ref_point_anchor_value is None:
            self.ref_point_lbl.setText(f"{head}: not set")
            return
        target_dose = self.prescription_dose * (self.ref_target_pct / 100.0)
        coord = ""
        if self.ref_point_world is not None and self.ref_anchor_mode != "dvh_stat":
            wx, wy, wz = self.ref_point_world
            coord = f"[{wx:.1f}, {wy:.1f}, {wz:.1f}] mm\n"
        if zero:
            self.ref_point_lbl.setText(f"{coord}{summary}\nValue: 0 Gy (cannot normalize)")
        else:
            # The effective scale lives in dose_scale_spin (we fold the
            # ref-point factor in there so the user can see + tweak it).
            eff_scale = (
                self.dose_scale_spin.value()
                if hasattr(self, "dose_scale_spin") else 1.0
            )
            self.ref_point_lbl.setText(
                f"{coord}{summary}\n"
                f"Raw {self.ref_point_anchor_value:.6g} Gy → "
                f"{target_dose:.2f} Gy "
                f"({self.ref_target_pct:.1f}% × Rx, ×{eff_scale:.3f})"
            )

    def _on_prescription_dose_changed(self, value):
        self.prescription_dose = float(value)

    def _on_ref_point_radius_changed(self, value):
        self.ref_point_radius_mm = float(value)
        self._place_ref_point_marker()

    def _on_ref_anchor_mode_changed(self, idx):
        self.ref_anchor_mode = ("click", "centroid", "dvh_stat")[idx]
        self._apply_ref_anchor_visibility()

    def _on_ref_structure_changed(self, _idx):
        name = self.ref_structure_combo.currentText()
        self.ref_structure_name = None if name == "(none)" else name

    def _on_ref_dvh_stat_changed(self, _idx):
        self.ref_dvh_stat = self.ref_dvh_stat_combo.currentText()

    def _on_ref_target_changed(self, value):
        self.ref_target_pct = float(value)

    # ── Structure helpers ────────────────────────────────────────────────

    def _compute_structure_centroid_mm(self, name):
        """Center-of-mass of the structure mask in world (mm), or None."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return None
        dims = mask_vtk.GetDimensions()                   # (nx, ny, nz)
        spacing = mask_vtk.GetSpacing()
        origin = mask_vtk.GetOrigin()
        arr = vtk_to_numpy(mask_vtk.GetPointData().GetScalars())
        arr = arr.reshape((dims[2], dims[1], dims[0]))    # (nz, ny, nx)
        idx = np.argwhere(arr > 0)
        if idx.size == 0:
            return None
        cz, cy, cx = idx.mean(axis=0)
        # Plain Python floats — numpy scalars leak into VTK setters downstream
        # (e.g. SetVisibility(numpy.bool_) raises a TypeError).
        return (
            float(origin[0] + cx * spacing[0]),
            float(origin[1] + cy * spacing[1]),
            float(origin[2] + cz * spacing[2]),
        )

    def _compute_dvh_stat(self, name, stat):
        """Resample the structure mask onto the dose grid, mask _dose_raw,
        return (value_gy, n_voxels, coverage). `stat` ∈ {D5..D99, Mean}.

        Anchoring on a truncated ROI rescales the whole plan off a statistic
        taken from part of it, so `coverage` comes back with the value."""
        s = self.structures.get(name) or {}
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None or not hasattr(self, "_dose_raw"):
            return None, None, None

        mask_arr, coverage = utils.resample_mask_to_dose(
            mask_vtk, self._dose_origin_lps, self._dose_spacing, self._dose_dims)
        if not mask_arr.any():
            return None, 0, 0.0
        values = self._dose_raw[mask_arr]
        n = int(values.size)
        if stat == "Mean":
            return float(values.mean()), n, coverage
        if not stat.startswith("D"):
            return None, n, coverage
        pct = float(stat[1:])                # D95 → 95
        return float(np.percentile(values, 100.0 - pct)), n, coverage
