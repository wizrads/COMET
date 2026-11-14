"""Structures: structure list, mask actors, PTV choice, contour trim."""

import vtk
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
)
from vtkmodules.util.numpy_support import numpy_to_vtk

import utils


class StructuresMixin:
    def _build_structures_section(self, sb):
        # ── 3 · Contours (RTStruct / NIfTI seg) ─────────────────────────────
        _, ct = self._collapsible_section("3 · Contours", sb, expanded=True)

        ct.addWidget(QLabel("Structures  (click name to toggle visibility)"))
        self.struct_list = QListWidget()
        self.struct_list.setMaximumHeight(120)
        self.struct_list.itemClicked.connect(self._on_struct_item_clicked)
        ct.addWidget(self.struct_list)
        self.struct_opacity_slider = self._make_slider(0, 100, 50)
        self.struct_opacity_slider.valueChanged.connect(self._on_struct_opacity_changed)
        ct.addLayout(self._labeled_slider("Opacity %:", self.struct_opacity_slider))
        self.struct_fill_cb = QCheckBox("Show fill")
        self.struct_fill_cb.setChecked(True)
        self.struct_fill_cb.toggled.connect(self._on_struct_fill_toggled)
        ct.addWidget(self.struct_fill_cb)

        ct.addWidget(self._separator())
        _lbl_ptv = QLabel("PTV — planning target")
        _lbl_ptv.setStyleSheet("font-weight: 600;")
        ct.addWidget(_lbl_ptv)
        self.ptv_combo = QComboBox()
        self.ptv_combo.addItem("(select PTV…)")
        self.ptv_combo.setToolTip(
            "Choose which structure is the planning target volume.\n"
            "The Collimator tab designs its aperture around this structure —\n"
            "selecting a PTV unlocks that step."
        )
        self.ptv_combo.currentIndexChanged.connect(self._on_ptv_changed)
        ct.addWidget(self.ptv_combo)

    def _build_trim_section(self, sb):
        # ── Advanced · Trim Contours ────────────────────────────────────────
        _, tr = self._collapsible_section("Advanced · Trim Contours", sb)

        _trim_note = QLabel(
            "⚠ Only use if the CT's ImagePositionPatient was NOT corrected.\n"
            "Set to 0 and re-apply if you already ran fix_trimmed_ct_ipp.py."
        )
        _trim_note.setWordWrap(True)
        _trim_note.setStyleSheet("color: #f59e0b; font-size: 10px;")
        tr.addWidget(_trim_note)

        tr.addWidget(QLabel("Row offset  (absolute — re-apply changes it)"))
        self._trim_offset_spin = QSpinBox()
        self._trim_offset_spin.setRange(-2000, 2000)
        self._trim_offset_spin.setValue(0)
        self._trim_offset_spin.setToolTip(
            "Absolute shift in CT rows applied to all contour masks.\n"
            "Negative = shift toward anterior (use when CT had its anterior rows removed).\n"
            "Example: CT trimmed by removing rows 0–123 → enter –124.\n"
            "Set to 0 and re-apply to reset."
        )
        self._trim_offset_spin.setSuffix(" rows")
        tr.addWidget(self._trim_offset_spin)

        self._trim_applied_lbl = QLabel("No trim applied.")
        self._trim_applied_lbl.setObjectName("mutedLabel")
        tr.addWidget(self._trim_applied_lbl)

        btn_trim = QPushButton("Apply Trim Offset")
        btn_trim.setToolTip(
            "Shift ALL loaded structure masks by this row count (absolute from\n"
            "original loaded position). Apply with 0 to reset."
        )
        btn_trim.clicked.connect(self._on_trim_contours)
        tr.addWidget(btn_trim)

        btn_export_rs = QPushButton("Export Trimmed RTStruct (.dcm)…")
        btn_export_rs.setToolTip(
            "Save a new RTStruct DICOM with contour coordinates shifted to match\n"
            "the trimmed CT.  Requires the original RTStruct to have been loaded."
        )
        btn_export_rs.clicked.connect(self._on_export_rtstruct)
        tr.addWidget(btn_export_rs)

    def _add_structures_to_list(self, new_structures):
        self.structures.update(new_structures)
        self.struct_list.blockSignals(True)
        for name, s in new_structures.items():
            item = QListWidgetItem("● " + name)
            item.setData(Qt.UserRole, name)  # store plain name
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            r, g, b = (int(c * 255) for c in s["color"])
            item.setForeground(QColor(r, g, b))
            item.setToolTip("Click to toggle visibility")
            self.struct_list.addItem(item)
        self.struct_list.blockSignals(False)
        # PTV combo must be refreshed before the CC tab syncs — the CC tab
        # keys its aperture extraction off the selected PTV.
        self._refresh_ptv_combo()
        # Push the new structures to the CC tab so the user doesn't have to
        # click "Use CT structures" / "Extract BEV" — they appear ready to go.
        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        # Keep the isodose "Clip to body" dropdown in sync with the loaded
        # structure list.
        self._refresh_isodose_body_combo()
        self._refresh_ref_structure_combo()
        # Contours are the DVH's other input — refresh it (and tab readiness)
        # so contours-after-dose works the same as dose-after-contours.
        self._sync_dvh_panel()

    def _build_mask_vtk_image_from_rtutils(self, mask, series_data):
        """Canonicalize an rt-utils mask onto the CT grid, or None if it does
        not land on that grid -- a misplaced ROI still looks plausible."""
        vol = utils.rtutils_mask_to_canonical(mask, series_data)
        dims = self.image.GetDimensions()
        if vol.shape != (dims[2], dims[1], dims[0]):
            return None
        return self._build_mask_vtk_image(
            vol, dims, self.image.GetSpacing(), self.image.GetOrigin()
        )

    def _build_mask_vtk_image(self, vol_uint8, dims, spacing, origin):
        img = vtk.vtkImageData()
        img.SetDimensions(*dims)
        img.SetSpacing(*spacing)
        img.SetOrigin(*origin)
        arr = numpy_to_vtk(vol_uint8.ravel(), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        img.GetPointData().SetScalars(arr)
        return img

    def _make_mask_3d_actor(self, mask_vtk, color, opacity):
        try:
            contour = vtk.vtkFlyingEdges3D()
        except AttributeError:
            contour = vtk.vtkMarchingCubes()
        contour.SetInputData(mask_vtk)
        contour.SetValue(0, 0.5)
        contour.ComputeNormalsOn()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(contour.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(opacity)
        actor.PickableOff()
        return actor

    def _make_mask_2d_overlays(self, mask_vtk, color, opacity):
        overlays = {}
        for view_name, d in self.views.items():
            ct_reslice = d["reslice"]
            renderer = d["renderer"]

            lut = vtk.vtkLookupTable()
            lut.SetNumberOfTableValues(2)
            lut.SetTableRange(0, 1)
            lut.SetTableValue(0, 0, 0, 0, 0)
            lut.SetTableValue(1, color[0], color[1], color[2], 1)
            lut.Build()

            reslice = vtk.vtkImageReslice()
            reslice.SetInputData(mask_vtk)
            reslice.SetOutputDimensionality(2)
            reslice.SetInterpolationModeToNearestNeighbor()
            reslice.SetBackgroundLevel(0)
            reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
            reslice.SetOutputSpacing(*ct_reslice.GetOutputSpacing())
            reslice.Update()

            color_map = vtk.vtkImageMapToColors()
            color_map.SetInputConnection(reslice.GetOutputPort())
            color_map.SetLookupTable(lut)
            color_map.SetOutputFormatToRGBA()

            fill_actor = vtk.vtkImageActor()
            fill_actor.GetMapper().SetInputConnection(color_map.GetOutputPort())
            fill_actor.SetOpacity(opacity * 0.3)
            fill_actor.SetVisibility(self.struct_fill_cb.isChecked())
            fill_actor.PickableOff()
            renderer.AddActor(fill_actor)

            contour = vtk.vtkContourFilter()
            contour.SetInputConnection(reslice.GetOutputPort())
            contour.SetValue(0, 0.5)

            contour_mapper = vtk.vtkPolyDataMapper()
            contour_mapper.SetInputConnection(contour.GetOutputPort())
            contour_mapper.ScalarVisibilityOff()

            contour_actor = vtk.vtkActor()
            contour_actor.SetMapper(contour_mapper)
            contour_actor.GetProperty().SetColor(*color)
            contour_actor.GetProperty().SetLineWidth(3)
            contour_actor.GetProperty().SetRenderLinesAsTubes(True)
            contour_actor.PickableOff()
            renderer.AddActor(contour_actor)

            overlays[view_name] = {
                "actor": fill_actor, "contour_actor": contour_actor,
                "reslice": reslice, "lut": lut,
            }
        return overlays

    def _sync_mask_overlay_spacing(self, view_name):
        if view_name not in self.views:
            return
        sp = self.views[view_name]["reslice"].GetOutputSpacing()
        for s in self.structures.values():
            ov = s.get("overlays", {}).get(view_name)
            if ov:
                ov["reslice"].SetOutputSpacing(*sp)

    def _on_struct_item_clicked(self, item):
        name = item.data(Qt.UserRole)
        if name is None:
            # Fallback for items added without UserRole (shouldn't happen)
            name = item.text().lstrip("● ◌ ").strip()
        if name not in self.structures:
            return
        s = self.structures[name]
        visible = not s.get("visible", True)
        s["visible"] = visible
        item.setText(("● " if visible else "◌ ") + name)
        if s.get("actor_3d"):
            s["actor_3d"].SetVisibility(visible)
        fill_on = visible and self.struct_fill_cb.isChecked()
        for ov in s.get("overlays", {}).values():
            ov["actor"].SetVisibility(fill_on)
            if ov.get("contour_actor"):
                ov["contour_actor"].SetVisibility(visible)
        self.render_window.Render()

    def _on_struct_item_changed(self, item):
        # No-op: visibility is handled entirely in _on_struct_item_clicked now.
        pass

    def _on_struct_opacity_changed(self, value):
        opacity = value / 100.0
        for s in self.structures.values():
            if s.get("actor_3d"):
                s["actor_3d"].GetProperty().SetOpacity(opacity)
            for ov in s.get("overlays", {}).values():
                ov["actor"].SetOpacity(opacity * 0.3)
        self.render_window.Render()

    def _on_struct_fill_toggled(self, checked):
        for s in self.structures.values():
            if not s.get("visible"):
                continue
            for ov in s.get("overlays", {}).values():
                ov["actor"].SetVisibility(checked)
        self.render_window.Render()

    # ------------------------------------------------------------------
    # Contour trim
    # ------------------------------------------------------------------

    def _on_trim_contours(self):
        """Apply an ABSOLUTE row-offset to all structure masks.

        Each call resets the mask to its original loaded origin and then
        applies the specified number of rows.  Setting the spinbox to 0
        and clicking Apply is a full reset.

        When the CT's ImagePositionPatient has NOT been fixed after trimming
        the CT DICOM, use a negative offset equal to the number of rows that
        were removed from the front (e.g. –124 if rows 0–123 were removed).

        If fix_trimmed_ct_ipp.py was already run, set the offset to 0.
        """
        if not self.structures:
            QMessageBox.warning(self, "No structures", "Load contours first.")
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return

        n_slices = self._trim_offset_spin.value()
        spacing  = self.image.GetSpacing()
        shift_y  = n_slices * spacing[1]   # absolute mm shift from original origin

        opacity = self.struct_opacity_slider.value() / 100.0
        for name, s in self.structures.items():
            mask_vtk = s.get("vtk_mask")
            if mask_vtk is None:
                continue

            # Restore original origin then apply absolute offset
            orig = s.get("_orig_mask_origin")
            if orig is None:
                orig = list(mask_vtk.GetOrigin())
                s["_orig_mask_origin"] = orig
            new_origin = [orig[0], orig[1] + shift_y, orig[2]]
            mask_vtk.SetOrigin(*new_origin)
            mask_vtk.Modified()

            # Rebuild 3D actor
            if s.get("actor_3d"):
                for ren in (self.ren_axial, self.ren_coronal,
                            self.ren_sagittal, self.ren_3d):
                    ren.RemoveActor(s["actor_3d"])
            actor_3d = self._make_mask_3d_actor(mask_vtk, s["color"], opacity)
            actor_3d.SetVisibility(s.get("visible", True))
            self.ren_3d.AddActor(actor_3d)
            s["actor_3d"] = actor_3d

            # Rebuild 2D overlays
            for ov in s.get("overlays", {}).values():
                for ren in (self.ren_axial, self.ren_coronal, self.ren_sagittal):
                    ren.RemoveActor(ov["actor"])
                    if ov.get("contour_actor"):
                        ren.RemoveActor(ov["contour_actor"])
            s["overlays"] = self._make_mask_2d_overlays(mask_vtk, s["color"], opacity)
            visible = s.get("visible", True)
            fill_on = visible and self.struct_fill_cb.isChecked()
            for ov in s["overlays"].values():
                ov["actor"].SetVisibility(fill_on)
                if ov.get("contour_actor"):
                    ov["contour_actor"].SetVisibility(visible)

        self.render_window.Render()
        msg = (f"Trim reset (0 offset)" if n_slices == 0
               else f"Trim applied: {n_slices} rows ({shift_y:.2f} mm along Y)")
        if hasattr(self, "_trim_applied_lbl"):
            self._trim_applied_lbl.setText(msg)
        self.app.statusBar().showMessage(msg)

    def _on_export_rtstruct(self):
        """Write a new RTStruct DICOM with contour Y-coords shifted to match
        the trimmed (and possibly wrong-IPP) CT, based on the current trim offset.

        For each ROI's ContourData the Y component of every (x,y,z) triplet is
        shifted by  n_rows × CT_spacing_Y  (same shift that was applied to the
        VTK mask origins).  Set the trim spinbox to 0 before exporting if the
        CT IPP has already been corrected by fix_trimmed_ct_ipp.py.
        """
        if not self._rtstruct_ds:
            QMessageBox.warning(
                self, "No RTStruct",
                "Load a DICOM RTStruct (.dcm) file first.\n"
                "NIfTI segmentations cannot be exported as RTStruct."
            )
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Trimmed RTStruct", "RTStruct_trimmed.dcm",
            "DICOM (*.dcm)"
        )
        if not out_path:
            return

        import copy
        n_slices = self._trim_offset_spin.value()
        spacing  = self.image.GetSpacing()
        shift_y  = n_slices * spacing[1]   # mm shift in LPS Y direction

        ds = copy.deepcopy(self._rtstruct_ds)
        n_pts_moved = 0
        for roi_contour in getattr(ds, "ROIContourSequence", []):
            for item in getattr(roi_contour, "ContourSequence", []):
                raw = [float(v) for v in item.ContourData]
                # ContourData layout: [x0,y0,z0, x1,y1,z1, ...]
                # Shift Y (index 1, 4, 7, …) by shift_y
                for i in range(1, len(raw), 3):
                    raw[i] += shift_y
                item.ContourData = [f"{v:.4f}" for v in raw]
                n_pts_moved += len(raw) // 3

        try:
            ds.save_as(out_path)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        self.app.statusBar().showMessage(
            f"RTStruct exported: {n_pts_moved} points shifted by "
            f"{shift_y:.2f} mm → {out_path}"
        )
        QMessageBox.information(
            self, "Export complete",
            f"Saved to:\n{out_path}\n\n"
            f"{n_pts_moved} contour points shifted by {shift_y:.2f} mm (Y axis).\n\n"
            f"Offset applied: {n_slices} rows × {spacing[1]:.4f} mm/row."
        )

    def _refresh_ptv_combo(self):
        """Rebuild the PTV dropdown from the loaded structures, keeping the
        current choice when it still exists."""
        if not hasattr(self, "ptv_combo"):
            return
        current = self.ptv_name
        self.ptv_combo.blockSignals(True)
        self.ptv_combo.clear()
        self.ptv_combo.addItem("(select PTV…)")
        for name in self.structures:
            self.ptv_combo.addItem(name)
        idx = self.ptv_combo.findText(current) if current else -1
        self.ptv_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.ptv_combo.blockSignals(False)
        if idx < 0:
            self.ptv_name = None

    def _on_ptv_changed(self, _idx):
        text = self.ptv_combo.currentText()
        self.ptv_name = text if text and not text.startswith("(") else None

        # The Collimator tab keys its aperture off the PTV — resync it.
        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()

        if self.ptv_name:
            self.app.statusBar().showMessage(
                f"PTV set to '{self.ptv_name}' — open the Collimator tab to "
                "design the aperture (margin, smoothing, BEV)."
            )
