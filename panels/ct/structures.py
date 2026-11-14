"""Structures: structure list, mask actors, PTV choice, contour trim."""

import copy

import numpy as np
import vtk
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
)
from vtkmodules.util.numpy_support import numpy_to_vtk

import utils


def _render_panel(panel):
    fn = getattr(panel, "_render", None)
    if fn is not None:
        fn()
    elif getattr(panel, "render_window", None) is not None:
        panel.render_window.Render()


def _line_alpha(opacity):
    return min(1.0, max(0.0, float(opacity) * 1.8))


class StructuresMixin:
    def _build_structures_section(self, ct):
        ct.addWidget(QLabel("Structures"))
        self.struct_list = QListWidget()
        self.struct_list.setMaximumHeight(120)
        self.struct_list.itemClicked.connect(self._on_struct_item_clicked)
        self.struct_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.struct_list.customContextMenuRequested.connect(self._on_struct_context_menu)
        ct.addWidget(self.struct_list)

        self.struct_opacity_slider = self._make_slider(0, 100, 50)
        self.struct_opacity_slider.setToolTip(
            "2D contour/fill and 3D structure surface opacity (%)."
        )
        self.struct_opacity_slider.valueChanged.connect(self._on_struct_opacity_changed)
        ct.addLayout(self._labeled_slider("Opacity %:", self.struct_opacity_slider))

        self.struct_fill_cb = QCheckBox("Fill contours")
        self.struct_fill_cb.setChecked(True)
        self.struct_fill_cb.toggled.connect(self._on_struct_fill_toggled)
        ct.addWidget(self.struct_fill_cb)

        ct.addWidget(self._separator())
        ct.addWidget(QLabel("Target (PTV)"))
        self.ptv_combo = QComboBox()
        self.ptv_combo.addItem("(Select PTV)")
        self.ptv_combo.setToolTip(
            "Select the planning target volume (PTV) used by the Collimator tab."
        )
        self.ptv_combo.currentIndexChanged.connect(self._on_ptv_changed)
        ct.addWidget(self.ptv_combo)

    def _build_trim_section(self, sb):
        _, tr = self._collapsible_section("Trim Contours", sb)

        _trim_note = QLabel(
            "Shift structure masks when CT ImagePositionPatient was not updated (0 = reset)."
        )
        _trim_note.setWordWrap(True)
        _trim_note.setObjectName("mutedLabel")
        tr.addWidget(_trim_note)

        tr.addWidget(QLabel("Row Offset"))
        self._trim_offset_spin = QSpinBox()
        self._trim_offset_spin.setRange(-2000, 2000)
        self._trim_offset_spin.setValue(0)
        self._trim_offset_spin.setToolTip(
            "Absolute shift in CT rows applied to all structure masks (0 resets)."
        )
        self._trim_offset_spin.setSuffix(" rows")
        tr.addWidget(self._trim_offset_spin)

        self._trim_applied_lbl = QLabel("No offset applied")
        self._trim_applied_lbl.setObjectName("mutedLabel")
        tr.addWidget(self._trim_applied_lbl)

        btn_trim = QPushButton("Apply Offset")
        btn_trim.setToolTip(
            "Shift all loaded structure masks by this row count from original origin."
        )
        btn_trim.clicked.connect(self._on_trim_contours)
        tr.addWidget(btn_trim)

        btn_export_rs = QPushButton("Export Structure Set…")
        btn_export_rs.setToolTip(
            "Export a DICOM RT Structure Set (.dcm) with coordinates shifted by the row offset."
        )
        btn_export_rs.clicked.connect(self._on_export_rtstruct)
        tr.addWidget(btn_export_rs)

    # ------------------------------------------------------------------
    # Actor lifecycle & structure management
    # ------------------------------------------------------------------

    def _remove_structure_actors(self, s):
        if not s:
            return
        actor_3d = s.get("actor_3d")
        if actor_3d is not None:
            if hasattr(self, "ren_3d") and self.ren_3d is not None:
                self.ren_3d.RemoveViewProp(actor_3d)
            s["actor_3d"] = None
        mpr_rens = list(self._ren_map.values()) if hasattr(self, "ren_axial") else []
        for view_name, ov in list(s.get("overlays", {}).items()):
            target_rens = []
            if hasattr(self, "views") and view_name in self.views:
                target_rens.append(self.views[view_name]["renderer"])
            target_rens.extend(r for r in mpr_rens if r not in target_rens)
            for key in ("actor", "contour_actor"):
                prop = ov.get(key)
                if prop is not None:
                    for ren in target_rens:
                        ren.RemoveViewProp(prop)
        if "overlays" in s:
            s["overlays"] = {}

    def _sync_structure_dependents(self):
        self._refresh_ptv_combo()
        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        self._refresh_isodose_body_combo()
        self._refresh_ref_structure_combo()
        if hasattr(self, "_refresh_contour_combo"):
            self._refresh_contour_combo()
            self._refresh_contour_status()
        self._sync_dvh_panel()
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()

    def _add_structures_to_list(self, new_structures):
        self.struct_list.blockSignals(True)
        for name, s in new_structures.items():
            if name in self.structures:
                self._remove_structure_actors(self.structures[name])
                for row in range(self.struct_list.count() - 1, -1, -1):
                    it = self.struct_list.item(row)
                    if it is not None and it.data(Qt.UserRole) == name:
                        self.struct_list.takeItem(row)
            self.structures[name] = s
            visible = bool(s.get("visible", True))
            item = QListWidgetItem(("● " if visible else "◌ ") + name)
            item.setData(Qt.UserRole, name)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            r, g, b = (
                max(0, min(255, int(round(float(c) * 255.0))))
                for c in s["color"]
            )
            item.setForeground(QColor(r, g, b))
            item.setToolTip("Click to toggle visibility (right-click for options)")
            self.struct_list.addItem(item)
        self.struct_list.blockSignals(False)
        self._sync_structure_dependents()

    def _remove_structure(self, name):
        s = self.structures.pop(name, None)
        if s is None:
            return
        if getattr(self, "_contour_stroke", None) and self._contour_stroke.get("name") == name:
            self._contour_cancel_stroke(render=False)
        self._remove_structure_actors(s)
        self.contour_volumes.pop(name, None)
        self.contour_axis_hint.pop(name, None)
        self._contour_undo = [u for u in self._contour_undo if u[0] != name]
        if hasattr(self, "_btn_contour_undo"):
            self._btn_contour_undo.setEnabled(bool(self._contour_undo))
        if self._contour_last_slice and self._contour_last_slice[0] == name:
            self._contour_last_slice = None
        if self._contour_active == name:
            self._contour_active = None
            if hasattr(self, "contour_draw_btn") and self.contour_draw_btn.isChecked():
                self.contour_draw_btn.setChecked(False)
        if self.ptv_name == name:
            self.ptv_name = None
        if getattr(self, "_isodose_body_name", None) == name:
            self._isodose_body_name = None
            self._isodose_body_reslices = {}
        if getattr(self, "ref_structure_name", None) == name:
            self.ref_structure_name = None

        self.struct_list.blockSignals(True)
        for row in range(self.struct_list.count() - 1, -1, -1):
            it = self.struct_list.item(row)
            if it is not None and it.data(Qt.UserRole) == name:
                self.struct_list.takeItem(row)
        self.struct_list.blockSignals(False)
        self._sync_structure_dependents()
        _render_panel(self)

    def _rename_structure(self, old_name, new_name):
        new_name = (new_name or "").strip()
        if not new_name or new_name == old_name or old_name not in self.structures:
            return False
        if new_name in self.structures:
            return False
        s = self.structures.pop(old_name)
        self.structures[new_name] = s
        if old_name in self.contour_volumes:
            self.contour_volumes[new_name] = self.contour_volumes.pop(old_name)
        if old_name in self.contour_axis_hint:
            self.contour_axis_hint[new_name] = self.contour_axis_hint.pop(old_name)
        self._contour_undo = [
            (new_name if u[0] == old_name else u[0], u[1], u[2], u[3])
            for u in self._contour_undo
        ]
        if self._contour_last_slice and self._contour_last_slice[0] == old_name:
            _, ax, idx = self._contour_last_slice
            self._contour_last_slice = (new_name, ax, idx)
        if self._contour_active == old_name:
            self._contour_active = new_name
        if self.ptv_name == old_name:
            self.ptv_name = new_name
        if getattr(self, "_isodose_body_name", None) == old_name:
            self._isodose_body_name = new_name
        if getattr(self, "ref_structure_name", None) == old_name:
            self.ref_structure_name = new_name

        visible = bool(s.get("visible", True))
        self.struct_list.blockSignals(True)
        for row in range(self.struct_list.count()):
            it = self.struct_list.item(row)
            if it is not None and it.data(Qt.UserRole) == old_name:
                it.setData(Qt.UserRole, new_name)
                it.setText(("● " if visible else "◌ ") + new_name)
                break
        self.struct_list.blockSignals(False)
        self._sync_structure_dependents()
        return True

    def _on_struct_context_menu(self, pos):
        item = self.struct_list.itemAt(pos)
        if item is None:
            return
        name = item.data(Qt.UserRole)
        if not name or name not in self.structures:
            return
        menu = QMenu(self)
        act_rename = menu.addAction("Rename…")
        act_delete = menu.addAction("Delete")
        chosen = menu.exec(self.struct_list.viewport().mapToGlobal(pos))
        if chosen == act_rename:
            new_name, ok = QInputDialog.getText(
                self, "Rename Structure", "New name:", text=name
            )
            if ok and new_name.strip() and new_name.strip() != name:
                if not self._rename_structure(name, new_name.strip()):
                    QMessageBox.warning(
                        self, "Rename Structure",
                        f"'{new_name.strip()}' already exists."
                    )
        elif chosen == act_delete:
            self._remove_structure(name)

    # ------------------------------------------------------------------
    # VTK mask & overlay builders
    # ------------------------------------------------------------------

    def _build_mask_vtk_image_from_rtutils(self, mask, series_data):
        """Canonicalize an rt-utils mask onto the CT grid, or None if mismatched."""
        vol = utils.rtutils_mask_to_canonical(mask, series_data)
        dims = self.image.GetDimensions()
        if vol.shape != (dims[2], dims[1], dims[0]):
            return None
        return self._build_mask_vtk_image(
            vol, dims, self.image.GetSpacing(), self.image.GetOrigin()
        )

    def _build_mask_vtk_image(self, vol_uint8, dims, spacing, origin):
        img = vtk.vtkImageData()
        img.SetDimensions(*(int(d) for d in dims))
        img.SetSpacing(*(float(s) for s in spacing))
        img.SetOrigin(*(float(o) for o in origin))
        flat = np.ascontiguousarray(vol_uint8, dtype=np.uint8).ravel()
        arr = numpy_to_vtk(flat, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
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
        contour.ComputeScalarsOff()
        if hasattr(contour, "ComputeGradientsOff"):
            contour.ComputeGradientsOff()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(contour.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        rgb = tuple(float(c) for c in color)
        alpha = float(opacity)
        actor.GetProperty().SetColor(*rgb)
        actor.GetProperty().SetOpacity(alpha)
        actor.PickableOff()
        return actor

    def _make_mask_2d_overlays(self, mask_vtk, color, opacity):
        overlays = {}
        rgb = tuple(float(c) for c in color)
        alpha = float(opacity)
        fill_checked = bool(self.struct_fill_cb.isChecked())

        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(2)
        lut.SetTableRange(0.0, 1.0)
        lut.SetTableValue(0, 0.0, 0.0, 0.0, 0.0)
        lut.SetTableValue(1, rgb[0], rgb[1], rgb[2], 1.0)
        lut.Build()

        for view_name, d in self.views.items():
            ct_reslice = d["reslice"]
            renderer = d["renderer"]
            sp = tuple(float(v) for v in ct_reslice.GetOutputSpacing())

            reslice = vtk.vtkImageReslice()
            reslice.SetInputData(mask_vtk)
            reslice.SetOutputDimensionality(2)
            reslice.SetInterpolationModeToNearestNeighbor()
            reslice.SetAutoCropOutput(True)
            reslice.SetBackgroundLevel(0)
            reslice.SetResliceAxes(ct_reslice.GetResliceAxes())
            reslice.SetOutputSpacing(*sp)

            color_map = vtk.vtkImageMapToColors()
            color_map.SetInputConnection(reslice.GetOutputPort())
            color_map.SetLookupTable(lut)
            color_map.SetOutputFormatToRGBA()

            fill_actor = vtk.vtkImageActor()
            fill_actor.GetMapper().SetInputConnection(color_map.GetOutputPort())
            fill_actor.SetOpacity(alpha * 0.3)
            fill_actor.SetVisibility(fill_checked)
            fill_actor.SetPosition(0.0, 0.0, 0.02)
            fill_actor.PickableOff()
            renderer.AddActor(fill_actor)

            contour = vtk.vtkContourFilter()
            contour.SetInputConnection(reslice.GetOutputPort())
            contour.SetValue(0, 0.5)
            contour.ComputeScalarsOff()
            contour.ComputeNormalsOff()
            contour.ComputeGradientsOff()

            contour_mapper = vtk.vtkPolyDataMapper()
            contour_mapper.SetInputConnection(contour.GetOutputPort())
            contour_mapper.ScalarVisibilityOff()

            contour_actor = vtk.vtkActor()
            contour_actor.SetMapper(contour_mapper)
            prop = contour_actor.GetProperty()
            prop.SetColor(*rgb)
            prop.SetLineWidth(1.8)
            prop.SetOpacity(_line_alpha(alpha))
            prop.LightingOff()
            contour_actor.SetPosition(0.0, 0.0, 0.08)
            contour_actor.PickableOff()
            renderer.AddActor(contour_actor)
            renderer.ResetCameraClippingRange()

            overlays[view_name] = {
                "actor": fill_actor,
                "contour_actor": contour_actor,
                "reslice": reslice,
                "lut": lut,
            }
        return overlays

    def _sync_mask_overlay_spacing(self, view_name):
        if view_name not in self.views:
            return
        d = self.views[view_name]
        ct_reslice = d["reslice"]
        axes = ct_reslice.GetResliceAxes()
        sp = tuple(float(v) for v in ct_reslice.GetOutputSpacing())
        for s in self.structures.values():
            ov = s.get("overlays", {}).get(view_name)
            if ov:
                if ov["reslice"].GetResliceAxes() is not axes:
                    ov["reslice"].SetResliceAxes(axes)
                ov["reslice"].SetOutputSpacing(*sp)
        dose_reslice = getattr(self, "dose_reslices", {}).get(view_name)
        if dose_reslice is not None:
            if dose_reslice.GetResliceAxes() is not axes:
                dose_reslice.SetResliceAxes(axes)
            dose_reslice.SetOutputSpacing(*sp)
        if (
            getattr(self, "dose_image", None) is not None
            and hasattr(self, "_update_isodose_overlay")
            and self._dose_display_mode() in ("iso", "dose_rate_iso")
        ):
            self._update_isodose_overlay(view_name)
        if getattr(self, "ref_point_world", None) is not None and hasattr(self, "_sync_ref_point_ring"):
            self._sync_ref_point_ring(view_name)
        d["renderer"].ResetCameraClippingRange()

    # ------------------------------------------------------------------
    # Visibility / opacity / fill handlers
    # ------------------------------------------------------------------

    def _on_struct_item_clicked(self, item):
        name = item.data(Qt.UserRole)
        if name is None:
            name = item.text().lstrip("● ◌ ").strip()
        if name not in self.structures:
            return
        s = self.structures[name]
        visible = bool(not s.get("visible", True))
        s["visible"] = visible
        item.setText(("● " if visible else "◌ ") + name)
        if s.get("actor_3d") is not None:
            s["actor_3d"].SetVisibility(visible)
            if visible and hasattr(self, "ren_3d"):
                self.ren_3d.ResetCameraClippingRange()
        fill_on = bool(visible and self.struct_fill_cb.isChecked())
        for view_name, ov in s.get("overlays", {}).items():
            ov["actor"].SetVisibility(fill_on)
            if ov.get("contour_actor") is not None:
                ov["contour_actor"].SetVisibility(visible)
            if visible and view_name in self.views:
                self.views[view_name]["renderer"].ResetCameraClippingRange()
        _render_panel(self)

    def _on_struct_item_changed(self, item):
        pass

    def _on_struct_opacity_changed(self, value):
        opacity = float(value) / 100.0
        line_opacity = _line_alpha(opacity)
        for s in self.structures.values():
            if s.get("actor_3d") is not None:
                s["actor_3d"].GetProperty().SetOpacity(opacity)
            for ov in s.get("overlays", {}).values():
                ov["actor"].SetOpacity(opacity * 0.3)
                if ov.get("contour_actor") is not None:
                    ov["contour_actor"].GetProperty().SetOpacity(line_opacity)
        _render_panel(self)

    def _on_struct_fill_toggled(self, checked):
        show_fill = bool(checked)
        for s in self.structures.values():
            if not s.get("visible", True):
                continue
            for ov in s.get("overlays", {}).values():
                ov["actor"].SetVisibility(show_fill)
        _render_panel(self)

    # ------------------------------------------------------------------
    # Contour trim
    # ------------------------------------------------------------------

    def _on_trim_contours(self):
        """Apply an absolute row-offset to all structure masks in place."""
        if not self.structures:
            QMessageBox.warning(self, "No Structures", "Load structures first.")
            return
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return

        n_slices = int(self._trim_offset_spin.value())
        spacing = self.image.GetSpacing()
        shift_y = float(n_slices) * float(spacing[1])

        for s in self.structures.values():
            mask_vtk = s.get("vtk_mask")
            if mask_vtk is None:
                continue
            orig = s.get("_orig_mask_origin")
            if orig is None:
                orig = [float(v) for v in mask_vtk.GetOrigin()]
                s["_orig_mask_origin"] = orig
            mask_vtk.SetOrigin(float(orig[0]), float(orig[1]) + shift_y, float(orig[2]))
            mask_vtk.Modified()
            for ov in s.get("overlays", {}).values():
                ov["reslice"].Modified()

        if hasattr(self, "ren_3d") and self.ren_3d is not None:
            self.ren_3d.ResetCameraClippingRange()
        for d in self.views.values():
            d["renderer"].ResetCameraClippingRange()
        if getattr(self, "_isodose_body_name", None) and hasattr(self, "_update_isodose_overlay"):
            for view_name in getattr(self, "isodose_actors", {}):
                self._update_isodose_overlay(view_name)

        _render_panel(self)
        msg = (
            "Offset reset (0 rows)"
            if n_slices == 0
            else f"Offset applied: {n_slices} rows ({shift_y:.2f} mm along Y)"
        )
        if hasattr(self, "_trim_applied_lbl"):
            self._trim_applied_lbl.setText(msg)
        self.app.statusBar().showMessage(msg)

    def _on_export_rtstruct(self):
        """Write a new RT Structure Set DICOM with contour Y-coords shifted by trim offset."""
        if not self._rtstruct_ds:
            QMessageBox.warning(
                self, "No Structure Set",
                "Load a DICOM RT Structure Set (.dcm) first.\n"
                "NIfTI segmentations cannot be exported here.",
            )
            return
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Shifted RT Structure Set", "RT_Structure_Set_shifted.dcm",
            "DICOM (*.dcm)"
        )
        if not out_path:
            return

        n_slices = int(self._trim_offset_spin.value())
        spacing = self.image.GetSpacing()
        shift_y = float(n_slices) * float(spacing[1])

        ds = copy.deepcopy(self._rtstruct_ds)
        n_pts_moved = 0
        for roi_contour in getattr(ds, "ROIContourSequence", []):
            for item in getattr(roi_contour, "ContourSequence", []):
                raw = [float(v) for v in item.ContourData]
                for i in range(1, len(raw), 3):
                    raw[i] += shift_y
                item.ContourData = [f"{v:.4f}" for v in raw]
                n_pts_moved += len(raw) // 3

        try:
            ds.save_as(out_path)
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", str(e))
            return

        self.app.statusBar().showMessage(
            f"Exported Structure Set ({n_pts_moved} points shifted by "
            f"{shift_y:.2f} mm) to {out_path}"
        )
        QMessageBox.information(
            self, "Export Complete",
            f"Saved to:\n{out_path}\n\n"
            f"{n_pts_moved} contour points shifted by {shift_y:.2f} mm (Y axis).\n"
            f"Offset applied: {n_slices} rows × {spacing[1]:.4f} mm/row.",
        )

    # ------------------------------------------------------------------
    # PTV selection
    # ------------------------------------------------------------------

    def _refresh_ptv_combo(self):
        if not hasattr(self, "ptv_combo"):
            return
        current = self.ptv_name
        self.ptv_combo.blockSignals(True)
        self.ptv_combo.clear()
        self.ptv_combo.addItem("(Select PTV)")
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

        cc = getattr(self.app, "cc_panel", None)
        if cc is not None and hasattr(cc, "sync_from_ct"):
            cc.sync_from_ct()
        if hasattr(self.app, "update_workflow_status"):
            self.app.update_workflow_status()
        if hasattr(self.app, "home_panel"):
            self.app.home_panel.refresh_status()

        if self.ptv_name:
            self.app.statusBar().showMessage(
                f"Target (PTV): {self.ptv_name} — open Collimator to generate BEV aperture"
            )
