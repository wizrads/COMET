"""Contouring: draw structures on the MPR views (strokes, undo,
interpolate, export).
"""

import os

import numpy as np
import vtk
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
)
from vtkmodules.util.numpy_support import numpy_to_vtk

import utils
from panels import contouring
from panels.base import NoScrollSpinBox
from panels.ct.structures import _render_panel


class ContouringMixin:
    def _build_contouring_section(self, cn):
        self._subheading(cn, "Contouring", (
            "Draw or edit structures on MPR views. Updates sync across "
            "3D, Target (PTV), Collimator, and DVH."
        ))

        row = QHBoxLayout()
        self.contour_struct_combo = QComboBox()
        self.contour_struct_combo.addItem("(None)")
        self.contour_struct_combo.setToolTip("Active structure for contour drawing.")
        self.contour_struct_combo.currentIndexChanged.connect(
            self._on_contour_struct_changed
        )
        row.addWidget(self.contour_struct_combo, 1)
        btn_new = QPushButton("New…")
        btn_new.setToolTip("Create a new structure for contouring.")
        btn_new.clicked.connect(self._on_contour_new_structure)
        row.addWidget(btn_new)
        cn.addLayout(row)

        self.contour_draw_btn = QPushButton("Draw Contour")
        self.contour_draw_btn.setObjectName("primaryButton")
        self.contour_draw_btn.setCheckable(True)
        self.contour_draw_btn.setToolTip(
            "Toggle drawing mode, then drag in any MPR view to trace a closed contour."
        )
        self.contour_draw_btn.toggled.connect(self._on_contour_draw_toggled)
        cn.addWidget(self.contour_draw_btn)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode:"))
        self.contour_mode_combo = QComboBox()
        self.contour_mode_combo.addItems(["Add", "Erase"])
        mode_row.addWidget(self.contour_mode_combo, 1)
        cn.addLayout(mode_row)

        undo_row = QHBoxLayout()
        self._btn_contour_undo = QPushButton("Undo")
        self._btn_contour_undo.setEnabled(False)
        self._btn_contour_undo.setToolTip("Undo the most recent contour edit.")
        self._btn_contour_undo.clicked.connect(self._on_contour_undo)
        undo_row.addWidget(self._btn_contour_undo)
        btn_clear = QPushButton("Clear Slice")
        btn_clear.setToolTip("Clear this structure on the slice last drawn.")
        btn_clear.clicked.connect(self._on_contour_clear_slice)
        undo_row.addWidget(btn_clear)
        cn.addLayout(undo_row)

        cn.addWidget(self._separator())

        cn.addWidget(QLabel("Slice Interpolation"))
        interp_row = QHBoxLayout()
        interp_row.addWidget(QLabel("Plane:"))
        self.contour_interp_axis_combo = QComboBox()
        self.contour_interp_axis_combo.addItems(
            ["Auto (last drawn)", "Axial", "Coronal", "Sagittal"]
        )
        interp_row.addWidget(self.contour_interp_axis_combo, 1)
        cn.addLayout(interp_row)

        gap_row = QHBoxLayout()
        gap_row.addWidget(QLabel("Max gap:"))
        self.contour_gap_spin = NoScrollSpinBox()
        self.contour_gap_spin.setRange(1, 500)
        self.contour_gap_spin.setValue(30)
        self.contour_gap_spin.setSuffix(" slices")
        self.contour_gap_spin.setToolTip(
            "Gaps wider than this slice count are left uninterpolated."
        )
        gap_row.addWidget(self.contour_gap_spin)
        gap_row.addStretch()
        cn.addLayout(gap_row)

        self._btn_contour_interp = QPushButton("Interpolate Slices")
        self._btn_contour_interp.setToolTip(
            "Shape-based signed-distance interpolation between contoured slices."
        )
        self._btn_contour_interp.clicked.connect(self._on_contour_interpolate)
        cn.addWidget(self._btn_contour_interp)

        cn.addWidget(self._separator())

        self._btn_contour_export_nifti = QPushButton("Export Mask (NIfTI)…")
        self._btn_contour_export_nifti.setToolTip(
            "Export the active drawn structure as a binary NIfTI mask (.nii.gz)."
        )
        self._btn_contour_export_nifti.clicked.connect(
            self._on_contour_export_nifti
        )
        cn.addWidget(self._btn_contour_export_nifti)

        self._btn_contour_export_rt = QPushButton("Export Structure Set…")
        self._btn_contour_export_rt.setToolTip(
            "Export drawn structures as a DICOM RT Structure Set (.dcm)."
        )
        self._btn_contour_export_rt.clicked.connect(self._on_contour_export_rtstruct)
        cn.addWidget(self._btn_contour_export_rt)

        self.contour_status_lbl = QLabel("No active structure")
        self.contour_status_lbl.setWordWrap(True)
        self.contour_status_lbl.setObjectName("mutedLabel")
        cn.addWidget(self.contour_status_lbl)

    # ------------------------------------------------------------------
    # Coordinate picking
    # ------------------------------------------------------------------

    def _get_contour_picker(self):
        picker = getattr(self, "_contour_picker", None)
        if picker is None:
            picker = vtk.vtkWorldPointPicker()
            self._contour_picker = picker
        return picker

    def _contour_view_axes(self, view_name):
        """(slice voxel axis, column voxel axis, row voxel axis) for a view."""
        axis = int(self.views[view_name].get("axis", 2))
        col_axis, row_axis = contouring.PLANE_AXES[axis]
        return axis, col_axis, row_axis

    def _contour_pick_both(self, x_pixel, y_pixel, view_name, renderer):
        """Single VTK pick returning both continuous CT voxel coords and 2D output point."""
        picker = self._get_contour_picker()
        picker.Pick(float(x_pixel), float(y_pixel), 0.0, renderer)
        out_pt = picker.GetPickPosition()
        screen_pt = (float(out_pt[0]), float(out_pt[1]), 0.0)

        d = self.views[view_name]
        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            world = [float(out_pt[0]), float(out_pt[1]), float(out_pt[2])]
        else:
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint([float(out_pt[0]), float(out_pt[1]), float(out_pt[2]), 1.0], lps_h)
            world = [float(lps_h[0]), float(lps_h[1]), float(lps_h[2])]
        axis = int(d.get("axis", 2))
        world[axis] = float(d["reslice"].GetResliceAxesOrigin()[axis])

        origin = self.image.GetOrigin()
        spacing = self.image.GetSpacing()
        voxel = tuple(
            (world[i] - float(origin[i])) / float(spacing[i]) if spacing[i] else 0.0
            for i in range(3)
        )
        return voxel, screen_pt

    def _contour_pick_voxel(self, x_pixel, y_pixel, view_name, renderer):
        """Click pixel -> continuous voxel coordinates (fx, fy, fz) on the CT grid."""
        voxel, _ = self._contour_pick_both(x_pixel, y_pixel, view_name, renderer)
        return voxel

    def _contour_output_point(self, x_pixel, y_pixel, renderer):
        """Click pixel -> reslice-output frame, flattened onto the slice plane."""
        picker = self._get_contour_picker()
        picker.Pick(float(x_pixel), float(y_pixel), 0.0, renderer)
        p = picker.GetPickPosition()
        return (float(p[0]), float(p[1]), 0.0)

    # ------------------------------------------------------------------
    # Stroke lifecycle
    # ------------------------------------------------------------------

    def _contour_begin_stroke(self, x, y, renderer):
        if not self.image:
            return False
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            self.app.statusBar().showMessage(
                "Create or select a structure first",
                4000,
            )
            return False
        view_name = next(
            (n for n, d in self.views.items() if d.get("renderer") is renderer),
            None,
        )
        if view_name is None:
            return False

        self._contour_cancel_stroke(render=False)

        voxel, screen_pt = self._contour_pick_both(x, y, view_name, renderer)
        axis, col_axis, row_axis = self._contour_view_axes(view_name)

        points = vtk.vtkPoints()
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(vtk.vtkCellArray())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        rgb = tuple(float(c) for c in self.structures[name]["color"])
        prop = actor.GetProperty()
        prop.SetColor(*rgb)
        prop.SetLineWidth(2.0)
        prop.LightingOff()
        actor.PickableOff()
        actor.SetPosition(0.0, 0.0, 0.2)
        renderer.AddActor(actor)
        renderer.ResetCameraClippingRange()

        self._contour_stroke = {
            "name": name,
            "view": view_name,
            "renderer": renderer,
            "axis": axis,
            "col_axis": col_axis,
            "row_axis": row_axis,
            "slice": int(round(voxel[axis])),
            "points": [(voxel[col_axis], voxel[row_axis])],
            "screen": [screen_pt],
            "actor": actor,
            "poly": poly,
            "vtk_points": points,
        }
        self._contour_update_preview()
        return True

    def _contour_extend_stroke(self, x, y):
        st = self._contour_stroke
        if st is None:
            return
        voxel, screen_pt = self._contour_pick_both(x, y, st["view"], st["renderer"])
        pt = (voxel[st["col_axis"]], voxel[st["row_axis"]])
        last = st["points"][-1]
        if abs(pt[0] - last[0]) < 0.25 and abs(pt[1] - last[1]) < 0.25:
            return
        st["points"].append(pt)
        st["screen"].append(screen_pt)
        self._contour_update_preview()

    def _contour_update_preview(self):
        st = self._contour_stroke
        if st is None:
            return
        pts, poly = st["vtk_points"], st["poly"]
        screen = st["screen"]
        n_have = pts.GetNumberOfPoints()
        if n_have > len(screen):
            pts.Reset()
            n_have = 0
        for p in screen[n_have:]:
            pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
        n_pts = pts.GetNumberOfPoints()
        lines = vtk.vtkCellArray()
        if n_pts > 1:
            lines.InsertNextCell(n_pts)
            for i in range(n_pts):
                lines.InsertCellPoint(i)
        poly.SetLines(lines)
        pts.Modified()
        poly.Modified()
        st["renderer"].ResetCameraClippingRange()
        _render_panel(self)

    def _contour_cancel_stroke(self, render=True):
        st = self._contour_stroke
        self._contour_stroke = None
        if st is None:
            return
        actor = st.get("actor")
        if actor is not None:
            ren = st.get("renderer")
            if ren is not None:
                ren.RemoveViewProp(actor)
            if hasattr(self, "ren_axial"):
                for r in self._ren_map.values():
                    if r is not None and r is not ren:
                        r.RemoveViewProp(actor)
            actor.SetMapper(None)
        if getattr(self, "_drag_left", False):
            self._drag_left = False
        if render:
            _render_panel(self)

    def _contour_finish_stroke(self):
        st = self._contour_stroke
        self._contour_stroke = None
        if st is None:
            return
        actor = st.get("actor")
        if actor is not None:
            st["renderer"].RemoveViewProp(actor)
            actor.SetMapper(None)

        name = st["name"]
        vol = self.contour_volumes.get(name)
        if vol is None:
            _render_panel(self)
            return

        axis, index = int(st["axis"]), int(st["slice"])
        if not (0 <= index < contouring.n_slices(vol.shape, axis)):
            _render_panel(self)
            return

        erase = self.contour_mode_combo.currentText() == "Erase"
        sel = contouring.slice_selector(axis, index)
        previous = vol[sel].copy()
        changed = contouring.paint_polygon(
            vol, axis, index, st["points"], erase=erase
        )
        if not changed:
            _render_panel(self)
            self.app.statusBar().showMessage(
                "Stroke too small — nothing changed on this slice.",
                4000,
            )
            return

        self._contour_undo.append((name, axis, index, previous))
        del self._contour_undo[:-40]
        self._btn_contour_undo.setEnabled(True)
        self.contour_axis_hint[name] = axis
        self._contour_last_slice = (name, axis, index)

        self._contour_push_volume(name, sel=sel)
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"{'Erased' if erase else 'Added'} {changed} voxels on "
            f"{contouring.AXIS_NAMES[axis]} slice {index} of '{name}'",
            4000,
        )

    # ------------------------------------------------------------------
    # Structure bookkeeping
    # ------------------------------------------------------------------

    def _contour_push_volume(self, name, sel=None):
        """Sync the editable numpy volume into the rendered VTK mask in place.

        When ``sel`` is given, only that 2D slice is copied into the existing
        VTK scalar buffer, avoiding full 3D volume allocations per stroke.
        """
        vol = self.contour_volumes.get(name)
        s = self.structures.get(name)
        if vol is None or s is None:
            return
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return
        scalars = mask_vtk.GetPointData().GetScalars()
        if scalars is not None and scalars.GetNumberOfTuples() == vol.size:
            dst = np.asarray(memoryview(scalars)).reshape(vol.shape)
            if sel is not None:
                dst[sel] = vol[sel]
            else:
                np.copyto(dst, vol)
            scalars.Modified()
        else:
            arr = np.ascontiguousarray(vol, dtype=np.uint8).ravel()
            vtk_arr = numpy_to_vtk(arr, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
            mask_vtk.GetPointData().SetScalars(vtk_arr)
        mask_vtk.Modified()
        for ov in s.get("overlays", {}).values():
            ov["reslice"].Modified()
        if hasattr(self, "ren_3d") and self.ren_3d is not None:
            self.ren_3d.ResetCameraClippingRange()
        _render_panel(self)

    def _on_contour_new_structure(self):
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        name, ok = QInputDialog.getText(
            self, "New Structure", "Structure name:", text="NewROI"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self.structures:
            QMessageBox.warning(
                self, "Name In Use",
                f"'{name}' already exists — choose a different name."
            )
            return

        color = QColorDialog.getColor(
            QColor(255, 170, 0), self, "Structure Color"
        )
        rgb = (
            (float(color.redF()), float(color.greenF()), float(color.blueF()))
            if color.isValid() else (1.0, 0.65, 0.0)
        )

        dims = self.image.GetDimensions()
        vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
        self._contour_register_structure(name, vol, rgb)

        idx = self.contour_struct_combo.findText(name)
        if idx >= 0:
            self.contour_struct_combo.setCurrentIndex(idx)
        self.contour_draw_btn.setChecked(True)
        self.app.statusBar().showMessage(
            f"Structure '{name}' created",
            4000,
        )

    def _contour_register_structure(self, name, vol, color):
        """Add (or replace) a drawn structure and wire up its VTK actors."""
        dims = self.image.GetDimensions()
        spacing = self.image.GetSpacing()
        origin = self.image.GetOrigin()
        opacity = float(self.struct_opacity_slider.value()) / 100.0
        rgb = tuple(float(c) for c in color)

        vol = np.ascontiguousarray(vol, dtype=np.uint8)
        mask_vtk = self._build_mask_vtk_image(vol, dims, spacing, origin)
        actor_3d = self._make_mask_3d_actor(mask_vtk, rgb, opacity)
        self.ren_3d.AddActor(actor_3d)
        self.ren_3d.ResetCameraClippingRange()
        overlays = self._make_mask_2d_overlays(mask_vtk, rgb, opacity)

        self.contour_volumes[name] = vol
        self._contour_active = name
        self._add_structures_to_list({
            name: {
                "color": rgb,
                "vtk_mask": mask_vtk,
                "actor_3d": actor_3d,
                "overlays": overlays,
                "visible": True,
                "roi_number": None,
                "drawn": True,
                "_orig_mask_origin": [float(v) for v in mask_vtk.GetOrigin()],
            }
        })
        self._refresh_contour_combo()
        self._refresh_contour_status()
        _render_panel(self)

    def _refresh_contour_combo(self):
        if not hasattr(self, "contour_struct_combo"):
            return
        current = self._contour_active
        self.contour_struct_combo.blockSignals(True)
        self.contour_struct_combo.clear()
        self.contour_struct_combo.addItem("(None)")
        for name in self.contour_volumes:
            self.contour_struct_combo.addItem(name)
        idx = self.contour_struct_combo.findText(current) if current else -1
        self.contour_struct_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.contour_struct_combo.blockSignals(False)
        if idx < 0:
            self._contour_active = None

    def _on_contour_struct_changed(self, _idx):
        self._contour_cancel_stroke()
        text = self.contour_struct_combo.currentText()
        self._contour_active = (
            text if text and not text.startswith("(") else None
        )
        if self._contour_active is None and self.contour_draw_btn.isChecked():
            self.contour_draw_btn.setChecked(False)
        self._refresh_contour_status()

    def _on_contour_draw_toggled(self, checked):
        if checked and not self._contour_active:
            self.contour_draw_btn.setChecked(False)
            QMessageBox.information(
                self, "No Structure",
                "Create or select a structure to contour first (New…)."
            )
            return
        if not checked:
            self._contour_cancel_stroke()
        self.contour_draw_btn.setText(
            "Stop Drawing" if checked else "Draw Contour"
        )
        if checked and getattr(self, "ref_point_btn", None) is not None:
            self.ref_point_btn.setChecked(False)
        self._refresh_contour_status()

    def _refresh_contour_status(self):
        if not hasattr(self, "contour_status_lbl"):
            return
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            self.contour_status_lbl.setText("No active structure")
            return
        vol = self.contour_volumes[name]
        axis = int(self.contour_axis_hint.get(name, 2))
        keys = contouring.contoured_slices(vol, axis)
        total = int(np.count_nonzero(vol))
        spacing = self.image.GetSpacing() if self.image else (1.0, 1.0, 1.0)
        cc = total * float(spacing[0]) * float(spacing[1]) * float(spacing[2]) / 1000.0
        if total == 0:
            vol_txt = "0 cm³"
        elif cc >= 0.1:
            vol_txt = f"{cc:.2f} cm³"
        elif cc >= 0.01:
            vol_txt = f"{cc:.3f} cm³"
        elif cc >= 1e-4:
            vol_txt = f"{cc:.4f} cm³"
        else:
            vol_txt = f"{cc:.2e} cm³"
        if keys:
            shown = ", ".join(str(k) for k in keys[:8])
            if len(keys) > 8:
                shown += f" +{len(keys) - 8} more"
            detail = f"{contouring.AXIS_NAMES[axis]} slices: {shown}"
        else:
            detail = "nothing drawn yet"
        self.contour_status_lbl.setText(
            f"'{name}' — {total:,} voxels ({vol_txt})\n{detail}"
        )

    # ------------------------------------------------------------------
    # Editing helpers
    # ------------------------------------------------------------------

    def _on_contour_undo(self):
        self._contour_cancel_stroke(render=False)
        if not self._contour_undo:
            return
        name, axis, index, previous = self._contour_undo.pop()
        vol = self.contour_volumes.get(name)
        if vol is not None:
            sel = contouring.slice_selector(axis, index)
            vol[sel] = previous
            self._contour_push_volume(name, sel=sel)
        self._btn_contour_undo.setEnabled(bool(self._contour_undo))
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"Undid last stroke on {contouring.AXIS_NAMES[axis]} slice {index}",
            4000,
        )

    def _on_contour_clear_slice(self):
        self._contour_cancel_stroke(render=False)
        target = self._contour_last_slice
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            return
        if target is None or target[0] != name:
            QMessageBox.information(
                self, "Clear Slice",
                "Draw on a slice first — this clears the slice you last drew on."
            )
            return
        _, axis, index = target
        vol = self.contour_volumes[name]
        sel = contouring.slice_selector(axis, index)
        self._contour_undo.append((name, axis, index, vol[sel].copy()))
        del self._contour_undo[:-40]
        self._btn_contour_undo.setEnabled(True)
        vol[sel] = 0
        self._contour_push_volume(name, sel=sel)
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"Cleared {contouring.AXIS_NAMES[axis]} slice {index} of '{name}'",
            4000,
        )

    def _on_contour_interpolate(self):
        self._contour_cancel_stroke(render=False)
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            QMessageBox.information(
                self, "Interpolate", "Pick a structure to interpolate."
            )
            return
        vol = self.contour_volumes[name]
        choice = self.contour_interp_axis_combo.currentIndex()
        axis = (
            int(self.contour_axis_hint.get(name, 2))
            if choice == 0
            else {1: 2, 2: 1, 3: 0}[choice]
        )

        keys = contouring.contoured_slices(vol, axis)
        if len(keys) < 2:
            QMessageBox.information(
                self, "Interpolate",
                f"Draw the structure on at least two {contouring.AXIS_NAMES[axis]} "
                "slices first.",
            )
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.app.statusBar().showMessage(
            f"Interpolating '{name}' across {keys[-1] - keys[0]} "
            f"{contouring.AXIS_NAMES[axis]} slices…",
            4000,
        )
        try:
            filled, skipped = contouring.interpolate_missing(
                vol, axis, max_gap=self.contour_gap_spin.value()
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Interpolate Failed", f"Could not interpolate:\n{exc}"
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._contour_undo.clear()
        self._btn_contour_undo.setEnabled(False)
        self._contour_push_volume(name)
        self._refresh_contour_status()
        self._sync_dvh_panel()

        msg = (
            f"Interpolated {filled} {contouring.AXIS_NAMES[axis]} slice(s) "
            f"of '{name}'."
        )
        if skipped:
            msg += (
                f"\n\n{skipped} gap(s) exceeded the "
                f"{self.contour_gap_spin.value()}-slice limit and were left empty."
            )
        self.app.statusBar().showMessage(msg.replace("\n\n", " "), 4000)
        QMessageBox.information(self, "Interpolation Complete", msg)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _contour_export_targets(self):
        """Drawn structures with at least one voxel."""
        return {n: v for n, v in self.contour_volumes.items() if v.any()}

    def _on_contour_export_nifti(self):
        targets = self._contour_export_targets()
        if not targets:
            QMessageBox.information(
                self, "Nothing To Export", "Draw a structure first."
            )
            return
        name = (
            self._contour_active
            if self._contour_active in targets
            else next(iter(targets))
        )

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export '{name}' Mask (NIfTI)", f"{name}.nii.gz",
            "NIfTI (*.nii.gz *.nii);;All files (*)",
        )
        if not path:
            return
        try:
            mask_vtk = self.structures[name]["vtk_mask"]
            utils.save_nifti(mask_vtk, self.F, self.G, self.N, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not write:\n{exc}")
            return
        self.app.statusBar().showMessage(f"Exported mask '{name}' to {path}", 4000)
        QMessageBox.information(
            self, "Export Complete",
            f"'{name}' saved as a binary mask:\n{path}\n\n"
            "Reload via Load Segmentation.",
        )

    def _on_contour_export_rtstruct(self):
        targets = self._contour_export_targets()
        if not targets:
            QMessageBox.information(
                self, "Nothing To Export", "Draw a structure first."
            )
            return
        if not self.dicom_series_path or not os.path.isdir(self.dicom_series_path):
            QMessageBox.warning(
                self, "DICOM CT Required",
                "RT Structure Set export requires a CT loaded from a "
                "DICOM folder.\n\nUse 'Export Mask (NIfTI)…' for NIfTI volumes.",
            )
            return
        try:
            from rt_utils import RTStructBuilder
        except ImportError:
            QMessageBox.critical(
                self, "rt-utils Missing",
                "RT Structure Set export requires the 'rt-utils' package.",
            )
            return

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Drawn Structures as RT Structure Set", "RT_Structure_Set.dcm",
            "DICOM (*.dcm);;All files (*)",
        )
        if not path:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rt = RTStructBuilder.create_new(dicom_series_path=self.dicom_series_path)
            for name, vol in targets.items():
                color = self.structures[name]["color"]
                rt.add_roi(
                    mask=np.ascontiguousarray(vol.transpose(1, 2, 0)).astype(bool),
                    color=[int(round(float(c) * 255)) for c in color],
                    name=name,
                )
            rt.save(path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Export Failed", f"Could not write RT Structure Set:\n{exc}"
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.app.statusBar().showMessage(
            f"Exported {len(targets)} structure(s) to {path}",
            4000,
        )
        QMessageBox.information(
            self, "Export Complete",
            f"{len(targets)} structure(s) written to:\n{path}\n\n"
            + ", ".join(targets)
        )
