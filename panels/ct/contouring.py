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


class ContouringMixin:
    def _build_contouring_section(self, sb):
        # ── 6 · Contouring (optional — draw your own structures) ────────────
        self._contour_body, cn = self._collapsible_section("6 · Contouring", sb)

        cn.addWidget(QLabel(
            "Draw a structure directly on the MPR views. Contours are shared\n"
            "by all views and the 3D scene, and behave like any loaded ROI\n"
            "(PTV selection, collimator, DVH)."
        ))

        row = QHBoxLayout()
        self.contour_struct_combo = QComboBox()
        self.contour_struct_combo.addItem("(none)")
        self.contour_struct_combo.setToolTip("Structure that strokes are painted into.")
        self.contour_struct_combo.currentIndexChanged.connect(
            self._on_contour_struct_changed
        )
        row.addWidget(self.contour_struct_combo, 1)
        btn_new = QPushButton("New…")
        btn_new.setToolTip("Create a new, empty structure to contour.")
        btn_new.clicked.connect(self._on_contour_new_structure)
        row.addWidget(btn_new)
        cn.addLayout(row)

        self.contour_draw_btn = QPushButton("Draw Contour")
        self.contour_draw_btn.setObjectName("primaryButton")
        self.contour_draw_btn.setCheckable(True)
        self.contour_draw_btn.setToolTip(
            "Toggle ON, then drag in any MPR view to trace the structure on "
            "that slice. The loop closes automatically when you release."
        )
        self.contour_draw_btn.toggled.connect(self._on_contour_draw_toggled)
        cn.addWidget(self.contour_draw_btn)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Brush:"))
        self.contour_mode_combo = QComboBox()
        self.contour_mode_combo.addItems(["Add", "Erase"])
        mode_row.addWidget(self.contour_mode_combo, 1)
        cn.addLayout(mode_row)

        undo_row = QHBoxLayout()
        self._btn_contour_undo = QPushButton("Undo Stroke")
        self._btn_contour_undo.setEnabled(False)
        self._btn_contour_undo.clicked.connect(self._on_contour_undo)
        undo_row.addWidget(self._btn_contour_undo)
        btn_clear = QPushButton("Clear Slice")
        btn_clear.setToolTip("Erase this structure from the slice last drawn on.")
        btn_clear.clicked.connect(self._on_contour_clear_slice)
        undo_row.addWidget(btn_clear)
        cn.addLayout(undo_row)

        cn.addWidget(self._separator())

        cn.addWidget(QLabel("Interpolate between drawn slices"))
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
            "Wider gaps between two drawn slices are left alone, so a stray "
            "contour far from the rest can't generate a bogus volume."
        )
        gap_row.addWidget(self.contour_gap_spin)
        gap_row.addStretch()
        cn.addLayout(gap_row)

        self._btn_contour_interp = QPushButton("Interpolate Slices")
        self._btn_contour_interp.setToolTip(
            "Shape-based (signed-distance) interpolation: fills every slice "
            "between the ones you drew, morphing smoothly from one contour "
            "to the next."
        )
        self._btn_contour_interp.clicked.connect(self._on_contour_interpolate)
        cn.addWidget(self._btn_contour_interp)

        cn.addWidget(self._separator())

        exp_row = QHBoxLayout()
        self._btn_contour_export_nifti = QPushButton("Export NIfTI…")
        self._btn_contour_export_nifti.clicked.connect(
            self._on_contour_export_nifti
        )
        exp_row.addWidget(self._btn_contour_export_nifti)
        self._btn_contour_export_rt = QPushButton("Export RTSTRUCT…")
        self._btn_contour_export_rt.setToolTip(
            "Write the drawn structures to a new RTSTRUCT DICOM "
            "(requires the CT to have been loaded from a DICOM folder)."
        )
        self._btn_contour_export_rt.clicked.connect(self._on_contour_export_rtstruct)
        exp_row.addWidget(self._btn_contour_export_rt)
        cn.addLayout(exp_row)

        self.contour_status_lbl = QLabel("No structure being contoured.")
        self.contour_status_lbl.setWordWrap(True)
        self.contour_status_lbl.setObjectName("mutedLabel")
        cn.addWidget(self.contour_status_lbl)

    # ------------------------------------------------------------------
    # Interactive contouring (sidebar section 6)
    # ------------------------------------------------------------------
    #
    # Hand-drawn structures are ordinary entries in ``self.structures`` — the
    # same dict RTSTRUCT / NIfTI segmentations land in — so they flow straight
    # through to the PTV picker, the collimator, isodose clipping and the DVH
    # tab. What makes them *editable* is the parallel uint8 volume kept in
    # ``self.contour_volumes[name]``; strokes are painted there and pushed
    # into the structure's vtkImageData scalars in place, which makes every
    # MPR overlay and the 3D isosurface update together.

    def _contour_view_axes(self, view_name):
        """(slice voxel axis, column voxel axis, row voxel axis) for a view."""
        axis = self.views[view_name].get("axis", 2)
        col_axis, row_axis = contouring.PLANE_AXES[axis]
        return axis, col_axis, row_axis

    def _contour_pick_voxel(self, x_pixel, y_pixel, view_name, renderer):
        """Click pixel → continuous voxel coordinates (fx, fy, fz) on the CT grid.

        Same transform chain as `_capture_ref_point`: the pick lands in the
        reslicer's *output* frame, so it has to go back through the reslice
        axes matrix and be snapped onto the current slice plane.
        """
        d = self.views[view_name]
        picker = vtk.vtkWorldPointPicker()
        picker.Pick(x_pixel, y_pixel, 0, renderer)
        out_pt = picker.GetPickPosition()

        axes = d["reslice"].GetResliceAxes()
        if axes is None:
            world = list(out_pt)
        else:
            lps_h = [0.0, 0.0, 0.0, 1.0]
            axes.MultiplyPoint([out_pt[0], out_pt[1], out_pt[2], 1.0], lps_h)
            world = [lps_h[0], lps_h[1], lps_h[2]]
        axis = d.get("axis", 2)
        world[axis] = d["reslice"].GetResliceAxesOrigin()[axis]

        origin = self.image.GetOrigin()
        spacing = self.image.GetSpacing()
        return tuple(
            (world[i] - origin[i]) / spacing[i] if spacing[i] else 0.0
            for i in range(3)
        )

    # ── Stroke lifecycle ────────────────────────────────────────────────

    def _contour_begin_stroke(self, x, y, renderer):
        if not self.image:
            return False
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            self.app.statusBar().showMessage(
                "Create a structure first (Contouring → New…)"
            )
            return False
        view_name = next(
            (n for n, d in self.views.items() if d.get("renderer") is renderer),
            None,
        )
        if view_name is None:
            return False

        voxel = self._contour_pick_voxel(x, y, view_name, renderer)
        axis, col_axis, row_axis = self._contour_view_axes(view_name)

        # Live preview polyline lives in the view's reslice-output frame,
        # which is the coordinate system its actors already use.
        points = vtk.vtkPoints()
        poly = vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(vtk.vtkCellArray())
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        color = self.structures[name]["color"]
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetLineWidth(2.5)
        actor.GetProperty().SetRenderLinesAsTubes(True)
        actor.PickableOff()
        # Nudge toward the camera so the trace isn't z-fighting the slice image
        # (MPR actors sit at z = 0 in the reslice output frame).
        actor.SetPosition(0.0, 0.0, 0.5)
        renderer.AddActor(actor)

        self._contour_stroke = {
            "name": name,
            "view": view_name,
            "renderer": renderer,
            "axis": axis,
            "col_axis": col_axis,
            "row_axis": row_axis,
            "slice": int(round(voxel[axis])),
            "points": [(voxel[col_axis], voxel[row_axis])],
            "screen": [self._contour_output_point(x, y, renderer)],
            "actor": actor,
            "poly": poly,
            "vtk_points": points,
        }
        self._contour_update_preview()
        return True

    def _contour_output_point(self, x_pixel, y_pixel, renderer):
        """Click pixel → reslice-output frame, flattened onto the slice plane."""
        picker = vtk.vtkWorldPointPicker()
        picker.Pick(x_pixel, y_pixel, 0, renderer)
        p = picker.GetPickPosition()
        return (p[0], p[1], 0.0)

    def _contour_extend_stroke(self, x, y):
        st = self._contour_stroke
        if st is None:
            return
        voxel = self._contour_pick_voxel(x, y, st["view"], st["renderer"])
        pt = (voxel[st["col_axis"]], voxel[st["row_axis"]])
        last = st["points"][-1]
        if abs(pt[0] - last[0]) < 0.25 and abs(pt[1] - last[1]) < 0.25:
            return                      # ignore sub-voxel jitter
        st["points"].append(pt)
        st["screen"].append(self._contour_output_point(x, y, st["renderer"]))
        self._contour_update_preview()

    def _contour_update_preview(self):
        st = self._contour_stroke
        if st is None:
            return
        pts, poly = st["vtk_points"], st["poly"]
        pts.Reset()
        for p in st["screen"]:
            pts.InsertNextPoint(p[0], p[1], p[2])
        lines = vtk.vtkCellArray()
        if pts.GetNumberOfPoints() > 1:
            lines.InsertNextCell(pts.GetNumberOfPoints())
            for i in range(pts.GetNumberOfPoints()):
                lines.InsertCellPoint(i)
        poly.SetLines(lines)
        poly.Modified()
        self.render_window.Render()

    def _contour_cancel_stroke(self):
        st = self._contour_stroke
        self._contour_stroke = None
        if st is not None:
            st["renderer"].RemoveActor(st["actor"])
            self.render_window.Render()

    def _contour_finish_stroke(self):
        st = self._contour_stroke
        self._contour_stroke = None
        if st is None:
            return
        st["renderer"].RemoveActor(st["actor"])

        name = st["name"]
        vol = self.contour_volumes.get(name)
        if vol is None:
            self.render_window.Render()
            return

        axis, index = st["axis"], st["slice"]
        if not (0 <= index < contouring.n_slices(vol.shape, axis)):
            self.render_window.Render()
            return

        erase = self.contour_mode_combo.currentText() == "Erase"
        sel = contouring.slice_selector(axis, index)
        previous = vol[sel].copy()
        changed = contouring.paint_polygon(
            vol, axis, index, st["points"], erase=erase
        )
        if not changed:
            self.render_window.Render()
            self.app.statusBar().showMessage(
                "Stroke too small — nothing changed on this slice."
            )
            return

        self._contour_undo.append((name, axis, index, previous))
        del self._contour_undo[:-40]           # keep the last 40 strokes
        self._btn_contour_undo.setEnabled(True)
        self.contour_axis_hint[name] = axis
        self._contour_last_slice = (name, axis, index)

        self._contour_push_volume(name)
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"{'Erased' if erase else 'Added'} {changed} voxels on "
            f"{contouring.AXIS_NAMES[axis]} slice {index} of '{name}'"
        )

    # ── Structure bookkeeping ───────────────────────────────────────────

    def _contour_push_volume(self, name):
        """Copy the editable numpy volume into the rendered VTK mask.

        Scalars are replaced in place so the per-view reslicers and the 3D
        contour filter — which already hold this vtkImageData — refresh
        without rebuilding any actors.
        """
        vol = self.contour_volumes.get(name)
        s = self.structures.get(name)
        if vol is None or s is None:
            return
        mask_vtk = s.get("vtk_mask")
        if mask_vtk is None:
            return
        arr = np.ascontiguousarray(vol.ravel())
        vtk_arr = numpy_to_vtk(arr, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        mask_vtk.GetPointData().SetScalars(vtk_arr)
        mask_vtk.Modified()
        for ov in s.get("overlays", {}).values():
            ov["reslice"].Modified()
        self.render_window.Render()

    def _on_contour_new_structure(self):
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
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
                f"'{name}' already exists — pick a different name."
            )
            return

        color = QColorDialog.getColor(
            QColor(255, 170, 0), self, "Structure colour"
        )
        rgb = ((color.redF(), color.greenF(), color.blueF())
               if color.isValid() else (1.0, 0.65, 0.0))

        dims = self.image.GetDimensions()                  # (nx, ny, nz)
        vol = np.zeros((dims[2], dims[1], dims[0]), dtype=np.uint8)
        self._contour_register_structure(name, vol, rgb)

        idx = self.contour_struct_combo.findText(name)
        if idx >= 0:
            self.contour_struct_combo.setCurrentIndex(idx)
        self.contour_draw_btn.setChecked(True)
        self.app.statusBar().showMessage(
            f"'{name}' created — drag in any MPR view to trace it."
        )

    def _contour_register_structure(self, name, vol, color):
        """Add (or replace) a drawn structure and wire up its VTK actors."""
        dims = self.image.GetDimensions()
        spacing = self.image.GetSpacing()
        origin = self.image.GetOrigin()
        opacity = self.struct_opacity_slider.value() / 100.0

        mask_vtk = self._build_mask_vtk_image(vol, dims, spacing, origin)
        actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
        self.ren_3d.AddActor(actor_3d)
        overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)

        self.contour_volumes[name] = vol
        self._add_structures_to_list({
            name: {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                "roi_number": None, "drawn": True,
                "_orig_mask_origin": list(mask_vtk.GetOrigin()),
            }
        })
        # Set the active name *before* refreshing, so the combo lands on it.
        self._contour_active = name
        self._refresh_contour_combo()
        self._refresh_contour_status()
        self.render_window.Render()

    def _refresh_contour_combo(self):
        if not hasattr(self, "contour_struct_combo"):
            return
        current = self._contour_active
        self.contour_struct_combo.blockSignals(True)
        self.contour_struct_combo.clear()
        self.contour_struct_combo.addItem("(none)")
        for name in self.contour_volumes:
            self.contour_struct_combo.addItem(name)
        idx = self.contour_struct_combo.findText(current) if current else -1
        self.contour_struct_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.contour_struct_combo.blockSignals(False)

    def _on_contour_struct_changed(self, _idx):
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
                "Create or pick a structure to contour first (New…)."
            )
            return
        if not checked:
            self._contour_cancel_stroke()
        self.contour_draw_btn.setText(
            "Drawing — click to stop" if checked else "Draw Contour"
        )
        # Placing a reference point and drawing are both left-drag gestures.
        if checked and getattr(self, "ref_point_btn", None) is not None:
            self.ref_point_btn.setChecked(False)
        self._refresh_contour_status()

    def _refresh_contour_status(self):
        if not hasattr(self, "contour_status_lbl"):
            return
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            self.contour_status_lbl.setText("No structure being contoured.")
            return
        vol = self.contour_volumes[name]
        axis = self.contour_axis_hint.get(name, 2)
        keys = contouring.contoured_slices(vol, axis)
        total = int(vol.sum())
        spacing = self.image.GetSpacing() if self.image else (1, 1, 1)
        cc = total * spacing[0] * spacing[1] * spacing[2] / 1000.0
        if keys:
            shown = ", ".join(str(k) for k in keys[:8])
            if len(keys) > 8:
                shown += f" +{len(keys) - 8} more"
            detail = (f"{contouring.AXIS_NAMES[axis]} slices: {shown}")
        else:
            detail = "nothing drawn yet"
        self.contour_status_lbl.setText(
            f"'{name}' — {total:,} voxels ({cc:.2f} cm³)\n{detail}"
        )

    # ── Editing helpers ─────────────────────────────────────────────────

    def _on_contour_undo(self):
        if not self._contour_undo:
            return
        name, axis, index, previous = self._contour_undo.pop()
        vol = self.contour_volumes.get(name)
        if vol is not None:
            vol[contouring.slice_selector(axis, index)] = previous
            self._contour_push_volume(name)
        self._btn_contour_undo.setEnabled(bool(self._contour_undo))
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"Undid last stroke on {contouring.AXIS_NAMES[axis]} slice {index}"
        )

    def _on_contour_clear_slice(self):
        target = self._contour_last_slice
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            return
        if target is None or target[0] != name:
            QMessageBox.information(
                self, "Clear Slice",
                "Draw on a slice first — this clears the slice you last "
                "drew on."
            )
            return
        _, axis, index = target
        vol = self.contour_volumes[name]
        sel = contouring.slice_selector(axis, index)
        self._contour_undo.append((name, axis, index, vol[sel].copy()))
        self._btn_contour_undo.setEnabled(True)
        vol[sel] = 0
        self._contour_push_volume(name)
        self._refresh_contour_status()
        self.app.statusBar().showMessage(
            f"Cleared {contouring.AXIS_NAMES[axis]} slice {index} of '{name}'"
        )

    def _on_contour_interpolate(self):
        name = self._contour_active
        if not name or name not in self.contour_volumes:
            QMessageBox.information(
                self, "Interpolate", "Pick a structure to interpolate."
            )
            return
        vol = self.contour_volumes[name]
        choice = self.contour_interp_axis_combo.currentIndex()
        axis = (self.contour_axis_hint.get(name, 2) if choice == 0
                else {1: 2, 2: 1, 3: 0}[choice])

        keys = contouring.contoured_slices(vol, axis)
        if len(keys) < 2:
            QMessageBox.information(
                self, "Interpolate",
                f"Draw the structure on at least two {contouring.AXIS_NAMES[axis]} "
                "slices — interpolation fills the slices between them.",
            )
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.app.statusBar().showMessage(
            f"Interpolating '{name}' across {keys[-1] - keys[0]} "
            f"{contouring.AXIS_NAMES[axis]} slices…"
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

        self._contour_undo.clear()      # slice-level undo can't cover this
        self._btn_contour_undo.setEnabled(False)
        self._contour_push_volume(name)
        self._refresh_contour_status()
        self._sync_dvh_panel()

        msg = (f"Interpolated {filled} {contouring.AXIS_NAMES[axis]} slice(s) "
               f"of '{name}'.")
        if skipped:
            msg += (f"\n\n{skipped} gap(s) exceeded the "
                    f"{self.contour_gap_spin.value()}-slice limit and were "
                    "left empty.")
        self.app.statusBar().showMessage(msg.replace("\n\n", " "))
        QMessageBox.information(self, "Interpolation Complete", msg)

    # ── Export ──────────────────────────────────────────────────────────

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
        name = self._contour_active if self._contour_active in targets else \
            next(iter(targets))

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export '{name}' as NIfTI mask", f"{name}.nii.gz",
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
        self.app.statusBar().showMessage(f"Exported '{name}' → {path}")
        QMessageBox.information(
            self, "Export Complete",
            f"'{name}' written as a binary mask:\n{path}\n\n"
            "It can be re-loaded here with 'Load NIfTI Seg'."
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
                "RTSTRUCT export needs the CT to have been loaded from a "
                "DICOM folder — the structure set references those slices.\n\n"
                "Use 'Export NIfTI…' instead for a NIfTI-loaded CT."
            )
            return
        try:
            from rt_utils import RTStructBuilder
        except ImportError:
            QMessageBox.critical(
                self, "rt-utils Missing",
                "RTSTRUCT export needs the 'rt-utils' package."
            )
            return

        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export drawn structures as RTSTRUCT", "contours.dcm",
            "DICOM (*.dcm);;All files (*)",
        )
        if not path:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rt = RTStructBuilder.create_new(dicom_series_path=self.dicom_series_path)
            for name, vol in targets.items():
                color = self.structures[name]["color"]
                # rt-utils wants (rows, cols, slices) = (ny, nx, nz); our
                # volumes are (nz, ny, nx) — the inverse of the transpose
                # used when loading an RTSTRUCT mask.
                rt.add_roi(
                    mask=np.ascontiguousarray(vol.transpose(1, 2, 0)).astype(bool),
                    color=[int(round(c * 255)) for c in color],
                    name=name,
                )
            rt.save(path)
        except Exception as exc:
            QMessageBox.critical(
                self, "Export Failed", f"Could not write RTSTRUCT:\n{exc}"
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.app.statusBar().showMessage(
            f"Exported {len(targets)} structure(s) → {path}"
        )
        QMessageBox.information(
            self, "Export Complete",
            f"{len(targets)} structure(s) written to:\n{path}\n\n"
            + ", ".join(targets)
        )
