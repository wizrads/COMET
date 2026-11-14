"""Loading: CT / RTSTRUCT / NIfTI seg / RTDose loaders, their sidebar
section, and the Save NIfTI / DICOM export section.
"""

import csv
import os
import sys

import numpy as np
import vtk
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
)

import utils
from panels.ct.background import busy, run_off_ui


def _nifti_label_metadata(path):
    """Return label names/colors from a Slicer ``.labels.csv`` sidecar.

    A segmentation named ``Segmentation.nii`` or ``Segmentation.nii.gz`` is
    paired with ``Segmentation.labels.csv``. Missing or malformed metadata is
    ignored per row so the NIfTI labelmap still loads with generic names.
    """
    lower_path = path.lower()
    if lower_path.endswith(".nii.gz"):
        sidecar = path[:-7] + ".labels.csv"
    elif lower_path.endswith(".nii"):
        sidecar = path[:-4] + ".labels.csv"
    else:
        sidecar = os.path.splitext(path)[0] + ".labels.csv"
    if not os.path.isfile(sidecar):
        return {}, None

    metadata = {}
    try:
        with open(sidecar, newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                try:
                    label = int(row.get("LabelValue", ""))
                except (TypeError, ValueError):
                    continue
                name = (row.get("Name") or "").strip()
                color = None
                try:
                    rgb = [float(row[f"Color_{channel}"]) for channel in "RGB"]
                    if all(np.isfinite(c) and 0.0 <= c <= 255.0 for c in rgb):
                        # Slicer writes 0-255, some tools write 0-1.  Anything
                        # above 1.0 settles it; an all-<=1.0 row is read as
                        # already normalized, since RGB(1,0,0) on a 0-255 scale
                        # (near-black) is far less likely than normalized red.
                        scale = 255.0 if max(rgb) > 1.0 else 1.0
                        color = tuple(c / scale for c in rgb)
                except (KeyError, TypeError, ValueError):
                    pass
                metadata[label] = {"name": name, "color": color}
    except (OSError, UnicodeError, csv.Error):
        return {}, sidecar
    return metadata, sidecar


def _read_rtdose(path):
    """Worker-thread read: parse the file and decode its pixels (cached on ds)."""
    import pydicom
    ds = pydicom.dcmread(path)
    ds.pixel_array
    return ds


class LoadingMixin:
    def _build_loading_section(self, ld):
        btn_load = QPushButton("Open CT  (DICOM / NIfTI)…")
        btn_load.setObjectName("primaryButton")
        btn_load.clicked.connect(self._on_load)
        ld.addWidget(btn_load)

        btn_rtstruct = QPushButton("Load RTStruct (.dcm)")
        btn_rtstruct.clicked.connect(self._on_load_rtstruct)
        ld.addWidget(btn_rtstruct)
        btn_nifti_seg = QPushButton("Load NIfTI Seg (.nii / .nii.gz)")
        btn_nifti_seg.clicked.connect(self._on_load_nifti_seg)
        ld.addWidget(btn_nifti_seg)
        btn_rtdose = QPushButton("Load RTDose (.dcm)")
        btn_rtdose.clicked.connect(self._on_load_rtdose)
        ld.addWidget(btn_rtdose)
        self._load_buttons = [btn_load, btn_rtstruct, btn_nifti_seg, btn_rtdose]

        self.info_label = QLabel("No data loaded.")
        self.info_label.setWordWrap(True)
        self.info_label.setObjectName("mutedLabel")
        ld.addWidget(self.info_label)

    def _build_export_section(self, sb):
        _, ex = self._collapsible_section("Export", sb)
        btn_nifti = QPushButton("Save NIfTI (.nii.gz)")
        btn_nifti.clicked.connect(self._on_save_nifti)
        ex.addWidget(btn_nifti)
        btn_dicom = QPushButton("Save DICOM (for TOPAS/TPS)")
        btn_dicom.clicked.connect(self._on_save_dicom)
        ex.addWidget(btn_dicom)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _on_load(self):
        if self.busy:
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()

        msg = QMessageBox(self)
        msg.setWindowTitle("Choose input type")
        msg.setText("Load a DICOM folder or a NIfTI file?")
        btn_dicom = msg.addButton("DICOM Folder", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI File", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()

        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
            if path:
                self._load_path(path)
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select NIfTI file", "", "NIfTI files (*.nii *.nii.gz)"
            )
            if path:
                self._load_path(path)

    @busy("Loading CT…")
    def _load_path(self, path):
        # Read first, so a failed read leaves the current scene untouched.
        reader = None
        if os.path.isdir(path):
            arr, spacing, origin, F, G, N = run_off_ui(utils.read_dicom_arrays, path)
            image = utils.arrays_to_vtk(arr, spacing, origin)
        elif path.endswith((".nii", ".nii.gz")):
            # NIfTI CT keeps vtkNIFTIImageReader (raw voxel order, origin 0),
            # which is VTK, so it stays on the UI thread.
            reader = vtk.vtkNIFTIImageReader()
            reader.SetFileName(path)
            reader.Update()
            image = vtk.vtkImageData()
            image.DeepCopy(reader.GetOutput())
            F, G, N = utils.extract_orientation(reader)
        else:
            QMessageBox.critical(self, "Error", f"Unsupported: {path}")
            return

        self._clear_rt_overlays()
        for plane in self.slice_planes.values():
            plane.SetEnabled(False)
        self.slice_planes.clear()

        for ren in (self.ren_axial, self.ren_coronal, self.ren_sagittal, self.ren_3d):
            ren.RemoveAllViewProps()
        self.views.clear()

        self.ct_path = path        # remembered for study save (DICOM or NIfTI)
        # A NIfTI CT has no DICOM folder backing it (clear any stale one).
        self.dicom_series_path = path if reader is None else None
        self.image, self.reader, self.F, self.G, self.N = image, reader, F, G, N

        dims = self.image.GetDimensions()
        spacing = self.image.GetSpacing()
        print(f"\n[LOAD] {path}")
        print(f"  IOP from reader: F={[round(v,3) for v in self.F]}  G={[round(v,3) for v in self.G]}  N={[round(v,3) for v in self.N]}")
        print(f"  Dims={dims}  Spacing={tuple(round(s,4) for s in spacing)}")
        print(f"  Origin={tuple(round(v,3) for v in self.image.GetOrigin())}")
        lo, hi = self.image.GetScalarRange()
        center = self.image.GetCenter()
        init_wl = (lo + hi) / 2.0
        init_ww = hi - lo

        self.info_label.setText(
            f"Dims: {dims[0]}x{dims[1]}x{dims[2]}\n"
            f"Spacing: {spacing[0]:.4f} x {spacing[1]:.4f} x {spacing[2]:.4f}\n"
            f"HU: [{lo:.0f}, {hi:.0f}]"
        )
        self._update_orient_label()

        mpr_renderers = {
            "Axial": self.ren_axial,
            "Coronal": self.ren_coronal,
            "Sagittal": self.ren_sagittal,
        }
        for view_name, renderer in mpr_renderers.items():
            self.views[view_name] = self._setup_mpr(
                renderer, view_name, center, init_wl, init_ww
            )

        self._update_mpr_orientations()
        self._setup_3d(self.ren_3d, lo, hi)
        self._setup_3d_surface()
        self._setup_slice_planes(init_wl, init_ww)
        self.ren_3d.AddActor2D(self._text("3D Slice Planes", 0.02, 0.94, size=13))

        self._init_slice_sliders()
        self._init_crosshairs()
        self._update_crosshairs()

        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(True)
        self.wl_window_slider.setValue(int(init_ww))
        self.wl_level_slider.setValue(int(init_wl))
        for s in (self.wl_window_slider, self.wl_level_slider):
            s.blockSignals(False)

        # Show the per-panel slice bar overlays now that CT is loaded
        for bar in self._slice_bar_widgets.values():
            bar.show()
            bar.raise_()

        self.app.recents.add("ct", path)
        self.app.home_panel.refresh_status()
        self._reposition_overlay_bars()   # ensure viewports + bars are correct
        self.render_window.Render()
        # Initial Render runs before Qt has finalized widget layout, so the
        # render window's size during ResetCamera is transitional and the
        # parallel-projection scale comes out wrong (text/edge labels render
        # huge, content tiny). A click would normally fix it via the resulting
        # resize event; we trigger the same effect by deferring one extra
        # camera reset + render to the next event-loop tick.
        QTimer.singleShot(0, self._refit_after_load)
        self.open_section("view")
        self.app.statusBar().showMessage(f"Loaded: {path}")

    def _refit_after_load(self):
        if not self.image:
            return
        self._reposition_overlay_bars()
        self._update_mpr_orientations()
        self.ren_3d.ResetCamera()
        self.ren_3d.ResetCameraClippingRange()
        self.render_window.Render()

    def _on_save_nifti(self):
        if not self.image:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save NIfTI", "reoriented_scan.nii.gz", "NIfTI (*.nii.gz)"
        )
        if path:
            utils.save_nifti(self.image, self.F, self.G, self.N, path)
            self.app.statusBar().showMessage(f"Saved NIfTI: {path}")

    def _on_save_dicom(self):
        if not self.image:
            return
        path = QFileDialog.getExistingDirectory(
            self, "Select output folder for DICOM series"
        )
        if path:
            utils.save_dicom(self.image, self.F, self.G, self.N, path, self.reader,
                             dicom_series_path=self.dicom_series_path)
            self.app.statusBar().showMessage(f"Saved DICOM: {path}")
            QMessageBox.information(
                self,
                "Export Complete",
                f"DICOM series exported to:\n{path}\n\n"
                f"TOPAS usage:\n"
                f'  s:Ge/Patient/DicomDirectory = "{os.path.abspath(path)}"',
            )

    def _clear_rt_overlays(self):
        for s in self.structures.values():
            if s.get("actor_3d"):
                self.ren_3d.RemoveActor(s["actor_3d"])
            for view_name, ov in s.get("overlays", {}).items():
                ren = self._ren_map.get(view_name)
                if ren:
                    for key in ("actor", "contour_actor"):
                        if ov.get(key):
                            ren.RemoveActor(ov[key])
        self.structures.clear()
        # Hand-drawn contours belong to the CT that was loaded — drop them too.
        self._contour_cancel_stroke()
        self.contour_volumes.clear()
        self.contour_axis_hint.clear()
        self._contour_undo.clear()
        self._contour_active = None
        self._contour_last_slice = None
        self._refresh_contour_combo()
        self._refresh_contour_status()
        if hasattr(self, "_btn_contour_undo"):
            self._btn_contour_undo.setEnabled(False)
        if hasattr(self, "contour_draw_btn") and self.contour_draw_btn.isChecked():
            self.contour_draw_btn.setChecked(False)
        self.rtstruct_path = None
        self._rtdose_path = None
        self._nifti_seg_path = None
        for view_name, actor in self.dose_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                ren.RemoveActor(actor)
        self.dose_actors.clear()
        self.dose_reslices.clear()
        for view_name, actors in self.isodose_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                for a in actors:
                    ren.RemoveActor(a)
        self.isodose_actors.clear()
        for view_name, actors in self.isodose_legend_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                for a in actors:
                    ren.RemoveActor(a)
        self.isodose_legend_actors.clear()
        if self.dose_volume_actor is not None:
            self.ren_3d.RemoveVolume(self.dose_volume_actor)
            self.dose_volume_actor = None
        self.dose_image = None
        self._max_dose = 1.0
        self._dose_ds = None
        self._rtstruct_ds = None
        if hasattr(self, "struct_list"):
            self.struct_list.blockSignals(True)
            self.struct_list.clear()
            self.struct_list.blockSignals(False)
        self._isodose_body_name = None
        self._isodose_body_reslices = {}
        self.ptv_name = None
        self._refresh_ptv_combo()
        self._refresh_isodose_body_combo()
        # Reference-point cleanup
        self.ref_point_world = None
        self.ref_point_voxel = None
        self.ref_point_anchor_value = None
        self.ref_structure_name = None
        self.ref_dose_scale_factor = 1.0
        if self.ref_point_actor is not None:
            for ren in self._all_renderers():
                ren.RemoveActor(self.ref_point_actor)
            self.ref_point_actor = None
        self._clear_rcf_overlay()
        self._refresh_ref_structure_combo()
        self._refresh_ref_point_label()

    def _on_load_rtstruct(self):
        if self.busy:
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self._on_load_rtstruct_path(path)

    @busy("Loading structures…")
    def _on_load_rtstruct_path(self, path, rt_utils=None):
        if not self.dicom_series_path:
            QMessageBox.warning(
                self, "DICOM CT required",
                "RTStruct loading requires the CT to be loaded from a DICOM directory.",
            )
            return
        def read():   # worker thread: rt-utils / pydicom only
            from rt_utils import RTStructBuilder
            rtstruct = RTStructBuilder.create_from(
                dicom_series_path=self.dicom_series_path, rt_struct_path=path,
            )
            # rt-utils allocates each OpenCV mask as (Columns, Rows), although
            # OpenCV interprets a 2D array as (Rows, Columns). Square clinical
            # images hide the bug; this mouse CT is non-square (191 x 164), so
            # the contours otherwise rasterize on a swapped/clipped canvas.
            # Temporarily exchange only these metadata values so rt-utils
            # allocates the correct (Rows, Columns) canvas, then restore them.
            series_dimensions = []
            for series_slice in getattr(rtstruct, "series_data", []):
                rows = int(series_slice.Rows)
                columns = int(series_slice.Columns)
                series_dimensions.append((series_slice, rows, columns))
                if rows != columns:
                    series_slice.Rows = columns
                    series_slice.Columns = rows
            masks = {}
            try:
                for name in rtstruct.get_roi_names():
                    try:
                        masks[name] = rtstruct.get_roi_mask_by_name(name)
                    except Exception:
                        masks[name] = None
            finally:
                for series_slice, rows, columns in series_dimensions:
                    series_slice.Rows = rows
                    series_slice.Columns = columns
            # The parsed Dataset and a name→ROINumber map feed the DVH panel.
            try:
                import pydicom
                ds = pydicom.dcmread(path)
            except Exception:
                ds = None
            return rtstruct.series_data, masks, self._rtstruct_roi_colors(path), ds

        try:
            series_data, masks, roi_colors, self._rtstruct_ds = run_off_ui(read)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load RTStruct:\n{e}")
            return

        try:
            name_to_roi = {
                getattr(it, "ROIName", f"ROI_{it.ROINumber}"): int(it.ROINumber)
                for it in getattr(self._rtstruct_ds, "StructureSetROISequence", [])
            }
        except Exception:
            name_to_roi = {}
        opacity = self.struct_opacity_slider.value() / 100.0
        new_structures = {}
        skipped = [name for name, mask in masks.items() if mask is None]
        for i, (name, mask) in enumerate(masks.items()):
            if mask is None or not mask.any():
                continue
            color = roi_colors.get(name) or self._auto_color(i, len(masks))
            mask_vtk = self._build_mask_vtk_image_from_rtutils(mask, series_data)
            if mask_vtk is None:
                skipped.append(name)
                continue
            actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
            self.ren_3d.AddActor(actor_3d)
            overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
            new_structures[name] = {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                "roi_number": name_to_roi.get(name),
                "_orig_mask_origin": list(mask_vtk.GetOrigin()),
            }

        if not new_structures:
            QMessageBox.information(self, "RTStruct", "No non-empty structures found.")
            return

        self._add_structures_to_list(new_structures)
        self.rtstruct_path = path
        self.open_section("structures")
        self.render_window.Render()
        self.app.home_panel.refresh_status()
        note = f" (skipped {', '.join(skipped)})" if skipped else ""
        self.app.statusBar().showMessage(
            f"Loaded {len(new_structures)} structures{note} from {path}"
        )

    def _rtstruct_roi_colors(self, rtstruct_path):
        try:
            import pydicom
            ds = pydicom.dcmread(rtstruct_path)
        except Exception:
            return {}
        num_to_name = {it.ROINumber: getattr(it, "ROIName", f"ROI_{it.ROINumber}")
                       for it in getattr(ds, "StructureSetROISequence", [])}
        colors = {}
        for rc in getattr(ds, "ROIContourSequence", []):
            name = num_to_name.get(rc.ReferencedROINumber)
            raw = getattr(rc, "ROIDisplayColor", None)
            if name and raw:
                colors[name] = tuple(float(c) / 255.0 for c in raw)
        return colors

    @staticmethod
    def _auto_color(i, n):
        import colorsys
        return colorsys.hsv_to_rgb(i / max(n, 1), 0.85, 0.95)

    def _on_load_nifti_seg(self):
        if self.busy:
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open NIfTI Segmentation", "",
            "NIfTI (*.nii *.nii.gz);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self._on_load_nifti_seg_path(path)

    @busy("Loading segmentation…")
    def _on_load_nifti_seg_path(self, path):
        try:
            arr, spacing, origin, _F, _G, _N = run_off_ui(utils.read_nifti_arrays, path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not read NIfTI:\n{e}")
            return

        dims = (arr.shape[2], arr.shape[1], arr.shape[0])
        labels = [int(v) for v in np.unique(arr) if v != 0]
        if not labels:
            QMessageBox.information(self, "NIfTI Seg", "No non-zero labels found.")
            return
        label_metadata, label_sidecar = _nifti_label_metadata(path)

        base = os.path.basename(path).replace(".nii.gz", "").replace(".nii", "")
        opacity = self.struct_opacity_slider.value() / 100.0

        new_structures = {}
        for idx, label in enumerate(labels):
            mask_vol = (arr == label).astype(np.uint8)
            if not mask_vol.any():
                continue
            metadata = label_metadata.get(label, {})
            color = metadata.get("color") or self._auto_color(idx, len(labels))
            mask_vtk = self._build_mask_vtk_image(mask_vol, dims, spacing, origin)
            actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
            self.ren_3d.AddActor(actor_3d)
            overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
            name = metadata.get("name") or f"{base}_L{label}"
            while name in self.structures or name in new_structures:
                name += "_"
            new_structures[name] = {
                "color": color, "vtk_mask": mask_vtk,
                "actor_3d": actor_3d, "overlays": overlays, "visible": True,
                "roi_number": None,    # NIfTI seg has no RTSTRUCT — DVH uses mask fallback
                "label_value": label,
                "_orig_mask_origin": list(mask_vtk.GetOrigin()),
            }

        if not new_structures:
            QMessageBox.information(self, "NIfTI Seg", "No non-empty labels found.")
            return

        self._add_structures_to_list(new_structures)
        self._nifti_seg_path = path
        self.open_section("structures")
        self.render_window.Render()
        self.app.home_panel.refresh_status()
        metadata_note = (
            f" using {os.path.basename(label_sidecar)}" if label_metadata else ""
        )
        self.app.statusBar().showMessage(
            f"Loaded {len(new_structures)} label(s){metadata_note} from {path}"
        )

    def _on_load_rtdose(self):
        if self.busy:
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTDose DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if not path:
            return
        if not self.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        self.app.recents.add("dose", path)
        self._on_load_rtdose_path(path)

    @busy("Loading dose…")
    def _on_load_rtdose_path(self, path):
        try:
            ds = run_off_ui(_read_rtdose, path)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not read file:\n{e}")
            return
        # Retain the parsed Dataset for the DVH panel (dicompyler-core
        # accepts pydicom Datasets directly via dvhcalc.get_dvh).
        self._dose_ds = ds

        try:
            scaling = float(ds.DoseGridScaling)
            # raw shape: (n_frames, n_rows, n_cols) = (Z, Y, X) — VTK order, no transpose needed.
            self._dose_raw = ds.pixel_array.astype(np.float32) * scaling

            n_frames, n_rows, n_cols = self._dose_raw.shape

            dose_origin = np.array([float(v) for v in ds.ImagePositionPatient])
            iop = [float(v) for v in ds.ImageOrientationPatient]
            row_dir = np.array(iop[0:3])
            col_dir = np.array(iop[3:6])
            normal_dir = np.cross(row_dir, col_dir)

            spacing_xy = [float(v) for v in ds.PixelSpacing]
            col_spacing = float(spacing_xy[0])
            row_spacing = float(spacing_xy[1])

            offsets = [float(v) for v in ds.GridFrameOffsetVector]
            spacing_z = (offsets[-1] - offsets[0]) / max(len(offsets) - 1, 1)

            self._dose_iop = (row_dir, col_dir, normal_dir, dose_origin, spacing_z)
            self._dose_dims = (n_cols, n_rows, n_frames)
            self._dose_spacing = (row_spacing, col_spacing, abs(spacing_z))
            self._dose_origin_lps = dose_origin

            self._rebuild_dose_vtk()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to parse RTDose:\n{e}")
            return

        self.dose_scale_spin.blockSignals(True)
        self.dose_scale_spin.setValue(1.0)
        self.dose_scale_spin.blockSignals(False)
        # Re-anchor ref point against the new dose grid (origin/spacing
        # may differ from any previous dose), and enable the Normalize button.
        if hasattr(self, "_btn_normalize"):
            self._btn_normalize.setEnabled(True)
        if (self.ref_anchor_mode != "click"
                or self.ref_point_world is not None):
            # Best-effort re-anchor: never let it abort the dose load (the
            # Monte-Carlo auto-load path goes through here too).
            try:
                self._update_ref_point_dose()
            except Exception as exc:
                print(f"Ref-point re-anchor skipped: {exc}", file=sys.stderr)
                self.ref_point_anchor_value = None
                self.ref_dose_scale_factor = 1.0
        self._setup_dose_overlays()
        # Default to colour wash on dose load — user can switch to isodose
        # via the "Dose display" combo.
        self.dose_display_combo.blockSignals(True)
        self._rtdose_path = path
        self.dose_display_combo.setCurrentIndex(1)
        self.dose_display_combo.blockSignals(False)
        self._on_dose_display_changed(1)
        # Dose cloud in the 3D viewport — built here so it appears as soon as
        # a dose distribution exists.
        self._update_dose_3d()
        self.open_section("dose")
        self.render_window.Render()
        self.app.home_panel.refresh_status()

        # Push the new dose straight through to the DVH tab so plan review is
        # ready without a visit + manual Refresh, and so the DVH tab turns
        # green as soon as the dose lands.
        n_dvhs = self._sync_dvh_panel(force=True)
        if n_dvhs:
            dvh_msg = f"  •  {n_dvhs} DVH(s) ready"
        elif not self.structures:
            dvh_msg = "  •  load contours for DVHs"
        else:
            dvh_msg = ""

        self.app.statusBar().showMessage(
            f"RTDose loaded: max {self._max_dose:.3f} Gy{dvh_msg} — {path}"
        )
