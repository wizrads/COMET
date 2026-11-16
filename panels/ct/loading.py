"""Loading: CT / RTSTRUCT / NIfTI seg / RTDose loaders and NIfTI / DICOM export."""

import colorsys
import csv
import os
import sys

import numpy as np
import vtk
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
)

import utils
from panels.ct.background import busy, run_off_ui
from panels.figures import format_dose_stat
from panels.uncertainty import (
    infield_uncertainty_summary,
    load_companion_uncertainty,
    refresh_ct_uncertainty_ui,
)


def _nifti_label_metadata(path):
    """Return ``(metadata_dict, sidecar_path)`` from a Slicer ``.labels.csv`` sidecar."""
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
                    rgb = [float(row[f"Color_{ch}"]) for ch in "RGB"]
                    if all(np.isfinite(c) and 0.0 <= c <= 255.0 for c in rgb):
                        scale = 255.0 if max(rgb) > 1.0 else 1.0
                        color = tuple(c / scale for c in rgb)
                except (KeyError, TypeError, ValueError):
                    pass
                metadata[label] = {"name": name, "color": color}
    except (OSError, UnicodeError, csv.Error):
        return {}, sidecar
    return metadata, sidecar


def _roi_colors_from_ds(ds):
    """Extract ``{roi_name: (r, g, b)}`` normalized colors from an RTSTRUCT Dataset."""
    if ds is None:
        return {}
    num_to_name = {
        it.ROINumber: getattr(it, "ROIName", f"ROI_{it.ROINumber}")
        for it in getattr(ds, "StructureSetROISequence", [])
    }
    colors = {}
    for rc in getattr(ds, "ROIContourSequence", []):
        name = num_to_name.get(getattr(rc, "ReferencedROINumber", None))
        raw = getattr(rc, "ROIDisplayColor", None)
        if name and raw:
            colors[name] = tuple(float(c) / 255.0 for c in raw)
    return colors


def _read_rtstruct(dicom_series_path, rtstruct_path):
    """Worker-thread RTSTRUCT rasterization + canonical LPS reorientation (no VTK/Qt)."""
    import pydicom
    from rt_utils import RTStructBuilder

    rtstruct = RTStructBuilder.create_from(
        dicom_series_path=dicom_series_path,
        rt_struct_path=rtstruct_path,
    )
    # rt-utils allocates OpenCV masks as (Columns, Rows) instead of (Rows, Columns).
    # Swap Rows/Columns temporarily on non-square slices during rasterization.
    series_data = getattr(rtstruct, "series_data", [])
    saved_dims = []
    for sl in series_data:
        rows, cols = int(sl.Rows), int(sl.Columns)
        saved_dims.append((sl, rows, cols))
        if rows != cols:
            sl.Rows, sl.Columns = cols, rows

    roi_names = list(rtstruct.get_roi_names())
    canonical_masks = {}
    skipped = []
    try:
        for name in roi_names:
            try:
                raw_mask = rtstruct.get_roi_mask_by_name(name)
            except Exception:
                skipped.append(name)
                continue
            if raw_mask is None:
                skipped.append(name)
                continue
            if not np.any(raw_mask):
                continue
            canonical_masks[name] = np.ascontiguousarray(
                utils.rtutils_mask_to_canonical(raw_mask, series_data),
                dtype=np.uint8,
            )
    finally:
        for sl, rows, cols in saved_dims:
            sl.Rows, sl.Columns = rows, cols

    ds = getattr(rtstruct, "ds", None)
    if ds is None:
        try:
            ds = pydicom.dcmread(rtstruct_path)
        except Exception:
            ds = None
    return roi_names, canonical_masks, skipped, _roi_colors_from_ds(ds), ds


def _read_nifti_seg(path):
    """Worker-thread NIfTI labelmap read + tight per-label mask extraction (no VTK/Qt)."""
    arr, spacing, origin, _F, _G, _N = utils.read_nifti_arrays(path)
    dims = (int(arr.shape[2]), int(arr.shape[1]), int(arr.shape[0]))
    label_metadata, label_sidecar = _nifti_label_metadata(path)

    nz_z = np.flatnonzero(np.any(arr != 0, axis=(1, 2)))
    if nz_z.size == 0:
        return dims, spacing, origin, [], label_metadata, label_sidecar

    z0, z1 = int(nz_z[0]), int(nz_z[-1]) + 1
    slab = arr[z0:z1]
    if slab.dtype.kind in ("i", "u"):
        lo, hi = int(slab.min()), int(slab.max())
        if 0 <= lo and hi <= 4096:
            counts = np.bincount(slab.ravel())
            labels = [int(v) for v in np.flatnonzero(counts[1:]) + 1]
        else:
            labels = sorted({int(v) for v in np.unique(slab[slab != 0]) if int(v) != 0})
    else:
        labels = sorted({int(v) for v in np.unique(slab[slab != 0]) if int(v) != 0})

    label_masks = []
    for label in labels:
        sub = slab == label
        if not np.any(sub):
            continue
        mask_vol = np.zeros(arr.shape, dtype=np.uint8)
        mask_vol[z0:z1] = sub
        label_masks.append((label, mask_vol))

    return dims, spacing, origin, label_masks, label_metadata, label_sidecar


def _read_rtdose(path):
    """Worker-thread RTDose parse + float32 Gy array extraction (no VTK/Qt)."""
    import pydicom

    ds = pydicom.dcmread(path)
    scaling = float(ds.DoseGridScaling)
    dose_raw = ds.pixel_array.astype(np.float32) * scaling
    n_frames, n_rows, n_cols = dose_raw.shape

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
    companion = load_companion_uncertainty(path, dose_raw.shape)

    return {
        "ds": ds,
        "dose_raw": dose_raw,
        "dose_iop": (row_dir, col_dir, normal_dir, dose_origin, spacing_z),
        "dose_dims": (n_cols, n_rows, n_frames),
        "dose_spacing": (row_spacing, col_spacing, abs(spacing_z)),
        "dose_origin_lps": dose_origin,
        **companion,
    }


class LoadingMixin:
    def _build_loading_section(self, ld):
        self.busy = getattr(self, "busy", False)

        btn_load = QPushButton("Load CT…")
        btn_load.setObjectName("primaryButton")
        btn_load.setToolTip("Load a CT DICOM folder or NIfTI volume (.nii / .nii.gz).")
        btn_load.clicked.connect(self._on_load)
        ld.addWidget(btn_load)

        btn_rtstruct = QPushButton("Load Structure Set…")
        btn_rtstruct.setToolTip("Load a DICOM RT Structure Set (.dcm).")
        btn_rtstruct.clicked.connect(self._on_load_rtstruct)
        ld.addWidget(btn_rtstruct)

        btn_nifti_seg = QPushButton("Load Segmentation…")
        btn_nifti_seg.setToolTip("Load a NIfTI label segmentation (.nii / .nii.gz).")
        btn_nifti_seg.clicked.connect(self._on_load_nifti_seg)
        ld.addWidget(btn_nifti_seg)

        btn_rtdose = QPushButton("Load RT Dose…")
        btn_rtdose.setToolTip("Load a DICOM RT Dose grid (.dcm).")
        btn_rtdose.clicked.connect(self._on_load_rtdose)
        ld.addWidget(btn_rtdose)
        self._load_buttons = [btn_load, btn_rtstruct, btn_nifti_seg, btn_rtdose]

        self.info_label = QLabel("No CT loaded")
        self.info_label.setWordWrap(True)
        self.info_label.setObjectName("mutedLabel")
        ld.addWidget(self.info_label)

    def _build_export_section(self, sb):
        _, ex = self._collapsible_section("Export", sb)
        btn_nifti = QPushButton("Export CT (NIfTI)…")
        btn_nifti.setToolTip("Export the reoriented CT volume as NIfTI (.nii.gz).")
        btn_nifti.clicked.connect(self._on_save_nifti)
        ex.addWidget(btn_nifti)
        btn_dicom = QPushButton("Export CT (DICOM)…")
        btn_dicom.setToolTip(
            "Export canonical LPS DICOM CT slices for TOPAS or external TPS import."
        )
        btn_dicom.clicked.connect(self._on_save_dicom)
        ex.addWidget(btn_dicom)

    # ------------------------------------------------------------------
    # Busy state & re-entrancy guard
    # ------------------------------------------------------------------

    def _set_busy(self, text=None):
        """Update busy flag, strip, override cursor, event filter, and notify shell."""
        busy_now = bool(text)
        was_busy = getattr(self, "busy", False)
        app = QApplication.instance()
        sb = self.app.statusBar() if getattr(self, "app", None) is not None else None

        if busy_now != was_busy:
            self.busy = busy_now
            if app is not None:
                if busy_now:
                    QApplication.setOverrideCursor(Qt.WaitCursor)
                    if isinstance(self, QObject):
                        app.installEventFilter(self)
                else:
                    QApplication.restoreOverrideCursor()
                    if isinstance(self, QObject):
                        app.removeEventFilter(self)
            for btn in getattr(self, "_load_buttons", ()):
                btn.setEnabled(not busy_now)
            if hasattr(self, "_busy_strip"):
                self._busy_strip.setVisible(busy_now)
            if not busy_now and sb is not None:
                if sb.currentMessage() == getattr(self, "_busy_text", None):
                    sb.clearMessage()
            sig = getattr(self, "busy_changed", None)
            if sig is not None:
                sig.emit(busy_now)

        if busy_now:
            self._busy_text = text
            if hasattr(self, "_busy_label"):
                self._busy_label.setText(text)
            if sb is not None:
                sb.showMessage(text)
        else:
            self._busy_text = None

        if (busy_now != was_busy or busy_now) and hasattr(self, "_on_busy_changed"):
            self._on_busy_changed(busy_now, text)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _on_load(self):
        if getattr(self, "busy", False):
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()

        msg = QMessageBox(self)
        msg.setWindowTitle("Load CT")
        msg.setText("Select CT input format:")
        btn_dicom = msg.addButton("DICOM Series…", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI Volume…", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()

        path = None
        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select CT DICOM Folder")
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select CT NIfTI Volume", "", "NIfTI (*.nii *.nii.gz)"
            )
        if path:
            try:
                self._load_path(path)
            except Exception as exc:
                QMessageBox.critical(self, "CT Load Failed", f"Could not load CT:\n{exc}")

    @busy("Loading CT…")
    def _load_path(self, path):
        # Read and validate BEFORE clearing existing views/overlays/structures/dose,
        # so a failed read leaves the currently loaded scene untouched.
        if not os.path.exists(path):
            raise FileNotFoundError(f"Path not found: {path}")

        reader = None
        if os.path.isdir(path):
            arr, spacing, origin, F, G, N = run_off_ui(utils.read_dicom_arrays, path)
            image = utils.arrays_to_vtk_image(arr, spacing, origin)
        elif path.lower().endswith((".nii", ".nii.gz")):
            # NIfTI CT keeps vtkNIFTIImageReader + extract_orientation on UI thread.
            reader = vtk.vtkNIFTIImageReader()
            reader.SetFileName(path)
            reader.Update()
            raw = reader.GetOutput()
            if (raw is None or raw.GetPointData().GetScalars() is None
                    or min(raw.GetDimensions()) <= 0):
                raise ValueError(f"Could not read NIfTI volume: {path}")
            repaired_affine, was_repaired = utils.repair_nifti_unit_sform_if_needed(path)
            if was_repaired:
                spacing_lps, origin_lps, F, G, N = utils.nifti_ras_affine_to_lps_geometry(
                    repaired_affine,
                    dims_xyz=raw.GetDimensions(),
                    qfac=float(reader.GetQFac()),
                )
                image = vtk.vtkImageData()
                image.DeepCopy(raw)
                image.SetSpacing(spacing_lps)
                image.SetOrigin(origin_lps)
            else:
                F, G, N = utils.extract_orientation(reader)
                image = vtk.vtkImageData()
                image.DeepCopy(raw)
        else:
            QMessageBox.critical(self, "Error", f"Unsupported: {path}")
            return

        with self._batch_render():
            self._clear_rt_overlays()
            if not getattr(self, "_restoring", False) and self.app is not None:
                from panels.workspace import WorkspaceAPI
                WorkspaceAPI(self.app).clear_kv_dose_prep()
                mc = getattr(self.app, "mc_panel", None)
                if mc is not None and hasattr(mc, "clear_kv_dose_prep"):
                    mc.clear_kv_dose_prep()
            if hasattr(self, "_detach_slice_planes"):
                self._detach_slice_planes()
            else:
                for plane in self.slice_planes.values():
                    plane.SetEnabled(False)
                self.slice_planes.clear()

            for ren in (self.ren_axial, self.ren_coronal, self.ren_sagittal, self.ren_3d):
                ren.RemoveAllViewProps()
            self.views.clear()

            self.ct_path = path
            self.dicom_series_path = path if reader is None else None
            self.image, self.reader, self.F, self.G, self.N = image, reader, F, G, N
            self._nifti_qfac = float(reader.GetQFac()) if reader is not None else 1.0
            self._initial_fgn = (
                tuple(float(v) for v in F),
                tuple(float(v) for v in G),
                tuple(float(v) for v in N),
            )

            dims = self.image.GetDimensions()
            spacing = self.image.GetSpacing()
            lo, hi = self.image.GetScalarRange()
            center = self.image.GetCenter()
            init_wl = (lo + hi) / 2.0
            init_ww = hi - lo

            self.info_label.setText(
                f"Matrix: {dims[0]} × {dims[1]} × {dims[2]}\n"
                f"Spacing: {spacing[0]:.3f} × {spacing[1]:.3f} × {spacing[2]:.3f} mm\n"
                f"Range: {lo:.0f} to {hi:.0f} HU"
            )
            self._update_orient_label()

            for view_name, renderer in (
                ("Axial", self.ren_axial),
                ("Coronal", self.ren_coronal),
                ("Sagittal", self.ren_sagittal),
            ):
                self.views[view_name] = self._setup_mpr(
                    renderer, view_name, center, init_wl, init_ww
                )

            self._update_mpr_orientations()
            self._setup_3d(self.ren_3d, lo, hi)
            self._setup_3d_surface()
            self._setup_slice_planes(init_wl, init_ww)
            self.ren_3d.AddViewProp(self._text("3D View", 0.02, 0.94, size=12, bold=True))

            self._init_slice_sliders()
            self._init_crosshairs()
            self._update_crosshairs()

            for s, val in (
                (self.wl_window_slider, int(init_ww)),
                (self.wl_level_slider, int(init_wl)),
            ):
                s.blockSignals(True)
                s.setValue(val)
                s.blockSignals(False)

            for bar in self._slice_bar_widgets.values():
                bar.show()
                bar.raise_()

            self.app.recents.add("ct", path)
            self.app.home_panel.refresh_status()
            self._reposition_overlay_bars()
            self._render()

        QTimer.singleShot(0, self._refit_after_load)
        self.open_section("view")
        self.app.statusBar().showMessage(f"CT loaded: {path}", 4000)

    def _refit_after_load(self):
        if not self.image:
            return
        with self._batch_render():
            self._reposition_overlay_bars()
            self._update_mpr_orientations()
            self._reset_3d_camera()
            self._render()

    def _on_save_nifti(self):
        if getattr(self, "busy", False) or not self.image:
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CT (NIfTI)", "reoriented_scan.nii.gz", "NIfTI (*.nii.gz)"
        )
        if path:
            utils.save_nifti(self.image, self.F, self.G, self.N, path)
            self.app.statusBar().showMessage(f"Exported CT (NIfTI): {path}", 4000)

    def _on_save_dicom(self):
        if getattr(self, "busy", False) or not self.image:
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        path = QFileDialog.getExistingDirectory(
            self, "Select Output Folder for DICOM CT Series"
        )
        if path:
            utils.save_dicom(
                self.image, self.F, self.G, self.N, path, self.reader,
                dicom_series_path=self.dicom_series_path,
            )
            self.app.statusBar().showMessage(f"Exported CT (DICOM): {path}", 4000)
            QMessageBox.information(
                self,
                "Export Complete",
                f"DICOM CT series exported to:\n{path}\n\n"
                f"TOPAS parameter:\n"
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
        self._rtdose_unc_path = None
        self._nifti_seg_path = None

        for view_name, actor in self.dose_actors.items():
            ren = self._ren_map.get(view_name)
            if ren:
                ren.RemoveActor(actor)
        self.dose_actors.clear()
        self.dose_reslices.clear()

        for store in (self.isodose_actors, self.isodose_legend_actors):
            for view_name, actors in store.items():
                ren = self._ren_map.get(view_name)
                if ren:
                    for actor in actors:
                        ren.RemoveActor(actor)
            store.clear()

        if self.dose_volume_actor is not None:
            self.ren_3d.RemoveVolume(self.dose_volume_actor)
            self.dose_volume_actor = None
        self.dose_image = None
        self._max_dose = 1.0
        self._dose_ds = None
        self._dose_raw = None
        self._dose_unc_raw = None
        self._mc_records = None
        self._mc_records_path = None
        self._dose_iop = None
        self._dose_dims = None
        self._dose_spacing = None
        self._dose_origin_lps = None
        self._rtstruct_ds = None
        refresh_ct_uncertainty_ui(self)

        if hasattr(self, "struct_list"):
            self.struct_list.blockSignals(True)
            self.struct_list.clear()
            self.struct_list.blockSignals(False)

        self._isodose_body_name = None
        self._isodose_body_reslices = {}
        self.ptv_name = None
        self._refresh_ptv_combo()
        self._refresh_isodose_body_combo()

        self.ref_point_world = None
        self.ref_point_voxel = None
        self.ref_point_anchor_value = None
        self._ref_coverage = None
        self.ref_structure_name = None
        self.ref_dose_scale_factor = 1.0
        if self.ref_point_actor is not None:
            for ren in self._all_renderers():
                ren.RemoveActor(self.ref_point_actor)
            self.ref_point_actor = None
        for d in self.views.values():
            if d.get("ref_point_actor_2d") is not None:
                d["renderer"].RemoveActor(d["ref_point_actor_2d"])
                d["ref_point_actor_2d"] = None

        self._clear_rcf_overlay()
        self._refresh_ref_structure_combo()
        self._refresh_ref_point_label()
        if hasattr(self, "_refresh_isodose_label"):
            self._refresh_isodose_label()

    def _on_load_rtstruct(self):
        if getattr(self, "busy", False):
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load RT Structure Set", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self._on_load_rtstruct_path(path)

    @busy("Loading structures…")
    def _on_load_rtstruct_path(self, path, rt_utils=None):
        if not self.dicom_series_path or not self.image:
            QMessageBox.warning(
                self, "DICOM CT Required",
                "RT Structure Set loading requires a CT loaded from a DICOM series.",
            )
            return
        try:
            roi_names, canonical_masks, skipped, roi_colors, ds = run_off_ui(
                _read_rtstruct, self.dicom_series_path, path
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Structure Set Load Failed",
                f"Could not load RT Structure Set:\n{exc}",
            )
            return

        dims = self.image.GetDimensions()
        expected_zyx = (dims[2], dims[1], dims[0])
        spacing = self.image.GetSpacing()
        origin = self.image.GetOrigin()
        opacity = self.struct_opacity_slider.value() / 100.0
        try:
            name_to_roi = {
                getattr(it, "ROIName", f"ROI_{it.ROINumber}"): int(it.ROINumber)
                for it in getattr(ds, "StructureSetROISequence", [])
            }
        except Exception:
            name_to_roi = {}

        new_structures = {}
        n_total = len(roi_names)
        with self._batch_render():
            for i, name in enumerate(roi_names):
                vol = canonical_masks.get(name)
                if vol is None:
                    continue
                if vol.shape != expected_zyx:
                    skipped.append(name)
                    continue
                color = roi_colors.get(name) or self._auto_color(i, n_total)
                mask_vtk = self._build_mask_vtk_image(vol, dims, spacing, origin)
                actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
                self.ren_3d.AddActor(actor_3d)
                overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
                new_structures[name] = {
                    "color": color,
                    "vtk_mask": mask_vtk,
                    "actor_3d": actor_3d,
                    "overlays": overlays,
                    "visible": True,
                    "roi_number": name_to_roi.get(name),
                    "_orig_mask_origin": list(mask_vtk.GetOrigin()),
                }

            if not new_structures:
                QMessageBox.information(
                    self, "RT Structure Set", "No non-empty structures found."
                )
                return

            self._rtstruct_ds = ds
            self._add_structures_to_list(new_structures)
            self.rtstruct_path = path
            self.open_section("structures")
            self._render()
        self.app.home_panel.refresh_status()
        note = f" (skipped {', '.join(skipped)})" if skipped else ""
        self.app.statusBar().showMessage(
            f"Structure Set loaded: {len(new_structures)} structure(s){note} — {path}",
            4000,
        )

    def _rtstruct_roi_colors(self, rtstruct_path):
        try:
            import pydicom
            return _roi_colors_from_ds(pydicom.dcmread(rtstruct_path))
        except Exception:
            return {}

    @staticmethod
    def _auto_color(i, n):
        return colorsys.hsv_to_rgb(i / max(n, 1), 0.85, 0.95)

    def _on_load_nifti_seg(self):
        if getattr(self, "busy", False):
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Segmentation (NIfTI)", "",
            "NIfTI (*.nii *.nii.gz);;All files (*)",
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self._on_load_nifti_seg_path(path)

    @busy("Loading segmentation…")
    def _on_load_nifti_seg_path(self, path):
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        try:
            dims, spacing, origin, label_masks, label_metadata, label_sidecar = (
                run_off_ui(_read_nifti_seg, path)
            )
        except Exception as exc:
            QMessageBox.critical(
                self, "Segmentation Load Failed",
                f"Could not read NIfTI segmentation:\n{exc}",
            )
            return

        if not label_masks:
            QMessageBox.information(self, "Segmentation", "No non-zero labels found.")
            return

        base = os.path.basename(path).replace(".nii.gz", "").replace(".nii", "")
        opacity = self.struct_opacity_slider.value() / 100.0
        n_labels = len(label_masks)

        new_structures = {}
        with self._batch_render():
            for idx, (label, mask_vol) in enumerate(label_masks):
                metadata = label_metadata.get(label, {})
                color = metadata.get("color") or self._auto_color(idx, n_labels)
                mask_vtk = self._build_mask_vtk_image(mask_vol, dims, spacing, origin)
                actor_3d = self._make_mask_3d_actor(mask_vtk, color, opacity)
                self.ren_3d.AddActor(actor_3d)
                overlays = self._make_mask_2d_overlays(mask_vtk, color, opacity)
                name = metadata.get("name") or f"{base}_L{label}"
                while name in self.structures or name in new_structures:
                    name += "_"
                new_structures[name] = {
                    "color": color,
                    "vtk_mask": mask_vtk,
                    "actor_3d": actor_3d,
                    "overlays": overlays,
                    "visible": True,
                    "roi_number": None,
                    "label_value": label,
                    "_orig_mask_origin": list(mask_vtk.GetOrigin()),
                }

            self._add_structures_to_list(new_structures)
            self._nifti_seg_path = path
            self.open_section("structures")
            self._render()
        self.app.home_panel.refresh_status()
        metadata_note = (
            f" using {os.path.basename(label_sidecar)}" if label_metadata else ""
        )
        self.app.statusBar().showMessage(
            f"Segmentation loaded: {len(new_structures)} structure(s){metadata_note} — {path}",
            4000,
        )

    def _on_load_rtdose(self):
        if getattr(self, "busy", False):
            return
        self.vtk_widget.clearFocus()
        self.app.activateWindow()
        if not self.image:
            QMessageBox.warning(self, "No CT Loaded", "Load a CT volume first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load RT Dose", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if not path:
            return
        self.app.recents.add("dose", path)
        self._on_load_rtdose_path(path)

    @busy("Loading dose…")
    def _on_load_rtdose_path(self, path):
        # Parse + validate all RTDose arrays off-UI BEFORE modifying scene state,
        # so an invalid or unreadable file leaves any existing dose untouched.
        try:
            parsed = run_off_ui(_read_rtdose, path)
        except Exception as exc:
            QMessageBox.critical(
                self, "RT Dose Load Failed", f"Could not load RT Dose:\n{exc}"
            )
            return

        self._dose_ds = parsed["ds"]
        self._dose_raw = parsed["dose_raw"]
        self._dose_unc_raw = parsed.get("dose_unc_raw")
        self._rtdose_unc_path = parsed.get("rtdose_unc_path")
        self._mc_records = parsed.get("mc_records")
        self._mc_records_path = parsed.get("mc_records_path")
        self._dose_iop = parsed["dose_iop"]
        self._dose_dims = parsed["dose_dims"]
        self._dose_spacing = parsed["dose_spacing"]
        self._dose_origin_lps = parsed["dose_origin_lps"]

        self.dose_scale_spin.blockSignals(True)
        self.dose_scale_spin.setValue(1.0)
        self.dose_scale_spin.blockSignals(False)
        self.ref_dose_scale_factor = 1.0

        try:
            self._rebuild_dose_vtk()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to build dose volume:\n{exc}")
            return

        with self._batch_render():
            if hasattr(self, "_btn_normalize"):
                self._btn_normalize.setEnabled(True)
            if self.ref_anchor_mode != "click" or self.ref_point_world is not None:
                try:
                    self._update_ref_point_dose()
                except Exception as exc:
                    print(f"Ref-point re-anchor skipped: {exc}", file=sys.stderr)
                    self.ref_point_anchor_value = None
                    self.ref_dose_scale_factor = 1.0
            self._refresh_ref_point_label()

            self._setup_dose_overlays()
            self.dose_display_combo.blockSignals(True)
            self._rtdose_path = path
            self.dose_display_combo.setCurrentIndex(1)
            self.dose_display_combo.blockSignals(False)
            self._on_dose_display_changed(1)
            self._update_dose_3d()
            self.open_section("dose")
            self._render()

        self.app.home_panel.refresh_status()

        n_dvhs = self._sync_dvh_panel(force=True)
        if hasattr(self, "_refresh_rcf_gamma_window"):
            self._refresh_rcf_gamma_window()
        if n_dvhs:
            dvh_msg = f"  ·  {n_dvhs} DVH(s) ready"
        else:
            dvh_msg = ""

        unc_msg = ""
        if self._dose_unc_raw is not None:
            summary = infield_uncertainty_summary(self._dose_raw, self._dose_unc_raw)
            if summary is not None:
                unc_msg = f"  ·  MC ±{summary[1]:.1f}% (1σ)"
            else:
                unc_msg = "  ·  MC 1σ loaded"

        self.app.statusBar().showMessage(
            f"RT Dose loaded: max {format_dose_stat(self._max_dose, 3)} Gy{unc_msg}{dvh_msg} — {path}",
            4000,
        )
