"""Workspace data access and structure import for FLASH TPS panels and extensions.

``WorkspaceAPI`` (available as ``self.workspace`` on every ``BasePanel``) gives
panels direct NumPy access to the loaded CT volume, prescription-scaled dose and
Monte Carlo 1-sigma uncertainty grids, anatomical structures, and UHDR pulse
settings, plus ``import_structures()`` to register segmented masks onto the CT
and DVH views without touching internal VTK or Qt widget attributes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from vtkmodules.util.numpy_support import vtk_to_numpy

import utils
from panels.uncertainty import effective_gy_scale


class WorkspaceAPI:
    """Plain NumPy and Python interface to the active treatment-planning study."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._mask_cache: dict[str, tuple[tuple, np.ndarray, float]] = {}
        self._local_kv_dose_prep: dict[str, Any] | None = None

    @property
    def _ct(self):
        return getattr(self._app, "ct_panel", None) if self._app is not None else None

    @property
    def _dvh(self):
        return getattr(self._app, "dvh_panel", None) if self._app is not None else None

    # ── Loaded data checks ───────────────────────────────────────────────

    @property
    def has_ct(self) -> bool:
        """True when a 3D CT volume is loaded."""
        ct = self._ct
        return ct is not None and getattr(ct, "image", None) is not None

    @property
    def has_dose(self) -> bool:
        """True when an RT Dose grid is loaded."""
        ct = self._ct
        return ct is not None and getattr(ct, "_dose_raw", None) is not None

    @property
    def has_uncertainty(self) -> bool:
        """True when a matching 1-sigma Monte Carlo uncertainty grid is loaded."""
        ct = self._ct
        if ct is None:
            return False
        dose_raw = getattr(ct, "_dose_raw", None)
        unc_raw = getattr(ct, "_dose_unc_raw", None)
        return (
            dose_raw is not None
            and unc_raw is not None
            and unc_raw.shape == dose_raw.shape
        )

    @property
    def has_structures(self) -> bool:
        """True when at least one anatomical structure is loaded or drawn."""
        ct = self._ct
        return bool(ct is not None and getattr(ct, "structures", None))

    # ── CT, Dose, Uncertainty & Simulation Metadata ──────────────────────

    def ct_volume(
        self,
    ) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]] | None:
        """Return ``(hu_zyx, spacing_mm, origin_mm)`` in canonical LPS, or ``None``."""
        ct = self._ct
        img = getattr(ct, "image", None) if ct is not None else None
        if img is None:
            return None
        dims = img.GetDimensions()
        scalars = img.GetPointData().GetScalars()
        if scalars is None or dims[0] <= 0 or dims[1] <= 0 or dims[2] <= 0:
            return None
        hu_zyx = np.reshape(vtk_to_numpy(scalars), (dims[2], dims[1], dims[0])).copy()
        spacing_mm = tuple(float(s) for s in img.GetSpacing())
        origin_mm = tuple(float(o) for o in img.GetOrigin())
        return hu_zyx, spacing_mm, origin_mm

    def ct_source_info(self) -> dict[str, Any]:
        """Inspect CT source file metadata and whether a NIfTI CT is unmodified in TPS."""
        ct = self._ct
        if ct is None or getattr(ct, "image", None) is None:
            return {
                "ct_path": None,
                "is_nifti": False,
                "fgn": None,
                "nifti_unmodified": False,
                "qfac": 1.0,
            }
        ct_path = getattr(ct, "ct_path", None)
        ct_path_str = str(ct_path) if ct_path else None
        is_nifti = bool(
            ct_path_str
            and ct_path_str.lower().endswith((".nii", ".nii.gz"))
            and getattr(ct, "dicom_series_path", None) is None
        )
        f_vec = tuple(float(v) for v in getattr(ct, "F", (1.0, 0.0, 0.0)))
        g_vec = tuple(float(v) for v in getattr(ct, "G", (0.0, 1.0, 0.0)))
        n_vec = tuple(float(v) for v in getattr(ct, "N", (0.0, 0.0, 1.0)))
        fgn = (f_vec, g_vec, n_vec)

        qfac_raw = getattr(ct, "_nifti_qfac", None)
        if qfac_raw is None:
            reader = getattr(ct, "reader", None)
            qfac = float(reader.GetQFac()) if (reader is not None and hasattr(reader, "GetQFac")) else 1.0
        else:
            qfac = float(qfac_raw)

        init_fgn = getattr(ct, "_initial_fgn", None)
        fgn_matches = False
        if init_fgn is not None and len(init_fgn) == 3:
            fgn_matches = all(
                len(cur) == 3 and len(orig) == 3 and all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(cur, orig))
                for cur, orig in zip(fgn, init_fgn)
            )
        nifti_unmodified = bool(is_nifti and ct_path_str and Path(ct_path_str).is_file() and fgn_matches)
        return {
            "ct_path": ct_path_str,
            "is_nifti": is_nifti,
            "fgn": fgn,
            "nifti_unmodified": nifti_unmodified,
            "qfac": qfac,
        }

    @property
    def kv_dose_prep(self) -> dict[str, Any] | None:
        """Active kV Monte Carlo dose-preparation bundle, or ``None``."""
        raw = (
            getattr(self._app, "_kv_dose_prep", None)
            if self._app is not None
            else self._local_kv_dose_prep
        )
        return dict(raw) if isinstance(raw, dict) else None

    def set_kv_dose_prep(
        self,
        dose_ready_dir: str | Path,
        summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register a kV Monte Carlo dose-preparation directory and optional summary."""
        ddir = Path(dose_ready_dir)
        summary_path = ddir / "dose_prep_summary.json"
        resolved_summary: dict[str, Any] | None = dict(summary) if isinstance(summary, dict) else None
        if resolved_summary is None and summary_path.is_file():
            try:
                loaded = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    resolved_summary = loaded
            except Exception:
                resolved_summary = None

        payload: dict[str, Any] = {
            "dose_ready_dir": str(ddir),
            "body_mask_path": str(ddir / "body_mask.nii.gz"),
            "ct_hu_body_masked_path": str(ddir / "ct_hu_body_masked.nii.gz"),
            "kv_material_map_path": str(ddir / "kv_material_map.nii.gz"),
            "mass_density_path": str(ddir / "mass_density_g_cm3.nii.gz"),
            "summary_path": str(summary_path),
            "summary": resolved_summary,
        }
        if self._app is not None:
            self._app._kv_dose_prep = payload
        self._local_kv_dose_prep = payload
        return dict(payload)

    def clear_kv_dose_prep(self) -> None:
        """Clear the active kV Monte Carlo dose-preparation state."""
        if self._app is not None:
            self._app._kv_dose_prep = None
        self._local_kv_dose_prep = None

    def send_kv_prep_to_mc(
        self,
        dose_ready_dir: str | Path,
        summary: dict[str, Any] | None = None,
        enable: bool = True,
    ) -> dict[str, Any]:
        """Register kV dose prep and hand it off to ``MonteCarloPanel`` if present."""
        payload = self.set_kv_dose_prep(dose_ready_dir, summary=summary)
        mc_panel = getattr(self._app, "mc_panel", None) if self._app is not None else None
        if mc_panel is not None and hasattr(mc_panel, "set_kv_dose_prep"):
            mc_panel.set_kv_dose_prep(
                payload["dose_ready_dir"],
                summary=payload.get("summary"),
                enable=bool(enable),
            )
        return payload

    def target_seed_zyx(self) -> tuple[int, int, int] | None:
        """Resolve an active physical LPS target seed or beam isocenter into CT ``(iz, iy, ix)``."""
        ct = self._ct
        img = getattr(ct, "image", None) if ct is not None else None
        if ct is None or img is None:
            return None
        nx, ny, nz = (int(v) for v in img.GetDimensions())
        sx, sy, sz = (float(v) for v in img.GetSpacing())
        ox, oy, oz = (float(v) for v in img.GetOrigin())
        if min(nx, ny, nz) <= 0 or min(abs(sx), abs(sy), abs(sz)) <= 0.0:
            return None

        def _clamp_zyx(ix_f: float, iy_f: float, iz_f: float) -> tuple[int, int, int]:
            return (
                max(0, min(nz - 1, int(round(iz_f)))),
                max(0, min(ny - 1, int(round(iy_f)))),
                max(0, min(nx - 1, int(round(ix_f)))),
            )

        f_vec = np.asarray(getattr(ct, "F", (1.0, 0.0, 0.0)), dtype=np.float64)
        g_vec = np.asarray(getattr(ct, "G", (0.0, 1.0, 0.0)), dtype=np.float64)
        n_vec = np.asarray(getattr(ct, "N", (0.0, 0.0, 1.0)), dtype=np.float64)
        mat = np.column_stack((f_vec, g_vec, n_vec))
        try:
            mat_inv = np.linalg.inv(mat)
        except np.linalg.LinAlgError:
            mat_inv = mat.T

        def _lps_to_zyx(wx: float, wy: float, wz: float) -> tuple[int, int, int]:
            delta_lps = np.array([float(wx) - ox, float(wy) - oy, float(wz) - oz], dtype=np.float64)
            ijk_mm = mat_inv @ delta_lps
            return _clamp_zyx(ijk_mm[0] / sx, ijk_mm[1] / sy, ijk_mm[2] / sz)

        # 1. Explicit CT reference point (physical LPS first, then VTK world)
        ref_lps = getattr(ct, "_ref_point_lps", None)
        if ref_lps is not None and len(ref_lps) >= 3:
            return _lps_to_zyx(float(ref_lps[0]), float(ref_lps[1]), float(ref_lps[2]))

        ref_world = getattr(ct, "ref_point_world", None)
        if ref_world is not None and len(ref_world) >= 3:
            wx, wy, wz = (float(ref_world[0]), float(ref_world[1]), float(ref_world[2]))
            return _clamp_zyx((wx - ox) / sx, (wy - oy) / sy, (wz - oz) / sz)

        # 2. Centroid of currently selected Target (PTV)
        ptv = self.ptv_name
        if ptv:
            structs = getattr(ct, "structures", None) or {}
            mask_vtk = (structs.get(ptv) or {}).get("vtk_mask")
            if mask_vtk is not None:
                m_dims = mask_vtk.GetDimensions()
                m_scalars = mask_vtk.GetPointData().GetScalars()
                if m_scalars is not None and min(m_dims) > 0:
                    m_arr = np.reshape(vtk_to_numpy(m_scalars), (m_dims[2], m_dims[1], m_dims[0]))
                    nz_idx = np.argwhere(m_arr > 0)
                    if nz_idx.size > 0:
                        cz, cy, cx = nz_idx.mean(axis=0)
                        if tuple(int(v) for v in m_dims) == (nx, ny, nz):
                            return _clamp_zyx(float(cx), float(cy), float(cz))
                        m_ox, m_oy, m_oz = (float(v) for v in mask_vtk.GetOrigin())
                        m_sx, m_sy, m_sz = (float(v) for v in mask_vtk.GetSpacing())
                        wx = m_ox + float(cx) * m_sx
                        wy = m_oy + float(cy) * m_sy
                        wz = m_oz + float(cz) * m_sz
                        return _clamp_zyx((wx - ox) / sx, (wy - oy) / sy, (wz - oz) / sz)

        # 3. Active Collimator CAX shift
        cc = None
        if self._app is not None:
            cc = getattr(self._app, "cc_panel", None) or getattr(self._app, "collimator_panel", None)
        if cc is not None:
            shift = getattr(cc, "last_dicom_shift_mm", None)
            has_bev = bool(getattr(cc, "last_roi_name", None) or getattr(cc, "bev_points", None))
            if shift is not None and len(shift) >= 2 and (
                has_bev or abs(float(shift[0])) > 1e-6 or abs(float(shift[1])) > 1e-6
            ):
                dx_mm, dy_mm = float(shift[0]), float(shift[1])
                r_img = mat_inv @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
                u_img = mat_inv @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                center_mm = np.array(
                    [(nx - 1.0) * 0.5 * sx, (ny - 1.0) * 0.5 * sy, (nz - 1.0) * 0.5 * sz],
                    dtype=np.float64,
                )
                pt_mm = center_mm + dx_mm * r_img + (-dy_mm) * u_img
                return _clamp_zyx(pt_mm[0] / sx, pt_mm[1] / sy, pt_mm[2] / sz)

        return None

    def dose_array(self) -> np.ndarray | None:
        """Return the ``(Z, Y, X)`` dose array in Gy scaled by active normalization."""
        ct = self._ct
        if not self.has_dose or ct is None:
            return None
        scale = effective_gy_scale(ct)
        return ct._dose_raw.astype(np.float64) * scale

    def dose_uncertainty_array(self) -> np.ndarray | None:
        """Return the ``(Z, Y, X)`` 1-sigma uncertainty array in Gy, or ``None``."""
        ct = self._ct
        if not self.has_uncertainty or ct is None:
            return None
        scale = effective_gy_scale(ct)
        return np.maximum(ct._dose_unc_raw.astype(np.float64) * scale, 0.0)

    @property
    def prescription_gy(self) -> float:
        """Active prescription dose (Rx) in Gy."""
        ct = self._ct
        if ct is None:
            return 0.0
        if hasattr(ct, "prescription_dose_spin"):
            return float(ct.prescription_dose_spin.value())
        return float(getattr(ct, "prescription_dose", 0.0) or 0.0)

    @property
    def mc_records(self) -> dict[str, Any] | None:
        """AAPM TG-268 RECORDS metadata dictionary if loaded with the dose grid."""
        ct = self._ct
        rec = getattr(ct, "_mc_records", None) if ct is not None else None
        return dict(rec) if isinstance(rec, dict) else None

    # ── Structures & Voxel Dose Extraction ───────────────────────────────

    def structure_names(self) -> list[str]:
        """Ordered list of loaded structure names."""
        ct = self._ct
        if ct is None:
            return []
        return list((getattr(ct, "structures", None) or {}).keys())

    @property
    def ptv_name(self) -> str | None:
        """Selected Target (PTV) structure name, or ``None``."""
        ct = self._ct
        if ct is None:
            return None
        ptv = getattr(ct, "ptv_name", None)
        structs = getattr(ct, "structures", None) or {}
        return ptv if (ptv and ptv in structs) else None

    def structure_color(self, name: str) -> tuple[float, float, float]:
        """RGB color tuple in ``[0, 1]`` for structure ``name``."""
        ct = self._ct
        structs = (getattr(ct, "structures", None) or {}) if ct is not None else {}
        col = structs.get(name, {}).get("color", (0.25, 0.60, 0.95))
        return (float(col[0]), float(col[1]), float(col[2]))

    def _resampled_mask(self, name: str, mask_vtk, ct) -> tuple[np.ndarray, float]:
        scalars = mask_vtk.GetPointData().GetScalars()
        key = (
            id(mask_vtk),
            int(mask_vtk.GetMTime()),
            int(scalars.GetMTime()) if scalars is not None else 0,
            tuple(float(v) for v in ct._dose_origin_lps),
            tuple(float(v) for v in ct._dose_spacing),
            tuple(int(v) for v in ct._dose_dims),
        )
        cached = self._mask_cache.get(name)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        mask, coverage = utils.resample_mask_to_dose(
            mask_vtk, ct._dose_origin_lps, ct._dose_spacing, ct._dose_dims
        )
        self._mask_cache[name] = (key, mask, float(coverage))
        return mask, float(coverage)

    def structure_dose(self, name: str) -> dict[str, Any] | None:
        """Sample scaled voxel doses (and 1-sigma uncertainties) inside ``name``.

        Returns a dictionary with keys ``name``, ``doses_gy``, ``sigmas_gy``,
        ``volume_cc``, ``coverage``, and ``color``, or ``None`` if unavailable.
        """
        ct = self._ct
        if not self.has_dose or ct is None:
            return None
        structs = getattr(ct, "structures", None) or {}
        for stale_name in list(self._mask_cache):
            if stale_name not in structs:
                self._mask_cache.pop(stale_name, None)

        entry = structs.get(name)
        mask_vtk = entry.get("vtk_mask") if entry is not None else None
        if mask_vtk is None:
            return None

        mask, coverage = self._resampled_mask(name, mask_vtk, ct)
        if not np.any(mask):
            return None

        scale = effective_gy_scale(ct)
        doses_gy = ct._dose_raw[mask].astype(np.float64) * scale
        sigmas_gy = (
            np.maximum(ct._dose_unc_raw[mask].astype(np.float64) * scale, 0.0)
            if self.has_uncertainty
            else None
        )
        sx, sy, sz = ct._dose_spacing
        voxel_cc = abs(float(sx)) * abs(float(sy)) * abs(float(sz)) / 1000.0
        volume_cc = float(int(doses_gy.size) * voxel_cc)

        return {
            "name": str(name),
            "doses_gy": doses_gy,
            "sigmas_gy": sigmas_gy,
            "volume_cc": volume_cc,
            "coverage": float(coverage),
            "color": self.structure_color(name),
        }

    def import_structures(
        self,
        masks_by_name: dict[str, np.ndarray],
        *,
        colors: dict[str, tuple[float, float, float]] | None = None,
        replace_existing: bool = True,
        set_ptv: str | None = None,
    ) -> list[str]:
        """Register binary ``(Z, Y, X)`` masks on the canonical LPS CT grid.

        Skips empty all-zero masks, cleans up old VTK actors when
        ``replace_existing`` is ``True``, updates the CT, Collimator, DVH, and
        Home panels, and returns the imported structure names.
        """
        ct = self._ct
        if not self.has_ct or ct is None:
            raise ValueError("Load a CT volume before importing structures.")

        dims = tuple(int(d) for d in ct.image.GetDimensions())
        expected_zyx = (dims[2], dims[1], dims[0])

        prepared: list[tuple[str, np.ndarray]] = []
        for raw_name, raw_mask in (masks_by_name or {}).items():
            name = str(raw_name or "").strip()
            if not name or raw_mask is None:
                continue
            arr = np.asarray(raw_mask)
            if arr.shape != expected_zyx:
                raise ValueError(
                    f"Mask {name!r} has shape {arr.shape}; expected canonical LPS "
                    f"CT shape {expected_zyx}."
                )
            vol = np.ascontiguousarray(arr > 0, dtype=np.uint8)
            if not np.any(vol):
                continue
            prepared.append((name, vol))

        if not prepared:
            return []

        spacing = ct.image.GetSpacing()
        origin = ct.image.GetOrigin()
        opacity = (
            float(ct.struct_opacity_slider.value()) / 100.0
            if hasattr(ct, "struct_opacity_slider")
            else 0.5
        )
        color_map = colors or {}
        n_total = len(prepared)
        prev_ptv = getattr(ct, "ptv_name", None)
        name_map: dict[str, str] = {}
        new_structures: dict[str, dict[str, Any]] = {}

        with ct._batch_render():
            for idx, (base_name, vol) in enumerate(prepared):
                target_name = base_name
                old_color = None
                if replace_existing:
                    if target_name in ct.structures:
                        old_entry = ct.structures.pop(target_name)
                        old_color = old_entry.get("color")
                        if (
                            getattr(ct, "_contour_stroke", None)
                            and ct._contour_stroke.get("name") == target_name
                        ):
                            ct._contour_cancel_stroke(render=False)
                        ct._remove_structure_actors(old_entry)
                        if hasattr(ct, "contour_volumes"):
                            ct.contour_volumes.pop(target_name, None)
                        if hasattr(ct, "contour_axis_hint"):
                            ct.contour_axis_hint.pop(target_name, None)
                        if hasattr(ct, "_contour_undo"):
                            ct._contour_undo = [
                                u for u in ct._contour_undo if u[0] != target_name
                            ]
                        if getattr(ct, "_contour_active", None) == target_name:
                            ct._contour_active = None
                        if getattr(ct, "_isodose_body_name", None) == target_name:
                            ct._isodose_body_reslices = {}
                        if hasattr(ct, "struct_list"):
                            ct.struct_list.blockSignals(True)
                            for row in range(ct.struct_list.count() - 1, -1, -1):
                                it = ct.struct_list.item(row)
                                if it is not None and it.data(Qt.UserRole) == target_name:
                                    ct.struct_list.takeItem(row)
                            ct.struct_list.blockSignals(False)
                        self._mask_cache.pop(target_name, None)
                else:
                    suffix = 2
                    while target_name in ct.structures or target_name in new_structures:
                        target_name = f"{base_name}_{suffix}"
                        suffix += 1

                raw_col = (
                    color_map.get(base_name)
                    or color_map.get(target_name)
                    or old_color
                    or ct._auto_color(idx, n_total)
                )
                rgb = (float(raw_col[0]), float(raw_col[1]), float(raw_col[2]))

                mask_vtk = ct._build_mask_vtk_image(vol, dims, spacing, origin)
                actor_3d = ct._make_mask_3d_actor(mask_vtk, rgb, opacity)
                ct.ren_3d.AddActor(actor_3d)
                overlays = ct._make_mask_2d_overlays(mask_vtk, rgb, opacity)
                new_structures[target_name] = {
                    "color": rgb,
                    "vtk_mask": mask_vtk,
                    "actor_3d": actor_3d,
                    "overlays": overlays,
                    "visible": True,
                    "roi_number": None,
                    "imported_mask": vol,
                    "_orig_mask_origin": [float(v) for v in mask_vtk.GetOrigin()],
                }
                name_map[base_name] = target_name

            ct._add_structures_to_list(new_structures)
            if hasattr(ct, "ren_3d") and ct.ren_3d is not None:
                ct.ren_3d.ResetCameraClippingRange()

            if hasattr(ct, "isodose_body_combo"):
                active_clip = getattr(ct, "_isodose_body_name", None)
                if ct.isodose_body_combo.currentIndex() == 0:
                    for candidate in ("body", "Body", "Mouse_Body"):
                        if candidate in ct.structures:
                            b_idx = ct.isodose_body_combo.findText(candidate)
                            if b_idx > 0:
                                ct.isodose_body_combo.setCurrentIndex(b_idx)
                                break
                elif active_clip and active_clip in new_structures:
                    b_idx = ct.isodose_body_combo.findText(active_clip)
                    if b_idx > 0:
                        ct._on_isodose_body_changed(b_idx)

            chosen_ptv = (
                name_map.get(set_ptv, set_ptv)
                if set_ptv
                else (prev_ptv if prev_ptv in ct.structures else None)
            )
            if chosen_ptv and hasattr(ct, "ptv_combo"):
                combo_idx = ct.ptv_combo.findText(chosen_ptv)
                if combo_idx >= 0:
                    if ct.ptv_combo.currentIndex() != combo_idx:
                        ct.ptv_combo.setCurrentIndex(combo_idx)
                    else:
                        ct._on_ptv_changed(combo_idx)

            if self._app is not None and hasattr(self._app, "home_panel"):
                self._app.home_panel.refresh_status()
            if self._app is not None and hasattr(self._app, "update_workflow_status"):
                self._app.update_workflow_status()
            ct._render()

        return list(new_structures.keys())

    # ── UHDR Delivery Parameters & Window Actions ────────────────────────

    def uhdr_params(self) -> dict[str, float | int]:
        """Return active UHDR pulse timing and dose-rate threshold settings."""
        dvh = self._dvh
        prf_hz = (
            float(dvh._prf_spin.value())
            if dvh is not None and hasattr(dvh, "_prf_spin")
            else 180.0
        )
        pulse_width_us = (
            float(dvh._pulse_us_spin.value())
            if dvh is not None and hasattr(dvh, "_pulse_us_spin")
            else 3.2
        )
        n_pulses = (
            int(dvh._n_pulses_spin.value())
            if dvh is not None and hasattr(dvh, "_n_pulses_spin")
            else 1
        )
        uhdr_threshold_gy_s = (
            float(dvh._uhdr_spin.value())
            if dvh is not None and hasattr(dvh, "_uhdr_spin")
            else 40.0
        )
        tau_s = pulse_width_us * 1.0e-6
        delivery_time_s = (
            tau_s
            if (n_pulses <= 1 or prf_hz <= 0.0)
            else ((n_pulses - 1) / prf_hz + tau_s)
        )
        return {
            "prf_hz": prf_hz,
            "pulse_width_us": pulse_width_us,
            "n_pulses": n_pulses,
            "delivery_time_s": float(delivery_time_s),
            "uhdr_threshold_gy_s": uhdr_threshold_gy_s,
        }

    def navigate_to(self, key: str) -> None:
        """Switch the main window to tab ``key``."""
        if self._app is not None and hasattr(self._app, "navigate_to"):
            self._app.navigate_to(key)

    def show_status(self, message: str, timeout_ms: int = 5000) -> None:
        """Display ``message`` in the main window status bar."""
        if self._app is not None and hasattr(self._app, "statusBar"):
            self._app.statusBar().showMessage(str(message), int(timeout_ms))
