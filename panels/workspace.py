"""Read-only workspace data access for FLASH TPS panels and extensions.

``WorkspaceAPI`` (available as ``self.workspace`` on every ``BasePanel``) gives
panels direct NumPy access to the loaded CT volume, prescription-scaled dose and
Monte Carlo 1-sigma uncertainty grids, anatomical structures, and UHDR pulse
settings without touching internal VTK or Qt widget attributes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy

import utils
from panels.uncertainty import effective_gy_scale


class WorkspaceAPI:
    """Plain NumPy and Python interface to the active treatment-planning study."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self._mask_cache: dict[str, tuple[tuple, np.ndarray, float]] = {}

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
