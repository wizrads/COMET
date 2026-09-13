"""Study save / load for FLASH TPS.

A study is a titled YAML file that captures enough state to restore a
session exactly: file paths, CT view settings, dose normalization, and
per-panel UI state. Every section is optional — save writes only what's
present, load skips missing keys so partial restores still work.
"""

import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

_CONFIG_FILE = Path.home() / ".ct_viewer" / "config.yaml"
_PROJECT_STUDIES = Path(__file__).parent / "studies"
_FALLBACK_STUDIES = Path.home() / ".ct_viewer" / "studies"
log = logging.getLogger(__name__)


def _to_python(obj):
    """Recursively convert numpy scalars / arrays to native Python types.

    yaml.safe_dump rejects numpy.float64/int64/ndarray — this strips them
    before serialisation so studies with VTK-derived world coordinates save
    without error.
    """
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(x) for x in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def get_studies_dir() -> Path:
    """Return the configured studies directory, defaulting to the project's
    studies/ folder if it exists, otherwise ~/.ct_viewer/studies/."""
    if _CONFIG_FILE.exists():
        cfg = yaml.safe_load(_CONFIG_FILE.read_text()) or {}
        if cfg.get("studies_dir"):
            return Path(cfg["studies_dir"])
    return _PROJECT_STUDIES if _PROJECT_STUDIES.exists() else _FALLBACK_STUDIES


def set_studies_dir(path: str | Path) -> None:
    """Persist the chosen studies directory to ~/.ct_viewer/config.yaml."""
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict = yaml.safe_load(_CONFIG_FILE.read_text()) or {} if _CONFIG_FILE.exists() else {}
    cfg["studies_dir"] = str(Path(path))
    _CONFIG_FILE.write_text(yaml.safe_dump(cfg, allow_unicode=True))


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_study(title: str, app) -> Path:
    """Snapshot the current session and write it to the studies directory.

    Returns the path written on success, raises on failure.
    """
    data: dict = {
        "title": title,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }

    ct = app.ct_panel

    # ── File paths ──────────────────────────────────────────────────────────
    files: dict = {}
    if getattr(ct, "dicom_series_path", None):
        files["ct"] = ct.dicom_series_path
    elif getattr(ct, "image", None):
        # NIfTI CT — no separate dicom_series_path, try reader path
        reader = getattr(ct, "reader", None)
        if reader and hasattr(reader, "GetFileName"):
            files["ct"] = reader.GetFileName()
    if getattr(ct, "rtstruct_path", None):
        files["rtstruct"] = ct.rtstruct_path
    if getattr(ct, "_nifti_seg_path", None):
        files["nifti_seg"] = ct._nifti_seg_path
    if getattr(ct, "_rtdose_path", None):
        files["rtdose"] = ct._rtdose_path
    if getattr(ct, "rcf_image_path", None):
        files["rcf_image"] = ct.rcf_image_path
    if files:
        data["files"] = files

    # ── CT view state ────────────────────────────────────────────────────────
    if getattr(ct, "image", None):
        data["ct"] = {
            "wl_window": ct.wl_window_slider.value(),
            "wl_level": ct.wl_level_slider.value(),
            "slice_axial": ct.slice_axial.value(),
            "slice_coronal": ct.slice_coronal.value(),
            "slice_sagittal": ct.slice_sagittal.value(),
            "iso_3d": ct.iso_slider.value(),
            "opacity_3d": ct.opacity_3d_slider.value(),
            "show_rulers": ct.show_rulers,
        }

    # ── Structures ───────────────────────────────────────────────────────────
    if ct.structures:
        vis: dict = {}
        for i in range(ct.struct_list.count()):
            item = ct.struct_list.item(i)
            vis[item.text()] = item.checkState() == Qt.Checked
        data["structures"] = {
            "opacity_pct": ct.struct_opacity_slider.value(),
            "fill": ct.struct_fill_cb.isChecked(),
            "visibility": vis,
        }

    # ── Dose display ─────────────────────────────────────────────────────────
    if getattr(ct, "_rtdose_path", None):
        data["dose"] = {
            "display": ct.dose_display_combo.currentText(),
            "opacity_pct": ct.dose_opacity_slider.value(),
            "scale": ct.dose_scale_spin.value(),
            "isodose_levels": ct.isodose_levels_edit.text(),
            "isodose_body": ct.isodose_body_combo.currentText(),
            "isodose_width": ct.isodose_width_slider.value(),
            "isodose_smooth": ct.isodose_smooth_slider.value(),
        }

    # ── Dose normalization ────────────────────────────────────────────────────
    if getattr(ct, "_rtdose_path", None):
        ref_pt = getattr(ct, "ref_point_world", None)
        data["normalization"] = {
            "prescription_dose": ct.prescription_dose_spin.value(),
            "target_pct": ct.ref_target_spin.value(),
            "anchor_mode": getattr(ct, "ref_anchor_mode", "click"),
            "structure": ct.ref_structure_combo.currentText(),
            "dvh_stat": ct.ref_dvh_stat_combo.currentText(),
            "ref_point_world": list(ref_pt) if ref_pt else None,
            "roi_radius_mm": ct.ref_point_radius_spin.value(),
        }

    # ── RCF film overlay ──────────────────────────────────────────────────────
    if getattr(ct, "rcf_image_path", None):
        data["rcf"] = {
            "pixel_size_mm": ct.rcf_pixel_size_spin.value(),
            "offset_x_mm": ct.rcf_offset_x_spin.value(),
            "offset_y_mm": ct.rcf_offset_y_spin.value(),
            "rotation_deg": ct.rcf_rotation_spin.value(),
            "flip_h": ct.rcf_flip_h_cb.isChecked(),
            "flip_v": ct.rcf_flip_v_cb.isChecked(),
            "opacity_pct": ct.rcf_opacity_slider.value(),
            "show": ct.rcf_show_cb.isChecked(),
            "film_coronal_index": ct.rcf_film_coronal_index,
        }

    # ── Collimator ────────────────────────────────────────────────────────────
    cc = getattr(app, "cc_panel", None)
    if cc is not None:
        try:
            data["collimator"] = {
                "roi": cc.roi_combo.currentText(),
                "margin": cc.margin_spin.value(),
                "simplify": cc.simplify_combo.currentText(),
                "tolerance": cc.tol_spin.value(),
                "hull": cc.hull_cb.isChecked(),
                "push_cax": cc.push_cax_cb.isChecked(),
            }
        except Exception:
            pass

    # ── Monte Carlo ────────────────────────────────────────────────────────────
    mc = getattr(app, "mc_panel", None)
    if mc is not None:
        try:
            data["mc"] = {
                "beam_source": getattr(mc, "beam_source_mode", "param"),
                "parameter_file": getattr(mc, "parameter_file", None),
                "phsp_file": getattr(mc, "phsp_file", None),
                "template_file": getattr(mc, "template_file", None),
                "histories": getattr(mc, "num_histories", 1_000_000),
            }
        except Exception:
            pass

    # ── DVH ────────────────────────────────────────────────────────────────────
    dvh = getattr(app, "dvh_panel", None)
    if dvh is not None:
        try:
            dvh_vis: dict = {}
            for i in range(dvh.struct_list.count()):
                item = dvh.struct_list.item(i)
                dvh_vis[item.text()] = item.checkState() == Qt.Checked
            data["dvh"] = {
                "dose_axis": dvh.dose_axis_combo.currentIndex(),
                "vol_axis": dvh.vol_axis_combo.currentIndex(),
                "dvh_type": dvh.dvh_type_combo.currentIndex(),
                "visibility": dvh_vis,
            }
        except Exception:
            pass

    # ── Write ─────────────────────────────────────────────────────────────────
    studies_dir = get_studies_dir()
    studies_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", title) or "study"
    out_path = studies_dir / f"{safe}.yaml"
    out_path.write_text(yaml.safe_dump(_to_python(data), allow_unicode=True, sort_keys=False))
    return out_path


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_study(path: str | Path, app) -> None:
    """Restore a session from a study YAML file. Best-effort: missing files
    produce warnings but loading continues for the rest."""
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("Invalid study file.")

    ct = app.ct_panel

    # ── 1. Files ─────────────────────────────────────────────────────────────
    files = data.get("files", {})
    ct_path = files.get("ct")
    if ct_path and Path(ct_path).exists():
        app.navigate_to("ct")
        ct._load_path(ct_path)
    elif ct_path:
        log.warning("Study: CT path not found: %s", ct_path)
        QMessageBox.warning(None, "Open Study",
                            f"CT path not found:\n{ct_path}\n\nContinuing with other data.")

    rt_path = files.get("rtstruct")
    if rt_path and Path(rt_path).exists():
        ct._on_load_rtstruct_path(rt_path)
    elif rt_path:
        log.warning("Study: RTStruct path not found: %s", rt_path)

    nifti_path = files.get("nifti_seg")
    if nifti_path and Path(nifti_path).exists():
        ct._on_load_nifti_seg_path(nifti_path)
    elif nifti_path:
        log.warning("Study: NIfTI seg path not found: %s", nifti_path)

    dose_path = files.get("rtdose")
    if dose_path and Path(dose_path).exists():
        ct._on_load_rtdose_path(dose_path)
    elif dose_path:
        log.warning("Study: RTDose path not found: %s", dose_path)

    rcf_path = files.get("rcf_image")
    if rcf_path and Path(rcf_path).exists():
        ct._on_load_rcf_image_path(rcf_path)
    elif rcf_path:
        log.warning("Study: RCF image path not found: %s", rcf_path)

    # ── 2. CT view state ──────────────────────────────────────────────────────
    _apply_ct_state(ct, data.get("ct", {}))
    _apply_structures_state(ct, data.get("structures", {}))
    _apply_rcf_state(ct, data.get("rcf", {}))

    # ── 3. Dose (normalization first, then display so scale factor is set) ────
    _apply_normalization_state(ct, data.get("normalization", {}))
    _apply_dose_state(ct, data.get("dose", {}))

    # ── 4. Other panels ────────────────────────────────────────────────────────
    _apply_cc_state(getattr(app, "cc_panel", None), data.get("collimator", {}))
    _apply_mc_state(getattr(app, "mc_panel", None), data.get("mc", {}))
    _apply_dvh_state(getattr(app, "dvh_panel", None), data.get("dvh", {}))

    # ── 5. Final render + refresh ─────────────────────────────────────────────
    try:
        ct.render_window.Render()
        app.home_panel.refresh_status()
        title = data.get("title") or Path(path).stem
        app.setWindowTitle(f"FLASH TPS — {title}")
        app.statusBar().showMessage(f"Study loaded: {title}")
    except Exception as exc:
        log.warning("Study: post-load refresh error: %s", exc)


# ---------------------------------------------------------------------------
# Per-section helpers
# ---------------------------------------------------------------------------

def _apply_ct_state(ct, d: dict) -> None:
    if not d or not getattr(ct, "image", None):
        return
    _set(ct.wl_window_slider, "setValue", d.get("wl_window"))
    _set(ct.wl_level_slider, "setValue", d.get("wl_level"))
    _set(ct.slice_axial, "setValue", d.get("slice_axial"))
    _set(ct.slice_coronal, "setValue", d.get("slice_coronal"))
    _set(ct.slice_sagittal, "setValue", d.get("slice_sagittal"))
    _set(ct.iso_slider, "setValue", d.get("iso_3d"))
    _set(ct.opacity_3d_slider, "setValue", d.get("opacity_3d"))
    if d.get("show_rulers") is not None and d["show_rulers"] != ct.show_rulers:
        ct._on_toggle_rulers()


def _apply_structures_state(ct, d: dict) -> None:
    if not d:
        return
    _set(ct.struct_opacity_slider, "setValue", d.get("opacity_pct"))
    _set(ct.struct_fill_cb, "setChecked", d.get("fill"))
    vis = d.get("visibility", {})
    for i in range(ct.struct_list.count()):
        item = ct.struct_list.item(i)
        name = item.text()
        if name in vis:
            item.setCheckState(Qt.Checked if vis[name] else Qt.Unchecked)


def _apply_dose_state(ct, d: dict) -> None:
    if not d or not getattr(ct, "_rtdose_path", None):
        return
    _set(ct.dose_display_combo, "setCurrentText", d.get("display"))
    _set(ct.dose_opacity_slider, "setValue", d.get("opacity_pct"))
    _set(ct.dose_scale_spin, "setValue", d.get("scale"))
    if d.get("isodose_levels") is not None:
        ct.isodose_levels_edit.setText(d["isodose_levels"])
        ct._on_isodose_levels_changed()
    _set(ct.isodose_body_combo, "setCurrentText", d.get("isodose_body"))
    _set(ct.isodose_width_slider, "setValue", d.get("isodose_width"))
    _set(ct.isodose_smooth_slider, "setValue", d.get("isodose_smooth"))


def _apply_normalization_state(ct, d: dict) -> None:
    if not d or not getattr(ct, "_rtdose_path", None):
        return
    _set(ct.prescription_dose_spin, "setValue", d.get("prescription_dose"))
    _set(ct.ref_target_spin, "setValue", d.get("target_pct"))
    # Anchor mode — drive via combo so visibility logic fires
    anchor_text = {"click": "Click point",
                   "centroid": "Structure centroid",
                   "dvh_stat": "Structure DVH stat"}.get(
        d.get("anchor_mode", "click"), "Click point")
    _set(ct.ref_anchor_combo, "setCurrentText", anchor_text)
    _set(ct.ref_structure_combo, "setCurrentText", d.get("structure"))
    _set(ct.ref_dvh_stat_combo, "setCurrentText", d.get("dvh_stat"))
    _set(ct.ref_point_radius_spin, "setValue", d.get("roi_radius_mm"))
    ref_pt = d.get("ref_point_world")
    if ref_pt and len(ref_pt) == 3:
        ct.ref_point_world = tuple(ref_pt)
        ct._compute_ref_point_voxel()
        ct._place_ref_point_marker()
        ct._update_ref_point_dose()


def _apply_rcf_state(ct, d: dict) -> None:
    """Restore film registration.  Runs after _on_load_rcf_image_path, which
    auto-fits pixel size and pins the film to whatever slice was showing."""
    if not d or getattr(ct, "rcf_actor", None) is None:
        return
    _set(ct.rcf_pixel_size_spin, "setValue", d.get("pixel_size_mm"))
    _set(ct.rcf_offset_x_spin, "setValue", d.get("offset_x_mm"))
    _set(ct.rcf_offset_y_spin, "setValue", d.get("offset_y_mm"))
    _set(ct.rcf_rotation_spin, "setValue", d.get("rotation_deg"))
    _set(ct.rcf_opacity_slider, "setValue", d.get("opacity_pct"))
    if d.get("flip_h") is not None:
        ct.rcf_flip_h_cb.setChecked(bool(d["flip_h"]))
    if d.get("flip_v") is not None:
        ct.rcf_flip_v_cb.setChecked(bool(d["flip_v"]))
    if d.get("show") is not None:
        ct.rcf_show_cb.setChecked(bool(d["show"]))
    index = d.get("film_coronal_index")
    if index is not None:
        ct.rcf_film_coronal_index = int(index)
        # Depth is an index into the current CT, so re-stamp the orientation
        # this registration belongs to rather than keeping the load-time one.
        ct.rcf_direction_cosines = (
            ct.views["Coronal"]["reslice"].GetResliceAxesDirectionCosines()
        )
    ct._apply_rcf_overlay_transform()


def _apply_cc_state(cc, d: dict) -> None:
    if cc is None or not d:
        return
    _set(cc.roi_combo, "setCurrentText", d.get("roi"))
    _set(cc.margin_spin, "setValue", d.get("margin"))
    _set(cc.simplify_combo, "setCurrentText", d.get("simplify"))
    _set(cc.tol_spin, "setValue", d.get("tolerance"))
    _set(cc.hull_cb, "setChecked", d.get("hull"))
    _set(cc.push_cax_cb, "setChecked", d.get("push_cax"))


def _apply_mc_state(mc, d: dict) -> None:
    if mc is None or not d:
        return
    try:
        mode = d.get("beam_source", "param")
        if mode == "phsp":
            mc._rb_phsp_mode.setChecked(True)
        else:
            mc._rb_param_mode.setChecked(True)
        if d.get("parameter_file"):
            mc.parameter_file = d["parameter_file"]
            mc._lbl_param.setText(Path(d["parameter_file"]).name)
        if d.get("phsp_file"):
            mc.phsp_file = d["phsp_file"]
            mc._lbl_phsp.setText(Path(d["phsp_file"]).name)
        if d.get("template_file"):
            mc.template_file = d["template_file"]
            mc._lbl_template.setText(Path(d["template_file"]).name)
        if d.get("histories") is not None:
            mc.num_histories = int(d["histories"])
    except Exception as exc:
        log.warning("Study: MC state restore error: %s", exc)


def _apply_dvh_state(dvh, d: dict) -> None:
    if dvh is None or not d:
        return
    try:
        _set(dvh.dose_axis_combo, "setCurrentIndex", d.get("dose_axis"))
        _set(dvh.vol_axis_combo, "setCurrentIndex", d.get("vol_axis"))
        _set(dvh.dvh_type_combo, "setCurrentIndex", d.get("dvh_type"))
        vis = d.get("visibility", {})
        for i in range(dvh.struct_list.count()):
            item = dvh.struct_list.item(i)
            name = item.text()
            if name in vis:
                item.setCheckState(Qt.Checked if vis[name] else Qt.Unchecked)
    except Exception as exc:
        log.warning("Study: DVH state restore error: %s", exc)


def _set(widget, method: str, value) -> None:
    """Call widget.method(value) safely, skipping None values."""
    if widget is None or value is None:
        return
    try:
        getattr(widget, method)(value)
    except Exception as exc:
        log.debug("Study: _set %s.%s(%r): %s", widget, method, value, exc)
