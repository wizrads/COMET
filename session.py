"""Study save / load for FLASH TPS.

A study is a titled YAML file that captures session state: file paths, CT view
settings, structures, RCF film registration, dose normalization, and per-panel
UI controls. Every section is optional so partial restores still succeed.
"""

import logging
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

_CONFIG_FILE = Path.home() / ".ct_viewer" / "config.yaml"
_PROJECT_STUDIES = Path(__file__).parent / "studies"
_FALLBACK_STUDIES = Path.home() / ".ct_viewer" / "studies"
log = logging.getLogger(__name__)

_ANCHOR_LABELS = {
    "click": "Click point",
    "centroid": "Structure centroid",
    "dvh_stat": "Structure DVH stat",
}

_DOSE_DISPLAY_ALIASES = {
    "Color wash": "Color Wash",
    "Isodose contours": "Isodose Lines",
    "Dose Rate – Wash": "Dose Rate (Wash)",
    "Dose Rate - Wash": "Dose Rate (Wash)",
    "Dose Rate – Isodose": "Dose Rate (Isodose)",
    "Dose Rate - Isodose": "Dose Rate (Isodose)",
}

_NONE_ALIASES = {"(none)": "(None)"}


def _to_python(obj):
    """Recursively convert numpy scalars and arrays to native Python types."""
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
    """Return the configured studies directory."""
    if _CONFIG_FILE.exists():
        cfg = yaml.safe_load(_CONFIG_FILE.read_text()) or {}
        if cfg.get("studies_dir"):
            return Path(cfg["studies_dir"])
    return _PROJECT_STUDIES if _PROJECT_STUDIES.exists() else _FALLBACK_STUDIES


def set_studies_dir(path: str | Path) -> None:
    """Persist the chosen studies directory to ``~/.ct_viewer/config.yaml``."""
    _CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg: dict = (
        yaml.safe_load(_CONFIG_FILE.read_text()) or {}
        if _CONFIG_FILE.exists()
        else {}
    )
    cfg["studies_dir"] = str(Path(path))
    _CONFIG_FILE.write_text(yaml.safe_dump(cfg, allow_unicode=True))


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_study(title: str, app) -> Path:
    """Snapshot the current session and write it to the studies directory."""
    data: dict = {
        "title": title,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }

    ct = app.ct_panel

    files: dict = {}
    if getattr(ct, "ct_path", None):
        files["ct"] = ct.ct_path
    elif getattr(ct, "dicom_series_path", None):
        files["ct"] = ct.dicom_series_path
    elif getattr(ct, "image", None):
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

    if getattr(ct, "image", None):
        data["ct"] = {
            "F": list(ct.F),
            "G": list(ct.G),
            "N": list(ct.N),
            "wl_window": ct.wl_window_slider.value(),
            "wl_level": ct.wl_level_slider.value(),
            "slice_axial": ct.slice_axial.value(),
            "slice_coronal": ct.slice_coronal.value(),
            "slice_sagittal": ct.slice_sagittal.value(),
            "iso_3d": ct.iso_slider.value(),
            "opacity_3d": ct.opacity_3d_slider.value(),
            "show_rulers": bool(ct.show_rulers),
        }

    if ct.structures:
        vis = {
            name: bool(info.get("visible", True))
            for name, info in ct.structures.items()
        }
        data["structures"] = {
            "opacity_pct": ct.struct_opacity_slider.value(),
            "fill": ct.struct_fill_cb.isChecked(),
            "ptv": getattr(ct, "ptv_name", None),
            "visibility": vis,
        }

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
        ref_pt = getattr(ct, "ref_point_world", None)
        data["normalization"] = {
            "normalized": bool(ct._is_dose_normalized()),
            "prescription_dose": ct.prescription_dose_spin.value(),
            "target_pct": ct.ref_target_spin.value(),
            "anchor_mode": getattr(ct, "ref_anchor_mode", "centroid"),
            "structure": ct.ref_structure_combo.currentText(),
            "dvh_stat": ct.ref_dvh_stat_combo.currentText(),
            "ref_point_world": list(ref_pt) if ref_pt else None,
            "roi_radius_mm": ct.ref_point_radius_spin.value(),
        }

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

    cc = getattr(app, "cc_panel", None)
    if cc is not None:
        try:
            data["collimator"] = {
                "ptv": getattr(ct, "ptv_name", None),
                "margin": cc.margin_spin.value(),
                "simplify": cc.simplify_combo.currentText(),
                "tolerance": cc.tol_spin.value(),
                "hull": cc.hull_cb.isChecked(),
                "push_cax": cc.push_cax_cb.isChecked(),
            }
        except Exception:
            pass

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

    dvh = getattr(app, "dvh_panel", None)
    if dvh is not None:
        try:
            dvh_vis = {
                dvh.struct_list.item(i).text(): (
                    dvh.struct_list.item(i).checkState() == Qt.Checked
                )
                for i in range(dvh.struct_list.count())
            }
            data["dvh"] = {
                "dose_axis": dvh.dose_axis_combo.currentIndex(),
                "vol_axis": dvh.vol_axis_combo.currentIndex(),
                "dvh_type": dvh.dvh_type_combo.currentIndex(),
                "visibility": dvh_vis,
            }
        except Exception:
            pass

    studies_dir = get_studies_dir()
    studies_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", title) or "study"
    out_path = studies_dir / f"{safe}.yaml"

    contours = _save_contours(ct, studies_dir / f"{safe}_contours.npz")
    if contours:
        data["contours"] = contours

    out_path.write_text(
        yaml.safe_dump(_to_python(data), allow_unicode=True, sort_keys=False)
    )
    return out_path


def _save_contours(ct, npz_path: Path):
    """Write drawn structures to ``npz_path``; return the YAML index or None."""
    volumes = {
        n: v
        for n, v in getattr(ct, "contour_volumes", {}).items()
        if v is not None and v.any()
    }
    if not volumes:
        if npz_path.exists():
            try:
                npz_path.unlink()
            except OSError:
                pass
        return None
    try:
        np.savez_compressed(
            npz_path, **{n: v.astype(np.uint8) for n, v in volumes.items()}
        )
    except Exception as exc:
        log.warning("Study: could not write contours: %s", exc)
        return None
    return {
        "file": npz_path.name,
        "structures": {
            name: {
                "color": [
                    float(c)
                    for c in ct.structures.get(name, {}).get(
                        "color", (1.0, 0.65, 0.0)
                    )
                ],
                "axis_hint": int(getattr(ct, "contour_axis_hint", {}).get(name, 2)),
            }
            for name in volumes
        },
    }


def _apply_contours(ct, d: dict, study_path: Path) -> None:
    """Rebuild hand-drawn structures from the study's ``.npz`` sidecar."""
    if not d or not getattr(ct, "image", None):
        return
    npz_path = study_path.parent / d.get("file", "")
    if not npz_path.exists():
        log.warning("Study: contour file missing: %s", npz_path)
        return
    dims = ct.image.GetDimensions()
    expected = (dims[2], dims[1], dims[0])
    meta = d.get("structures", {})
    with np.load(npz_path) as bundle:
        for name in bundle.files:
            vol = bundle[name]
            if tuple(vol.shape) != expected:
                log.warning(
                    "Study: contour '%s' shape %s != CT %s — skipped",
                    name, vol.shape, expected,
                )
                continue
            info = meta.get(name, {})
            color = tuple(float(c) for c in info.get("color", (1.0, 0.65, 0.0)))
            name_out = f"{name}_drawn" if name in ct.structures else name
            ct._contour_register_structure(name_out, vol.astype(np.uint8), color)
            ct.contour_axis_hint[name_out] = int(info.get("axis_hint", 2))


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def _step(label, fn, problems):
    """Run one restore step; record failures instead of aborting the study load."""
    try:
        fn()
    except Exception as exc:
        log.warning("Study: %s failed: %s", label, exc, exc_info=True)
        problems.append(f"{label}: {exc}")


def load_study(path: str | Path, app) -> None:
    """Restore a session from a study YAML file."""
    ct = app.ct_panel
    ct._restoring = True
    try:
        _restore_study(path, app)
    finally:
        ct._restoring = False
    ct.open_section_for_loaded()


def _restore_study(path, app) -> None:
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Invalid study file.")

    ct = app.ct_panel
    problems: list[str] = []
    missing: list[str] = []

    files = data.get("files", {})
    ct_path = files.get("ct")
    if ct_path and Path(ct_path).exists():
        app.navigate_to("ct")
        _step("CT", lambda: ct._load_path(ct_path), problems)
        # Flush the deferred 0-ms _refit_after_load timer before applying saved
        # slice indices and orientation so it cannot overwrite them later.
        qapp = QApplication.instance()
        if qapp is not None:
            qapp.processEvents()
    elif ct_path:
        missing.append(f"CT: {ct_path}")

    for key, label, loader_name in (
        ("rtstruct", "Structure Set", "_on_load_rtstruct_path"),
        ("nifti_seg", "Segmentation", "_on_load_nifti_seg_path"),
        ("rtdose", "RT Dose", "_on_load_rtdose_path"),
    ):
        p = files.get(key)
        if not p:
            continue
        loader = getattr(ct, loader_name, None)
        if not Path(p).exists():
            missing.append(f"{label}: {p}")
        elif loader is None:
            problems.append(f"{label}: no loader available")
        else:
            _step(label, lambda p=p, fn=loader: fn(p), problems)

    _step("CT view", lambda: _apply_ct_state(ct, data.get("ct", {})), problems)
    _step(
        "contours",
        lambda: _apply_contours(ct, data.get("contours", {}), path),
        problems,
    )
    _step(
        "structures",
        lambda: _apply_structures_state(ct, data.get("structures", {})),
        problems,
    )

    rcf_path = files.get("rcf_image")
    if rcf_path and Path(rcf_path).exists():
        def _load_and_apply_rcf():
            ct._on_load_rcf_image_path(rcf_path)
            _apply_rcf_state(ct, data.get("rcf", {}))

        _step("RCF film", _load_and_apply_rcf, problems)
    elif rcf_path:
        missing.append(f"RCF film: {rcf_path}")

    _step(
        "normalization",
        lambda: _apply_normalization_state(ct, data.get("normalization", {})),
        problems,
    )
    _step(
        "dose display",
        lambda: _apply_dose_state(ct, data.get("dose", {})),
        problems,
    )

    _step(
        "collimator",
        lambda: _apply_cc_state(
            getattr(app, "cc_panel", None), data.get("collimator", {})
        ),
        problems,
    )
    _step(
        "monte carlo",
        lambda: _apply_mc_state(getattr(app, "mc_panel", None), data.get("mc", {})),
        problems,
    )
    _step(
        "DVH",
        lambda: _apply_dvh_state(
            getattr(app, "dvh_panel", None), data.get("dvh", {})
        ),
        problems,
    )

    title = data.get("title") or path.stem
    try:
        getattr(ct, "_render", ct.render_window.Render)()
        if hasattr(ct, "_sync_dvh_panel"):
            ct._sync_dvh_panel()
        if hasattr(app, "update_workflow_status"):
            app.update_workflow_status()
        app.home_panel.refresh_status()
        app.setWindowTitle(f"FLASH TPS — {title}")
        app.statusBar().showMessage(f"Study loaded: {title}")
    except Exception as exc:
        log.warning("Study: post-load refresh error: %s", exc)
        problems.append(f"refresh: {exc}")

    if missing or problems:
        detail = ""
        if missing:
            detail += (
                "Files no longer at the saved path:\n  "
                + "\n  ".join(missing)
                + "\n"
            )
        if problems:
            detail += (
                "\nSections that could not be restored:\n  "
                + "\n  ".join(problems)
            )
        QMessageBox.warning(
            None,
            "Study Loaded With Warnings",
            f"'{title}' was loaded, but some parts were skipped.\n\n{detail}",
        )


# ---------------------------------------------------------------------------
# Per-section helpers
# ---------------------------------------------------------------------------


def _apply_ct_state(ct, d: dict) -> None:
    if not d or not getattr(ct, "image", None):
        return
    if all(k in d and len(d[k]) == 3 for k in ("F", "G", "N")):
        saved_fgn = (
            [float(v) for v in d["F"]],
            [float(v) for v in d["G"]],
            [float(v) for v in d["N"]],
        )
        if saved_fgn != (list(ct.F), list(ct.G), list(ct.N)):
            ct.F, ct.G, ct.N = saved_fgn
            ct._update_mpr_orientations()
            ct._update_orient_label()

    _set(ct.wl_window_slider, "setValue", d.get("wl_window"))
    _set(ct.wl_level_slider, "setValue", d.get("wl_level"))

    for slider, view_name, key in (
        (ct.slice_axial, "Axial", "slice_axial"),
        (ct.slice_coronal, "Coronal", "slice_coronal"),
        (ct.slice_sagittal, "Sagittal", "slice_sagittal"),
    ):
        val = d.get(key)
        if val is not None:
            idx = int(val)
            slider.blockSignals(True)
            slider.setValue(idx)
            slider.blockSignals(False)
            if hasattr(ct, "_sync_ovl_slice"):
                ct._sync_ovl_slice(view_name, idx)
            ct._on_slice_slider(view_name, idx)

    _set(ct.iso_slider, "setValue", d.get("iso_3d"))
    _set(ct.opacity_3d_slider, "setValue", d.get("opacity_3d"))
    if d.get("show_rulers") is not None and bool(d["show_rulers"]) != bool(ct.show_rulers):
        ct._on_toggle_rulers()


def _apply_structures_state(ct, d: dict) -> None:
    if not d:
        return
    _set(ct.struct_opacity_slider, "setValue", d.get("opacity_pct"))
    _set(ct.struct_fill_cb, "setChecked", d.get("fill"))
    if d.get("ptv") and hasattr(ct, "ptv_combo"):
        _set(ct.ptv_combo, "setCurrentText", d["ptv"])
    vis = d.get("visibility", {})
    for i in range(ct.struct_list.count()):
        item = ct.struct_list.item(i)
        name = item.data(Qt.UserRole) or item.text().lstrip("● ◌").strip()
        if name in vis and name in ct.structures:
            want = bool(vis[name])
            cur = bool(ct.structures[name].get("visible", True))
            if want != cur:
                ct._on_struct_item_clicked(item)


def _apply_dose_state(ct, d: dict) -> None:
    if not d or not getattr(ct, "_rtdose_path", None):
        return
    _set(ct.dose_opacity_slider, "setValue", d.get("opacity_pct"))
    if d.get("scale") is not None:
        target_scale = float(d["scale"])
        if abs(ct.dose_scale_spin.value() - target_scale) > 1e-9:
            _set(ct.dose_scale_spin, "setValue", target_scale)
    _set(ct.isodose_width_slider, "setValue", d.get("isodose_width"))
    _set(ct.isodose_smooth_slider, "setValue", d.get("isodose_smooth"))
    body = d.get("isodose_body")
    _set(ct.isodose_body_combo, "setCurrentText", _NONE_ALIASES.get(body, body))
    if d.get("isodose_levels") is not None:
        ct.isodose_levels_edit.setText(d["isodose_levels"])
        ct._on_isodose_levels_changed()
    disp = d.get("display")
    _set(
        ct.dose_display_combo,
        "setCurrentText",
        _DOSE_DISPLAY_ALIASES.get(disp, disp),
    )


def _apply_normalization_state(ct, d: dict) -> None:
    if not d or not getattr(ct, "_rtdose_path", None):
        return
    _set(ct.prescription_dose_spin, "setValue", d.get("prescription_dose"))
    _set(ct.ref_target_spin, "setValue", d.get("target_pct"))
    anchor_text = _ANCHOR_LABELS.get(
        d.get("anchor_mode", "centroid"), "Structure centroid"
    )
    _set(ct.ref_anchor_combo, "setCurrentText", anchor_text)
    struct = d.get("structure")
    _set(ct.ref_structure_combo, "setCurrentText", _NONE_ALIASES.get(struct, struct))
    _set(ct.ref_dvh_stat_combo, "setCurrentText", d.get("dvh_stat"))
    _set(ct.ref_point_radius_spin, "setValue", d.get("roi_radius_mm"))

    ref_pt = d.get("ref_point_world")
    if ref_pt and len(ref_pt) == 3:
        ct.ref_point_world = tuple(float(v) for v in ref_pt)
        ct._compute_ref_point_voxel()
        ct._place_ref_point_marker()

    if d.get("normalized", bool(ref_pt and len(ref_pt) == 3)):
        ct._update_ref_point_dose(interactive=False)


def _apply_rcf_state(ct, d: dict) -> None:
    """Restore film registration on top of the loaded RCF image."""
    if not d:
        return
    widgets = {
        ct.rcf_pixel_size_spin: ("setValue", d.get("pixel_size_mm")),
        ct.rcf_offset_x_spin: ("setValue", d.get("offset_x_mm")),
        ct.rcf_offset_y_spin: ("setValue", d.get("offset_y_mm")),
        ct.rcf_rotation_spin: ("setValue", d.get("rotation_deg")),
        ct.rcf_opacity_slider: ("setValue", d.get("opacity_pct")),
        ct.rcf_flip_h_cb: ("setChecked", d.get("flip_h")),
        ct.rcf_flip_v_cb: ("setChecked", d.get("flip_v")),
        ct.rcf_show_cb: ("setChecked", d.get("show")),
    }
    for widget, (method, value) in widgets.items():
        widget.blockSignals(True)
        _set(widget, method, value)
        widget.blockSignals(False)
    if d.get("film_coronal_index") is not None:
        ct.rcf_film_coronal_index = int(d["film_coronal_index"])
    ct._apply_rcf_overlay_transform()


def _apply_cc_state(cc, d: dict) -> None:
    if cc is None or not d:
        return
    ptv = d.get("ptv") or d.get("roi")
    if ptv:
        ct = getattr(cc.app, "ct_panel", None)
        if ct is not None and hasattr(ct, "ptv_combo"):
            _set(ct.ptv_combo, "setCurrentText", ptv)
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
            if hasattr(mc, "set_num_histories"):
                mc.set_num_histories(int(d["histories"]), save=False)
            else:
                mc.num_histories = int(d["histories"])
        if hasattr(mc, "_update_labels"):
            mc._update_labels()
        if hasattr(mc, "_refresh_run_state"):
            mc._refresh_run_state()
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
    """Call ``widget.method(value)`` safely, skipping ``None`` values."""
    if widget is None or value is None:
        return
    try:
        getattr(widget, method)(value)
    except Exception as exc:
        log.debug("Study: _set %s.%s(%r): %s", widget, method, value, exc)
