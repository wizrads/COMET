"""Study save / load for FLASH TPS.

A study is a titled YAML file that captures session state: file paths, CT view
settings, structures, RCF film registration, dose normalization, and per-panel
UI controls. Every section is optional so partial restores still succeed.
"""

import logging
import re
import shutil
import tempfile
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


def save_study(title: str, app, out_path: str | Path | None = None) -> Path:
    """Snapshot the current session and write it to ``out_path`` or the studies directory."""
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
    if getattr(ct, "_rtdose_unc_path", None):
        files["rtdose_uncertainty"] = ct._rtdose_unc_path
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
                "extracted": bool(getattr(cc, "bev_points", None)),
            }
        except Exception:
            pass

    if out_path is not None:
        out_path = Path(out_path)
        studies_dir = out_path.parent
        studies_dir.mkdir(parents=True, exist_ok=True)
        safe = out_path.stem or "study"
    else:
        studies_dir = get_studies_dir()
        studies_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_\-]", "_", title) or "study"
        out_path = studies_dir / f"{safe}.yaml"

    mc = getattr(app, "mc_panel", None)
    if mc is not None:
        try:
            ap_file = getattr(mc, "aperture_file", None)
            ap_sent = bool(getattr(mc, "aperture_sent", False))
            ap_sidecar_name = f"{safe}_aperture.ap"
            ap_sidecar_path = studies_dir / ap_sidecar_name

            mc_data = {
                "beam_source": getattr(mc, "beam_source_mode", "param"),
                "parameter_file": getattr(mc, "parameter_file", None),
                "phsp_file": getattr(mc, "phsp_file", None),
                "template_file": getattr(mc, "template_file", None),
                "histories": int(getattr(mc, "num_histories", 1_000_000)),
                "override_histories": (
                    bool(mc._override_hist_cb.isChecked())
                    if hasattr(mc, "_override_hist_cb")
                    else bool(getattr(mc, "override_histories", False))
                ),
                "num_threads": getattr(mc, "num_threads", 0),
                "apply_position": (
                    bool(mc._apply_pos_cb.isChecked())
                    if hasattr(mc, "_apply_pos_cb")
                    else bool(getattr(mc, "apply_position", True))
                ),
                "trans_x": (
                    float(mc._trans_x_spin.value())
                    if hasattr(mc, "_trans_x_spin")
                    else float(getattr(mc, "trans_x", 0.0))
                ),
                "trans_y": (
                    float(mc._trans_y_spin.value())
                    if hasattr(mc, "_trans_y_spin")
                    else float(getattr(mc, "trans_y", 0.0))
                ),
                "output_dir": getattr(mc, "output_dir", None),
                "auto_load_dose": bool(getattr(mc, "auto_load_dose", False)),
                "aperture_sent": ap_sent,
                "aperture_file": ap_file,
                "last_dose_output": getattr(mc, "last_dose_output", None),
                "kv_dose_prep_dir": getattr(mc, "kv_dose_prep_dir", "") or "",
                "use_kv_dose_prep": bool(getattr(mc, "use_kv_dose_prep", False)),
            }

            if ap_file and Path(ap_file).is_file():
                try:
                    if Path(ap_file).resolve() != ap_sidecar_path.resolve():
                        shutil.copyfile(ap_file, ap_sidecar_path)
                    if _is_temp_aperture_path(ap_file) or ap_sent:
                        mc_data["aperture_sidecar"] = ap_sidecar_name
                except OSError as exc:
                    log.warning("Study: could not write aperture sidecar: %s", exc)
            elif not ap_file and ap_sidecar_path.exists():
                try:
                    ap_sidecar_path.unlink()
                except OSError:
                    pass

            data["mc"] = mc_data
        except Exception as exc:
            log.warning("Study: MC state save error: %s", exc)

    dvh = getattr(app, "dvh_panel", None)
    if dvh is not None:
        try:
            dvh_vis = {
                dvh.struct_list.item(i).text(): (
                    dvh.struct_list.item(i).checkState() == Qt.Checked
                )
                for i in range(dvh.struct_list.count())
            }
            dvh_payload = {
                "dose_axis": dvh.dose_axis_combo.currentIndex(),
                "vol_axis": dvh.vol_axis_combo.currentIndex(),
                "dvh_type": dvh.dvh_type_combo.currentIndex(),
                "show_uncertainty": (
                    bool(dvh.show_unc_cb.isChecked())
                    if hasattr(dvh, "show_unc_cb")
                    else True
                ),
                "visibility": dvh_vis,
            }
            if hasattr(dvh, "_prf_spin"):
                dvh_payload["prf_hz"] = float(dvh._prf_spin.value())
            if hasattr(dvh, "_pulse_us_spin"):
                dvh_payload["pulse_us"] = float(dvh._pulse_us_spin.value())
            if hasattr(dvh, "_n_pulses_spin"):
                dvh_payload["n_pulses"] = int(dvh._n_pulses_spin.value())
            if hasattr(dvh, "_uhdr_spin"):
                dvh_payload["uhdr_threshold"] = float(dvh._uhdr_spin.value())
            if hasattr(dvh, "_right_tabs"):
                dvh_payload["active_tab"] = int(dvh._right_tabs.currentIndex())
            data["dvh"] = dvh_payload
        except Exception:
            pass

    contours = _save_contours(ct, studies_dir / f"{safe}_contours.npz")
    if contours:
        data["contours"] = contours

    extensions_data: dict = {}
    for ext_key, entry in getattr(app, "_extensions", {}).items():
        if not entry.get("mounted"):
            continue
        ext_panel = entry.get("panel")
        if ext_panel is None or not hasattr(ext_panel, "save_state"):
            continue
        try:
            try:
                ext_state = ext_panel.save_state(
                    study_dir=studies_dir, study_stem=safe
                )
            except TypeError:
                ext_state = ext_panel.save_state()
            payload = dict(ext_state) if isinstance(ext_state, dict) else {}
            payload.setdefault("mounted", True)
            extensions_data[ext_key] = payload
        except Exception as exc:
            log.warning("Study: extension '%s' state save error: %s", ext_key, exc)
    if extensions_data:
        data["extensions"] = extensions_data

    out_path.write_text(
        yaml.safe_dump(_to_python(data), allow_unicode=True, sort_keys=False)
    )
    return out_path


def _save_contours(ct, npz_path: Path):
    """Write drawn and workspace-imported structures to ``npz_path``."""
    drawn = {
        n: v
        for n, v in getattr(ct, "contour_volumes", {}).items()
        if v is not None and np.any(v)
    }
    imported = {
        n: s["imported_mask"]
        for n, s in getattr(ct, "structures", {}).items()
        if n not in drawn
        and s.get("imported_mask") is not None
        and np.any(s["imported_mask"])
    }
    volumes = {**drawn, **imported}
    if not volumes:
        if npz_path.exists():
            try:
                npz_path.unlink()
            except OSError:
                pass
        return None
    try:
        np.savez_compressed(
            npz_path, **{n: np.asarray(v, dtype=np.uint8) for n, v in volumes.items()}
        )
    except Exception as exc:
        log.warning("Study: could not write contours: %s", exc)
        return None
    return {
        "file": npz_path.name,
        "structures": {
            name: {
                "source": "drawn" if name in drawn else "imported",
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
    """Rebuild hand-drawn and workspace-imported structures from ``.npz`` sidecar."""
    if not d or not getattr(ct, "image", None):
        return
    npz_path = study_path.parent / d.get("file", "")
    if not npz_path.exists():
        log.warning("Study: contour file missing: %s", npz_path)
        return
    dims = ct.image.GetDimensions()
    expected = (dims[2], dims[1], dims[0])
    meta = d.get("structures", {})
    imported_masks: dict[str, np.ndarray] = {}
    imported_colors: dict[str, tuple[float, float, float]] = {}
    drawn_entries: list[tuple[str, np.ndarray, tuple[float, float, float], int]] = []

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
            if info.get("source") == "imported":
                imported_masks[name] = vol.astype(np.uint8)
                imported_colors[name] = color
            else:
                drawn_entries.append(
                    (name, vol.astype(np.uint8), color, int(info.get("axis_hint", 2)))
                )

    if imported_masks and getattr(ct, "app", None) is not None:
        from panels.workspace import WorkspaceAPI

        WorkspaceAPI(ct.app).import_structures(
            imported_masks, colors=imported_colors, replace_existing=True
        )

    for name, vol_u8, color, axis_hint in drawn_entries:
        name_out = f"{name}_drawn" if name in ct.structures else name
        ct._contour_register_structure(name_out, vol_u8, color)
        ct.contour_axis_hint[name_out] = axis_hint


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


def _reset_session_before_load(app, has_valid_ct: bool) -> None:
    """Clear stale state across all panels before restoring another study."""
    ct = app.ct_panel
    for attr in ("_gamma_window", "_profile_window"):
        win = getattr(ct, attr, None)
        if win is not None:
            try:
                win.close()
            except Exception:
                pass
            setattr(ct, attr, None)

    for win in list(getattr(ct, "_profile_windows", []) or []):
        try:
            win.close()
        except Exception:
            pass
    if hasattr(ct, "_profile_windows"):
        ct._profile_windows = []

    app._kv_dose_prep = None
    mc = getattr(app, "mc_panel", None)
    if mc is not None:
        prev_proc = getattr(mc, "preview_process", None)
        if prev_proc is not None and prev_proc.poll() is None:
            try:
                if hasattr(mc, "_terminate_proc"):
                    mc._terminate_proc(prev_proc)
                else:
                    prev_proc.terminate()
            except Exception:
                pass
            mc.preview_process = None

    # Clear CT overlays & reset CT controls to clean defaults
    try:
        ct._clear_rt_overlays()
        if not has_valid_ct and getattr(ct, "image", None) is not None:
            if hasattr(ct, "_detach_slice_planes"):
                ct._detach_slice_planes()
            for ren in (ct.ren_axial, ct.ren_coronal, ct.ren_sagittal, ct.ren_3d):
                ren.RemoveAllViewProps()
            ct.views.clear()
            ct.image = None
            ct.reader = None
            ct.ct_path = None
            ct.dicom_series_path = None
            ct.info_label.setText("No CT loaded")
            for bar in getattr(ct, "_slice_bar_widgets", {}).values():
                bar.hide()

        ct._dose_rate_Ttotal = None
        ct._applied_dose_scale = None
        ct._applied_dose_raw_id = None
        for w, method, val in (
            (getattr(ct, "dose_display_combo", None), "setCurrentIndex", 0),
            (getattr(ct, "dose_opacity_slider", None), "setValue", 40),
            (getattr(ct, "dose_scale_spin", None), "setValue", 1.0),
            (getattr(ct, "isodose_width_slider", None), "setValue", 4),
            (getattr(ct, "isodose_smooth_slider", None), "setValue", 10),
            (getattr(ct, "dose_3d_cb", None), "setChecked", True),
            (getattr(ct, "dose_3d_opacity_slider", None), "setValue", 45),
            (getattr(ct, "dose_3d_floor_slider", None), "setValue", 20),
            (getattr(ct, "prescription_dose_spin", None), "setValue", 2.0),
            (getattr(ct, "ref_target_spin", None), "setValue", 100.0),
            (getattr(ct, "ref_anchor_combo", None), "setCurrentText", "Structure centroid"),
            (getattr(ct, "ref_dvh_stat_combo", None), "setCurrentText", "D95"),
            (getattr(ct, "ref_point_radius_spin", None), "setValue", 2.0),
            (getattr(ct, "struct_opacity_slider", None), "setValue", 50),
            (getattr(ct, "struct_fill_cb", None), "setChecked", True),
        ):
            if w is not None:
                w.blockSignals(True)
                _set(w, method, val)
                w.blockSignals(False)
        ct.prescription_dose = 2.0
        ct.ref_target_pct = 100.0
        ct.ref_anchor_mode = "centroid"
        ct.ref_dvh_stat = "D95"
        ct.ref_point_radius_mm = 2.0
        if hasattr(ct, "_apply_ref_anchor_visibility"):
            ct._apply_ref_anchor_visibility()
        if hasattr(ct, "_dose_scale_lbl"):
            ct._dose_scale_lbl.setText("Dose Scale (×)")
        if hasattr(ct, "isodose_levels_edit"):
            ct.isodose_levels_edit.setText("20, 50, 80, 95, 100, 110")
            ct.isodose_levels_edit.setToolTip(
                "Comma-separated isodose levels as percentages, e.g. 20, 50, 80, 95, 100, 110."
            )
            ct._isodose_levels = list(ct._ISODOSE_LEVELS)
            ct._isodose_dr_levels = list(ct._ISODOSE_DR_DEFAULTS)
        if hasattr(ct, "_refresh_dr_timing_label"):
            ct._refresh_dr_timing_label()
        if hasattr(ct, "_reset_rcf_registration"):
            ct._reset_rcf_registration()
    except Exception as exc:
        log.debug("Study: CT reset error: %s", exc)

    cc = getattr(app, "cc_panel", None)
    if cc is not None:
        try:
            cc.bev_contours.clear()
            cc._contour_cache.clear()
            cc._drr_cache = None
            cc.bev_points = []
            cc._ptv_display = None
            cc.last_roi_name = None
            cc.last_dicom_shift_mm = (0.0, 0.0)
            cc.rtstruct_path = None
            for w, method, val in (
                (cc.margin_spin, "setValue", 2.0),
                (cc.simplify_combo, "setCurrentText", "Ramer-Douglas-Peucker"),
                (cc.tol_spin, "setValue", 0.5),
                (cc.hull_cb, "setChecked", False),
                (cc.push_cax_cb, "setChecked", True),
            ):
                w.blockSignals(True)
                _set(w, method, val)
                w.blockSignals(False)
            cc.preview.clear()
            cc.summary_label.setText("")
            cc.btn_export.setEnabled(False)
            cc.btn_to_mc.setEnabled(False)
        except Exception as exc:
            log.debug("Study: Collimator reset error: %s", exc)

    if mc is not None:
        try:
            mc.aperture_file = None
            mc.aperture_sent = False
            if hasattr(mc, "aperture_radius_cm"):
                mc.aperture_radius_cm = None
            mc.apply_position = False
            mc.trans_x = 0.0
            mc.trans_y = 0.0
            mc.last_dose_output = None
            mc.last_dose_summary = None
            mc.last_uncertainty_output = None
            mc.last_records = None
            mc.last_records_output = None
            if hasattr(mc, "_last_composed_run_text"):
                mc._last_composed_run_text = ""
            if hasattr(mc, "console_output") and mc.console_output is not None:
                mc.console_output.clear()
            for w, method, val in (
                (getattr(mc, "_apply_pos_cb", None), "setChecked", False),
                (getattr(mc, "_trans_x_spin", None), "setValue", 0.0),
                (getattr(mc, "_trans_y_spin", None), "setValue", 0.0),
            ):
                if w is not None:
                    w.blockSignals(True)
                    _set(w, method, val)
                    w.blockSignals(False)
            if hasattr(mc, "_pos_form_widget"):
                mc._pos_form_widget.setEnabled(False)
            if hasattr(mc, "_result_bar"):
                mc._result_bar.setVisible(False)
            if hasattr(mc, "clear_kv_dose_prep"):
                mc.clear_kv_dose_prep(save=False)
            else:
                mc.kv_dose_prep_dir = ""
                mc.use_kv_dose_prep = False
        except Exception as exc:
            log.debug("Study: MC reset error: %s", exc)

    dvh = getattr(app, "dvh_panel", None)
    if dvh is not None:
        try:
            for w, method, val in (
                (dvh.dose_axis_combo, "setCurrentIndex", 0),
                (dvh.vol_axis_combo, "setCurrentIndex", 0),
                (dvh.dvh_type_combo, "setCurrentIndex", 0),
                (getattr(dvh, "show_unc_cb", None), "setChecked", True),
                (getattr(dvh, "_prf_spin", None), "setValue", 180.0),
                (getattr(dvh, "_pulse_us_spin", None), "setValue", 3.2),
                (getattr(dvh, "_n_pulses_spin", None), "setValue", 1),
                (getattr(dvh, "_uhdr_spin", None), "setValue", 40.0),
                (getattr(dvh, "_right_tabs", None), "setCurrentIndex", 0),
            ):
                if w is not None:
                    w.blockSignals(True)
                    _set(w, method, val)
                    w.blockSignals(False)
            dvh._dvhs.clear()
            dvh._drvhs.clear()
            dvh._plot_data.clear()
            dvh._drvh_plot_data.clear()
            dvh._mask_cache.clear()
            dvh._dvh_cache_key = None
            dvh._highlighted_struct = None
            if hasattr(dvh, "_drvh_status_lbl"):
                dvh._drvh_status_lbl.setText("")
        except Exception as exc:
            log.debug("Study: DVH reset error: %s", exc)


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
    has_valid_ct = bool(ct_path and Path(ct_path).exists())
    _reset_session_before_load(app, has_valid_ct=has_valid_ct)
    app._current_study_path = str(path.resolve())

    if has_valid_ct:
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

    unc_p = files.get("rtdose_uncertainty")
    if unc_p and getattr(ct, "_dose_raw", None) is not None and getattr(ct, "_dose_unc_raw", None) is None:
        if Path(unc_p).exists():
            from panels.uncertainty import apply_explicit_uncertainty_path

            _step("RT Dose Uncertainty", lambda u=unc_p: apply_explicit_uncertainty_path(ct, u), problems)
        else:
            missing.append(f"RT Dose Uncertainty: {unc_p}")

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

    dvh_panel = getattr(app, "dvh_panel", None)
    dvh_data = data.get("dvh", {})
    _step(
        "DVH pulse timing",
        lambda: _apply_dvh_pulse_state(dvh_panel, dvh_data),
        problems,
    )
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
        lambda: _apply_mc_state(getattr(app, "mc_panel", None), data.get("mc", {}), path),
        problems,
    )
    _step(
        "DVH sync",
        lambda: ct._sync_dvh_panel(force=True) if hasattr(ct, "_sync_dvh_panel") else None,
        problems,
    )
    _step(
        "DVH",
        lambda: _apply_dvh_state(dvh_panel, dvh_data),
        problems,
    )
    _step(
        "extensions",
        lambda: _apply_extensions_state(app, data.get("extensions", {}), path),
        problems,
    )

    title = data.get("title") or path.stem
    try:
        getattr(ct, "_render", ct.render_window.Render)()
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
    if cc is None:
        return
    if d:
        ptv = d.get("ptv") or d.get("roi")
        if ptv:
            ct = getattr(cc.app, "ct_panel", None)
            if ct is not None and hasattr(ct, "ptv_combo"):
                _set(ct.ptv_combo, "setCurrentText", ptv)
        for w, method, val in (
            (cc.margin_spin, "setValue", d.get("margin")),
            (cc.simplify_combo, "setCurrentText", d.get("simplify")),
            (cc.tol_spin, "setValue", d.get("tolerance")),
            (cc.hull_cb, "setChecked", d.get("hull")),
            (cc.push_cax_cb, "setChecked", d.get("push_cax")),
        ):
            if val is not None:
                w.blockSignals(True)
                _set(w, method, val)
                w.blockSignals(False)
        if hasattr(cc, "_on_simplify_changed"):
            cc._on_simplify_changed(cc.simplify_combo.currentText())
    if hasattr(cc, "sync_from_ct"):
        cc.sync_from_ct()
    if d and d.get("extracted") is False:
        cc.bev_points = []
        cc.preview.clear()
        cc.summary_label.setText("")
        cc.btn_export.setEnabled(False)
        cc.btn_to_mc.setEnabled(False)


def _is_temp_aperture_path(path_str: str | Path) -> bool:
    """Return True if ``path_str`` resides under the OS temporary directory."""
    raw = str(path_str)
    if raw.startswith("/tmp/") or raw.startswith("/private/tmp/"):
        return True
    try:
        resolved = Path(raw).resolve()
    except OSError:
        return False
    for tmp_root in {Path(tempfile.gettempdir()), Path("/tmp")}:
        try:
            if resolved.is_relative_to(tmp_root.resolve()):
                return True
        except Exception:
            continue
    return False


def _call_mc_setter(mc, method_name: str, value) -> bool:
    """Invoke ``mc.<method_name>(value, save=False)`` if available, falling back to 1-arg."""
    fn = getattr(mc, method_name, None)
    if not callable(fn):
        return False
    try:
        fn(value, save=False)
    except TypeError:
        fn(value)
    return True


def _apply_mc_state(mc, d: dict, study_path: Path | None = None) -> None:
    if mc is None:
        return
    if not d:
        if hasattr(mc, "_update_labels"):
            mc._update_labels()
        if hasattr(mc, "_refresh_run_state"):
            mc._refresh_run_state()
        return
    try:
        # Restore output_dir first so _update_labels() always sees a valid string path.
        if "output_dir" in d or getattr(mc, "output_dir", None) is None:
            out_dir = d.get("output_dir") or ""
            if not _call_mc_setter(mc, "set_output_dir", out_dir):
                default_out = str(getattr(mc, "_DEFAULT_OUTPUT_DIR", ""))
                mc.output_dir = str(out_dir) if out_dir else default_out

        mode = d.get("beam_source", "param")
        if mode == "phsp" and hasattr(mc, "_rb_phsp_mode"):
            mc._rb_phsp_mode.setChecked(True)
        elif hasattr(mc, "_rb_param_mode"):
            mc._rb_param_mode.setChecked(True)
        mc.beam_source_mode = "phsp" if mode == "phsp" else "param"
        if hasattr(mc, "_apply_beam_source_visibility"):
            mc._apply_beam_source_visibility()

        if "parameter_file" in d:
            pf = d.get("parameter_file")
            if pf:
                if not _call_mc_setter(mc, "set_parameter_file", pf):
                    mc.parameter_file = pf
                    if hasattr(mc, "_lbl_param"):
                        mc._lbl_param.setText(Path(pf).name)
            else:
                mc.parameter_file = None

        if "template_file" in d and d.get("template_file"):
            tf = d["template_file"]
            if not _call_mc_setter(mc, "set_template_file", tf):
                mc.template_file = tf
                if hasattr(mc, "_lbl_template"):
                    mc._lbl_template.setText(Path(tf).name)

        if "phsp_file" in d:
            phsp = d.get("phsp_file")
            if phsp:
                if not _call_mc_setter(mc, "set_phsp_file", phsp):
                    mc.phsp_file = phsp
                    if hasattr(mc, "_lbl_phsp"):
                        mc._lbl_phsp.setText(Path(phsp).name)
            else:
                mc.phsp_file = None

        if "override_histories" in d and d["override_histories"] is not None:
            ov_hist = bool(d["override_histories"])
            mc.override_histories = ov_hist
            if hasattr(mc, "_override_hist_cb"):
                mc._override_hist_cb.blockSignals(True)
                mc._override_hist_cb.setChecked(ov_hist)
                mc._override_hist_cb.blockSignals(False)

        if d.get("histories") is not None:
            if not _call_mc_setter(mc, "set_num_histories", int(d["histories"])):
                mc.num_histories = int(d["histories"])

        if "num_threads" in d:
            thr = d.get("num_threads")
            thr_val = None if thr is None else int(thr)
            if not _call_mc_setter(mc, "set_num_threads", thr_val):
                mc.num_threads = thr_val
                if hasattr(mc, "_sync_threads_ui"):
                    mc._sync_threads_ui()

        if "auto_load_dose" in d and d["auto_load_dose"] is not None:
            ald = bool(d["auto_load_dose"])
            if not _call_mc_setter(mc, "set_auto_load_dose", ald):
                mc.auto_load_dose = ald
                for cb_attr in ("_auto_load_dose_cb", "_cb_auto_load_dose", "auto_load_dose_cb"):
                    cb = getattr(mc, cb_attr, None)
                    if cb is not None and hasattr(cb, "setChecked"):
                        cb.blockSignals(True)
                        cb.setChecked(ald)
                        cb.blockSignals(False)

        if "trans_x" in d and d["trans_x"] is not None:
            tx = float(d["trans_x"])
            mc.trans_x = tx
            if hasattr(mc, "_trans_x_spin"):
                mc._trans_x_spin.blockSignals(True)
                mc._trans_x_spin.setValue(tx)
                mc._trans_x_spin.blockSignals(False)

        if "trans_y" in d and d["trans_y"] is not None:
            ty = float(d["trans_y"])
            mc.trans_y = ty
            if hasattr(mc, "_trans_y_spin"):
                mc._trans_y_spin.blockSignals(True)
                mc._trans_y_spin.setValue(ty)
                mc._trans_y_spin.blockSignals(False)

        if "apply_position" in d and d["apply_position"] is not None:
            ap_pos = bool(d["apply_position"])
            mc.apply_position = ap_pos
            if hasattr(mc, "_apply_pos_cb"):
                mc._apply_pos_cb.blockSignals(True)
                mc._apply_pos_cb.setChecked(ap_pos)
                mc._apply_pos_cb.blockSignals(False)
            if hasattr(mc, "_pos_form_widget"):
                mc._pos_form_widget.setEnabled(ap_pos)
        if hasattr(mc, "_refresh_position_state"):
            mc._refresh_position_state()

        # Restore custom / library aperture (preferring sidecar next to study YAML)
        ap_resolved: str | None = None
        sidecar_rel = d.get("aperture_sidecar")
        if study_path is not None and sidecar_rel:
            sc_path = Path(study_path).parent / str(sidecar_rel)
            if sc_path.is_file():
                ap_resolved = str(sc_path)
        if ap_resolved is None and d.get("aperture_file"):
            orig_ap = Path(str(d["aperture_file"]))
            if orig_ap.is_file():
                ap_resolved = str(orig_ap)
            elif study_path is not None:
                fallback_sc = Path(study_path).parent / f"{Path(study_path).stem}_aperture.ap"
                if fallback_sc.is_file():
                    ap_resolved = str(fallback_sc)

        if ap_resolved is not None:
            if hasattr(mc, "set_aperture_file"):
                try:
                    mc.set_aperture_file(ap_resolved, silent=True, save=False)
                except TypeError:
                    mc.set_aperture_file(ap_resolved, silent=True)
            else:
                mc.aperture_file = ap_resolved
            if "aperture_sent" in d:
                mc.aperture_sent = bool(d["aperture_sent"])
        elif "aperture_file" in d or "aperture_sent" in d:
            if d.get("aperture_file") is None and not sidecar_rel:
                mc.aperture_file = None
                if hasattr(mc, "aperture_radius_cm"):
                    mc.aperture_radius_cm = None
            if "aperture_sent" in d:
                mc.aperture_sent = bool(d["aperture_sent"])

        last_dose = d.get("last_dose_output")
        if last_dose and Path(str(last_dose)).is_file() and hasattr(mc, "_update_last_dose_banner"):
            mc._update_last_dose_banner(str(last_dose))

        kv_dir = str(d.get("kv_dose_prep_dir") or "").strip()
        use_kv = bool(d.get("use_kv_dose_prep", False))
        if kv_dir and Path(kv_dir).is_dir() and (Path(kv_dir) / "ct_hu_body_masked.nii.gz").is_file():
            if hasattr(mc, "set_kv_dose_prep"):
                mc.set_kv_dose_prep(kv_dir, enable=use_kv, save=False)
            else:
                mc.kv_dose_prep_dir = kv_dir
                mc.use_kv_dose_prep = use_kv
        elif hasattr(mc, "clear_kv_dose_prep"):
            mc.clear_kv_dose_prep(save=False)
        else:
            mc.kv_dose_prep_dir = ""
            mc.use_kv_dose_prep = False

        if hasattr(mc, "_update_labels"):
            mc._update_labels()
        if hasattr(mc, "_refresh_run_state"):
            mc._refresh_run_state()
    except Exception as exc:
        log.warning("Study: MC state restore error: %s", exc)


def _apply_dvh_pulse_state(dvh, d: dict) -> None:
    if dvh is None or not d:
        return
    try:
        for attr, key in (
            ("_prf_spin", "prf_hz"),
            ("_pulse_us_spin", "pulse_us"),
            ("_n_pulses_spin", "n_pulses"),
            ("_uhdr_spin", "uhdr_threshold"),
        ):
            w = getattr(dvh, attr, None)
            if w is not None and d.get(key) is not None:
                w.blockSignals(True)
                _set(w, "setValue", d[key])
                w.blockSignals(False)
    except Exception as exc:
        log.debug("Study: DVH pulse timing restore error: %s", exc)


def _apply_dvh_state(dvh, d: dict) -> None:
    if dvh is None:
        return
    try:
        if d:
            _set(dvh.dose_axis_combo, "setCurrentIndex", d.get("dose_axis"))
            _set(dvh.vol_axis_combo, "setCurrentIndex", d.get("vol_axis"))
            _set(dvh.dvh_type_combo, "setCurrentIndex", d.get("dvh_type"))
            if hasattr(dvh, "show_unc_cb") and d.get("show_uncertainty") is not None:
                _set(dvh.show_unc_cb, "setChecked", bool(d["show_uncertainty"]))
            vis = d.get("visibility", {})
            for i in range(dvh.struct_list.count()):
                item = dvh.struct_list.item(i)
                name = item.text()
                if name in vis:
                    item.setCheckState(Qt.Checked if vis[name] else Qt.Unchecked)
        if hasattr(dvh, "_maybe_auto_compute_drvh"):
            dvh._maybe_auto_compute_drvh()
        if d and d.get("active_tab") is not None and hasattr(dvh, "_right_tabs"):
            _set(dvh._right_tabs, "setCurrentIndex", int(d["active_tab"]))
    except Exception as exc:
        log.warning("Study: DVH state restore error: %s", exc)


def _apply_extensions_state(app, d: dict, study_path: Path | None = None) -> None:
    if app is None:
        return
    d = d if isinstance(d, dict) else {}
    ext_map = getattr(app, "_extensions", {})
    study_dir = Path(study_path).parent if study_path is not None else None
    for ext_key, entry in ext_map.items():
        panel = entry.get("panel")
        if panel is None:
            continue
        ext_state = d.get(ext_key)
        try:
            if isinstance(ext_state, dict):
                want_mounted = bool(ext_state.get("mounted", True))
                if hasattr(app, "set_extension_mounted"):
                    app.set_extension_mounted(ext_key, want_mounted)
                if hasattr(panel, "load_state"):
                    try:
                        panel.load_state(ext_state, study_dir=study_dir)
                    except TypeError:
                        panel.load_state(ext_state)
            else:
                default_mount = bool(getattr(panel, "auto_mount", False))
                if hasattr(app, "set_extension_mounted"):
                    app.set_extension_mounted(ext_key, default_mount)
                if hasattr(panel, "load_state"):
                    try:
                        panel.load_state({}, study_dir=study_dir)
                    except TypeError:
                        panel.load_state({})
            if hasattr(panel, "on_study_changed"):
                panel.on_study_changed()
        except Exception as exc:
            log.warning("Study: extension '%s' restore error: %s", ext_key, exc)


def _set(widget, method: str, value) -> None:
    """Call ``widget.method(value)`` safely, skipping ``None`` values."""
    if widget is None or value is None:
        return
    try:
        getattr(widget, method)(value)
    except Exception as exc:
        log.debug("Study: _set %s.%s(%r): %s", widget, method, value, exc)
