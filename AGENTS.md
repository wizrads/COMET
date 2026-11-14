# FLASH TPS Project

## What this is

A PySide6 + VTK treatment-planning shell with a centered six-tab navigation
(Home, CT, CC, MC, DVH, AI). The CT tab is a 2×2 MPR + 3D viewer with an
interactive sidebar; the other tabs are placeholders or partial ports
pending integration.

A minimal pure-VTK fallback (`archive/vtk_ct_view.py`) is invoked via the
`--vtk` flag and bypasses Qt entirely.

## Install

Pick one:

```bash
# pip / venv
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# conda
conda env create -f environment.yml
conda activate flash-tps
```

Python 3.10–3.12 supported. On macOS, PySide6 ships its own Qt — no Homebrew Qt needed.

## Test data

`MousePhantomCT/` — 222 DICOM slices, 512×512, spacing 0.129×0.129×0.600 mm, HU range [-1000, 866].

## Run

```bash
python main.py MousePhantomCT          # DICOM folder
python main.py scan.nii.gz             # NIfTI file
python main.py MousePhantomCT --vtk    # pure VTK fallback (no Qt)
```

The `flash_tps` conda env lacks PySide6; use
`~/miniconda3/bin/python main.py data/MousePhantomCT`.

## File layout

```
main.py                  Entry point — QApplication, MainWindow, optional CT preload
main_window.py           MainWindow shell — tabs, menubar, recents, navigate_to,
                         CenteredTabs, macOS helpers, Qt message filter
utils.py                 Orientation helpers, save_nifti, save_dicom,
                         RecentFilesManager, small VTK helpers (make_lut, dot,
                         make_ruler_axis)
panels/
  base.py                BasePanel — _build(), _collapsible_section, _separator,
                         _make_slider, _labeled_slider
  home.py                HomePanel — FLASH TPS landing page
  ct_viewer.py           Shim re-exporting panels/ct/panel.py
  ct/                    CTViewerPanel, split into mixins by job:
    panel.py               CTViewerPanel — state, sidebar, VTK layout
    loading.py             Data section: CT / RTSTRUCT / NIfTI seg / RTDose loaders, export
    views.py               View section: MPR, 3D, presets, crosshairs; Flip
    interaction.py         Mouse / key handling
    structures.py          Structures section; Trim Contours
    contouring.py          Interactive contouring
    dose.py                Dose section: wash, isodose
    normalization.py       Dose normalization
    film.py                RCF Film Overlay
    background.py          run_off_ui + busy strip for off-thread reads
  collimator.py          CollimatorPanel — placeholder
  monte_carlo.py         MonteCarloPanel — TOPAS run controller + console
  dvh.py                 DVHPanel — DVHs via dicompyler-core +
                         matplotlib plot + per-structure metrics table
  ai.py                  AIPanel — placeholder
to_refactor/             Legacy wxPython source for the panels still to port
archive/                 Old gui.py and pure-VTK reference implementations
```

Panels register themselves at startup in `MainWindow._build_ui()`. To add a
panel, subclass `BasePanel`, give it a `title`, implement `_build()`, then
import it in `panels/__init__.py` and add it to `MainWindow._TAB_ORDER` /
`_NAV_LABELS`.

## Tab order

Centered native tab bar above the content frame. `Ctrl+1`…`Ctrl+6` jump to
the corresponding tab via `MainWindow.navigate_to(key)`.

| Key   | Title         | Panel              |
| ----- | ------------- | ------------------ |
| home  | Home          | HomePanel          |
| ct    | CT            | CTViewerPanel      |
| cc    | CC            | CollimatorPanel    |
| mc    | MC            | MonteCarloPanel    |
| dvh   | DVH           | DVHPanel           |
| ai    | AI            | AIPanel            |

## Home panel layout

Stacked top-to-bottom:

- Title: **FLASH TPS** (centered, 28pt bold)
- **Workspace Status** group: 3 rows — CT Volume, Dose, Structures
- **Recent Files** group (takes vertical stretch): 3 columns — CT Data, Dose
  Files, RT Structs. Categories `ct`, `dose`, `rtstruct` in
  `RecentFilesManager`. Up to **10** entries per column
  (`RecentFilesManager(max_items=10)` in [main_window.py](main_window.py)).
- **Action row**: Load Recent Session · Load CT… · Load Dose… · Load RTSTRUCT…

Tab navigation (`Ctrl+1`…`Ctrl+6`) replaces the old "Open <tab>" quick-action
buttons. Status labels and recent-file buttons refresh via
`HomePanel.refresh_status()`. CT/RT/dose loaders call this after every state
change so the home page stays in sync.

## CT viewer layout

| Panel | Viewport (normalized) |
| --- | --- |
| Axial (top-left) | (0.0, 0.5, 0.5, 1.0) |
| Coronal (top-right) | (0.5, 0.5, 1.0, 1.0) |
| Sagittal (bottom-left) | (0.0, 0.0, 0.5, 0.5) |
| 3D Volume (bottom-right) | (0.5, 0.0, 1.0, 0.5) |

Sidebar is on the right, scrollable (`QScrollArea`).

## Key bindings

| Key | Action |
| --- | --- |
| `1` | Soft Tissue (WL=40, WW=400) |
| `2` | Lung (WL=-600, WW=1500) |
| `3` | Bone (WL=400, WW=1800) |
| `4` | Brain (WL=40, WW=80) |
| `r` | Reset windowing to scalar range |
| `t` | Toggle rulers |
| `s` | Save NIfTI (reoriented_scan.nii.gz) |
| `d` | Save DICOM (dicom_export/) |
| `q` / `Esc` | Quit |

## Mouse

- **2D panels**: scroll = change slice, left-drag = pan, right-drag = zoom
- **3D panel**: scroll = zoom, left-drag = rotate, right-drag = zoom

## CT sidebar sections

Five accordion sections (one open at a time); loading something opens its
section.

- **Data**: Load CT / RTStruct / NIfTI Seg / RTDose
- **View**: Window/Level, 3D Surface ISO + opacity, rulers
- **Structures**: structure list, opacity, fill, contouring
- **Dose**: dose overlay + opacity, isodose, **Dose Normalization** (below)
- **More**: independent collapsibles — RCF Film Overlay (see below), Trim
  Contours, Flip, Export (Save NIfTI / DICOM)

Window presets and zoom are in the viewer toolbar; slice sliders are on each
MPR view.

CT, RTSTRUCT, NIfTI seg and RTDose reads run off the UI thread
(`run_off_ui`, `panels/ct/background.py`) with a busy strip above the
sidebar; NIfTI CT loads synchronously.

### Dose Normalization (Reference Point)

Three-mode anchor combo at the bottom of the Dose section:

1. **Click point (ROI mean)** — toggle `Set Ref Point`, click an MPR
   view, mean dose in a sphere of `Radius (mm)` (default 2.0) becomes
   the anchor.
2. **Structure centroid (ROI mean)** — pick a structure; the same
   spherical ROI is centered on the structure's centroid.
3. **Structure DVH stat** — pick a structure + DVH statistic
   (D5…D99 or Mean); the structure mask is resampled onto the dose
   grid (nearest-neighbour `vtkImageReslice`) and the chosen percentile
   becomes the anchor.

The `Target = N % of Rx` spinner sets the desired dose at the anchor
(e.g. `D95 = 95 % of Rx` → set Target to 95 %, DVH stat to D95). The
scale factor `prescription_dose × target_pct/100 / anchor_value` is
folded into `_rebuild_dose_vtk()` so all downstream wash + isodose
display the normalized dose. A translucent yellow sphere marker
(radius = ROI radius) is rendered in all four viewports for click +
centroid modes, and at the structure centroid as a visual cue for
DVH-stat mode. `_dose_raw` is never modified — only the displayable
`dose_image` carries the scale.

### RCF Film Overlay

A scanned radiochromic film is loaded as a `vtkImageActor` into the **Coronal**
renderer only and registered by hand — there is no automatic registration and
no dose calibration, so this is a *relative* visual comparison; film colours
are never converted to Gy.

Registration is a pixel size (mm/px), in-plane offsets, a rotation and
flips, applied in `_apply_rcf_overlay_transform()`. The film is pinned to one
coronal slice (`rcf_film_coronal_index`) plus the direction cosines that were
active when it was set; `_update_rcf_visibility()` hides it whenever the view
leaves that slice or the CT orientation changes, so a flip/rotate can never
leave a stale film sitting over unrelated anatomy.

The actor sits at `RCF_DEPTH_OFFSET_MM` (+Z, sub-voxel) rather than z=0, so it
composites above the other 2D props, which are all coplanar at z=0 and ordered
only by `AddActor` order. (Those four still are — the general fix is a z-stack
for all 2D props, not done.) `UseBoundsOff()` keeps it out of `ResetCamera`.

Registration state persists through Save/Open Study (`session.py`,
`files["rcf_image"]` + the `rcf` block). Restore loads the film **after**
`_apply_ct_state`, so it pins itself to the restored slice and orientation —
stamping cosines from a pre-restore view would make `_rcf_orientation_matches()`
vacuously true and defeat the guard above.

## Structure mask coordinates

Structures reach `self.structures[name]["vtk_mask"]` from two sources, and
both must end up on the CT's canonical LPS grid:

- **NIfTI seg** — `read_nifti_to_vtk`/sitk already canonicalizes, so the array
  is used directly.
- **RTSTRUCT** — `rt_utils` rasterizes in *raw* DICOM index order, while the
  CT went through `sitk.DICOMOrient(..., "LPS")` on load. `utils.rtutils_mask_to_canonical()`
  runs the mask through that same call so the two agree by construction.
  Skipping it mirrors structures for HFP/FFS/FFP (silently — it looks
  plausible on a symmetric subject). A mask whose grid still does not match
  the CT is reported by name rather than drawn. Covered by
  `tests/test_rtstruct_orientation.py`.

Optional NIfTI label names/colors come from a `<stem>.labels.csv` sidecar
(`LabelValue`, `Name`, `Color_R/G/B`; 0-255 or 0-1 colour scale).

## CTViewerPanel architecture

See the file layout; method names below live in the matching `panels/ct/` module.

- `_build()` — builds sidebar + VTK widget; initializes state attributes
- `_load_path(path)` — auto-detects DICOM / NIfTI; sets up MPR views, 3D
  volume, 3D surface, crosshairs, slice sliders
- `_setup_mpr(...)` — builds `vtkImageReslice → vtkImageMapToColors → vtkImageActor`
  per 2D view; stores state in `self.views` dict
- `_update_mpr_orientations()` — recomputes direction cosines, output
  spacing, origin clamping, slider ranges, ResetCamera for all 3 MPR views
  after flip/rotate
- `_setup_3d(...)` — builds `vtkSmartVolumeMapper` with composite blend +
  HU transfer functions
- `_setup_3d_surface()` — builds `vtkFlyingEdges3D` (fallback
  `vtkMarchingCubes`) isosurface actor in the 3D renderer
- `_step_slice(...)` — moves `SetResliceAxesOrigin` along slice axis by one
  voxel, clamped to bounds; syncs sidebar slider and crosshairs
- `_apply_preset(level, window)` — applies `SetLevel/SetWindow` to all three
  reslicers; syncs W/L sliders
- `_init_crosshairs()` / `_update_crosshairs()` — H+V `vtkLineSource` actors
  per MPR renderer
- `_on_load_rtstruct_path` / `_on_load_nifti_seg_path` / `_on_load_rtdose_path`
  / `_on_load_rcf_image_path` — public path-based loaders the home panel,
  recents-replay and study restore can call without re-prompting

### Public surface (consumed by other panels)

- `image`, `dose_image`, `structures`, `_max_dose`, `dicom_series_path`
- `_load_path(path)`, `_on_load_rtstruct_path(path)`,
  `_on_load_nifti_seg_path(path)`, `_on_load_rtdose_path(path)`,
  `_on_load_rcf_image_path(path)`
- `_on_load_rtdose()` — opens file dialog (used by HomePanel "Load Dose…")
- `cleanup()` — disables slice planes, finalizes VTK widget

## Monte Carlo panel — beam source modes

The MC sidebar has a top-level **Beam Source** radio toggle:

| Mode | Sidebar widgets | Run target |
| --- | --- | --- |
| Parameter File (default) | `_btn_param`, `_lbl_param`, `_btn_edit_param` | `self.parameter_file` (unchanged) |
| Phase Space File | `_btn_phsp`/`_lbl_phsp`, `_cb_histories`/`_lbl_histories`, `_btn_template`/`_lbl_template` | rendered temp file `<template_stem>_phasespace_run.txt` next to the template |

Both mode containers (`_param_mode_widget`, `_phsp_mode_widget`) are siblings;
`_on_beam_source_changed` toggles their visibility. State (`beam_source_mode`,
`phsp_file`, `template_file`, `num_histories`) is persisted in
`~/.ct_viewer/mc_config.json`.

Histories presets in `_cb_histories`: Default 1e6, Quick 100, Fine 1e7,
Custom… (opens `QInputDialog.getInt`, reverts combo on cancel via
`blockSignals`).

### Phase space template rendering

`_render_phsp_template()` reads the template, line-substitutes:

- `# PHASESPACE_FILE_PLACEHOLDER` → 4-line block:
  `s:So/PhaseSpaceSource/Component/Type` + `PhaseSpaceFileName` (absolute
  path **without** `.phsp` extension per TOPAS convention) + uncertainty
  scoring flag.
- `# HISTORIES_PLACEHOLDER` → `i:So/PhaseSpaceSource/NumberOfHistoriesInRun = N`.

Both placeholders are required. The temp file is written next to the
template so TOPAS resolves relative includes (HU LUT, apertures) the way
the template expects. It is deleted in `_on_sim_finished` (and on early
failure paths in `_on_run_mc`).

### Active-param routing for shared editors

`_active_param_path()` returns the template in phsp mode, the parameter
file otherwise. `_inject_aperture`, `_relative_to_param`, `_apply_aperture`,
and `_ensure_param_copy` route through it so aperture injection in phsp
mode persists into the **template** (and the next render picks it up).
`_update_dicom_directory` and `_update_output_filenames` accept an optional
`param_path` and operate on the run-time path passed by `_on_run_mc`.

Example template lives at
[data/topas_templates/phsp_template_default.txt](data/topas_templates/phsp_template_default.txt).

### Preview Geometry (Qt)

`_btn_preview` ("Preview Geometry (Qt)") sits directly above the Run
button and launches TOPAS's built-in Qt visualizer with ~20 histories so
users can eyeball geometry/beam/aperture before committing to a full
simulation. `_on_preview_geometry` reads the active parameter file (or
the rendered phsp run-file in PHSP mode), prepends `b:Ts/UseQt = "true"`
+ `b:Ts/PauseBeforeQuit = "true"`, replaces (or appends)
`i:Ts/NumberOfHistoriesInRun = 20`, and writes the result next to the
source as `<stem>_qt_preview.txt`. The preview is a fire-and-forget
`subprocess.Popen` stored on `self.preview_process`; the button is
disabled while `self.topas_process` is active. Re-clicking while a
preview is already running prompts to kill and relaunch.

## MPR direction cosines

```python
'Axial':    dc=(1,0,0, 0,1,0, 0,0,1), axis=2  # step Z
'Coronal':  dc=(1,0,0, 0,0,1, 0,-1,0), axis=1  # step Y
'Sagittal': dc=(0,1,0, 0,0,1, 1,0,0),  axis=0  # step X
```

## Known gotchas

- `vtkImageReslice.SetOutputSpacing(sp_r, sp_u, 1.0)` must be set explicitly
  after changing direction cosines — otherwise a flip can collapse output
  extent to zero in one dimension.
- `cam.SetViewUp(*u_img)` must be called **before** `ResetCamera()` in
  `_update_mpr_orientations()` — otherwise an antiparallel ViewUp collapses
  the parallel projection to a line.
- Crosshair actors must be hidden (`VisibilityOff`) before `ResetCamera()`
  and restored after — stale world-space line coordinates inflate
  `ComputeVisiblePropBounds()` and cause wrong camera scale.
- Clicking the VTK viewport steals Qt focus; call `vtk_widget.clearFocus()`
  + `app.activateWindow()` before opening file dialogs.
- The home page must be constructed **after** the CT panel — HomePanel's
  `refresh_status()` reads `self.app.ct_panel.image / dose_image / structures`.

## 3D transfer function (HU)

Opacity: -1000→0, -50→0.05, 40→0.15, 400→0.4, 600→0.8, 1000→1.0
Color: air=black, fat=tan, soft tissue=pink, bone=white
Gradient opacity on (surface enhancement), shading on.

## DVH panel

DVHs are computed directly from the **already-scaled** dose array that
the CT viewer displays — `_dose_raw × dose_scale_spin.value()` — so
DVH dose values are guaranteed to match the wash and isodose contours
without any separate code path that can drift out of sync.

Per structure, the panel:
1. Resamples `structure["vtk_mask"]` onto the dose grid via
   `vtkImageReslice` (nearest neighbour). Same path for both
   RTSTRUCT- and NIfTI-loaded structures.
2. Pulls scaled dose values `_dose_raw[mask] * eff_scale`.
3. Histograms onto a dense bin grid sized to the actual scaled max,
   then converts to cumulative volume %.
4. Computes statistics (volume_cc, mean, max, min, D95, D50, D5)
   directly from the masked voxel values (more accurate than from
   the binned curve).

Architecture inspired by `to_refactor/dvh_panel.py` (the wxPython
predecessor). dicompyler-core was tried for contour-based DVH first
but its raw-RTDose bin scheme combined badly with our downstream
ref-point normalization — the mask-based approach is robust to
arbitrary `eff_scale` values.

### Dose grid coverage (TPS-008)

A TOPAS scorer covers the cropped simulation CT while structures are drawn
on the full uncropped one, so step 1's resample silently discards whatever
falls outside the dose grid. `utils.dose_grid_coverage()` reports the
covered fraction (exact box test — both grids are axis-aligned in LPS).
It appears as the **Dose cov.** column in both metrics tables and in the CT
panel's normalization label when the anchor is a `Structure DVH stat`. Below
`utils.DOSE_COVERAGE_WARN_THRESHOLD` it is flagged amber, never refused.
Covered by `tests/test_dose_coverage.py`.

`utils.resample_mask_to_dose()` does the mask→dose-grid reslice and returns
the coverage alongside it, so all three call sites (both DVH paths and
`_compute_dvh_stat`) share one implementation.

UI: matplotlib `FigureCanvasQTAgg` + `NavigationToolbar2QT` (pan /
zoom / save), structure-list sidebar with checkboxes, side metrics
table, hover annotation showing `Dose / Volume` at the cursor.
Auto-refresh on `showEvent`; manual Refresh button. Sub-clinical
noise is suppressed via a 0.01 Gy threshold (mirrors the older
framework).

## Dependencies

- `vtk` (tested with VTK 9+)
- `PySide6`
- `numpy`, `pydicom`, `rt-utils`
- `dicompyler-core`, `matplotlib` — DVH panel
- `utils.py` — `read_dicom_to_vtk` (SimpleITK-backed DICOM loader returning
  vtkImageData + canonical LPS F/G/N), `extract_orientation` (NIfTI only),
  `get_mpr_params`, `edge_labels`, `update_rulers`, `save_nifti`,
  `save_dicom`, `RecentFilesManager`, `make_lut`, `dot`, `make_ruler_axis`
