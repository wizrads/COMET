# FLASH TPS Project

## What this is

A PySide6 + VTK treatment-planning shell for clinical and preclinical (UHDR /
small-animal) FLASH radiotherapy with centered five-tab navigation (`Home`,
`CT`, `Collimator`, `Monte Carlo`, `DVH`), clinical Arial typography, and a
dark/light clinical theme (`Ctrl+D`). The CT tab is a 2×2 MPR + 3D viewer with a
five-section accordion sidebar; `Collimator` extracts BEV apertures over a
radiograph DRR portal, `Monte Carlo` composes and runs TOPAS simulations without
modifying user templates, and `DVH` computes cached DVHs, live reactive DRVHs,
and publication PDF exports.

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
python main.py --examples              # mount bundled example extension tabs
python main.py MousePhantomCT --vtk    # pure VTK fallback (no Qt)
```

The `flash_tps` conda env lacks PySide6; use
`~/miniconda3/bin/python main.py data/MousePhantomCT`.

## File layout

```
main.py                  Entry point — QApplication, theme init, MainWindow, optional CT preload
main_window.py           MainWindow shell — tabs, menubar, theme toggle, study actions,
                         workflow status, CenteredTabs, macOS helpers, Qt message filter
theme.py                 Dark/light clinical palette, QSS stylesheet, style_mpl(), persistence
session.py               Save / Open Study (.yaml + drawn contours .npz sidecar)
utils.py                 Pure-Python / SimpleITK array readers (read_dicom_arrays,
                         read_nifti_arrays), canonical LPS orientation helpers, save_nifti,
                         save_dicom, dose_grid_coverage, resample_mask_to_dose, VTK helpers
panels/
  base.py                BasePanel — _build(), self.workspace, lifecycle hooks,
                         _collapsible_section, _make_sidebar_splitter, NoScrollSpinBox
  workspace.py           WorkspaceAPI — plain NumPy / Python study access + import_structures()
  auto_seg_engine.py     CPU-first preclinical mouse 3D auto-segmentation & postprocessing engine
  home.py                HomePanel — workflow stepper, workspace status, recents, actions
  ct_viewer.py           Shim re-exporting panels/ct/panel.py
  contouring.py          Pure-NumPy brush, polygon rasterization, slice interpolation, export
  figures.py             format_dose_stat, format_volume_cc, Matplotlib theme + PDF export
  profile_window.py      Interactive 1D dose / dose-rate / HU line profile window
  ct/                    CTViewerPanel, split into mixins (each <= 1000 lines):
    panel.py               CTViewerPanel — state, sidebar, VTK layout, _batch_render / _render
    loading.py             Data section: CT / RTSTRUCT / NIfTI seg / RTDose loaders, export
    views.py               View section: MPR, 3D, presets, crosshairs; Flip
    interaction.py         Mouse / key handling, line profile tool
    structures.py          Structures section; PTV selector; Trim Contours
    contouring.py          Interactive contouring UI + VTK stroke preview
    dose.py                Dose section: wash, UHDR dose-rate wash, cached isodose pipelines, 3D dose
    normalization.py       Dose normalization (Click ROI, Centroid ROI, Structure DVH stat)
    film.py                RCF Film Overlay
    background.py          run_off_ui (QThreadPool + local QEventLoop) + @busy guard
  collimator.py          CollimatorPanel — BEV aperture + cached DRR + .ap export / MC handoff
  monte_carlo.py         MonteCarloPanel — read-only template TOPAS runner + Qt preview + console
  dvh.py                 DVHPanel — cached DVH & DRVH plots, metrics tables, CSV / PDF export
  ai.py                  AIPanel — placeholder (not mounted in _TAB_ORDER)
extensions/              Auto-discovered contributor extension tabs (see extensions/README.md)
  auto_segmentation.py      Preclinical mouse CPU auto-segmentation tab (auto_mount = True)
  example_flash_biology.py  Bundled LQ BED / EQD2 + FMF radiobiology example (View > Extensions)
to_refactor/             Legacy wxPython source reference
archive/                 Old gui.py and pure-VTK fallback implementations
```

Core panels register in `MainWindow._build_ui()`. Contributor panels can simply
be dropped into `extensions/` as a `.py` file subclassing `BasePanel` (using
`self.workspace` from `panels/workspace.py`); `auto_mount = True` mounts as a
tab automatically, while `auto_mount = False` adds a toggle under `View` >
`Extensions` (or `--examples`). See `extensions/README.md` for a 30-line starter
template.

## Tab order

Centered tab bar above the content frame with a top-right `Light` / `Dark`
theme toggle (`Ctrl+D`). `Ctrl+1`…`Ctrl+5` jump to the corresponding tab via
`MainWindow.navigate_to(key)`.

| Key   | Tab label   | Menu label  | Panel           |
| ----- | ----------- | ----------- | --------------- |
| home  | Home        | Home        | HomePanel       |
| ct    | CT          | CT          | CTViewerPanel   |
| cc    | Collimator  | Collimator  | CollimatorPanel |
| mc    | Monte Carlo | Monte Carlo | MonteCarloPanel |
| dvh   | DVH         | DVH         | DVHPanel        |

## Home panel layout

Centered container (`max-width: 940 px`) stacked top-to-bottom:

- Title: **FLASH TPS** + subtitle *For research use only*
- **Workflow stepper**: 6 compact chips (`Load CT` → `Structures & PTV` → `Collimator (BEV)` → `Monte Carlo` → `Normalize Dose` → `DVH Evaluation`)
- **Workspace Status** group: 4 rows — CT Volume, Structures, Target (PTV), RT Dose
- **Recent Files** group: 3 columns — CT Volumes, RT Dose, Structure Sets
  (categories `ct`, `dose`, `rtstruct` in `RecentFilesManager(max_items=10)`)
- **Action row**: `Save Study` · `Open Study…` · `Load CT…` · `Load RT Dose…` · `Load Structure Set…`

Status labels, workflow badges, and recent-file buttons refresh via
`HomePanel.refresh_status()`. While `ct_panel.busy` is active, load/study
actions in the Home panel, CT sidebar, and `File` menu are disabled and window
close is deferred.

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

- **Data**: Load CT / Structure Set / Segmentation / RT Dose
- **View**: Window/Level (HU), 3D Surface Threshold (HU) + Opacity, Toggle Rulers (mm)
- **Structures**: structure list, Target (PTV) selector, opacity, fill, interactive contouring
- **Dose**: Color Wash / Isodose Lines / Dose Rate (Wash & Isodose) + opacity, **Dose Normalization** (below)
- **More**: independent collapsibles — RCF Film Overlay (see below), Trim
  Contours, Orientation, Export (`Export CT (NIfTI)…` / `Export CT (DICOM)…`)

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

## Collimator panel — BEV portal & TOPAS `.ap` export

Projects the CT tab's selected `Target (PTV)` onto the anterior BEV plane
`(LPS-X, LPS-Z)` centered on `CAX (0, 0)` at the PTV centroid, preserving
multi-loop target contours (`cross_section_loops_from_mask`), optional radial
margin, convex hull, and pure-NumPy 2D polygon simplification (`RDP` or
`Visvalingam-Whyatt`). `BEVPreview` renders a clinical collimator portal with
exterior `QPainterPath` block shading, log-attenuation + bone-emphasized cached
DRR radiograph, verified `R/L/S/I` edge labels, exterior millimeter frame
rulers, scale bar, and mouse-wheel zoom / drag pan / double-click reset, then
exports `.ap` or hands off aperture + `Patient/TransX,Y` CAX shift directly to
Monte Carlo.

## Monte Carlo panel — read-only template composition

The MC sidebar treats user templates and parameter files as **read-only**:
every simulation or preview composes a fresh file (`<stem>_run_<ts>.txt` or
`<stem>_preview.txt`) next to the template so relative TOPAS `includeFile`
paths resolve identically without mutating the source file.

| Mode | Sidebar widgets | Source read by `_compose_topas_text()` |
| --- | --- | --- |
| Self-contained parameter file (`param`) | `_btn_param`, `_lbl_param`, `_btn_edit_param` | `self.parameter_file` |
| Template + phase space source (`phsp`) | `_btn_template`/`_lbl_template`, `_btn_phsp`/`_lbl_phsp`, `_cb_histories`/`_lbl_histories` | `self.template_file` (default `data/topas_templates/phsp_template_default.txt`) |

State (`beam_source_mode`, `phsp_file`, `template_file`, `num_histories`,
`apply_position`, `trans_x`, `trans_y`) is persisted in
`~/.ct_viewer/mc_config.json`. Histories presets in `_cb_histories`:
`Default (1e6)`, `Quick (100)`, `Fast (1e5)`, `Fine (1e7)`, and `Custom…`
(`QInputDialog.getInt`, reverting combo via `blockSignals` on cancel).

In `phsp` mode, `_compose_topas_text()` substitutes `# PHASESPACE_FILE_PLACEHOLDER`
(with `PhaseSpaceFileName` stripped of `.phsp` per TOPAS convention) and
`# HISTORIES_PLACEHOLDER` (falling back to `_set_topas` if placeholders are
absent), injects any loaded `.ap` file into `TsAperture` components, optionally
overrides `Ge/Patient/TransX,Y` (`0.001 cm` UI resolution), and sets
`s:Ge/Patient/DicomDirectory` (auto-exporting canonical LPS DICOM when the CT
was flipped/rotated or loaded from NIfTI, while preserving template
`Ge/Patient/RotX,Y,Z` beamline rotations).

`_btn_preview` ("Preview Geometry (Qt)") writes `<stem>_preview.txt` with
`Ts/UseQt = "True"`, `Ts/PauseBeforeQuit = "True"`, OpenGL viewer defaults, and
20 histories, launching TOPAS in `self.preview_process`.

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
It appears as the **Coverage** column in both metrics tables and in the CT
panel's normalization label when the anchor is a `Structure DVH stat`. Below
`utils.DOSE_COVERAGE_WARN_THRESHOLD` it is flagged amber, never refused.
Covered by `tests/test_dose_coverage.py`.

`utils.resample_mask_to_dose()` does the mask→dose-grid reslice and returns
the coverage alongside it, so all three call sites (both DVH paths and
`_compute_dvh_stat`) share one implementation.

UI: matplotlib `FigureCanvasQTAgg` + streamlined Light/Dark-tinted
`NavigationToolbar2QT` (`Home`, `Back`, `Forward`, `Pan`, `Zoom`, `Save`),
structure-list sidebar with color-swatch checkboxes, DVH and live-reactive UHDR
DRVH tabs (`T_total = (N_p - 1)/PRF + tau`, `103.5%` ceiling so `100%` plateaus
never clip, hairline crosshair hover readout, scroll-wheel zoom / double-click
reset, and clickable table-row curve highlighting), CSV export, and white-canvas
publication PDF export (`panels/figures.py`). Resampled masks are cached per
structure/dose grid so checkbox, axis, highlight, and theme switches do zero VTK
reslices. `adaptive_dose_floor()` (`TPS-003`) keeps the `0.01 Gy` noise floor for
clinical (`>= 1 Gy`) plans while scaling to `0.1%` of `max_dose` for raw
sub-cGy Monte Carlo runs, and `format_dose_stat()` / `format_volume_cc()`
(`TPS-004`) preserve significant digits for sub-cGy doses and sub-0.1 cm³
small-animal structures.

## Dependencies

- `vtk` (tested with VTK 9+)
- `PySide6`
- `numpy`, `pydicom`, `rt-utils`
- `dicompyler-core`, `matplotlib` — DVH panel
- `utils.py` — `read_dicom_to_vtk` (SimpleITK-backed DICOM loader returning
  vtkImageData + canonical LPS F/G/N), `extract_orientation` (NIfTI only),
  `get_mpr_params`, `edge_labels`, `update_rulers`, `save_nifti`,
  `save_dicom`, `RecentFilesManager`, `make_lut`, `dot`, `make_ruler_axis`
