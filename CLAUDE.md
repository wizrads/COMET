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
  ct_viewer.py           CTViewerPanel — VTK 2x2 MPR + 3D + RT overlays + sidebar
  collimator.py          CollimatorPanel — placeholder
  monte_carlo.py         MonteCarloPanel — TOPAS run controller + console
  dvh.py                 DVHPanel — placeholder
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

- Title: **FLASH TPS** (centered, 28pt bold)
- **Workspace Status** group: 4 rows — CT Volume, Dose, Structures, AI Model
- **Recent Files** group: 3 columns — CT Data, Dose Files, RT Structs
  (categories `ct`, `dose`, `rtstruct` in `RecentFilesManager`)
- **Quick Actions** group: 4×2 grid
  - Load Recent Session, Load CT…
  - Load Dose…, Load RTSTRUCT…
  - Open CT Viewer, Open Collimator
  - Open Monte Carlo, Open AI Panel

Status labels and recent-file buttons refresh via
`HomePanel.refresh_status()`. CT/RT/dose loaders call this after every state
change so the home page stays in sync.

## CT viewer layout

| Panel | Viewport (normalized) |
| --- | --- |
| Axial (top-left) | (0.0, 0.5, 0.5, 1.0) |
| Coronal (top-right) | (0.5, 0.5, 1.0, 1.0) |
| Sagittal (bottom-left) | (0.0, 0.0, 0.5, 0.5) |
| 3D Volume (bottom-right) | (0.5, 0.0, 1.0, 0.5) |

Sidebar is on the right, scrollable (`QScrollArea`, 300 px wide).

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

All sections are collapsible (`QToolButton` toggle, `▶`/`▼`).

- **View Controls** (collapsible): Window/Level sliders + Reset, Slice
  index sliders (Axial/Coronal/Sagittal), 3D Surface ISO + opacity sliders,
  Toggle Rulers
- **Flip / Rotate** (collapsible): Flip X/Y/Z + Rot X/Y/Z, orientation label
- **Export**: Save NIfTI, Save DICOM
- **RT Overlays** (collapsible): Load RTStruct / NIfTI Seg / RTDose,
  structure list, opacity, fill toggle, dose overlay toggle + opacity,
  isodose toggle

## CTViewerPanel architecture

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
  — public path-based loaders the home panel and recents-replay can call
  without re-prompting

### Public surface (consumed by other panels)

- `image`, `dose_image`, `structures`, `_max_dose`, `dicom_series_path`
- `_load_path(path)`, `_on_load_rtstruct_path(path)`,
  `_on_load_nifti_seg_path(path)`, `_on_load_rtdose_path(path)`
- `_on_load_rtdose()` — opens file dialog (used by HomePanel "Load Dose…")
- `cleanup()` — disables slice planes, finalizes VTK widget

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

## Dependencies

- `vtk` (tested with VTK 9+)
- `PySide6`
- `numpy`, `pydicom`, `rt-utils`
- `utils.py` — `read_dicom_to_vtk` (SimpleITK-backed DICOM loader returning
  vtkImageData + canonical LPS F/G/N), `extract_orientation` (NIfTI only),
  `get_mpr_params`, `edge_labels`, `update_rulers`, `save_nifti`,
  `save_dicom`, `RecentFilesManager`, `make_lut`, `dot`, `make_ruler_axis`
