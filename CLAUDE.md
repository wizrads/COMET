# CT Viewer Project

## What this is

A PySide6 + VTK 2×2 CT viewer (`gui_pyside.py`) with an interactive sidebar.
A minimal pure-VTK version also exists (`ct_viewer.py`) with no GUI framework.

## Test data

`MousePhantomCT/` — 222 DICOM slices, 512×512, spacing 0.129×0.129×0.600 mm, HU range [-1000, 866].

## Run

```bash
python gui_pyside.py MousePhantomCT    # DICOM folder
python gui_pyside.py scan.nii.gz       # NIfTI file
python ct_viewer.py MousePhantomCT     # pure VTK fallback
```

## Layout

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

## Sidebar sections

All sections are collapsible (`QToolButton` toggle, `▶`/`▼`).

- **View Controls** (collapsible)
  - Windowing: Window/Level sliders + Reset button
  - Slice: Axial / Coronal / Sagittal index sliders (enabled after load)
  - 3D Surface: ISO (HU) slider + 3D Opacity % slider
  - Toggle Rulers button
- **Flip / Rotate** (collapsible): Flip X/Y/Z + Rot X/Y/Z buttons, orientation label
- **Export**: Save NIfTI, Save DICOM

## Architecture (`gui_pyside.py`)

### Class `CTViewerWindow(QMainWindow)`

- `_build_ui()` — builds sidebar + VTK widget layout; uses `_collapsible_section()` for expandable groups
- `_load_path(path)` — auto-detects DICOM / NIfTI; sets up MPR views, 3D volume, 3D surface, crosshairs, slice sliders
- `_setup_mpr(renderer, label, ...)` — builds `vtkImageReslice → vtkImageMapToWindowLevelColors → vtkImageActor` per 2D view; stores state in `self.views` dict
- `_update_mpr_orientations()` — recomputes direction cosines, output spacing, origin clamping, slider ranges, ViewUp, and ResetCamera for all 3 MPR views after flip/rotate
- `_setup_3d(renderer, lo, hi)` — builds `vtkSmartVolumeMapper` with composite blend + HU transfer functions
- `_setup_3d_surface()` — builds `vtkFlyingEdges3D` (fallback `vtkMarchingCubes`) isosurface actor in the 3D renderer
- `_step_slice(renderer, delta)` — moves `SetResliceAxesOrigin` along slice axis by one voxel, clamped to bounds; syncs sidebar slider and crosshairs
- `_apply_preset(level, window)` — applies `SetLevel/SetWindow` to all three `vtkImageMapToWindowLevelColors`; syncs W/L sliders
- `_init_crosshairs()` — adds two `vtkLineSource` actors (H+V) per MPR renderer for crosshair lines
- `_update_crosshairs()` — repositions crosshair lines based on current slice indices and image actor bounds
- `_on_scroll_*` / `_handle_scroll()` — uses `FindPokedRenderer(x,y)` to dispatch scroll to slice step or 3D dolly
- `_on_flip(axis)` / `_on_rotate(axis)` — updates F/G/N vectors, calls `_update_mpr_orientations()`
- `_collapsible_section(title, parent_layout)` — returns `(body_widget, body_layout)`; toggle button shows/hides body

### Key state

- `self.views[name]` — dict per MPR view: `reslice`, `image_actor`, `color_map`, `lut`, `slice_actor`, `edge_actors`, `renderer`, `bottom_axis`, `left_axis`, `outline_source`, `crosshair_h`, `crosshair_v`, `axis`, `dc`, `n_img`, `bounds_min`, `bounds_max`, `spacing`, `total`
- `self.F, self.G, self.N` — current patient orientation vectors (flipped/rotated by buttons)
- `self.slice_axial/coronal/sagittal` — `QSlider` widgets for per-view slice index

## MPR direction cosines

```python
'Axial':    dc=(1,0,0, 0,1,0, 0,0,1), axis=2  # step Z
'Coronal':  dc=(1,0,0, 0,0,1, 0,-1,0), axis=1  # step Y
'Sagittal': dc=(0,1,0, 0,0,1, 1,0,0),  axis=0  # step X
```

## Known gotchas

- `vtkImageReslice.SetOutputSpacing(sp_r, sp_u, 1.0)` must be set explicitly after changing direction cosines — otherwise a flip can collapse output extent to zero in one dimension.
- `cam.SetViewUp(*u_img)` must be called **before** `ResetCamera()` in `_update_mpr_orientations()` — otherwise an antiparallel ViewUp collapses the parallel projection to a line.
- Crosshair actors must be hidden (`VisibilityOff`) before `ResetCamera()` and restored after — stale world-space line coordinates inflate `ComputeVisiblePropBounds()` and cause wrong camera scale.
- Clicking the VTK viewport steals Qt focus; call `vtk_widget.clearFocus()` + `activateWindow()` before opening file dialogs.

## 3D transfer function (HU)

Opacity: -1000→0, -50→0.05, 40→0.15, 400→0.4, 600→0.8, 1000→1.0
Color: air=black, fat=tan, soft tissue=pink, bone=white
Gradient opacity on (surface enhancement), shading on.

## Dependencies

- `vtk` (tested with VTK 9+)
- `PySide6`
- `utils.py` — `get_mpr_params`, `extract_orientation`, `edge_labels`, `update_rulers`, `save_nifti`, `save_dicom`
