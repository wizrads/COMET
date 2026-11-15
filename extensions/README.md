# Writing Extension Panels for FLASH TPS

You can add a new tab to FLASH TPS without editing any core application files.
Create a `.py` file in `extensions/` that subclasses `BasePanel`, and FLASH TPS
discovers and mounts it automatically at startup.

## 30-Line Starter Template

Save this file as `extensions/my_panel.py` and run `python main.py`:

```python
import numpy as np
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout
from panels.base import BasePanel


class MeanDoseCheckPanel(BasePanel):
    key = "mean_check"
    title = "Mean Check"
    icon_name = "dose"
    auto_mount = True  # Set False to keep hidden until toggled in View > Extensions

    def _build(self) -> None:
        lay = QVBoxLayout(self)
        self.readout = QLabel("Load structures and RT Dose to compute mean doses.")
        btn = QPushButton("Recompute")
        btn.clicked.connect(self.on_study_changed)
        lay.addWidget(self.readout)
        lay.addWidget(btn)
        lay.addStretch(1)

    def on_study_changed(self) -> None:
        if not (self.workspace.has_dose and self.workspace.has_structures):
            self.readout.setText("Load structures and RT Dose to compute mean doses.")
            return
        lines = []
        for name in self.workspace.structure_names():
            info = self.workspace.structure_dose(name)
            if info is not None:
                lines.append(f"{name}: {float(np.mean(info['doses_gy'])):.2f} Gy")
        self.readout.setText("\n".join(lines))
```

## Reading Study Data (`self.workspace`)

Every `BasePanel` provides `self.workspace` (`panels/workspace.py`), which returns
plain NumPy arrays and Python dictionaries already scaled by the active
prescription and reference-point normalization:

| Member | Return value |
| --- | --- |
| `has_ct`, `has_dose`, `has_uncertainty`, `has_structures` | `bool` flags for loaded data |
| `ct_volume()` | `(hu_zyx, spacing_mm, origin_mm)` in canonical LPS, or `None` |
| `dose_array()` | `(Z, Y, X)` `float64` dose grid in Gy, or `None` |
| `dose_uncertainty_array()` | `(Z, Y, X)` `float64` 1-sigma Monte Carlo uncertainty in Gy, or `None` |
| `prescription_gy` | Active prescription dose in Gy (`float`) |
| `mc_records` | AAPM TG-268 RECORDS simulation dictionary if present, or `None` |
| `structure_names()`, `ptv_name`, `structure_color(name)` | Loaded ROI names, selected Target (PTV), and `(r, g, b)` color in `[0, 1]` |
| `structure_dose(name)` | `{"name", "doses_gy", "sigmas_gy", "volume_cc", "coverage", "color"}` resampled onto the dose grid via `utils.resample_mask_to_dose` |
| `import_structures(masks_by_name, *, colors=None, replace_existing=True, set_ptv=None)` | Registers `(Z, Y, X)` binary masks on the canonical LPS CT grid, updating `CT`, `Collimator`, `DVH`, and `Home` |
| `uhdr_params()` | `{"prf_hz", "pulse_width_us", "n_pulses", "delivery_time_s", "uhdr_threshold_gy_s"}` |
| `navigate_to(key)`, `show_status(msg, timeout_ms=5000)` | Switch tabs or post a message to the bottom status bar |

## Optional Panel Methods (`BasePanel`)

Override only the methods your panel needs:

- `on_study_changed()`: called whenever CT, structures, PTV selection, or dose normalization changes.
- `on_theme_changed()`: called when switching between Dark and Light modes (`Ctrl+D`).
- `is_ready() -> tuple[bool, str] | None`: returns `(ok, tooltip)` to display a green `✓` readiness badge on the tab.
- `save_state() -> dict` and `load_state(state: dict)`: saves and restores your panel's settings inside `.yaml` study files (`session.py` under `extensions:<key>`).

## Repository Map

| File | Role |
| --- | --- |
| `main_window.py` | Tab bar, menus (`View` > `Extensions`, `Navigate`), `register_panel()`, `set_extension_mounted()`, theme and study refresh dispatch |
| `panels/workspace.py` | `WorkspaceAPI` (`self.workspace`) giving clean NumPy access to CT, scaled dose, `1σ` uncertainty, structures, and UHDR pulse timing |
| `panels/base.py` | `BasePanel` base class, `_collapsible_section()`, `_make_sidebar_splitter()`, `NoScrollSpinBox`, `NoScrollDoubleSpinBox` |
| `panels/figures.py` | Clinical Arial Matplotlib styling (`apply_mpl_theme`, `style_mpl_toolbar`, `legible_color`, `safe_tight_layout`) and number formatters (`format_dose_stat`, `format_volume_cc`) |
| `icons.py` | Vector clinical icons (`ICON_NAMES`) applied automatically to tabs, section headers, menus, and buttons |
| `session.py` | Study `.yaml` save and restore, including `extensions:<key>` state dictionaries |
| `panels/auto_seg_engine.py` | CPU-first 3D preclinical mouse segmentation engine (PyTorch/TorchScript, MONAI `state_dict`, ONNX Runtime, nnU-Net/CLI, and built-in mouse HU segmenter) |

## Auto-Mounted Extension: `extensions/auto_segmentation.py`

`AutoSegmentationPanel` (`key = "seg"`, `title = "Segmentation"`, `auto_mount = True`)
mounts automatically in the main tab bar and provides CPU-first preclinical mouse
organ segmentation with voxel resampling, HU normalization, mouse cradle removal,
3D sliding-window patch inference, connected-component postprocessing, interactive
2D slice contour preview, NIfTI labelmap + `.labels.csv` export, and one-click
import into `CT` and `DVH` via `self.workspace.import_structures()`.

## Bundled Example: `extensions/example_flash_biology.py`

`FLASHBiologyPanel` (`key = "bio"`, `auto_mount = False`) is a complete reference
extension (~250 lines) built using only `BasePanel`, `self.workspace`, and
`panels.figures`:

- Computes voxelwise **FLASH Radiobiological Effective Dose** (`BED` and `EQD2`)
  from the Linear-Quadratic model with a dose-rate **FLASH Modifying Factor
  (`FMF`)**.
- Normal-tissue voxels whose mean dose rate `D / T_total` meets or exceeds the
  UHDR threshold scale physical dose by `Normal Tissue FMF` (default `0.70`),
  while the selected Target (PTV) retains `FMF = 1.00`.
- Propagates companion `1σ` Monte Carlo uncertainty into cumulative `BEDVH` and
  `EQD2-VH` confidence ribbons (`fill_between`), populates a structure summary
  table, exports CSV metrics, and persists parameters in saved studies.

Because `auto_mount = False`, default startup keeps the standard five core tabs.
Enable it at any time from **`View` > `Extensions` > `FLASH Biology (Example)`**
or launch directly with:

```bash
python main.py --examples
```
