# Simplify the FLASH TPS UI and Code — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A calmer, denser CT sidebar (5 sections, one open at a time), a Home page without empty boxes, `panels/ct_viewer.py` split into readable files, and CT/structure/dose loading that doesn't freeze the window — with no behavior change in orientation, normalization, coverage or DVH numbers.

**Architecture:** Split `CTViewerPanel` into mixins under `panels/ct/` (pure move first), then regroup its sidebar using an accordion option on `BasePanel._collapsible_section`, then move file reads to a `QThreadPool` worker behind a synchronous `run_off_ui()` helper so existing callers stay unchanged.

**Tech Stack:** Python 3.12, PySide6 6.9, VTK 9.6, SimpleITK, pydicom, rt-utils, pytest.

**Spec:** `docs/superpowers/specs/2026-11-13-simplify-ui-design.md`

## Global Constraints

- Branch `simplify-ui`, local only. Never push.
- Run everything with `~/miniconda3/bin/python` (the `flash_tps` env lacks PySide6). Test command: `~/miniconda3/bin/python -m pytest tests -q`.
- `tests/*` is gitignored; add new test files with `git add -f`.
- No feature removed; every existing control remains reachable.
- CT panel public surface unchanged: `image`, `dose_image`, `structures`, `_max_dose`, `dicom_series_path`, `_load_path`, `_on_load_rtstruct_path`, `_on_load_nifti_seg_path`, `_on_load_rtdose_path`, `_on_load_rcf_image_path`, `_on_load_rtdose`, `cleanup`. `from panels.ct_viewer import CTViewerPanel` keeps working.
- VTK and Qt objects are touched only on the UI thread.
- NIfTI **CT** keeps `vtkNIFTIImageReader` + `extract_orientation` on the UI thread (no orientation change).
- No new dependencies. Use existing theme color tokens only.
- Commit message trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Study restore (`session.py`) with CT + seg + dose + RCF film: everything restores in order and the film pins to the restored slice — pinned by Task 5's `test_study_restore_roundtrip`.
2. Starting a second load while one is running (double-click, Home recents/action buttons, File menu shortcuts, closing the window during a load): refused, not nested — pinned by Task 5's `test_second_load_refused_while_busy`.
3. A failed read (corrupt file / empty folder) behaves as today (dialog or exception), leaves the previous scene intact, and leaves the busy strip hidden and buttons enabled — pinned by Task 5's `test_failed_read_restores_ui`.
4. Loading while the CT tab is hidden (Home, MC "load result") still shows a sharp view on switch — pinned by existing `tests/test_ui_smooth.py`, re-run every task.
5. Normalization numbers unchanged after the split/regroup (Structure DVH stat D95 on `testContours` + dose) — pinned by Task 2's `test_normalization_numbers_unchanged`.

---

### Task 1: Letter spacing and Home empty space

**Files:**
- Modify: `theme.py:93-102` (drop both `letter-spacing` lines)
- Modify: `panels/home.py:25-26,123` (margins/spacing, recent box stretch, bottom spacer)
- Test: `tests/test_layout_density.py` (new)

**Interfaces:** Produces nothing other tasks use.

- [ ] **Step 1: Write failing tests** in `tests/test_layout_density.py` (same Qt bootstrap as `tests/test_ui_smooth.py`):
  - `test_no_letter_spacing`: `"letter-spacing" not in theme._qss(theme.DARK)` (use whichever palette dict `theme.py` defines; check both light and dark).
  - `test_home_boxes_fit_content`: show `MainWindow` at 1400×900 on Home, `_settle(app)` so layout runs, then for `recent_box` and `status_box` (expose as `self._recent_box`, `self._status_box`), assert `box.height() <= box.sizeHint().height() + 4`.
- [ ] **Step 2: Run** `~/miniconda3/bin/python -m pytest tests/test_layout_density.py -q` → both FAIL.
- [ ] **Step 3: Implement.** Remove the two `letter-spacing` lines. In `HomePanel._build`: root margins `(24, 16, 24, 16)`, spacing `12`; change `root.addWidget(recent_box, 1)` (line 123) to no stretch; **keep** each column's `col.addStretch()` (line 120) so short columns stay top-aligned; add `root.addStretch(1)` *before* the action row so buttons stay at the bottom; store `self._recent_box` / `self._status_box`.
- [ ] **Step 4: Run** the new tests + `tests/test_ui_smooth.py` → PASS.
- [ ] **Step 5: Commit** `git add -f tests/test_layout_density.py && git add theme.py panels/home.py && git commit -m "Remove letter spacing; size Home boxes to content"`.

### Task 2: Split `ct_viewer.py` into `panels/ct/` (pure move)

**Files:**
- Create: `panels/ct/__init__.py`, `panel.py`, `loading.py`, `views.py`, `interaction.py`, `structures.py`, `contouring.py`, `dose.py`, `normalization.py`, `film.py`
- Modify: `panels/ct_viewer.py` → shim re-exporting `CTViewerPanel`, `_VtkArea`, `PRESET_KEYS`, `WINDOWING_PRESETS` (`main_window.py:31` imports the last two; `panels/__init__.py:17` imports the first). Module-level constants move to `panels/ct/panel.py`.
- Test: `tests/test_ct_split.py` (new), `tests/ct_method_snapshot.txt` (new, generated)

**Interfaces:**
- Produces: mixin classes `LoadingMixin`, `ViewsMixin`, `InteractionMixin`, `StructuresMixin`, `ContouringMixin`, `DoseMixin`, `NormalizationMixin`, `FilmMixin`; `CTViewerPanel(LoadingMixin, ViewsMixin, …, BasePanel)` in `panel.py`. Each mixin owns `_build_<job>_section(self, layout)` for its sidebar widgets (Tasks 3–4 call these).
- File → methods mapping follows the spec table (§2). Methods that straddle jobs go where their *sidebar handler* lives.

- [ ] **Step 1: Snapshot before moving.** Write `tests/ct_method_snapshot.txt`: sorted names of every attribute defined in `CTViewerPanel.__dict__` and class constants, generated from the current file. Write `tests/test_ct_split.py`:
  - `test_all_methods_still_present`: every name in the snapshot is `hasattr(CTViewerPanel, name)`.
  - `test_shim_import`: `from panels.ct_viewer import CTViewerPanel, PRESET_KEYS, WINDOWING_PRESETS, _VtkArea` works and `CTViewerPanel is panels.ct.panel.CTViewerPanel`.
  - `test_no_file_too_long`: every `panels/ct/*.py` ≤ 1000 lines.
  - `test_normalization_numbers_unchanged`: load `data/MousePhantomCT`, `data/testContours.nii.gz`, `data/dose_20260504_155516.dcm`. Drive the **widgets**, not attributes (`_update_ref_point_dose` re-reads them): `ref_anchor_combo` → DVH-stat entry, `ref_structure_combo.setCurrentText(first)`, `ref_dvh_stat_combo.setCurrentText("D95")`, `ref_target_spin.setValue(95.0)`, `prescription_dose_spin.setValue(2.0)` (confirm exact widget names in the file). Call `_update_ref_point_dose(interactive=False)`. Assert `dose_scale_spin.value()`, `_max_dose`, `ref_point_anchor_value`, `_compute_dvh_stat(first, "D95")` equal floats recorded **before** the move (run the same code on the unsplit file in Step 1; `pytest.approx(rel=1e-9)`). Do **not** assert `ref_dose_scale_factor` — it is always 1.0 by design.
- [ ] **Step 2: Run** → `test_shim_import` and `test_no_file_too_long` FAIL, others PASS (baseline).
- [ ] **Step 3: Move methods verbatim** into the mixins (no edits beyond imports and indentation). Split `_build()` so each section's widget code becomes `_build_<job>_section(layout)` in the owning mixin, called in the original order from `panel.py`'s `_build()`. State init stays in `panel.py`, grouped by job with comments.
- [ ] **Step 4: Run** full suite → all PASS. Launch app, load CT + seg + dose, screenshot CT tab, compare with pre-split screenshot.
- [ ] **Step 5: Commit** `"Split CT viewer into panels/ct/ by job (pure move)"`.

### Task 3: Accordion sections and denser sidebar

**Files:**
- Modify: `panels/base.py:215-250` (`_collapsible_section`)
- Modify: `panels/ct/panel.py` (sidebar margins/spacing)
- Test: `tests/test_layout_density.py`

**Interfaces:**
- Produces: `BasePanel._collapsible_section(title, parent_layout, expanded=False, group=None) -> (body, body_layout)`. `group` is a caller-owned `list`; each section appends its header button; checking one unchecks the others in the same list. `body._section_btn` unchanged.

- [ ] **Step 1: Failing tests:**
  - `test_accordion_one_open`: three sections sharing `group=[]`; check #2 → #1 and #3 unchecked and `body.isHidden()` (use `isHidden()`/`isChecked()`, not `isVisible()`, which is False for unshown windows).
  - `test_no_group_independent`: without `group`, two sections can both be open (MC/CC unchanged).
  - `test_sidebar_density`: body layout margins `m = layout.contentsMargins(); (m.left(), m.top(), m.right(), m.bottom()) == (6, 4, 6, 6)` and spacing `== 4`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** the `group` behavior; body margins `(6, 4, 6, 6)`, spacing `4`; CT sidebar layout margins `(6, 6, 6, 6)`, spacing `4`.
- [ ] **Step 4: Run** full suite → PASS.
- [ ] **Step 5: Commit** `"Accordion option and tighter section spacing"`.

### Task 4: Regroup CT sidebar into 5 sections, auto-open on load

**Files:**
- Modify: `panels/ct/panel.py` (`_build`), each mixin's `_build_*_section`
- Modify: `session.py` (call `ct.open_section_for_loaded()` once after restore)
- Modify: `panels/monte_carlo.py:1177-1188` (use `ct.open_section("dose")`; message text → "the Dose section")
- Test: `tests/test_ct_sidebar.py` (new)

**Interfaces:**
- Consumes: `_collapsible_section(..., group=...)` (Task 3).
- Produces: `CTViewerPanel.sections: dict[str, QWidget]` keyed `"data","view","structures","dose","more"`; `open_section(key: str) -> None`; `open_section_for_loaded() -> None` (opens dose if `dose_image`, else structures if `structures`, else view if `image`); a `_restoring: bool` flag that suppresses per-load auto-open during study restore.

- [ ] **Step 1: Failing tests:**
  - `test_five_sections_in_order`: header texts (without arrow) == `["Data", "View", "Structures", "Dose", "More"]`; only Data open at start.
  - `test_auto_open_on_load`: after `_load_path(CT)` → view open; after `_on_load_nifti_seg_path(testContours)` → structures open; after `_on_load_rtdose_path(dose)` → dose open; exactly one open each time.
  - `test_controls_still_reachable`: every widget attribute that existed before (list: `wl_window_slider`, `wl_level_slider`, `ptv_combo`, `contour_struct_combo`, `rcf_offset_x_spin`, `rcf_set_depth_btn`, dose scale spin, isodose controls, trim and export buttons — take the full list from Task 2's sidebar builders, **excluding** the parentless placeholder sliders `slice_axial/coronal/sagittal`) exists and its ancestor chain reaches one of `sections.values()`.
  - `test_mc_opens_dose_section`: with no `_dn_section_body` attribute, MC's post-run hook (`monte_carlo.py:1177`) opens the Dose section.
  - `test_restore_flag_reset_on_error`: `session` restore of a malformed YAML leaves `ct._restoring is False`.
  - Use `btn.isChecked()` / `body.isHidden()` for open/closed checks.
  - `test_more_subsections_collapsible`: inside More, Film / Trim / Flip / Export are each collapsible and independent (no group).
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.** Data = load buttons + info label. View = View Controls. Structures = Contours list/PTV + Contouring (plain sub-heading, blurb → tooltip). Dose = Dose Visualization + Dose Normalization (sub-heading). More = Film, Trim, Flip, Export as collapsibles. Drop number prefixes. Multi-line blurbs (Contouring `ct_viewer.py:602`, Normalization `:470`, RCF film `:779`) become tooltips. Call `open_section` at the end of each `*_path` loader unless `_restoring`. `session.py` sets `ct._restoring = True`, runs the restore in `try/finally` (finally resets it to False), then calls `open_section_for_loaded()`.
- [ ] **Step 4: Run** full suite → PASS. Screenshot CT tab.
- [ ] **Step 5: Commit** `"Regroup CT sidebar into five sections"`.

### Task 5: Background loading with a busy strip

**Files:**
- Create: `panels/ct/background.py`
- Modify: `utils.py:98-158` — split `read_dicom_to_vtk` / `read_nifti_to_vtk` into pure readers `read_dicom_arrays(path)` / `read_nifti_arrays(path)` returning `(arr, spacing, origin, F, G, N)` with **no VTK calls**; the old functions become `_sitk_to_vtk_image`-style wrappers around them (same results, existing tests keep using them).
- Modify: `panels/ct/loading.py` (split DICOM CT, RTSTRUCT, NIfTI seg, RTDose into read/apply), `panels/ct/panel.py` (busy strip), `panels/home.py` (disable recents + action row while busy; navigate to CT before dose/RTSTRUCT loads), `panels/monte_carlo.py:1162` (navigate to CT before loading result), `main_window.py` (disable File load/open-study actions while busy; ignore `closeEvent` while busy)
- Test: `tests/test_background_load.py` (new)

**Interfaces:**
- Produces: `run_off_ui(fn: Callable[..., T], *args, **kwargs) -> T` — runs `fn` on `QThreadPool.globalInstance()`, spins a local `QEventLoop` until done, returns the result or re-raises the worker's exception in the caller. `CTViewerPanel.busy: bool`; `_set_busy(text: str | None) -> None` shows/hides the strip (label + indeterminate `QProgressBar`), sets/restores the busy cursor, and disables load buttons and Home recents; signal `busy_changed(bool)` on the panel for Home to follow.

- [ ] **Step 1: Failing tests:**
  - `test_run_off_ui_returns_and_pumps_events`: `fn` sleeps 0.3 s and returns 42; a `QTimer` started before the call fires during it; result `== 42`.
  - `test_run_off_ui_reraises`: worker raises `ValueError("x")` → caller sees `ValueError("x")`.
  - `test_dicom_load_identical`: `_load_path(MousePhantomCT)` gives `image.GetDimensions()`, `GetSpacing()`, `GetOrigin()`, `F/G/N` equal to `utils.read_dicom_to_vtk` called directly.
  - `test_run_off_ui_fast_worker`: worker returns immediately (before the loop starts) → call returns, no hang (guard with a 5 s watchdog timer that fails the test).
  - `test_readers_make_no_vtk`: `read_dicom_arrays(MousePhantomCT)` returns numpy/tuples only (no `vtk` objects); wrapping it gives the same dims/spacing/origin as `read_dicom_to_vtk`.
  - `test_second_load_refused_while_busy`: run a slow fake reader inside a real `run_off_ui`; from a `QTimer.singleShot` mid-loop assert load buttons, Home recents and Home action-row buttons are disabled, then call `_load_path`, `_on_load_rtdose_path`, `_on_load_rtstruct_path`, `_on_load_nifti_seg_path`, `_on_load_rcf_image_path` — each returns immediately without changing state.
  - `test_failed_read_restores_ui`: `_on_load_rtdose_path("/nonexistent.dcm")` with `QMessageBox.critical` patched → it was called; strip hidden, `busy` False, buttons enabled. And `_load_path(empty_tmp_dir)` → raises `FileNotFoundError` (as today) with `busy` False afterwards, and the previously loaded CT/views still intact.
  - `test_study_restore_roundtrip`: CT + seg + dose + a temp PNG as RCF film; step coronal slice away from mid, `_set_rcf_film_depth()`, set `rcf_offset_x_spin` to 3.0, normalize (widgets as in Task 2). Save via `session.py`, restore into a fresh `MainWindow`, `_settle(app)`; assert `rcf_image_path`, `rcf_film_coronal_index`, `rcf_actor.GetVisibility()`, `rcf_offset_x_spin.value()`, `dose_scale_spin.value()`, `_max_dose`, structure names.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement.**
  - `run_off_ui`: emitter `QObject` kept alive on the caller frame, `runnable.setAutoDelete(False)`, `Qt.QueuedConnection` to `loop.quit`, and a `done` flag checked before `loop.exec()` (no hang if the worker already finished). Re-raise the worker's exception.
  - Every loader and dialog slot starts with `if self.busy: return`. `_set_busy` only pushes/pops the override cursor on a real state change (existing `setOverrideCursor` pairs in contouring stay balanced), and is reset in `finally`.
  - Each loader runs its `run_off_ui` read **before** clearing overlays/views/props, so a failed read leaves the previous scene intact and nothing is half-cleared while events pump.
  - Busy strip lives **above** the sidebar `QScrollArea` in a container passed to `_make_sidebar_splitter` (never scrolls away); also mirror the text in `MainWindow.statusBar()` so loads started from Home/MC are visible.
  - NIfTI CT stays synchronous but still calls `_set_busy`.
- [ ] **Step 4: Run** full suite → PASS. Launch the app, load CT from Home, confirm the window repaints (drag it) during load.
- [ ] **Step 5: Commit** `"Load CT, structures and dose off the UI thread"`.

### Task 6: Docs and final check

**Files:**
- Modify: `CLAUDE.md`, `AGENTS.md` (file layout, sidebar sections, run command note about base env)

- [ ] **Step 1:** Update the file layout, "CT sidebar sections", and "CTViewerPanel architecture" sections to the new structure.
- [ ] **Step 2:** Full suite → PASS. Launch app, screenshot Home and CT tab with CT + seg + dose loaded; compare normalization numbers with Task 2's recorded values.
- [ ] **Step 3: Commit** `"Update project docs for the simplified CT tab"`.
