# Simplify the FLASH TPS UI and code (local trial)

Date: 2026-11-13 · Branch: `simplify-ui` (local only, not pushed)

## Why

The TPS should be as simple and easy to follow as possible, the UI above all,
while staying responsive. Two audiences matter equally: people running a plan
(e.g. a mouse phantom) who need to find the next control without hunting, and
colleagues who will read and extend the code later. The current look (dark
theme, centered tabs) is already clean and stays.

## Goals

1. **Calmer CT sidebar.** Group the 10 current sections into 5, ordered by
   workflow, with only one open at a time by default.
2. **Readable CT code.** Split `panels/ct_viewer.py` (4,825 lines) by job so
   each file can be read in one sitting (target: no file over ~1,000 lines).
3. **No freezes on load.** CT, RTSTRUCT, NIfTI seg and RTDose reads run off the
   UI thread with a visible busy indicator.
4. **Normal letter spacing.** Remove the 1 px / 3 px `letter-spacing` on
   `appTitle` / `appSubtitle` in `theme.py`.
5. **Less empty space** (added 2026-11-13 after the user saw the app).
   - Home: the Recent Files and Workspace Status boxes size to their content
     instead of stretching to fill the window; leftover height goes to a
     spacer at the bottom, so the page reads top-down without a big empty box.
   - CT sidebar: tighter section padding and row spacing (margins and spacing
     roughly halved) so more of the controls fit on screen at once.
   - Applies through `BasePanel` helpers / theme where possible, so the other
     tabs get the same density without per-panel edits.

Already done on this branch (`9bdc4de`): tab bar stays centered; CT views
redraw at the right size when the tab is shown.

## Non-goals

- No feature is removed. Every control that exists today is still reachable.
- No visual redesign of the theme, colors, tab bar or the 2×2 viewer layout.
- Other tabs (MC, CC, DVH, Home, AI) are not restructured in this pass. Small
  consistency fixes are fine; a second pass can follow if this one works.
- No new dependencies.

## Anti-goals (would make this a failure even if it "works")

- Any behavior change in orientation, RTSTRUCT reorientation, dose
  normalization, dose coverage, or DVH numbers. These were hard-won fixes.
- Breaking the CT panel's public surface (listed in `CLAUDE.md`) that Home,
  session restore, DVH, CC and MC rely on.
- Breaking study save/load (`session.py`), including RCF film restore order.
- Clever abstractions that make the code *harder* to follow than one big file.

## Constraints

- PySide6 + VTK. VTK objects must only be touched on the UI thread; only pure
  file reading/decoding (SimpleITK, pydicom, rt-utils, numpy) can move to a
  worker.
- Callers (`session.py`, `panels/home.py`, `panels/monte_carlo.py`) call the
  `_on_load_*_path` / `_load_path` methods in sequence and expect each to have
  finished when it returns.
- Existing tests in `tests/` must keep passing. Run with the base miniconda
  Python (`~/miniconda3/bin/python`); the `flash_tps` env lacks PySide6.

## Approaches considered

- **A. Regroup sidebar + split code by job + background loading (chosen).**
  Best fit for both audiences; moderate effort; risk controlled by keeping the
  public surface and running tests after each step.
- **B. Sidebar regroup only.** Fast and low-risk, but leaves the 4,800-line
  file and the load freezes, so it misses two of the three goals.
- **C. Rewrite the CT tab.** Rejected: discards recent, tested correctness
  fixes and has the highest risk of silent regressions.

## Design

### 1. Sidebar: 10 sections → 5

| New section | Contains (today's sections) | Default |
|---|---|---|
| **Data** | 1 · Load Data (+ the status line) | open |
| **View** | 2 · View Controls | closed |
| **Structures** | 3 · Contours, 6 · Contouring | closed |
| **Dose** | 4 · Dose Visualization, 5 · Dose Normalization | closed |
| **More** | RCF Film Overlay, Advanced · Trim Contours, Orientation · Flip, Export | closed |

- Drop the "1 ·", "2 ·" numbering; the order itself shows the workflow.
- Accordion behavior: opening one top-level section closes the others
  (`BasePanel._collapsible_section` gains an optional group). Inside a section,
  former sections become plain sub-headings, not nested collapsibles, except
  inside **More**, where each tool stays collapsible because they're unrelated.
- The section for whatever you just loaded opens automatically: CT →
  **View**, RTSTRUCT / NIfTI seg → **Structures** (so the PTV selector that
  unlocks the CC tab is visible), RTDose → **Dose**. This keeps the "one open
  at a time" rule from hiding what you just loaded. During a study restore the
  section is chosen once at the end (Dose if a dose was restored, else
  Structures, else View) rather than flickering per step. *(Builder-check
  answer; Claude's call.)*
- Long explanatory labels (e.g. the 3-line contouring blurb) become tooltips.

Sketch:

```
▼ Data        [Open CT…] [RTStruct] [NIfTI Seg] [RTDose]
              MousePhantomCT · 512×512×222 · 0.13×0.13×0.60 mm
▶ View        window/level, presets, slices, 3D surface
▶ Structures  list, opacity, fill · draw / undo / interpolate / export
▶ Dose        wash, isodose, 3D dose · normalization (Rx, anchor, target)
▶ More        film overlay · trim contours · flip/rotate · export
```

### 2. Code: split `ct_viewer.py` by job

Use Python mixin classes, one file per job, combined by `CTViewerPanel`.
This keeps `self.<attr>` access and every public method name identical, so no
caller changes. Proposed files under `panels/ct/`:

| File | Job |
|---|---|
| `panel.py` | `CTViewerPanel`: state init, sidebar assembly, mixin list |
| `loading.py` | CT / RTSTRUCT / NIfTI seg / RTDose / film path loaders |
| `views.py` | MPR setup, orientation, slices, crosshairs, W/L, flip/rotate, 3D |
| `interaction.py` | mouse/keyboard handlers, coordinate readout, zoom |
| `structures.py` | structure list, mask actors, PTV, trim |
| `contouring.py` | interactive drawing (strokes, undo, interpolate, export) |
| `dose.py` | dose wash, isodose, 3D dose, legend |
| `normalization.py` | reference point and dose normalization |
| `film.py` | RCF film overlay |

`panels/ct_viewer.py` stays as a 2-line shim re-exporting `CTViewerPanel` so
existing imports keep working. Each mixin's sidebar widgets are built by a
`_build_<job>_section(layout)` method in that mixin, so a section's widgets
and their handlers live in the same file. State attributes stay initialized in
one place (`panel.py`), grouped and commented by job, so there is one list of
"what the panel remembers".

The split is a pure move: methods are moved verbatim first, tests run, and
only then is anything tidied.

### 3. Background loading

A small helper, `run_off_ui(fn, *args)`, runs the pure read step in a
`QThreadPool` worker and waits with a local `QEventLoop`, so:

- the window keeps painting and shows a busy indicator (busy cursor + a thin
  status strip with an indeterminate progress bar pinned at the top of the
  sidebar, *outside* the collapsible sections, so it is visible whichever
  section is open and for loads started from Home, the menu, MC or a study
  restore; hidden when idle). *(Builder-check answer; Claude's call.)*
- callers still see a synchronous call, so session restore, recents and the
  MC "load result" keep working unchanged;
- while busy, load buttons and recents are disabled to prevent a second load
  starting inside the first (the main re-entrancy risk of a nested loop).

Each loader is split into `read` (worker: sitk/pydicom/rt-utils/numpy only)
and `apply` (UI thread: everything VTK and Qt).

**Exception — NIfTI CT.** Today a NIfTI *CT* goes through
`vtkNIFTIImageReader` + `utils.extract_orientation` (raw voxel order,
orientation carried in F/G/N, origin left at 0), unlike DICOM CT and NIfTI
segs, which SimpleITK canonicalizes to LPS. Switching it to SimpleITK would
change orientation/origin behavior, which the anti-goals forbid. So NIfTI CT
keeps its current reader on the UI thread (busy indicator still shown; it
just isn't off-thread). Unifying it is a separate, tested change for later.
DICOM CT, RTSTRUCT, NIfTI seg and RTDose all move off-thread.
*(Builder-check answer; Claude's call.)*

### 4. Theme

Delete the two `letter-spacing` lines in `theme.py`.

## Testing

- Existing `tests/` pass after every step.
- Manual smoke on `data/MousePhantomCT` + `data/dose_*.dcm` +
  `data/testContours.nii.gz`: load each, normalize by structure DVH stat,
  open DVH tab, save and re-open the study in `studies/`. Before/after numbers
  (dose scale, D95, coverage) must match exactly.
- Screenshot before/after of the CT tab for review.

## Left to the builder

- Exact mixin boundaries where a method straddles two jobs.
- Busy-indicator styling (must use existing theme colors).
- Whether `run_off_ui` lives in `utils.py` or `panels/ct/`.
- Order of steps, provided tests run between them.
