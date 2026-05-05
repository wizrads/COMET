# TODO — What's left for you (current session)

Consolidated checklist of user-side items from the most recent work
(Reference Point + Dose Normalization, sidebar cleanup, isodose legend,
linked MPR zoom, camera-angle readout, stuck-flag fix, UHDR/dose-rate map).
Detailed follow-ups for each feature live in the per-feature sections below.

## Decisions you need to make

- [ ] **Default 3D camera angle.** The lower-left of the 3D view now
      shows live `Az / El / Roll / d` — pose the view how you want,
      read off the four numbers, then hard-code them in `_setup_3d`
      ([panels/ct_viewer.py](panels/ct_viewer.py)) via
      `cam.SetPosition / SetFocalPoint / SetViewUp`. Until then,
      `ResetCamera()` picks a generic default.
- [ ] **Isodose threshold basis after normalization.** Currently when a
      ref point is set, isodose levels switch from `% of max` to
      `% of Rx` automatically (and the legend header reflects this).
      Confirm this is what you want, or expose an explicit toggle in
      the Dose section.
- [ ] **Default `Target = 100 % of Rx`.** Confirm this default fits
      your typical workflow. If you mostly do `D95 = 95 % of Rx`,
      change the spinner default in
      [panels/ct_viewer.py](panels/ct_viewer.py) (`self.ref_target_pct = 100.0`).
- [ ] **Default ROI radius (2 mm).** OK for mouse-phantom voxels
      (~0.13 × 0.13 × 0.6 mm spacing → ~5–15 voxels averaged). May want
      to bump for human-scale CTs.
- [ ] **Dose Scale spinner step.** Currently `1.0`. After ref-point
      normalization the spinner reads e.g. `16.250` — a step of `1.0`
      makes nudging awkward. Consider switching to `0.1` or making the
      step adaptive.
- [ ] **Persist Dose Normalization state across app restarts?** Today
      the ref point, anchor mode, structure choice, DVH stat, target %,
      and Rx are all in-memory only. Tying them to the loaded CT path
      in `~/.ct_viewer/ref_point.json` would be a small addition.

## Smoke tests against real data

- [ ] **Reference Point — Click mode.** Load `MousePhantomCT` + an
      RTDose, expand "Dose Normalization", click `Set / Move Ref Point`,
      click on the axial view. Confirm:
  - Yellow translucent sphere appears in **all four** viewports at the
    actual click point (not floating at world Z=0 in 3D).
  - Status label shows `Raw … Gy → … Gy (… % × Rx, ×…)`.
  - `Dose Scale (×)` spinner jumps to the new effective scale.
  - Color wash colors visibly shift (Rx-anchored LUT).
  - Click another voxel without toggling off → marker moves.
- [ ] **Reference Point — Centroid mode.** Switch Anchor → "Structure
      centroid", pick a structure → marker moves to its centroid.
- [ ] **Reference Point — DVH stat mode.** Switch Anchor → "Structure
      DVH stat", pick a structure, set `D95` + Target = `95 %` →
      label shows D95 in Gy and dose rescales.
- [ ] **Isodose lines reflect rescaling.** Switch dose display to
      "Isodose contours". Confirm:
  - Top-right legend shows `Isodose (% of Rx)` header + colored
    `pct % — value Gy` rows in each MPR.
  - After clicking a ref point, contour positions visibly migrate
    (because levels switched from `% of max` to `% of Rx`).
- [ ] **Linked MPR zoom.** Right-drag to zoom in any one MPR view →
      the other two MPR views adopt the same `ParallelScale` on
      release. 3D view is intentionally unaffected.
- [ ] **Stuck-flag bug fix.** Right-drag a zoom on an MPR pane, drag
      the cursor *off the FLASH window* before releasing, return to
      the 3D view, click+drag to rotate, release. Confirm the camera
      stops on release (no longer "locked into rotation" until you
      right-click in 3D).
- [ ] **Sidebar layout.** Confirm the new "Contours" / "Dose" /
      "Dose Normalization" collapsibles look clean (no buttons
      touching the right edge — base.py margin fix).

## Documentation

- [ ] **Update [CLAUDE.md](CLAUDE.md)** — the "CT sidebar sections"
      bullet still describes a single "RT Overlays" collapsible. It is
      now split into **Contours** (RTStruct/NIfTI seg + structure
      list) and **Dose** (RTDose + display + isodose), with a
      separate **Dose Normalization** section. The "Dose Normalization"
      subsection is already added but the parent listing is stale.

---

# TODO — DVH panel follow-ups

The DVH panel is implemented in [panels/dvh.py](panels/dvh.py) using
`dicompylercore.dvhcalc.get_dvh` for RTSTRUCT structures and a
mask-based numpy fallback for NIfTI seg structures. Items deferred:

- [ ] **Smoke-test on real data**: load DICOM CT + RTSTRUCT + RTDose,
      navigate to DVH tab (`Ctrl+5`), confirm structure list populates,
      curves render with the right colours, and metrics table shows
      reasonable values for at least one structure (compare against a
      known-good DVH from another tool — e.g. dicompyler GUI).
- [ ] **Mask-fallback path**: load a NIfTI seg, navigate to DVH tab,
      confirm a curve is computed (may differ from a contour-based
      reference because of mask discretisation; that's expected).
- [ ] **Live refresh**: today the DVH refreshes only on tab `showEvent`
      and the manual Refresh button. If you change the Reference
      Point or Prescription Dose, you must re-enter the DVH tab to
      see the update. Consider adding a Qt signal from CTViewerPanel
      when its dose state changes (e.g. `dose_state_changed = Signal()`)
      and connect it in `DVHPanel._build`.
- [ ] **Bin width control**: mask-fallback uses a hard-coded 1000 bins
      from 0 to `max(dose × 1.05, Rx × 1.5)`. Consider a sidebar
      spinner if you want finer/coarser histograms for differential
      DVH plots.
- [ ] **D-something / V-something configurability**: the metrics table
      hard-codes D95, D2cc, V_Rx. Consider a column-config dialog
      (D5, D50, D90, D98, D99, V20Gy, etc.).
- [ ] **PNG export**: currently only CSV. Add `figure.savefig(path)`
      via the Export button or a separate "Save figure…" entry.
- [ ] **Cache RTSTRUCT-path DVHs across recomputes** — `dvhcalc.get_dvh`
      is cheap on a mouse phantom but can be slow on full clinical
      structures. If recompute becomes noticeable, cache by
      (rtstruct_id, dose_id, roi_number) and only rescale bins on
      ref-point / scale changes.
- [ ] **NIfTI ↔ RTSTRUCT consistency check**: if the same anatomy is
      loaded both ways, compare DVHs as a sanity test (mask path
      should be close to contour path within a few %).

---

# TODO — Phase Space mode follow-ups

Things you (the user) need to handle yourself before the Phase Space beam-
source mode can be considered production-ready. Code-side scaffolding is in
place — these are decisions and verification steps that need real TOPAS,
real `.phsp` data, or domain judgment.

## Validation against real TOPAS

- [ ] Run `phsp_template_default.txt` end-to-end with a real `.phsp` and
      confirm TOPAS accepts the rendered run-file. Likely tweaks:
  - [ ] Confirm `s:So/PhaseSpaceSource/Component = "World"` is correct for
        your source placement (or whether you need a dedicated TsBox/Group
        positioned at the SAD).
  - [ ] Confirm `EnableUncertaintyScoring` is the right flag name in your
        TOPAS version (some builds use different casing / scope).
  - [ ] Verify `PhaseSpaceFileName` should be the **stem only** (no `.phsp`)
        — current implementation strips the extension. Adjust
        `_render_phsp_template()` in [panels/monte_carlo.py](panels/monte_carlo.py)
        if your TOPAS expects the full path.
  - [ ] Decide whether `i:Ts/NumberOfThreads = 0` (auto) is OK on your
        machine; some clusters require an explicit count.

## Template content decisions

- [ ] Add a `TsAperture` block to `phsp_template_default.txt` if you want
      aperture injection to work in phsp mode (right now `_inject_aperture`
      will raise `RuntimeError` because the default template has no
      `s:Ge/<Name>/Type = "TsAperture"`).
- [ ] Decide whether the template should reference `MousePhantomCT`
      hard-coded as the default `DicomDirectory`, or be empty (FLASH
      overwrites it at run time via `_update_dicom_directory`).
- [ ] Pick a real output naming scheme for `s:Sc/DoseOnCTGrid/OutputFile`.
      The template currently uses `dose_phsp`, which gets timestamp-suffixed
      by `_update_output_filenames`. Confirm that's what you want.
- [ ] Choose whether to include a physics list block (`Ph/Default/Modules`),
      kill cuts, range cuts, etc. — current template defers to TOPAS
      defaults.

## UX / feature gaps

- [ ] Histories Custom… input is `QInputDialog.getInt` with max 10¹². If
      you want scientific notation entry (e.g. `5e8`), swap to `getText`
      with a parser.
- [ ] No drag-and-drop for `.phsp` or template files yet — only file dialog.
- [ ] No "Edit Template" button analogous to `_btn_edit_param`. Consider
      whether you want one.
- [ ] Aperture injection in phsp mode writes to the template **in place**
      (with `.bak`). Decide whether you want a copy-on-first-edit pattern
      like `_ensure_param_copy` so the user-picked template stays pristine.
- [ ] No visual indication while a run is in progress that the temp file
      exists / where it is. If a run hangs, the user has to know to look
      next to the template.

## Collimator / BEV integration

- [ ] If `CollimatorPanel` is supposed to drive phase-space runs (auto-
      extract aperture → run TOPAS in phsp mode), wire that up. Currently
      `set_aperture_file(...)` only injects into `_active_param_path()` —
      this does the right thing but nothing automates the run.
- [ ] Decide how DICOM-shift (`dicom_shift_cm` arg in `_inject_aperture`)
      should behave when the aperture is loaded against a template that
      lacks `d:Ge/Patient/TransX/Y` lines. `_set_topas` will append them,
      but you may want them in a specific section.

## Testing

- [ ] Add a unit test that calls `_render_phsp_template()` against a fixture
      template + fixture phsp path and asserts the substituted contents
      byte-for-byte. (No tests exist for `monte_carlo.py` yet.)
- [ ] Add a smoke test for the missing-placeholder error path.
- [ ] Manually verify temp-file cleanup on: success, user Stop (-9/-15),
      crash exit, `Popen` failure, validation failure.

## Documentation

- [ ] Once a phsp run has been demonstrated end-to-end, capture a short
      "Phase Space mode" walkthrough (5–6 lines) and add it to the README
      or a new `docs/` page.

---

# TODO — Collimator / Aperture section in MonteCarloPanel

The plan is at
`/Users/joeys/.claude/plans/collimator-aperture-section.md`. These are the
items only you can decide / verify before or while implementing.

## Things the spec assumed that aren't true

- [ ] **`extract_contour_bev` does not exist** on `CTViewerPanel`. The
      BEV-extraction logic is in `CollimatorPanel._on_extract_bev`
      ([panels/collimator.py:739](panels/collimator.py)). Decide whether
      you want to:
      (a) extract a shared helper from CC and call it from MC (plan's
          recommendation), or
      (b) move the whole pipeline into a third location (e.g.
          `utils.py` or a new `aperture.py`), or
      (c) duplicate the math in MC (not recommended).
- [ ] **`apply_margin_and_simplify` operates in mm, not cm** (the spec
      said cm). All `.ap` files are mm. Confirm this is what you want for
      the premade files too.
- [ ] **X is negated on write** in CC's `_write_ap_file`
      ([panels/collimator.py:1042](panels/collimator.py)) to match TOPAS
      patient-frame conventions. Decide whether the **premade** `.ap`
      files should also be authored with X negated (so they apply
      verbatim) or pre-negation (so they get flipped at load time like
      CC does). Plan assumes "already negated, written directly" —
      double-check.

## Premade aperture decisions

- [ ] Approve the proposed shapes / sizes (mm):
  - whole_abdomen: rounded rectangle 300×200
  - whole_brain: ellipse 180×220
  - bilateral_lung: rounded rectangle 280×180
  - unilateral_lung: rectangle 160×180, +80 mm X offset
  - subcutaneous: ellipse 80×60
  These are not clinical — they're geometric placeholders. Replace any
  before clinical use.
- [ ] Decide whether unilateral lung should be left-side (+X) or
      right-side (−X). TOPAS-X corresponds to patient-LPS-X negated; pick
      one and stick with it.
- [ ] Decide whether premade files should be regenerable from a script
      committed to `scripts/` (reproducibility) or hand-curated text
      files.

## PTV-from-contour flow

- [ ] Today CollimatorPanel **already** does PTV→BEV→.ap and pushes the
      result to MC via `set_aperture_file(...)`. Decide: is the new MC
      "From PTV Contour" button intended to replace that workflow, or
      coexist with it? If coexist, document for users which one to use.
- [ ] DICOM shift: CC computes a `dicom_shift_cm` and passes it through
      `set_aperture_file`. The new MC PTV path should do the same — but
      verify the centroid math matches if the helper is moved/changed.
- [ ] Decide whether the temp file path
      `data/apertures/temp_ptv_contour.ap` should be reused (overwritten
      each click) or timestamped per click. Plan assumes overwrite.
- [ ] Decide whether margin units stay mm or expose a cm option. Spec
      said mm, range 0–30, step 0.5 — confirm.

## UX / structure list refresh

- [ ] The `refresh_structure_list()` hook fires from CT viewer's
      `_add_structures_to_list`. Confirm that's the only place
      structures appear; if NIfTI seg loading uses a different path,
      both need the hook.
- [ ] Decide whether MC should also clear its PTV combo if the user
      *removes* a structure. Today CC and MC both ignore removals.

## Testing

- [ ] Manual: run all five premade options against `MousePhantomCT` and
      confirm the dose distribution makes sense. Compare to a CC-derived
      aperture for the same anatomy as a sanity check.
- [ ] Add a unit test for `extract_bev_polygon_mm` once it's a pure
      helper. No tests for `_on_extract_bev` exist today.

## Documentation

- [ ] Once the section is implemented, update [CLAUDE.md](CLAUDE.md)
      under "Monte Carlo panel" with a brief description of the three
      aperture sources, the premade catalog, and the PTV margin spinner
      semantics.

---

# TODO — Reference Point / Dose Normalization follow-ups

The Reference Point feature is implemented in
[panels/ct_viewer.py](panels/ct_viewer.py) under `_update_ref_point_dose`
and friends. Items deferred to future work:

- [ ] **MC auto-load hook**: when `_on_sim_finished` in
      [panels/monte_carlo.py](panels/monte_carlo.py) is extended to
      auto-load the resulting RTDose into the CT viewer, the existing
      `_on_load_rtdose_path()` already calls `_update_ref_point_dose()`
      at the end, so normalization will follow automatically. If the
      auto-load path bypasses `_on_load_rtdose_path`, add a manual
      `self.app.ct_panel._update_ref_point_dose()` after the load.
- [ ] **DVH integration**: when [panels/dvh.py](panels/dvh.py) is
      implemented, route DVH histogram bins from
      `CTViewerPanel.dose_image` (the normalized VTK volume), not from
      `_dose_raw` directly. See the module-level TODO comment in
      `dvh.py`.
- [ ] **Persist last ref point**: optionally save `ref_point_world`,
      `ref_anchor_mode`, `ref_structure_name`, etc. in
      `~/.ct_viewer/ref_point.json` so the user's normalization survives
      app restarts. Tie to the loaded CT path so a different patient
      doesn't inherit a stale point.
- [ ] **Smoke tests**:
  - [ ] Load `MousePhantomCT`, load any RTDose, click "Set Ref Point",
        click axial view → marker appears in all 4 viewports, label
        shows ROI mean + scale, color wash rescales.
  - [ ] Switch Anchor → "Structure centroid", pick a structure →
        marker moves to centroid, label updates.
  - [ ] Switch Anchor → "Structure DVH stat", pick a structure, set
        D95 + Target = 95.0 % → label shows D95 in Gy and rescaled wash.
  - [ ] Change Prescription Dose, Radius, Target % → all propagate
        without reload.
  - [ ] Load a different RTDose with different origin/spacing →
        anchor value re-computes against the new grid.

---

# TODO — Preview Geometry (Qt) follow-ups

The "Preview Geometry (Qt)" button is implemented in
[panels/monte_carlo.py](panels/monte_carlo.py) (`_on_preview_geometry`).
Items left for verification and polish:

- [ ] Smoke-test against a real TOPAS install on macOS in both **Param**
      and **PHSP** modes. Confirm the Qt visualizer pops up within a few
      seconds and that the 20-history preview renders the expected
      geometry/beam/aperture.
- [ ] Verify `b:Ts/PauseBeforeQuit = "true"` is the correct directive
      for the installed TOPAS version. Some builds use
      `Ts/PauseAtEndOfSession` or different casing — if the Qt window
      closes immediately after the 20 histories finish, this is why.
- [ ] Decide whether to also clean up `*_qt_preview.txt` on app exit
      (currently only cleaned at the start of the next preview click,
      via `self._qt_preview_file.unlink(missing_ok=True)`).
- [ ] Consider exposing the 20-history preview count as a sidebar
      spinner (or a small QInputDialog) for users who want denser
      geometry preview.
- [ ] Decide whether killing the parent FLASH app should also kill any
      running `self.preview_process`. Today the Qt visualizer is
      fire-and-forget and survives parent exit on POSIX.

---

# TODO — Collimator / Aperture section follow-ups (post-implementation)

The two-mode section (Premade + Custom) is implemented in
[panels/monte_carlo.py](panels/monte_carlo.py). PTV-from-contour was
intentionally omitted — that workflow lives in the CC tab and the file
it generates is loaded here as a Custom Aperture File. These items still
need your attention:

## Premade aperture realism

- [ ] The six `.ap` files in
      [data/apertures_templates/](data/apertures_templates/) are
      **geometric placeholders** (clinical-scale rectangles/ellipses,
      not anatomy-derived). Replace with real apertures before any
      clinical/published run:
      - whole_abdomen.ap (rounded rect 300×200 mm)
      - whole_brain.ap (ellipse 180×220 mm)
      - bilateral_lung.ap (rounded rect 280×180 mm)
      - unilateral_lung_left.ap (rect 160×180 mm at X = −80 mm)
      - unilateral_lung_right.ap (rect 160×180 mm at X = +80 mm)
      - subcutaneous.ap (ellipse 80×60 mm)
- [ ] Mouse-phantom note: the existing files in
      [data/apertures_custom/](data/apertures_custom/) are mouse-scale
      (~10–30 mm). Decide whether to also ship a mouse-scale set
      (e.g. `whole_abdomen_mouse.ap`) so the premade combo is useful
      against `MousePhantomCT`.
- [ ] X is **pre-negated** in these files (matches CC's TOPAS-frame
      convention). If you ever change CC's X convention, regenerate
      these.

## UX gaps

- [ ] Premade combo has a sentinel "— Select premade —" at index 0 so
      opening the panel doesn't auto-inject. Decide whether you'd rather
      auto-apply the last-used premade on startup.
- [ ] No "preview the polygon" plot for premades. Could add a tiny
      matplotlib/QPainter preview underneath the combo so users know
      what they're picking before injection runs.
- [ ] Switching the radio doesn't undo the currently injected aperture —
      injection is sticky. Confirm that's the intended behavior.

## Smoke tests to run

- [ ] Start app, MC tab → confirm "Collimator / Aperture" group appears
      above Run/Stop with two radios + stacked panel.
- [ ] Premade: pick each of the six → console prints
      `Aperture '<file>.ap' applied to N TsAperture component(s)…` and
      `_lbl_aperture` updates.
- [ ] Custom: switch radio → click Load .ap… → behavior identical to
      previous build.
- [ ] Confirm both modes still inject correctly when MC is in Phase
      Space mode (template path is the active target).
- [ ] Delete one premade file and click it → expect MessageBox warning,
      no crash, combo reverts to sentinel.

## Documentation

- [ ] Update [CLAUDE.md](CLAUDE.md) "Monte Carlo panel" with the new
      Collimator/Aperture group: two sources, the six premade entries,
      and the pre-negated X convention.

---

# TODO — UHDR / Dose Rate Map follow-ups

The DRVH panel and dose-rate CT display are implemented in
[panels/dvh.py](panels/dvh.py) and [panels/ct_viewer.py](panels/ct_viewer.py).

## Formulas implemented — verify against your data

### Mean Dose Rate (MDR) — primary UHDR metric

```
T_total = (N_p − 1) / PRF + τ          [seconds]
MDR(x)  = D(x) / T_total               [Gy/s per voxel]
```

- Reference: Farr et al. 2022, Med. Phys., doi:10.1002/mp.15659 (PMC9544515)
- **UHDR threshold**: MDR ≥ 40 Gy/s (consensus; see also Montay-Gruel 2021)
- **Single-pulse case** (N_p = 1): T_total = τ, so MDR = DPP / τ = IDR ✓

### Instantaneous Dose Rate (IDR) — reported in status label only

```
DPP(x) = D(x) / N_p                    [Gy per pulse per voxel]
IDR(x) = DPP(x) / τ                    [Gy/s; typically kGy/s range]
```

IDR is NOT used for UHDR classification — MDR is. IDR is shown in the
DRVH status label for reference.

### Isodose contour basis in dose-rate mode

```
Rx_DR = prescription_dose / T_total    [Gy/s]
```

Contour levels (e.g. 95 %) are expressed as % of Rx_DR, so `95 % — X Gy/s`
means "voxels receiving 95 % of the prescribed dose rate".

## Units used throughout — confirm these match your workflow

| Parameter | Unit | Widget | Default | Typical range |
|-----------|------|--------|---------|---------------|
| PRF | Hz | `_prf_spin` | 10 Hz | 5–200 Hz |
| Pulse duration τ | **µs** | `_pulse_us_spin` | 3.0 µs | 0.5–4 µs |
| No. pulses N_p | — | `_n_pulses_spin` | 1 | 1–1000s |
| UHDR threshold | Gy/s | `_uhdr_spin` | 40 Gy/s | 40 Gy/s (consensus) |
| MDR per voxel | Gy/s | computed | — | 0–600 Gy/s |
| V_UHDR | % | metrics table | — | 0–100 % |

- [ ] **Confirm τ = 3 µs default** matches your LINAC (Mobetron: 0.5–4 µs,
      typical 3 µs; eRT6: similar).
- [ ] **Confirm PRF default** of 10 Hz is appropriate (Mobetron: 5–90 Hz).
- [ ] **Confirm UHDR threshold** of 40 Gy/s. Some groups use 100 Gy/s
      or site-specific thresholds — the `_uhdr_spin` is user-adjustable.

## Smoke tests

- [ ] **DRVH computation.** Load CT + RTDose + RTStruct, compute DVH, then
      set PRF=100 Hz, τ=3 µs, N_p=1. Click "Compute DRVH".
  - T_total should = (1-1)/100 + 3e-6 = 3 µs = 3×10⁻⁶ s.
  - MDR = dose / 3e-6. For a 2 Gy voxel: MDR = 666,667 Gy/s.
  - V_UHDR should be near 100 % for any dose-loaded structure.
  - Status label should show `τ 3.00 µs`.
- [ ] **Multi-pulse check.** Set PRF=100, τ=3 µs, N_p=10.
  - T_total = 9/100 + 3e-6 ≈ 0.09 s.
  - MDR = dose / 0.09. For 2 Gy: MDR ≈ 22.2 Gy/s (below UHDR).
  - V_UHDR should drop to near 0 % for typical phantom doses.
- [ ] **Dose Rate – Wash display.** Select "Dose Rate – Wash" in CT viewer
      dose combo. Confirm color wash reflects dose rate values (Gy/s), not
      dose (Gy). Switching back to "Color wash" should restore Gy values.
- [ ] **Dose Rate – Isodose display.** Select "Dose Rate – Isodose".
  - Legend header should read `Dose Rate (% of Rx DR)`.
  - Each entry should read `XX % — YYY.YY Gy/s`.
  - Contour positions should differ from the dose isodose contours.
- [ ] **PDF export includes DRVH page.** After computing DRVH, click
      "Export PDF…". Open the PDF — page 1 = DVH, page 2 = DRVH with
      UHDR threshold line and shaded region, correct `Gy/s` axis labels,
      and `V_UHDR` in legend.

## Known limitations / open questions

- [ ] **Spatial dose rate heterogeneity.** The current model assumes the
      entire dose distribution is delivered in the same T_total. In reality,
      scanning or moving fields have position-dependent delivery times — not
      relevant for broad-beam electron FLASH but worth noting for future work.
- [ ] **IDR not histogrammed.** IDR values are computed per-structure mean
      only (shown in status label). If you need a per-voxel IDR distribution,
      a separate IDRVH would be needed. Low priority for electron FLASH where
      MDR is the primary metric.
- [ ] **DPP not displayed per-voxel.** Dose per pulse is shown as a mean in
      the status label. Per-voxel DPP distribution follows the same spatial
      pattern as dose (DPP = dose / N_p), so no separate panel is needed.
- [ ] **Session save/load.** DRVH beam parameters (PRF, τ, N_p, threshold)
      are NOT currently saved in study YAML files. Add to `session.py`
      `save_study` / `load_study` if you want these to persist across sessions.

## Documentation

- [ ] Add a "DRVH / Dose Rate" section to [CLAUDE.md](CLAUDE.md) describing
      the MDR formula, the beam parameter inputs, and the two CT display modes.
- [ ] Add the UHDR threshold reference (Favaudon 2014, Vozenin 2019) to any
      in-app tooltip or help text so collaborators understand where 40 Gy/s
      comes from.
