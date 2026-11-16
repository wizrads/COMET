"""The CT viewer split into panels/ct/ is a pure move.

Checks every attribute of the old one-file CTViewerPanel still exists, the
old import path still works, no mixin file grows past 1000 lines, and dose
normalization gives the same numbers it gave before the split.
"""

import glob
import os

import pytest

from test_ui_smooth import REPO, _app, _settle  # noqa: E402  (sets up Qt/VTK)

from main_window import MainWindow  # noqa: E402
from panels.ct_viewer import CTViewerPanel  # noqa: E402

SNAPSHOT = os.path.join(REPO, "tests", "ct_method_snapshot.txt")
DATA = os.path.join(REPO, "data")

# Recorded on the unsplit panels/ct_viewer.py (commit 18a3832).
BASELINE = {
    "dose_scale": 14323939.815,
    "max_dose": 420.830810546875,
    "anchor": 1.3264507003896142e-07,
    "d95": 0.0,
}


def test_all_methods_still_present():
    with open(SNAPSHOT) as f:
        names = [line.strip() for line in f if line.strip()]
    missing = [n for n in names if not hasattr(CTViewerPanel, n)]
    assert not missing, f"lost in the split: {missing}"


def test_shim_import():
    from panels.ct_viewer import (  # noqa: F401
        PRESET_KEYS, WINDOWING_PRESETS, CTViewerPanel, _VtkArea,
    )
    import panels.ct.panel

    assert CTViewerPanel is panels.ct.panel.CTViewerPanel


def test_no_file_too_long():
    files = glob.glob(os.path.join(REPO, "panels", "ct", "*.py"))
    assert files, "panels/ct/ does not exist yet"
    lengths = {os.path.basename(p): sum(1 for _ in open(p)) for p in files}
    assert all(n <= 1000 for n in lengths.values()), lengths


def normalization_numbers():
    """Load CT + seg + dose, normalize the first structure's mean dose to
    95 % of 2 Gy through the sidebar widgets, and return the numbers.

    (Mean, not D95: this test dose is sparse, so D95 of either structure is
    0 Gy and normalizing on it would leave nothing to compare.)"""
    app = _app()
    w = MainWindow()
    ct = w.ct_panel
    ct._load_path(os.path.join(DATA, "MousePhantomCT"))
    ct._on_load_nifti_seg_path(os.path.join(DATA, "testContours.nii.gz"))
    ct._on_load_rtdose_path(os.path.join(DATA, "dose_20260504_155516.dcm"))
    _settle(app)
    first = sorted(ct.structures)[0]
    ct.ref_anchor_combo.setCurrentIndex(2)          # "Structure DVH stat"
    ct.ref_structure_combo.setCurrentText(first)
    ct.ref_dvh_stat_combo.setCurrentText("Mean")
    ct.ref_target_spin.setValue(95.0)
    ct.prescription_dose_spin.setValue(2.0)
    ct._update_ref_point_dose(interactive=False)
    numbers = {
        "dose_scale": ct.dose_scale_spin.value(),
        "max_dose": ct._max_dose,
        "anchor": ct.ref_point_anchor_value,
        "d95": ct._compute_dvh_stat(first, "D95")[0],
    }
    ct.cleanup()
    w.close()
    return numbers


@pytest.mark.skipif(
    not (
        os.path.isdir(os.path.join(DATA, "MousePhantomCT"))
        and os.path.isfile(os.path.join(DATA, "testContours.nii.gz"))
        and os.path.isfile(os.path.join(DATA, "dose_20260504_155516.dcm"))
    ),
    reason="Local MousePhantomCT baseline fixtures not present in data/",
)
def test_normalization_numbers_unchanged():
    got = normalization_numbers()
    for key, want in BASELINE.items():
        assert got[key] == pytest.approx(want, rel=1e-9), key


if __name__ == "__main__":
    print(normalization_numbers())
