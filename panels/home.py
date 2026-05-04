"""Home panel — FLASH TPS landing page (workspace status, recent files, quick actions)."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from panels.base import BasePanel


class HomePanel(BasePanel):
    title = "Home"

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(18)

        title = QLabel("FLASH TPS")
        title.setAlignment(Qt.AlignCenter)
        f = title.font()
        f.setPointSize(28)
        f.setBold(True)
        title.setFont(f)
        root.addWidget(title)

        mid = QHBoxLayout()
        mid.setSpacing(16)

        status_box = QGroupBox("Workspace Status")
        sg = QGridLayout(status_box)
        sg.setHorizontalSpacing(12)
        sg.setVerticalSpacing(8)

        rows = (
            ("CT Volume:",  "_ct_status",     "Not loaded"),
            ("Dose:",       "_dose_status",   "Not loaded"),
            ("Structures:", "_struct_status", "Not loaded"),
            ("AI Model:",   "_ai_status",     "No model"),
        )
        for r, (caption, attr, default_text) in enumerate(rows):
            cap = QLabel(caption)
            cf = cap.font()
            cf.setBold(True)
            cap.setFont(cf)
            sg.addWidget(cap, r, 0)
            value = QLabel(default_text)
            setattr(self, attr, value)
            sg.addWidget(value, r, 1)
        sg.setColumnStretch(1, 1)
        sg.setRowStretch(len(rows), 1)
        mid.addWidget(status_box, 1)

        recent_box = QGroupBox("Recent Files")
        rh = QHBoxLayout(recent_box)
        rh.setSpacing(16)

        self._recent_btn_lists = {}
        recent_columns = (
            ("ct",       "CT Data"),
            ("dose",     "Dose Files"),
            ("rtstruct", "RT Structs"),
        )
        for category, label in recent_columns:
            col = QVBoxLayout()
            col.setSpacing(2)
            hdr = QLabel(label)
            hf = hdr.font()
            hf.setBold(True)
            hdr.setFont(hf)
            col.addWidget(hdr)
            btns = []
            for _ in range(self.app.recents.max_items):
                b = QPushButton()
                b.setFlat(True)
                b.setStyleSheet(
                    "QPushButton { text-align: left; color: palette(link); }"
                    "QPushButton:hover { text-decoration: underline; }"
                )
                b.setVisible(False)
                b.clicked.connect(self._make_recent_handler(category, b))
                col.addWidget(b)
                btns.append(b)
            col.addStretch()
            self._recent_btn_lists[category] = btns
            rh.addLayout(col, 1)

        mid.addWidget(recent_box, 2)
        root.addLayout(mid)

        actions_box = QGroupBox("Quick Actions")
        ag = QGridLayout(actions_box)
        ag.setHorizontalSpacing(12)
        ag.setVerticalSpacing(8)

        def _go(key):
            return lambda: self.app.navigate_to(key)

        action_buttons = (
            (0, 0, "Load Recent Session", self._load_recent_session),
            (0, 1, "Load CT…",            self._load_ct),
            (1, 0, "Load Dose…",          self._load_dose),
            (1, 1, "Load RTSTRUCT…",      self._load_rtstruct),
            (2, 0, "Open CT Viewer",      _go("ct")),
            (2, 1, "Open Collimator",     _go("cc")),
            (3, 0, "Open Monte Carlo",    _go("mc")),
            (3, 1, "Open AI Panel",       _go("ai")),
        )
        for r, c, text, slot in action_buttons:
            b = QPushButton(text)
            b.clicked.connect(slot)
            ag.addWidget(b, r, c)
        ag.setColumnStretch(0, 1)
        ag.setColumnStretch(1, 1)

        root.addWidget(actions_box)
        root.addStretch()

        self.refresh_status()

    # ── Status / recents ────────────────────────────────────────────────

    def refresh_status(self):
        """Re-read state from the CT panel and recents store, repaint labels."""
        ct = self.app.ct_panel
        loaded_style = "color: green;"
        empty_style = "color: gray;"

        if ct.image:
            d = ct.image.GetDimensions()
            sp = ct.image.GetSpacing()
            self._ct_status.setText(
                f"{d[0]}×{d[1]}×{d[2]} vox  |  {sp[0]:.3f} mm"
            )
            self._ct_status.setStyleSheet(loaded_style)
        else:
            self._ct_status.setText("Not loaded")
            self._ct_status.setStyleSheet(empty_style)

        if ct.dose_image:
            self._dose_status.setText(f"loaded (max {ct._max_dose:.2f} Gy)")
            self._dose_status.setStyleSheet(loaded_style)
        else:
            self._dose_status.setText("Not loaded")
            self._dose_status.setStyleSheet(empty_style)

        n = len(ct.structures)
        if n:
            self._struct_status.setText(
                f"{n} structure{'s' if n != 1 else ''} loaded"
            )
            self._struct_status.setStyleSheet(loaded_style)
        else:
            self._struct_status.setText("Not loaded")
            self._struct_status.setStyleSheet(empty_style)

        self._ai_status.setText("No model")
        self._ai_status.setStyleSheet(empty_style)

        for category, btns in self._recent_btn_lists.items():
            entries = self.app.recents.get(category)
            for i, btn in enumerate(btns):
                if i < len(entries):
                    path = entries[i]
                    label = Path(path).name or path
                    btn.setText(label)
                    btn.setToolTip(path)
                    btn.setVisible(True)
                else:
                    btn.setVisible(False)

    def _make_recent_handler(self, category, btn):
        def _handler():
            path = btn.toolTip()
            if not path:
                return
            ct = self.app.ct_panel
            if category == "ct":
                # Navigate first so the CT panel is laid out before the
                # initial Render — avoids the brief mis-sized viewport.
                self.app.navigate_to("ct")
                ct._load_path(path)
                return
            if not ct.image:
                QMessageBox.warning(self, "No CT", "Load a CT scan first.")
                return
            self.app.navigate_to("ct")
            if category == "rtstruct":
                if path.endswith((".nii", ".nii.gz")):
                    ct._on_load_nifti_seg_path(path)
                else:
                    ct._on_load_rtstruct_path(path)
            elif category == "dose":
                ct._on_load_rtdose_path(path)
        return _handler

    # ── Quick action slots ──────────────────────────────────────────────

    def _load_recent_session(self):
        ct_entries = self.app.recents.get("ct")
        if not ct_entries:
            QMessageBox.information(self, "No recent session", "No recent CT files found.")
            return
        ct = self.app.ct_panel
        # Navigate first so the CT panel lays out before any rendering.
        self.app.navigate_to("ct")
        ct._load_path(ct_entries[0])

        rt_entries = self.app.recents.get("rtstruct")
        if rt_entries:
            path = rt_entries[0]
            if path.endswith((".nii", ".nii.gz")):
                ct._on_load_nifti_seg_path(path)
            else:
                ct._on_load_rtstruct_path(path)

        dose_entries = self.app.recents.get("dose")
        if dose_entries:
            ct._on_load_rtdose_path(dose_entries[0])

    def _load_ct(self):
        self.app.activateWindow()
        msg = QMessageBox(self)
        msg.setWindowTitle("Load CT")
        msg.setText("DICOM folder or NIfTI file?")
        btn_dicom = msg.addButton("DICOM Folder", QMessageBox.YesRole)
        btn_nifti = msg.addButton("NIfTI File", QMessageBox.NoRole)
        msg.addButton(QMessageBox.Cancel)
        msg.exec()
        path = None
        if msg.clickedButton() == btn_dicom:
            path = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
        elif msg.clickedButton() == btn_nifti:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select NIfTI file", "", "NIfTI (*.nii *.nii.gz)"
            )
        if path:
            self.app.recents.add("ct", path)
            # Navigate first so the CT panel is laid out at its final size
            # before _load_path's initial Render runs.
            self.app.navigate_to("ct")
            self.app.ct_panel._load_path(path)

    def _load_dose(self):
        self.app.ct_panel._on_load_rtdose()

    def _load_rtstruct(self):
        self.app.activateWindow()
        if not self.app.ct_panel.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("rtstruct", path)
            self.app.ct_panel._on_load_rtstruct_path(path)
            self.app.navigate_to("ct")
