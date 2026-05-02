"""Home panel — landing page with workspace status, recent files, and quick actions."""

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
        root.setContentsMargins(48, 36, 48, 36)
        root.setSpacing(24)

        # ── Header ──────────────────────────────────────────────────────────
        title = QLabel("CT Viewer")
        title.setAlignment(Qt.AlignCenter)
        f = title.font()
        f.setPointSize(32)
        f.setBold(True)
        title.setFont(f)
        root.addWidget(title)

        subtitle = QLabel("Medical Imaging — DICOM · NIfTI · RTStruct · RTDose")
        subtitle.setAlignment(Qt.AlignCenter)
        root.addWidget(subtitle)

        # ── Middle row: status | recent files ───────────────────────────────
        mid = QHBoxLayout()
        mid.setSpacing(20)

        # Workspace status
        status_box = QGroupBox("Workspace")
        sg = QGridLayout(status_box)
        sg.setSpacing(8)

        for row, caption in enumerate(("CT Volume:", "Structures:")):
            sg.addWidget(QLabel(caption), row, 0)

        self._ct_status = QLabel("Not loaded")
        self._struct_status = QLabel("0 structures")
        sg.addWidget(self._ct_status, 0, 1)
        sg.addWidget(self._struct_status, 1, 1)
        sg.setRowStretch(2, 1)

        mid.addWidget(status_box, 1)

        # Recent files
        recent_box = QGroupBox("Recent Files")
        rg = QVBoxLayout(recent_box)
        rg.setSpacing(4)

        self._recent_btn_lists = {}
        for category, label in (("ct", "CT / NIfTI"), ("seg", "Segmentation")):
            hdr = QLabel(label)
            hf = hdr.font()
            hf.setBold(True)
            hdr.setFont(hf)
            rg.addWidget(hdr)
            btns = []
            for _ in range(self.app.recents.max_items):
                b = QPushButton()
                b.setFlat(True)
                b.setStyleSheet("QPushButton { text-align: left; }")
                b.setVisible(False)
                b.clicked.connect(self._make_recent_handler(category, b))
                rg.addWidget(b)
                btns.append(b)
            self._recent_btn_lists[category] = btns
            rg.addSpacing(6)

        mid.addWidget(recent_box, 2)
        root.addLayout(mid)

        # ── Action buttons ───────────────────────────────────────────────────
        actions = QHBoxLayout()
        actions.setSpacing(12)

        def _btn(text, slot, default=False):
            b = QPushButton(text)
            b.setDefault(default)
            b.clicked.connect(slot)
            actions.addWidget(b)

        _btn("Load CT…", self._load_ct, default=True)
        _btn("Load NIfTI Seg…", self._load_nifti_seg)
        _btn("Load RTStruct…", self._load_rtstruct)
        _btn("Open CT Viewer →", lambda: self.app.navigate_to(1), default=True)

        root.addLayout(actions)
        root.addStretch()

        self.refresh_status()

    # ── Status / recents ────────────────────────────────────────────────

    def refresh_status(self):
        """Update workspace status labels and recent-file buttons."""
        ct = self.app.ct_panel
        if ct.image:
            d = ct.image.GetDimensions()
            sp = ct.image.GetSpacing()
            self._ct_status.setText(f"{d[0]}×{d[1]}×{d[2]} vox  |  {sp[0]:.3f} mm")
            self._ct_status.setStyleSheet("color: green;")
        else:
            self._ct_status.setText("Not loaded")
            self._ct_status.setStyleSheet("color: gray;")

        n = len(ct.structures)
        self._struct_status.setText(
            f"{n} structure{'s' if n != 1 else ''} loaded" if n else "0 structures"
        )
        self._struct_status.setStyleSheet("color: green;" if n else "color: gray;")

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
                ct._load_path(path)
                self.app.navigate_to(1)
            else:
                self.app.navigate_to(1)
                if path.endswith((".nii", ".nii.gz")):
                    ct._on_load_nifti_seg_path(path)
                else:
                    ct._on_load_rtstruct_path(path)
        return _handler

    # ── Action button slots ─────────────────────────────────────────────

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
            self.app.ct_panel._load_path(path)
            self.app.navigate_to(1)

    def _load_nifti_seg(self):
        self.app.activateWindow()
        if not self.app.ct_panel.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open NIfTI Segmentation", "", "NIfTI (*.nii *.nii.gz);;All files (*)"
        )
        if path:
            self.app.recents.add("seg", path)
            self.app.ct_panel._on_load_nifti_seg_path(path)
            self.app.navigate_to(1)

    def _load_rtstruct(self):
        self.app.activateWindow()
        if not self.app.ct_panel.image:
            QMessageBox.warning(self, "No CT", "Load a CT scan first.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open RTStruct DICOM", "", "DICOM (*.dcm *.DCM);;All files (*)"
        )
        if path:
            self.app.recents.add("seg", path)
            self.app.ct_panel._on_load_rtstruct_path(path)
            self.app.navigate_to(1)
