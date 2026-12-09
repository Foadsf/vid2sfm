# SPDX-License-Identifier: Apache-2.0
"""MVVM layering, ViewModel behaviour headless, and an offscreen smoke test of the Studio window."""

import ast
import os
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1] / "vid2sfm"
pytest.importorskip("PySide6")


def _imports(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


def test_layering_model_has_no_qt_and_viewmodel_only_qtcore():
    for mod in ("model.py", "pipeline.py", "scene.py", "rsba.py", "sfm.py", "turntable.py", "export.py"):
        assert not any(i.startswith("PySide6") for i in _imports(PKG / mod)), mod
    vm = {i for i in _imports(PKG / "viewmodel.py") if i.startswith("PySide6")}
    assert vm == {"PySide6.QtCore"}, vm


@pytest.fixture()
def vm():
    from PySide6.QtWidgets import QApplication  # a QApplication so the GUI test can share the process
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from vid2sfm.viewmodel import MainViewModel
    return MainViewModel()


def test_license_gate_blocks_noncommercial_until_override(vm):
    assert not vm.isLicenseBlocked
    vm.sfmAlgo = "mast3r"
    assert vm.isLicenseBlocked and vm.spdxBadgeText.startswith("BLOCKED")
    assert not vm.canStart
    vm.allowNonCommercial = True
    assert not vm.isLicenseBlocked and "Override" in vm.spdxBadgeText


def test_presets_and_custom_edits(vm):
    vm.applyPresetCommand("turntable_object")
    assert vm.presetId == "turntable_object" and vm.turntableMode and vm.readoutFraction == 0.0
    vm.readoutFraction = 1.7  # clamped
    assert vm.readoutFraction == 1.0 and vm.presetId == "custom"
    vm.toggleExportFormatCommand("mesh", "step", False)
    assert "step" not in vm.selected_mesh_formats
    vm.toggleExportFormatCommand("mesh", "dwg", True)  # unknown format ignored
    assert "dwg" not in vm.selected_mesh_formats


def test_demo_pick_measure_and_metric_calibration(vm):
    vm.loadSyntheticDemoCommand()
    p = vm.latest_payload
    assert p.camera_count == 24 and p.triangle_count > 1000 and p.mesh_vbo.shape[1] == 13
    # chart -> camera mapping
    vm.selectCameraByDiagnosticIndexCommand(4)
    assert vm.selectedCameraIndex >= 0 and vm.selectedDiagnosticIndex == 4
    # ray-pick a camera: aim at its optical centre from outside
    rec = vm.store.camera_records[10]
    o = np.asarray(rec.optical_center) * 3.0
    vm.pickViewportRayCommand(o, np.asarray(rec.optical_center) - o)
    assert vm.selectedCameraIndex == 10
    # measure two surface points along rays that hit the torus, then calibrate to millimetres
    vm.activeTool = "measure_scale"
    c = np.asarray(p.bbox_center)
    for target in (c + np.array([p.bbox_radius * 0.55, 0, 0]), c - np.array([p.bbox_radius * 0.55, 0, 0])):
        o = target + np.array([0.0, -10.0, 0.0])
        vm.pickViewportRayCommand(o, target - o)
    assert vm.hasTwoRulerPoints, vm.statusBanner
    d0 = vm.measuredDistance
    vm.applyMetricScaleCommand(250.0)
    assert vm.isMetricCalibrated and vm.unitName == "mm"
    assert abs(vm.measuredDistance - 250.0) < 1e-6 * 250
    p2 = vm.latest_payload
    assert abs(p2.bbox_radius / p.bbox_radius - 250.0 / d0) < 1e-3 * (250.0 / d0)


def test_align_and_trim_platter_on_demo(vm):
    vm.loadSyntheticDemoCommand()
    vm.alignAndCropPlatterCommand()
    assert vm.isCanonicalTurntable, vm.statusBanner
    assert vm.latest_payload.up_axis == "+Z"


@pytest.mark.gui
def test_control_channel_reads_back_and_refuses(tmp_path):
    """The automation pipe the desktop driver uses: every reply carries state; bad requests are refused."""
    import json
    import uuid

    from PySide6.QtNetwork import QLocalSocket
    from PySide6.QtWidgets import QApplication

    from vid2sfm import studio

    app = QApplication.instance() or QApplication([])
    w = studio.StudioWindow(studio.MainViewModel())
    name = f"vid2sfm-test-{uuid.uuid4().hex[:8]}"
    w.control = studio.StudioControlServer(w, name)
    w.vm.loadSyntheticDemoCommand()
    sock = QLocalSocket()
    sock.connectToServer(name)
    for _ in range(200):
        app.processEvents()
        if sock.state() == QLocalSocket.ConnectedState:
            break
    assert sock.state() == QLocalSocket.ConnectedState

    def call(**req):
        sock.write((json.dumps(req) + "\n").encode())
        sock.flush()
        buf = b""
        for _ in range(2000):
            app.processEvents()
            sock.waitForReadyRead(5)
            buf += bytes(sock.readAll())
            if buf.endswith(b"\n"):
                return json.loads(buf)
        raise TimeoutError(req)

    st = call(op="state")["state"]
    assert st["camera_count"] == 24 and st["renderStyle"] == "cad_lit_wire"
    assert call(op="set", prop="renderStyle", value="heatmap")["state"]["renderStyle"] == "heatmap"
    assert call(op="select_camera", index=5)["state"]["selectedCameraIndex"] == 5
    bad = call(op="set", prop="outputDir", value="C:/")
    assert not bad["ok"] and "not settable" in bad["error"]
    assert not call(op="nope")["ok"]
    g = call(op="grab", path=str(tmp_path / "w.png"))
    assert g["ok"] and (tmp_path / "w.png").stat().st_size > 1000
    sock.disconnectFromServer()
    w.close()


@pytest.mark.gui
def test_studio_window_renders(tmp_path):
    if os.environ.get("VID2SFM_SKIP_GUI"):
        pytest.skip("VID2SFM_SKIP_GUI set")
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from vid2sfm import studio

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication.instance() or QApplication([])
    studio.apply_dark_palette(app)
    w = studio.StudioWindow(studio.MainViewModel())
    w.vm.loadSyntheticDemoCommand()
    w.resize(1400, 860)
    w.show()
    shots = {}

    def grab():
        for mode in studio.MODE_INDEX:
            w.vm.renderStyle = mode
            app.processEvents()
            shots[mode] = w.viewport.grabFramebuffer()
        app.quit()

    QTimer.singleShot(1200, grab)
    app.exec()
    w.close()
    if not w.viewport.gl_info:
        pytest.skip("no OpenGL 3.3 core context on this host")
    means = {}
    for mode, img in shots.items():
        img = img.convertToFormat(img.Format.Format_RGB888)
        arr = np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes()).reshape(img.height(), img.bytesPerLine())
        arr = arr[:, : img.width() * 3].reshape(img.height(), img.width(), 3)
        centre = arr[arr.shape[0] // 3: 2 * arr.shape[0] // 3, arr.shape[1] // 3: 2 * arr.shape[1] // 3]
        means[mode] = centre.reshape(-1, 3).mean(0)
        assert centre.std() > 8.0, f"{mode}: viewport centre is flat — nothing rendered"
    # the shading modes must actually differ from one another
    keys = list(means)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert np.abs(means[keys[i]] - means[keys[j]]).sum() > 1.0, (keys[i], keys[j])
