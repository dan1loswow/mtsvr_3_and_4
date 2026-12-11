"""Interface tests that do not require an OpenGL context."""

from __future__ import annotations

import os
from pathlib import Path
import sys

if sys.platform != "win32" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from src.depthmap_converter.app import main_window
from src.depthmap_converter.core.mesh_builder import Mesh


class _ViewerStub(QWidget):
    """Record the main window's viewer calls without creating a GL context."""

    initialization_failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mesh: Mesh | None = None
        self.mode = "solid"
        self.axes_visible = True
        self.grid_visible = True

    def set_mesh(self, mesh: Mesh) -> None:
        self.mesh = mesh

    def set_render_mode(self, mode: str) -> None:
        self.mode = mode

    def reset_camera(self) -> None:
        return None

    def set_axes_visible(self, visible: bool) -> None:
        self.axes_visible = visible

    def set_grid_visible(self, visible: bool) -> None:
        self.grid_visible = visible


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """Create the QApplication required by Qt widgets once per test module."""
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def stub_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the real QOpenGLWidget with an inspectable QWidget stub."""
    monkeypatch.setattr(main_window, "GLViewer", _ViewerStub)


def test_main_window_loads_test_map_and_updates_model_information(qapp: QApplication) -> None:
    """Load the default map and show counts from the resulting Mesh."""
    window = main_window.MainWindow()

    assert window.current_map_index == 0
    assert window.current_mesh is not None
    assert window.viewer.mesh is window.current_mesh
    assert window.current_mesh.vertex_count == 80_492
    assert window.current_mesh.face_count == 159_874
    assert window._info_values["map_name"].text() == "Тестовая карта"
    assert window._info_values["dimensions"].text() == "640 × 480"
    assert window._info_values["vertices"].text() == "80 492"
    assert window._info_values["triangles"].text() == "159 874"
    assert window._info_values["normals"].text() == "80 492"


def test_switching_map_rebuilds_mesh_and_updates_information(qapp: QApplication) -> None:
    """Switch to the variant map and forward the new mesh to the viewer."""
    window = main_window.MainWindow()

    window.map_selector.setCurrentIndex(1)

    assert window.current_map_index == 1
    assert window.current_mesh is window.viewer.mesh
    assert window.current_mesh is not None
    assert window.current_mesh.vertex_count == 39_447
    assert window.current_mesh.face_count == 77_443
    assert window._info_values["map_name"].text() == "Вариант 12"
    assert window._info_values["vertices"].text() == "39 447"
    assert window._info_values["triangles"].text() == "77 443"


def test_render_mode_and_helper_controls_forward_to_viewer(qapp: QApplication) -> None:
    """Change render mode, axes, and grid without rebuilding the mesh."""
    window = main_window.MainWindow()
    loaded_mesh = window.current_mesh

    window.mode_selector.setCurrentIndex(1)
    window.axes_checkbox.setChecked(False)
    window.grid_checkbox.setChecked(False)

    assert window.viewer.mode == "wireframe"
    assert window.viewer.axes_visible is False
    assert window.viewer.grid_visible is False
    assert window.current_mesh is loaded_mesh


def test_missing_startup_map_shows_error_and_keeps_window_alive(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Handle an unavailable DAT file without terminating window creation."""
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append("shown"))

    window = main_window.MainWindow(data_directory=tmp_path)

    assert window.current_mesh is None
    assert window.current_map_index is None
    assert errors == ["shown"]
    assert "Не удалось загрузить" in window.statusBar().currentMessage()


def test_mesh_build_error_is_reported_without_replacing_current_mesh(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the previously loaded map when building the next map fails."""
    window = main_window.MainWindow()
    previous_mesh = window.current_mesh
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append("shown"))
    monkeypatch.setattr(main_window, "build_mesh", lambda _depth_map: (_ for _ in ()).throw(ValueError("bad map")))

    loaded = window.load_map(1)

    assert loaded is False
    assert window.current_mesh is previous_mesh
    assert window.current_map_index == 0
    assert window.map_selector.currentIndex() == 0
    assert errors == ["shown"]


def test_export_button_uses_loaded_mesh_and_vrml_file_dialog(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the existing mesh and a VRML save dialog without rebuilding it."""
    window = main_window.MainWindow()
    mesh = window.current_mesh
    assert mesh is not None
    dialog_calls: list[tuple[str, str, str]] = []
    export_calls: list[tuple[Mesh, Path]] = []
    messages: list[str] = []

    def choose_path(_parent: QWidget, title: str, initial: str, file_filter: str) -> tuple[str, str]:
        dialog_calls.append((title, initial, file_filter))
        return str(tmp_path / "saved-model"), "VRML 1.0 (*.vrml)"

    def fake_export(mesh_arg: Mesh, output_path: str | Path) -> Path:
        export_calls.append((mesh_arg, Path(output_path)))
        return Path(output_path)

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_path)
    monkeypatch.setattr(main_window, "export_vrml", fake_export)
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: messages.append("success"))

    window.export_vrml_button.click()

    assert dialog_calls == [
        ("Экспортировать модель в VRML", str(Path("output") / "DepthMap_Test.vrml"), "VRML 1.0 (*.vrml)")
    ]
    assert export_calls == [(mesh, tmp_path / "saved-model.vrml")]
    assert window.current_mesh is mesh
    assert messages == ["success"]
    assert "saved-model.vrml" in window.statusBar().currentMessage()


def test_export_dialog_cancel_does_not_write(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat cancellation as a no-op."""
    window = main_window.MainWindow()
    calls: list[str] = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: ("", ""))
    monkeypatch.setattr(main_window, "export_vrml", lambda *_args: calls.append("export"))

    window.export_vrml_button.click()

    assert calls == []


def test_export_error_is_shown_to_user(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    """Display the exporter failure text in both the dialog and status bar."""
    window = main_window.MainWindow()
    errors: list[str] = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: ("failed.vrml", ""))
    monkeypatch.setattr(main_window, "export_vrml", lambda *_args: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, message: errors.append(message))

    window.export_vrml_button.click()

    assert len(errors) == 1
    assert "disk full" in errors[0]
    assert "disk full" in window.statusBar().currentMessage()
