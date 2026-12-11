"""Main window and controls for loading and viewing depth maps."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh
from src.depthmap_converter.exporters.vrml_exporter import export_vrml

from .gl_viewer import GLViewer


_MAP_OPTIONS = (
    ("Тестовая карта", "DepthMap_Test.dat"),
    ("Вариант 12", "DepthMap_12.dat"),
)


class MainWindow(QMainWindow):
    """Desktop interface for selecting and inspecting depth-map meshes."""

    def __init__(self, data_directory: str | Path | None = None) -> None:
        """Initialize controls and load the test map as the starting model.

        Args:
            data_directory: Optional input directory override, primarily useful
                for installations and automated interface tests.
        """
        super().__init__()
        project_root = Path(__file__).resolve().parents[3]
        self._data_directory = Path(data_directory) if data_directory is not None else project_root / "data"
        self._current_map_index: int | None = None
        self._current_mesh: Mesh | None = None

        self.setWindowTitle("Конвертация карты глубины")
        self.resize(1280, 820)
        self.setMinimumSize(900, 620)
        self._build_ui()
        self._connect_signals()
        self.statusBar().showMessage("Загрузка тестовой карты…")
        self.load_map(0)

    @property
    def current_mesh(self) -> Mesh | None:
        """Return the currently loaded mesh, if loading succeeded."""
        return self._current_mesh

    @property
    def current_map_index(self) -> int | None:
        """Return the index of the most recently loaded map option."""
        return self._current_map_index

    def load_map(self, map_index: int) -> bool:
        """Read, build, and display one selected map, keeping the prior state on error."""
        if not 0 <= map_index < len(_MAP_OPTIONS):
            raise IndexError(f"Неизвестный индекс карты: {map_index}.")

        map_title, filename = _MAP_OPTIONS[map_index]
        file_path = self._data_directory / filename
        try:
            depth_map = read_depth_map(file_path)
            mesh = build_mesh(depth_map)
            self.viewer.set_mesh(mesh)
        except Exception as error:
            message = f"Не удалось загрузить карту «{map_title}» из файла {file_path}:\n{error}"
            self.statusBar().showMessage(message, 10000)
            QMessageBox.critical(self, "Ошибка загрузки карты", message)
            if self._current_map_index is not None:
                self.map_selector.blockSignals(True)
                self.map_selector.setCurrentIndex(self._current_map_index)
                self.map_selector.blockSignals(False)
            return False

        self._current_mesh = mesh
        self._current_map_index = map_index
        self._update_model_information(map_title, mesh)
        self.statusBar().showMessage(f"Загружена карта «{map_title}».")
        if self.map_selector.currentIndex() != map_index:
            self.map_selector.blockSignals(True)
            self.map_selector.setCurrentIndex(map_index)
            self.map_selector.blockSignals(False)
        return True

    def _build_ui(self) -> None:
        """Create the toolbar, OpenGL area, and model information panel."""
        central_widget = QWidget(self)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(14, 14, 14, 10)
        root_layout.setSpacing(12)

        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Карта:"))
        self.map_selector = QComboBox()
        self.map_selector.setObjectName("mapSelector")
        for title, _ in _MAP_OPTIONS:
            self.map_selector.addItem(title)
        self.map_selector.setMinimumWidth(190)
        toolbar.addWidget(self.map_selector)

        toolbar.addSpacing(14)
        toolbar.addWidget(QLabel("Отображение:"))
        self.mode_selector = QComboBox()
        self.mode_selector.setObjectName("renderModeSelector")
        self.mode_selector.addItem("Сплошная поверхность", "solid")
        self.mode_selector.addItem("Каркасная модель", "wireframe")
        self.mode_selector.setMinimumWidth(190)
        toolbar.addWidget(self.mode_selector)

        self.reset_camera_button = QPushButton("Сбросить камеру")
        self.reset_camera_button.setObjectName("resetCameraButton")
        toolbar.addWidget(self.reset_camera_button)
        self.export_vrml_button = QPushButton("Экспортировать в VRML")
        self.export_vrml_button.setObjectName("exportVrmlButton")
        toolbar.addWidget(self.export_vrml_button)
        toolbar.addStretch(1)
        root_layout.addLayout(toolbar)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)
        self.viewer = GLViewer(central_widget)
        self.viewer.setObjectName("glViewer")
        content_layout.addWidget(self.viewer, 1)

        info_panel = QFrame(central_widget)
        info_panel.setObjectName("infoPanel")
        info_panel.setFrameShape(QFrame.Shape.StyledPanel)
        info_panel.setMinimumWidth(250)
        info_panel.setMaximumWidth(310)
        info_layout = QVBoxLayout(info_panel)
        info_layout.setContentsMargins(16, 16, 16, 16)
        info_layout.setSpacing(12)

        heading = QLabel("Информация о модели")
        heading.setStyleSheet("font-size: 16px; font-weight: 600;")
        info_layout.addWidget(heading)
        self._info_values: dict[str, QLabel] = {}
        details = QFormLayout()
        details.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        details.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        for key, title, initial_value in (
            ("map_name", "Карта", "—"),
            ("dimensions", "Размер", "—"),
            ("valid_points", "Допустимые точки", "—"),
            ("vertices", "Вершины", "—"),
            ("triangles", "Треугольники", "—"),
            ("normals", "Нормали", "—"),
        ):
            value = QLabel(initial_value)
            value.setWordWrap(True)
            value.setObjectName(f"info_{key}")
            self._info_values[key] = value
            details.addRow(f"{title}:", value)
        info_layout.addLayout(details)
        info_layout.addSpacing(12)

        settings_heading = QLabel("Вспомогательные элементы")
        settings_heading.setStyleSheet("font-weight: 600;")
        info_layout.addWidget(settings_heading)
        self.axes_checkbox = QCheckBox("Координатные оси")
        self.axes_checkbox.setChecked(True)
        self.grid_checkbox = QCheckBox("Вспомогательная сетка")
        self.grid_checkbox.setChecked(True)
        info_layout.addWidget(self.axes_checkbox)
        info_layout.addWidget(self.grid_checkbox)
        info_layout.addStretch(1)
        tip = QLabel("ЛКМ — вращение\nКолёсико — приближение")
        tip.setStyleSheet("color: #64748b;")
        info_layout.addWidget(tip)
        content_layout.addWidget(info_panel)

        root_layout.addLayout(content_layout, 1)
        self.setCentralWidget(central_widget)
        self.setStyleSheet(
            "QMainWindow { background: #f3f6fa; }"
            "QFrame#infoPanel { background: #ffffff; border: 1px solid #d8e0e9; border-radius: 8px; }"
            "QComboBox, QPushButton { min-height: 30px; padding: 2px 8px; }"
            "QPushButton { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 5px; }"
            "QPushButton:hover { background: #eaf2fa; }"
        )

    def _connect_signals(self) -> None:
        """Connect user controls to map loading and viewer settings."""
        self.map_selector.currentIndexChanged.connect(self.load_map)
        self.mode_selector.currentIndexChanged.connect(self._set_render_mode)
        self.reset_camera_button.clicked.connect(self.viewer.reset_camera)
        self.export_vrml_button.clicked.connect(self._export_current_mesh)
        self.axes_checkbox.toggled.connect(self.viewer.set_axes_visible)
        self.grid_checkbox.toggled.connect(self.viewer.set_grid_visible)
        self.viewer.initialization_failed.connect(
            self._show_gl_error, Qt.ConnectionType.QueuedConnection
        )

    def _set_render_mode(self, selector_index: int) -> None:
        """Forward the selected display mode to the viewer without reloading data."""
        mode = self.mode_selector.itemData(selector_index)
        self.viewer.set_render_mode(mode)

    def _export_current_mesh(self) -> None:
        """Choose a destination and export the mesh currently shown in the viewer."""
        if self._current_mesh is None or self._current_map_index is None:
            QMessageBox.warning(self, "Нет модели", "Сначала загрузите карту глубины.")
            return

        _, filename = _MAP_OPTIONS[self._current_map_index]
        suggested_name = Path(filename).stem + ".vrml"
        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспортировать модель в VRML",
            str(Path("output") / suggested_name),
            "VRML 1.0 (*.vrml)",
        )
        if not output_path:
            return

        destination = Path(output_path)
        if destination.suffix.lower() != ".vrml":
            destination = destination.with_suffix(".vrml")
        try:
            export_vrml(self._current_mesh, destination)
        except (OSError, ValueError) as error:
            message = f"Не удалось экспортировать модель:\n{error}"
            self.statusBar().showMessage(message, 10000)
            QMessageBox.critical(self, "Ошибка экспорта VRML", message)
            return

        message = f"Модель сохранена в «{destination}»."
        self.statusBar().showMessage(message, 10000)
        QMessageBox.information(self, "Экспорт VRML", message)

    def _update_model_information(self, map_title: str, mesh: Mesh) -> None:
        """Refresh all values in the model information panel."""
        height, width = mesh.map_shape
        information = {
            "map_name": map_title,
            "dimensions": f"{width} × {height}",
            "valid_points": f"{mesh.vertex_count:,}".replace(",", " "),
            "vertices": f"{mesh.vertex_count:,}".replace(",", " "),
            "triangles": f"{mesh.face_count:,}".replace(",", " "),
            "normals": f"{mesh.normals.shape[0]:,}".replace(",", " "),
        }
        for key, value in information.items():
            self._info_values[key].setText(value)

    def _show_gl_error(self, message: str) -> None:
        """Report an OpenGL initialization problem without terminating the app."""
        self.statusBar().showMessage(f"Ошибка OpenGL: {message}", 15000)
        QMessageBox.critical(self, "Ошибка OpenGL", message)
