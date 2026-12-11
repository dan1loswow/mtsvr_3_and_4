# Листинг программы
## check_opengl.py


````python

import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from OpenGL.GL import glGetString, GL_VERSION, GL_RENDERER


class OpenGLTestWidget(QOpenGLWidget):
    def initializeGL(self):
        version = glGetString(GL_VERSION)
        renderer = glGetString(GL_RENDERER)

        print("OpenGL успешно инициализирован!")
        print("Версия:", version.decode() if version else "Не определена")
        print("Видеоустройство:", renderer.decode() if renderer else "Не определено")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Проверка OpenGL")
        self.resize(800, 600)

        self.viewer = OpenGLTestWidget()
        self.setCentralWidget(self.viewer)


def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
````

## main.py


````python
"""Application entry point for the depth map converter."""

from __future__ import annotations

import sys

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from src.depthmap_converter.app.main_window import MainWindow


def main() -> int:
    """Create and run the desktop application."""
    surface_format = QSurfaceFormat()
    surface_format.setVersion(3, 3)
    surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    surface_format.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(surface_format)

    application = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
````

## src/__init__.py


````python
"""Application source package."""
````

## src/depthmap_converter/__init__.py


````python
"""Depth map conversion application package."""
````

## src/depthmap_converter/app/__init__.py


````python
"""Desktop application interface modules."""
````

## src/depthmap_converter/app/gl_viewer.py


````python
"""OpenGL 3.3 Core viewer for depth-map meshes."""

from __future__ import annotations

from ctypes import c_void_p
from math import exp
from typing import Literal

import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_FLOAT,
    GL_LINES,
    GL_FALSE,
    GL_STATIC_DRAW,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    glBindBuffer,
    glBindVertexArray,
    glBufferData,
    glClear,
    glClearColor,
    glDeleteBuffers,
    glDeleteVertexArrays,
    glDisable,
    glDrawArrays,
    glDrawElements,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glLineWidth,
    glVertexAttribPointer,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (
    QMatrix4x4,
    QMouseEvent,
    QOpenGLContext,
    QSurfaceFormat,
    QWheelEvent,
    QVector3D,
)
from PySide6.QtOpenGL import QOpenGLShaderProgram
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from src.depthmap_converter.core.mesh_builder import Mesh


_VERTEX_SHADER = """#version 330 core
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_color;

uniform mat4 u_mvp;
uniform mat4 u_view;

out vec3 v_normal;
out vec3 v_color;

void main() {
    gl_Position = u_mvp * vec4(a_position, 1.0);
    v_normal = mat3(u_view) * a_normal;
    v_color = a_color;
}
"""

_FRAGMENT_SHADER = """#version 330 core
in vec3 v_normal;
in vec3 v_color;

uniform bool u_lighting;
uniform bool u_override_color;
uniform vec3 u_override_rgb;

out vec4 fragment_color;

void main() {
    vec3 base_color = u_override_color ? u_override_rgb : v_color;
    if (u_lighting) {
        vec3 normal = normalize(v_normal);
        vec3 light_direction = normalize(vec3(-0.45, 0.65, 0.8));
        float diffuse = max(dot(normal, light_direction), 0.0);
        float light = 0.34 + 0.66 * diffuse;
        fragment_color = vec4(base_color * light, 1.0);
    } else {
        fragment_color = vec4(base_color, 1.0);
    }
}
"""


class GLViewer(QOpenGLWidget):
    """Render a :class:`Mesh` with orbit and zoom controls."""

    initialization_failed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize viewer state; GL resources are created in ``initializeGL``."""
        super().__init__(parent)
        surface_format = QSurfaceFormat()
        surface_format.setVersion(3, 3)
        surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        surface_format.setDepthBufferSize(24)
        self.setFormat(surface_format)
        self.setMinimumSize(520, 420)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._mesh: Mesh | None = None
        self._shader_program = None
        self._uniform_locations: dict[str, int] = {}
        self._gl_ready = False
        self._gl_error_emitted = False
        self._mesh_vao: int | None = None
        self._mesh_vbo: int | None = None
        self._mesh_ebo: int | None = None
        self._mesh_line_ebo: int | None = None
        self._mesh_index_count = 0
        self._mesh_line_index_count = 0
        self._helper_vao: int | None = None
        self._helper_vbo: int | None = None
        self._helper_vertex_count = 0
        self._grid_vertex_count = 0

        self._render_mode: Literal["solid", "wireframe"] = "solid"
        self._show_axes = True
        self._show_grid = True
        self._center = np.zeros(3, dtype=np.float64)
        self._radius = 1.0
        self._camera_distance = 2.8
        self._yaw = -28.0
        self._pitch = 24.0
        self._drag_position = None

    @property
    def mesh(self) -> Mesh | None:
        """Return the currently displayed mesh, if one has been assigned."""
        return self._mesh

    @property
    def render_mode(self) -> Literal["solid", "wireframe"]:
        """Return the active render mode."""
        return self._render_mode

    def set_mesh(self, mesh: Mesh) -> None:
        """Assign a mesh and upload its buffers once the GL context is ready."""
        self._mesh = mesh
        if mesh.vertices.size:
            bounds_min = np.min(mesh.vertices, axis=0)
            bounds_max = np.max(mesh.vertices, axis=0)
            self._center = (bounds_min + bounds_max) * 0.5
            self._radius = max(float(np.linalg.norm(mesh.vertices - self._center, axis=1).max()), 1e-6)
        else:
            self._center = np.zeros(3, dtype=np.float64)
            self._radius = 1.0
        self.reset_camera()
        if self._gl_ready:
            self.makeCurrent()
            try:
                self._upload_mesh()
            finally:
                self.doneCurrent()
        self.update()

    def set_render_mode(self, mode: Literal["solid", "wireframe"]) -> None:
        """Select solid triangle fill or triangle wireframe rendering."""
        if mode not in ("solid", "wireframe"):
            raise ValueError(f"Неизвестный режим отображения: {mode!r}.")
        self._render_mode = mode
        self.update()

    def set_axes_visible(self, visible: bool) -> None:
        """Show or hide the coordinate axes."""
        self._show_axes = visible
        self.update()

    def set_grid_visible(self, visible: bool) -> None:
        """Show or hide the reference grid."""
        self._show_grid = visible
        self.update()

    def reset_camera(self) -> None:
        """Restore the initial orbit and fit the currently assigned mesh."""
        self._yaw = -28.0
        self._pitch = 24.0
        self._camera_distance = max(self._radius * 2.9, 0.15)
        self.update()

    def initializeGL(self) -> None:
        """Create shaders and GPU resources for the current OpenGL context."""
        try:
            context = QOpenGLContext.currentContext()
            if context is None:
                raise RuntimeError("OpenGL-контекст не был создан.")
            actual_format = context.format()
            if (actual_format.majorVersion(), actual_format.minorVersion()) < (3, 3):
                raise RuntimeError(
                    "Требуется OpenGL 3.3 Core Profile; драйвер предоставил "
                    f"{actual_format.majorVersion()}.{actual_format.minorVersion()}."
                )
            if actual_format.profile() != QSurfaceFormat.OpenGLContextProfile.CoreProfile:
                raise RuntimeError("Не удалось создать контекст OpenGL Core Profile.")

            from PySide6.QtOpenGL import QOpenGLShader

            program = QOpenGLShaderProgram(self)
            if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER):
                raise RuntimeError(f"Ошибка компиляции vertex shader: {program.log()}")
            if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT_SHADER):
                raise RuntimeError(f"Ошибка компиляции fragment shader: {program.log()}")
            if not program.link():
                raise RuntimeError(f"Ошибка связывания OpenGL-программы: {program.log()}")

            self._shader_program = program
            self._uniform_locations = {
                name: program.uniformLocation(name)
                for name in (
                    "u_mvp",
                    "u_view",
                    "u_lighting",
                    "u_override_color",
                    "u_override_rgb",
                )
            }
            self._gl_ready = True
            context.aboutToBeDestroyed.connect(self._cleanup_gl)
            if self._mesh is not None:
                self._upload_mesh()
            glEnable(GL_DEPTH_TEST)
            glDisable(GL_CULL_FACE)
            glClearColor(0.055, 0.075, 0.11, 1.0)
        except Exception as error:  # A driver or shader failure must not crash the GUI.
            self._gl_ready = False
            self._emit_initialization_error(str(error))

    def paintGL(self) -> None:
        """Draw the cached mesh and optional scene guides without rebuilding it."""
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self._gl_ready or self._shader_program is None:
            return

        projection = QMatrix4x4()
        aspect_ratio = max(self.width(), 1) / max(self.height(), 1)
        near_plane = max(self._radius * 0.001, 0.001)
        far_plane = max(self._radius * 100.0, 100.0)
        projection.perspective(45.0, aspect_ratio, near_plane, far_plane)

        view = QMatrix4x4()
        view.translate(0.0, 0.0, -self._camera_distance)
        view.rotate(self._pitch, 1.0, 0.0, 0.0)
        view.rotate(self._yaw, 0.0, 1.0, 0.0)
        view.translate(-float(self._center[0]), -float(self._center[1]), -float(self._center[2]))
        mvp = projection * view

        program = self._shader_program
        if not program.bind():
            self._emit_initialization_error(f"Не удалось активировать OpenGL-программу: {program.log()}")
            return
        self._set_uniform("u_mvp", mvp)
        self._set_uniform("u_view", view)

        if self._mesh_vao is not None and self._mesh_index_count:
            self._set_uniform("u_lighting", True)
            self._set_uniform("u_override_color", self._render_mode == "wireframe")
            self._set_uniform("u_override_rgb", QVector3D(0.82, 0.88, 0.96))
            if self._render_mode == "wireframe":
                glLineWidth(1.0)
                glBindVertexArray(self._mesh_vao)
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._mesh_line_ebo)
                glDrawElements(GL_LINES, self._mesh_line_index_count, GL_UNSIGNED_INT, None)
            else:
                glBindVertexArray(self._mesh_vao)
                glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._mesh_ebo)
                glDrawElements(GL_TRIANGLES, self._mesh_index_count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)

        if self._helper_vao is not None and self._helper_vertex_count:
            if self._show_grid:
                self._draw_helpers(program, view, mvp, 0, self._grid_vertex_count, lighting=False)
            if self._show_axes:
                self._draw_helpers(
                    program,
                    view,
                    mvp,
                    self._grid_vertex_count,
                    self._helper_vertex_count - self._grid_vertex_count,
                    lighting=False,
                )
        program.release()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Begin orbit rotation when the left mouse button is pressed."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_position = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Update yaw and pitch from left-button drag movement."""
        if self._drag_position is not None and event.buttons() & Qt.MouseButton.LeftButton:
            position = event.position().toPoint()
            delta = position - self._drag_position
            self._drag_position = position
            self._yaw += delta.x() * 0.55
            self._pitch = float(np.clip(self._pitch + delta.y() * 0.45, -88.0, 88.0))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish orbit rotation on left-button release."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_position = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom while keeping camera distance within a safe model-relative range."""
        wheel_steps = event.angleDelta().y() / 120.0
        zoom_factor = exp(-wheel_steps * 0.12)
        self._camera_distance = float(
            np.clip(self._camera_distance * zoom_factor, self._radius * 0.18, self._radius * 35.0)
        )
        self.update()
        event.accept()

    def _upload_mesh(self) -> None:
        """Create static GPU buffers for interleaved position and normal data."""
        if not self._gl_ready or self._mesh is None:
            return
        self._delete_mesh_buffers()
        if not self._mesh.vertices.size or not self._mesh.faces.size:
            self._upload_helpers()
            return

        vertex_colors = np.tile(np.array([[0.25, 0.67, 0.86]], dtype=np.float32), (self._mesh.vertex_count, 1))
        interleaved = np.ascontiguousarray(
            np.column_stack((self._mesh.vertices, self._mesh.normals, vertex_colors)), dtype=np.float32
        )
        indices = np.ascontiguousarray(self._mesh.faces.reshape(-1), dtype=np.uint32)
        triangle_edges = np.concatenate(
            (self._mesh.faces[:, [0, 1]], self._mesh.faces[:, [1, 2]], self._mesh.faces[:, [2, 0]]),
            axis=0,
        )
        unique_edges = np.unique(np.sort(triangle_edges, axis=1), axis=0)
        line_indices = np.ascontiguousarray(unique_edges.reshape(-1), dtype=np.uint32)

        self._mesh_vao = int(glGenVertexArrays(1))
        self._mesh_vbo = int(glGenBuffers(1))
        self._mesh_ebo = int(glGenBuffers(1))
        self._mesh_line_ebo = int(glGenBuffers(1))
        glBindVertexArray(self._mesh_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._mesh_vbo)
        glBufferData(GL_ARRAY_BUFFER, interleaved.nbytes, interleaved, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._mesh_ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._mesh_line_ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, line_indices.nbytes, line_indices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self._mesh_ebo)

        stride = 9 * np.dtype(np.float32).itemsize
        for attribute_index, component_count, byte_offset in ((0, 3, 0), (1, 3, 12), (2, 3, 24)):
            glEnableVertexAttribArray(attribute_index)
            glVertexAttribPointer(
                attribute_index,
                component_count,
                GL_FLOAT,
                GL_FALSE,
                stride,
                c_void_p(byte_offset),
            )
        glBindVertexArray(0)
        self._mesh_index_count = int(indices.size)
        self._mesh_line_index_count = int(line_indices.size)
        self._upload_helpers()

    def _upload_helpers(self) -> None:
        """Upload a reference grid and colored coordinate axes as line vertices."""
        if not self._gl_ready:
            return
        self._delete_helper_buffers()
        if self._mesh is None:
            return

        grid_lines: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
        if self._mesh.vertices.size:
            grid_z = float(np.min(self._mesh.vertices[:, 2])) - max(self._radius * 0.035, 0.015)
        else:
            grid_z = -0.05
        grid_color = (0.20, 0.25, 0.32)
        grid_values = np.linspace(-0.5, 0.5, 11)
        for coordinate in grid_values:
            grid_lines.append(((-0.5, float(coordinate), grid_z), (0.5, float(coordinate), grid_z), grid_color))
            grid_lines.append(((float(coordinate), -0.5, grid_z), (float(coordinate), 0.5, grid_z), grid_color))

        axis_lines = [
            ((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.95, 0.28, 0.28)),
            ((0.0, -0.5, 0.0), (0.0, 0.5, 0.0), (0.35, 0.88, 0.48)),
            ((0.0, 0.0, -0.5), (0.0, 0.0, 0.5), (0.32, 0.56, 1.0)),
        ]
        line_records = grid_lines + axis_lines
        helper_data: list[list[float]] = []
        for start, end, color in line_records:
            helper_data.append([*start, 0.0, 0.0, 1.0, *color])
            helper_data.append([*end, 0.0, 0.0, 1.0, *color])
        data = np.ascontiguousarray(helper_data, dtype=np.float32)

        self._grid_vertex_count = len(grid_lines) * 2
        self._helper_vertex_count = data.shape[0]
        self._helper_vao = int(glGenVertexArrays(1))
        self._helper_vbo = int(glGenBuffers(1))
        glBindVertexArray(self._helper_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._helper_vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        stride = 9 * np.dtype(np.float32).itemsize
        for attribute_index, component_count, byte_offset in ((0, 3, 0), (1, 3, 12), (2, 3, 24)):
            glEnableVertexAttribArray(attribute_index)
            glVertexAttribPointer(
                attribute_index,
                component_count,
                GL_FLOAT,
                GL_FALSE,
                stride,
                c_void_p(byte_offset),
            )
        glBindVertexArray(0)

    def _draw_helpers(
        self,
        program: QOpenGLShaderProgram,
        view: QMatrix4x4,
        mvp: QMatrix4x4,
        first: int,
        count: int,
        lighting: bool,
    ) -> None:
        """Draw part of the helper line buffer with lighting disabled."""
        if count <= 0 or self._helper_vao is None:
            return
        self._set_uniform("u_mvp", mvp)
        self._set_uniform("u_view", view)
        self._set_uniform("u_lighting", lighting)
        self._set_uniform("u_override_color", False)
        glBindVertexArray(self._helper_vao)
        glDrawArrays(GL_LINES, first, count)
        glBindVertexArray(0)

    def _delete_mesh_buffers(self) -> None:
        """Delete the currently allocated mesh VAO and buffers."""
        if self._mesh_vao is not None:
            glDeleteVertexArrays(1, [self._mesh_vao])
        buffer_ids = [
            buffer_id
            for buffer_id in (self._mesh_vbo, self._mesh_ebo, self._mesh_line_ebo)
            if buffer_id is not None
        ]
        if buffer_ids:
            glDeleteBuffers(len(buffer_ids), buffer_ids)
        self._mesh_vao = self._mesh_vbo = self._mesh_ebo = self._mesh_line_ebo = None
        self._mesh_index_count = 0
        self._mesh_line_index_count = 0

    def _set_uniform(self, name: str, value: bool | QMatrix4x4 | QVector3D) -> None:
        """Set a cached shader uniform by its linked integer location."""
        location = self._uniform_locations.get(name, -1)
        if location >= 0 and self._shader_program is not None:
            self._shader_program.setUniformValue(location, value)

    def _delete_helper_buffers(self) -> None:
        """Delete the currently allocated helper VAO and VBO."""
        if self._helper_vao is not None:
            glDeleteVertexArrays(1, [self._helper_vao])
        if self._helper_vbo is not None:
            glDeleteBuffers(1, [self._helper_vbo])
        self._helper_vao = self._helper_vbo = None
        self._helper_vertex_count = 0
        self._grid_vertex_count = 0

    def _cleanup_gl(self) -> None:
        """Release GPU resources before the context is destroyed."""
        if not self._gl_ready:
            return
        self.makeCurrent()
        self._delete_mesh_buffers()
        self._delete_helper_buffers()
        if self._shader_program is not None:
            self._shader_program.removeAllShaders()
            self._shader_program = None
        self._gl_ready = False
        self.doneCurrent()

    def _emit_initialization_error(self, message: str) -> None:
        """Emit one user-visible initialization failure for this context."""
        if not self._gl_error_emitted:
            self._gl_error_emitted = True
            self.initialization_failed.emit(message)
````

## src/depthmap_converter/app/main_window.py


````python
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
````

## src/depthmap_converter/core/__init__.py


````python
"""Core data and geometry modules (implementation deferred)."""
````

## src/depthmap_converter/core/depth_reader.py


````python
"""Read and validate little-endian binary depth maps."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


_HEADER_FORMAT = "<dd"
_HEADER_SIZE = struct.calcsize(_HEADER_FORMAT)
_DEPTH_DTYPE = np.dtype("<f8")


class DepthMapError(Exception):
    """Base class for errors encountered while reading a depth map."""


class DepthMapFormatError(DepthMapError):
    """Raised when a depth map does not match the documented binary format."""


def read_depth_map(file_path: str | Path) -> NDArray[np.float64]:
    """Read a depth map and return its values in ``(height, width)`` order.

    The file consists of little-endian double precision height and width
    values followed by ``height * width`` little-endian double precision
    samples stored row by row. Zero samples are preserved.

    Args:
        file_path: Path to the binary ``.dat`` file.

    Returns:
        A writable NumPy array with dtype ``float64`` and shape
        ``(height, width)``.

    Raises:
        FileNotFoundError: If the requested file does not exist.
        DepthMapError: If the file cannot be read.
        DepthMapFormatError: If the header, dimensions, data length, or
            depth values are invalid.
    """
    path = Path(file_path)

    try:
        with path.open("rb") as data_file:
            header = data_file.read(_HEADER_SIZE)
            if len(header) != _HEADER_SIZE:
                raise DepthMapFormatError(
                    f"Некорректный заголовок {path}: ожидалось {_HEADER_SIZE} байт, "
                    f"получено {len(header)}."
                )

            height_value, width_value = struct.unpack(_HEADER_FORMAT, header)
            height = _validate_dimension(height_value, "Height", path)
            width = _validate_dimension(width_value, "Width", path)
            expected_size = _HEADER_SIZE + height * width * _DEPTH_DTYPE.itemsize

            actual_size = path.stat().st_size
            if actual_size != expected_size:
                expected_values = height * width
                payload_size = max(actual_size - _HEADER_SIZE, 0)
                raise DepthMapFormatError(
                    f"Некорректный размер файла {path}: ожидалось {expected_size} байт "
                    f"({expected_values} значений), получено {actual_size} байт "
                    f"(данные: {payload_size} байт)."
                )

            depth_values = np.fromfile(data_file, dtype=_DEPTH_DTYPE, count=height * width)
    except FileNotFoundError:
        raise
    except DepthMapError:
        raise
    except OSError as error:
        raise DepthMapError(f"Не удалось прочитать файл {path}: {error}") from error

    if depth_values.size != height * width:
        raise DepthMapFormatError(
            f"Файл {path} был изменён во время чтения: ожидалось {height * width} "
            f"значений, прочитано {depth_values.size}."
        )

    finite_mask = np.isfinite(depth_values)
    if not finite_mask.all():
        invalid_index = int(np.flatnonzero(~finite_mask)[0])
        row, column = divmod(invalid_index, width)
        invalid_value = depth_values[invalid_index]
        raise DepthMapFormatError(
            f"Файл {path} содержит NaN или Inf по индексу ({row}, {column}). "
            f"Значение: {invalid_value}."
        )

    return depth_values.reshape((height, width))


def _validate_dimension(value: float, field_name: str, path: Path) -> int:
    """Validate a header dimension and convert it to an integer."""
    if not math.isfinite(value) or value <= 0 or not value.is_integer():
        raise DepthMapFormatError(
            f"Некорректное значение {field_name} в заголовке {path}: {value!r}; "
            "ожидалось положительное целое число."
        )
    return int(value)
````

## src/depthmap_converter/core/mesh_builder.py


````python
"""Build a triangular surface mesh from a two-dimensional depth map."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class Mesh:
    """Triangular mesh and metadata linking it to its source depth map.

    ``vertex_indices`` has the same shape as the source map and contains a
    vertex index for each nonzero sample, or ``-1`` for an absent sample.
    Coordinates use the agreed conditional, dimensionless scale.
    """

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]
    normals: NDArray[np.float64]
    vertex_indices: NDArray[np.int64]
    map_shape: tuple[int, int]
    depth_median: float
    xy_scale: float
    z_scale: float

    @property
    def vertex_count(self) -> int:
        """Return the number of vertices in the mesh."""
        return int(self.vertices.shape[0])

    @property
    def face_count(self) -> int:
        """Return the number of triangular faces in the mesh."""
        return int(self.faces.shape[0])


def build_mesh(depth_map: NDArray[np.number]) -> Mesh:
    """Convert nonzero depth samples into vertices and triangular faces.

    The map is centered in X and Y. X/Y use ``1 / max(width - 1,
    height - 1)`` as the common scale. Z is centered around the median
    nonzero depth, inverted, and normalized by the nonzero depth range. If all valid
    depths are identical, Z is zero for every vertex and a unit Z scale is
    recorded because the range based scale is undefined in that case.

    Cells with four valid corners are split along the shorter 3D diagonal;
    a tie selects the upper-left to lower-right diagonal. Cells with exactly
    three valid corners produce one face. Other cells produce no faces.
    Face winding follows the centered image axes and is consistent across
    the surface. Vertex normals are area-weighted sums of adjacent face
    normals; isolated vertices receive a zero vector.

    Args:
        depth_map: Nonempty, finite, real numeric array shaped
            ``(height, width)``. Zero values mark absent samples.

    Returns:
        A :class:`Mesh` containing vertices, faces, vertex normals, and a
        source-pixel-to-vertex index map.

    Raises:
        TypeError: If the input is not a real numeric NumPy array.
        ValueError: If the array is empty, not two-dimensional, or contains
            NaN or infinity.
    """
    if not isinstance(depth_map, np.ndarray):
        raise TypeError("depth_map должен быть двумерным массивом NumPy.")
    if depth_map.ndim != 2:
        raise ValueError(f"Ожидался двумерный массив глубины, получена форма {depth_map.shape}.")
    if depth_map.shape[0] == 0 or depth_map.shape[1] == 0:
        raise ValueError("Массив карты глубины не должен быть пустым.")
    if (
        not np.issubdtype(depth_map.dtype, np.number)
        or np.issubdtype(depth_map.dtype, np.complexfloating)
    ):
        raise TypeError(f"Ожидался вещественный числовой массив, получен тип {depth_map.dtype}.")

    depth_values = np.asarray(depth_map, dtype=np.float64)
    if not np.isfinite(depth_values).all():
        raise ValueError("Карта глубины содержит NaN или Inf.")

    height, width = depth_values.shape
    valid_mask = depth_values != 0
    valid_depths = depth_values[valid_mask]
    vertex_count = int(valid_depths.size)
    vertex_indices = np.full((height, width), -1, dtype=np.int64)
    if vertex_count == 0:
        return Mesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
            normals=np.empty((0, 3), dtype=np.float64),
            vertex_indices=vertex_indices,
            map_shape=(height, width),
            depth_median=0.0,
            xy_scale=1.0 / max(width - 1, height - 1, 1),
            z_scale=1.0,
        )

    depth_median = float(np.median(valid_depths))
    depth_min = float(valid_depths.min())
    depth_max = float(valid_depths.max())
    depth_range = depth_max - depth_min
    z_scale = 1.0 / depth_range if depth_range > 0 else 1.0
    xy_scale = 1.0 / max(width - 1, height - 1, 1)

    rows, columns = np.nonzero(valid_mask)
    vertex_indices[rows, columns] = np.arange(vertex_count, dtype=np.int64)
    vertices = np.empty((vertex_count, 3), dtype=np.float64)
    vertices[:, 0] = (columns - (width - 1) / 2.0) * xy_scale
    vertices[:, 1] = ((height - 1) / 2.0 - rows) * xy_scale
    vertices[:, 2] = -(valid_depths - depth_median) * z_scale
    if not np.isfinite(vertices).all():
        raise ValueError("Нормирование карты глубины привело к NaN или Inf в координатах.")

    faces = _build_faces(vertices, vertex_indices)
    normals = _calculate_vertex_normals(vertices, faces)
    return Mesh(
        vertices=vertices,
        faces=faces,
        normals=normals,
        vertex_indices=vertex_indices,
        map_shape=(height, width),
        depth_median=depth_median,
        xy_scale=xy_scale,
        z_scale=z_scale,
    )


def _build_faces(
    vertices: NDArray[np.float64], vertex_indices: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Triangulate each source-map cell according to its valid corners."""
    if vertex_indices.shape[0] < 2 or vertex_indices.shape[1] < 2:
        return np.empty((0, 3), dtype=np.int64)

    top_left = vertex_indices[:-1, :-1]
    top_right = vertex_indices[:-1, 1:]
    bottom_left = vertex_indices[1:, :-1]
    bottom_right = vertex_indices[1:, 1:]
    corners = (top_left, top_right, bottom_left, bottom_right)
    valid_count = sum(corner >= 0 for corner in corners)

    face_groups: list[NDArray[np.int64]] = []
    four_valid = valid_count == 4
    if np.any(four_valid):
        top_left_to_bottom_right = _edge_lengths_squared(
            vertices, top_left[four_valid], bottom_right[four_valid]
        )
        top_right_to_bottom_left = _edge_lengths_squared(
            vertices, top_right[four_valid], bottom_left[four_valid]
        )
        choose_first_diagonal = top_left_to_bottom_right <= top_right_to_bottom_left
        tl = top_left[four_valid]
        tr = top_right[four_valid]
        bl = bottom_left[four_valid]
        br = bottom_right[four_valid]

        if np.any(choose_first_diagonal):
            face_groups.append(
                np.column_stack((tl[choose_first_diagonal], bl[choose_first_diagonal], br[choose_first_diagonal]))
            )
            face_groups.append(
                np.column_stack((tl[choose_first_diagonal], br[choose_first_diagonal], tr[choose_first_diagonal]))
            )
        choose_second_diagonal = ~choose_first_diagonal
        if np.any(choose_second_diagonal):
            face_groups.append(
                np.column_stack((tl[choose_second_diagonal], bl[choose_second_diagonal], tr[choose_second_diagonal]))
            )
            face_groups.append(
                np.column_stack((tr[choose_second_diagonal], bl[choose_second_diagonal], br[choose_second_diagonal]))
            )

    three_valid = valid_count == 3
    if np.any(three_valid):
        tl = top_left[three_valid]
        tr = top_right[three_valid]
        bl = bottom_left[three_valid]
        br = bottom_right[three_valid]
        has_tl = tl >= 0
        has_tr = tr >= 0
        has_bl = bl >= 0
        has_br = br >= 0
        face_groups.extend(
            (
                np.column_stack((tr[~has_tl], bl[~has_tl], br[~has_tl])),
                np.column_stack((tl[~has_tr], bl[~has_tr], br[~has_tr])),
                np.column_stack((tl[~has_bl], br[~has_bl], tr[~has_bl])),
                np.column_stack((tl[~has_br], bl[~has_br], tr[~has_br])),
            )
        )

    nonempty_groups = [group for group in face_groups if group.size]
    if not nonempty_groups:
        return np.empty((0, 3), dtype=np.int64)
    faces = np.concatenate(nonempty_groups, axis=0).astype(np.int64, copy=False)

    if np.any(faces < 0) or np.any(faces >= vertices.shape[0]):
        raise RuntimeError("Построенная грань ссылается на несуществующую вершину.")
    if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
        raise RuntimeError("Построен вырожденный треугольник с повторяющимися индексами.")

    face_vectors_1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    face_vectors_2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    doubled_areas = np.linalg.norm(np.cross(face_vectors_1, face_vectors_2), axis=1)
    if not np.isfinite(doubled_areas).all() or np.any(doubled_areas == 0):
        raise RuntimeError("Построена грань с нулевой или некорректной площадью.")
    return faces


def _edge_lengths_squared(
    vertices: NDArray[np.float64],
    start_indices: NDArray[np.int64],
    end_indices: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Return squared 3D distances for corresponding pairs of vertices."""
    differences = vertices[start_indices] - vertices[end_indices]
    return np.einsum("ij,ij->i", differences, differences)


def _calculate_vertex_normals(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Accumulate area-weighted face normals and normalize per vertex."""
    normals = np.zeros_like(vertices)
    if faces.size == 0:
        return normals

    face_vectors_1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    face_vectors_2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    face_normals = np.cross(face_vectors_1, face_vectors_2)
    if not np.isfinite(face_normals).all():
        raise ValueError("Расчёт нормалей привёл к NaN или Inf.")
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    lengths = np.linalg.norm(normals, axis=1)
    has_normal = lengths > 0
    normals[has_normal] /= lengths[has_normal, np.newaxis]
    if not np.isfinite(normals).all():
        raise ValueError("Нормализация нормалей привела к NaN или Inf.")
    return normals
````

## src/depthmap_converter/exporters/__init__.py


````python
"""File-format exporters for generated depth-map meshes."""
````

## src/depthmap_converter/exporters/vrml_exporter.py


````python
"""Export triangular depth-map meshes as VRML 1.0 ASCII."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.depthmap_converter.core.mesh_builder import Mesh


class VRMLExportError(ValueError):
    """Raised when a mesh cannot be represented as a valid VRML surface."""


def export_vrml(mesh: Mesh, output_path: str | Path) -> Path:
    """Write ``mesh`` to a VRML 1.0 ASCII file and return its path.

    Coordinates, faces, and vertex normals are copied from the supplied mesh.
    No geometry is generated, transformed, or repaired during export.

    Args:
        mesh: Existing triangular mesh produced by ``build_mesh``.
        output_path: Destination file path. The parent directory must exist.

    Returns:
        The destination path.

    Raises:
        VRMLExportError: If a mesh array is malformed or contains invalid data.
        OSError: If the destination cannot be written.
    """
    _validate_mesh(mesh)
    destination = Path(output_path)
    contents = _serialize_mesh(mesh)
    try:
        destination.write_text(contents, encoding="ascii", newline="\n")
    except (OSError, UnicodeError) as error:
        raise OSError(f"Не удалось записать VRML-файл «{destination}»: {error}") from error
    return destination


def _validate_mesh(mesh: Mesh) -> None:
    """Validate mesh arrays before emitting any file contents."""
    if not isinstance(mesh, Mesh):
        raise VRMLExportError("Ожидался объект Mesh.")

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    normals = np.asarray(mesh.normals)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or vertices.shape[0] == 0:
        raise VRMLExportError("Mesh должен содержать непустой массив вершин формы (N, 3).")
    if faces.ndim != 2 or faces.shape[1:] != (3,):
        raise VRMLExportError("Массив граней должен содержать только треугольники формы (M, 3).")
    if not np.issubdtype(faces.dtype, np.integer):
        raise VRMLExportError("Индексы граней должны быть целыми числами.")
    if normals.shape != vertices.shape:
        raise VRMLExportError("Для каждой вершины должна быть задана одна нормаль формы (N, 3).")
    if not np.issubdtype(vertices.dtype, np.number) or not np.isrealobj(vertices):
        raise VRMLExportError("Координаты вершин должны быть вещественными числами.")
    if not np.issubdtype(normals.dtype, np.number) or not np.isrealobj(normals):
        raise VRMLExportError("Нормали должны быть вещественными числами.")
    if not np.isfinite(vertices).all():
        raise VRMLExportError("Координаты вершин содержат NaN или Inf.")
    if not np.isfinite(normals).all():
        raise VRMLExportError("Нормали содержат NaN или Inf.")
    if faces.size and (np.any(faces < 0) or np.any(faces >= vertices.shape[0])):
        raise VRMLExportError("Индекс грани выходит за пределы массива вершин.")


def _format_number(value: np.number | float) -> str:
    """Format a finite number with a locale-independent decimal point."""
    return format(float(value), ".17g")


def _serialize_mesh(mesh: Mesh) -> str:
    """Serialize a validated mesh using VRML 1.0 node and index syntax."""
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    normals = np.asarray(mesh.normals)

    lines = [
        "#VRML V1.0 ascii",
        "# Generated by DepthMapConverter",
        "Separator {",
        "  Material {",
        "    ambientColor 0.2 0.2 0.2",
        "    diffuseColor 0.72 0.75 0.8",
        "    specularColor 0.18 0.18 0.18",
        "    shininess 0.25",
        "  }",
        "  ShapeHints {",
        "    vertexOrdering COUNTERCLOCKWISE",
        "    shapeType UNKNOWN_SHAPE_TYPE",
        "    faceType CONVEX",
        "  }",
        "  Coordinate3 {",
        "    point [",
    ]
    lines.extend(f"      {_vector_text(row)}," for row in vertices)
    lines.extend(("    ]", "  }", "  NormalBinding {", "    value PER_VERTEX_INDEXED", "  }", "  Normal {", "    vector ["))
    lines.extend(f"      {_vector_text(row)}," for row in normals)
    lines.extend(("    ]", "  }", "  IndexedFaceSet {", "    coordIndex ["))
    lines.extend(f"      {int(a)} {int(b)} {int(c)} -1," for a, b, c in faces)
    lines.extend(("    ]", "    normalIndex ["))
    lines.extend(f"      {int(a)} {int(b)} {int(c)} -1," for a, b, c in faces)
    lines.extend(("    ]", "  }", "}", ""))
    return "\n".join(lines)


def _vector_text(vector: np.ndarray) -> str:
    """Format a three-component coordinate or normal."""
    return " ".join(_format_number(component) for component in vector)
````

## tests/test_depth_reader.py


````python
"""Tests for reading and validating binary depth maps."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from src.depthmap_converter.core.depth_reader import (
    DepthMapFormatError,
    read_depth_map,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"


def _write_map(path: Path, height: float, width: float, values: list[float]) -> None:
    """Write a small test map using the documented binary layout."""
    with path.open("wb") as output_file:
        output_file.write(struct.pack("<dd", height, width))
        output_file.write(np.asarray(values, dtype="<f8").tobytes())


def test_reads_test_depth_map_with_expected_shape_and_zero_count() -> None:
    """Read the supplied test map and verify its documented statistics."""
    depth_map = read_depth_map(DATA_DIRECTORY / "DepthMap_Test.dat")

    assert depth_map.shape == (480, 640)
    assert depth_map.dtype == np.float64
    assert np.count_nonzero(depth_map == 0) == 226_708
    assert np.count_nonzero(depth_map != 0) == 80_492
    assert float(depth_map[depth_map != 0].min()) == pytest.approx(188.6077)
    assert float(depth_map.max()) == pytest.approx(300.0381)


def test_reads_main_depth_map_with_expected_shape_and_zero_count() -> None:
    """Read the supplied variant 12 map and verify its documented statistics."""
    depth_map = read_depth_map(DATA_DIRECTORY / "DepthMap_12.dat")

    assert depth_map.shape == (480, 640)
    assert depth_map.dtype == np.float64
    assert np.count_nonzero(depth_map == 0) == 267_753
    assert np.count_nonzero(depth_map != 0) == 39_447
    assert float(depth_map[depth_map != 0].min()) == pytest.approx(258.7657)
    assert float(depth_map.max()) == pytest.approx(322.7535)


def test_preserves_zero_values_and_row_major_shape(tmp_path: Path) -> None:
    """Keep zeros and map sequential input samples to rows in order."""
    path = tmp_path / "small.dat"
    _write_map(path, 2, 3, [0.0, 1.0, 2.0, 3.0, 0.0, 5.0])

    result = read_depth_map(path)

    np.testing.assert_array_equal(result, [[0, 1, 2], [3, 0, 5]])
    assert result.flags.writeable


def test_missing_file_raises_file_not_found_error(tmp_path: Path) -> None:
    """Report a missing input file with the standard file exception."""
    with pytest.raises(FileNotFoundError):
        read_depth_map(tmp_path / "missing.dat")


@pytest.mark.parametrize("header", [b"", b"short header"])
def test_rejects_truncated_header(tmp_path: Path, header: bytes) -> None:
    """Reject files that do not contain both header dimensions."""
    path = tmp_path / "bad_header.dat"
    path.write_bytes(header)

    with pytest.raises(DepthMapFormatError, match="заголовок"):
        read_depth_map(path)


@pytest.mark.parametrize("height,width", [(0, 1), (-1, 1), (1.5, 2), (float("nan"), 1), (1, float("inf"))])
def test_rejects_invalid_dimensions(tmp_path: Path, height: float, width: float) -> None:
    """Reject dimensions that cannot describe a positive rectangular array."""
    path = tmp_path / "bad_dimensions.dat"
    _write_map(path, height, width, [])

    with pytest.raises(DepthMapFormatError, match="Height|Width"):
        read_depth_map(path)


@pytest.mark.parametrize("values", [[1.0], [1.0, 2.0, 3.0]])
def test_rejects_wrong_number_of_payload_values(tmp_path: Path, values: list[float]) -> None:
    """Reject payloads that are shorter or longer than the header describes."""
    path = tmp_path / "wrong_count.dat"
    _write_map(path, 1, 2, values)

    with pytest.raises(DepthMapFormatError, match="размер файла"):
        read_depth_map(path)


def test_rejects_payload_with_partial_double(tmp_path: Path) -> None:
    """Reject payloads whose byte length is not the required number of doubles."""
    path = tmp_path / "partial_value.dat"
    path.write_bytes(struct.pack("<dd", 1, 1) + b"\x00")

    with pytest.raises(DepthMapFormatError, match="размер файла"):
        read_depth_map(path)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_depth_values(tmp_path: Path, invalid_value: float) -> None:
    """Reject NaN and either sign of infinity in the depth data."""
    path = tmp_path / "non_finite.dat"
    _write_map(path, 1, 2, [0.0, invalid_value])

    with pytest.raises(DepthMapFormatError, match="NaN или Inf"):
        read_depth_map(path)
````

## tests/test_gl_viewer.py


````python
"""Framebuffer and GPU attribute-layout regression tests for GLViewer."""

from __future__ import annotations

from pathlib import Path
import os
import sys

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BUFFER_SIZE,
    GL_ELEMENT_ARRAY_BUFFER,
    GL_ELEMENT_ARRAY_BUFFER_BINDING,
    GL_NO_ERROR,
    GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING,
    GL_VERTEX_ATTRIB_ARRAY_POINTER,
    glBindBuffer,
    glBindVertexArray,
    glGetBufferParameteriv,
    glGetIntegerv,
    glGetVertexAttribPointerv,
    glGetVertexAttribiv,
    glGetError,
)

from src.depthmap_converter.app.gl_viewer import GLViewer
from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import build_mesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    """Create the QApplication used by the real GL widget tests."""
    if sys.platform != "win32" and not (Path("/tmp/.X11-unix").exists() or os.environ.get("DISPLAY")):
        pytest.skip("A desktop OpenGL display is not available in this environment.")
    return QApplication.instance() or QApplication([])


def _frame_pixels(viewer: GLViewer, qapp: QApplication) -> np.ndarray:
    """Capture the widget framebuffer as an RGBA NumPy array."""
    qapp.processEvents()
    QTest.qWait(80)
    image = viewer.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
    return pixels.reshape((image.height(), image.width(), 4)).copy()


@pytest.mark.parametrize("filename", ["DepthMap_Test.dat", "DepthMap_12.dat"])
def test_real_gl_context_renders_mesh_and_scene_guides(qapp: QApplication, filename: str) -> None:
    """Verify GPU attribute offsets and nonblank solid/wireframe framebuffers."""
    depth_map = read_depth_map(PROJECT_ROOT / "data" / filename)
    mesh = build_mesh(depth_map)
    viewer = GLViewer()
    viewer.resize(720, 540)
    viewer.set_mesh(mesh)
    errors: list[str] = []
    viewer.initialization_failed.connect(errors.append)
    viewer.show()
    qapp.processEvents()
    QTest.qWait(150)

    if not viewer._gl_ready:
        viewer.close()
        pytest.skip(f"OpenGL context unavailable: {errors!r}")

    context_format = viewer.context().format()
    assert (context_format.majorVersion(), context_format.minorVersion()) >= (3, 3)
    assert context_format.profile().name == "CoreProfile"
    assert viewer._mesh_index_count == mesh.face_count * 3
    assert viewer._mesh_line_index_count > 0

    viewer.makeCurrent()
    try:
        glBindVertexArray(viewer._mesh_vao)
        assert glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING) == viewer._mesh_ebo
        assert glGetVertexAttribiv(0, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING)[0] == viewer._mesh_vbo
        glBindBuffer(GL_ARRAY_BUFFER, viewer._mesh_vbo)
        assert glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE) == mesh.vertex_count * 9 * 4
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, viewer._mesh_ebo)
        assert glGetBufferParameteriv(GL_ELEMENT_ARRAY_BUFFER, GL_BUFFER_SIZE) == mesh.face_count * 3 * 4
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, viewer._mesh_line_ebo)
        assert glGetBufferParameteriv(GL_ELEMENT_ARRAY_BUFFER, GL_BUFFER_SIZE) == viewer._mesh_line_index_count * 4
        actual_offsets = [
            int(glGetVertexAttribPointerv(index, GL_VERTEX_ATTRIB_ARRAY_POINTER))
            for index in range(3)
        ]
        assert actual_offsets == [0, 12, 24]
        glBindVertexArray(0)
    finally:
        viewer.doneCurrent()

    solid_pixels = _frame_pixels(viewer, qapp)
    assert np.unique(solid_pixels.reshape((-1, 4)), axis=0).shape[0] > 8
    viewer.makeCurrent()
    try:
        assert glGetError() == GL_NO_ERROR
    finally:
        viewer.doneCurrent()

    viewer.set_render_mode("wireframe")
    wireframe_pixels = _frame_pixels(viewer, qapp)
    assert np.unique(wireframe_pixels.reshape((-1, 4)), axis=0).shape[0] > 8
    assert np.any(solid_pixels != wireframe_pixels)
    viewer.makeCurrent()
    try:
        assert glGetError() == GL_NO_ERROR
    finally:
        viewer.doneCurrent()

    viewer.set_grid_visible(False)
    viewer.set_axes_visible(False)
    guides_hidden_pixels = _frame_pixels(viewer, qapp)
    assert np.any(wireframe_pixels != guides_hidden_pixels)

    initial_yaw, initial_pitch = viewer._yaw, viewer._pitch
    QTest.mousePress(viewer, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
    QTest.mouseMove(viewer, QPoint(155, 145), 30)
    QTest.mouseRelease(viewer, Qt.MouseButton.LeftButton, pos=QPoint(155, 145))
    assert viewer._yaw != initial_yaw
    assert viewer._pitch != initial_pitch

    initial_distance = viewer._camera_distance
    wheel_position = QPoint(200, 200)
    wheel_event = QWheelEvent(
        QPointF(wheel_position),
        QPointF(viewer.mapToGlobal(wheel_position)),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewer, wheel_event)
    assert viewer._camera_distance != initial_distance
    viewer.reset_camera()
    assert viewer._yaw == -28.0
    assert viewer._pitch == 24.0
    assert viewer._camera_distance == pytest.approx(viewer._radius * 2.9)

    viewer.close()
    qapp.processEvents()
````

## tests/test_main_window.py


````python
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
````

## tests/test_mesh_builder.py


````python
"""Tests for building triangular meshes from depth maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _face_areas(mesh: Mesh) -> np.ndarray:
    """Return twice the area of every triangle in a mesh."""
    first_edges = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    second_edges = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 0]]
    return np.linalg.norm(np.cross(first_edges, second_edges), axis=1)


def test_builds_two_valid_triangles_for_four_point_cell() -> None:
    """Triangulate a complete 2 by 2 cell without degenerate faces."""
    mesh = build_mesh(np.ones((2, 2), dtype=np.float64))

    assert mesh.vertices.shape == (4, 3)
    assert mesh.faces.shape == (2, 3)
    assert mesh.normals.shape == (4, 3)
    assert np.all((mesh.faces >= 0) & (mesh.faces < mesh.vertex_count))
    assert np.all(_face_areas(mesh) > 0)
    assert np.all(mesh.normals[:, 2] > 0)
    assert mesh.map_shape == (2, 2)


@pytest.mark.parametrize("missing", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_three_valid_points_make_one_triangle(missing: tuple[int, int]) -> None:
    """Create one correctly indexed, nondegenerate face for three corners."""
    depth_map = np.ones((2, 2), dtype=np.float64)
    depth_map[missing] = 0

    mesh = build_mesh(depth_map)

    assert mesh.vertices.shape == (3, 3)
    assert mesh.faces.shape == (1, 3)
    assert np.all((mesh.faces >= 0) & (mesh.faces < mesh.vertex_count))
    assert np.all(_face_areas(mesh) > 0)


def test_two_valid_points_create_vertices_but_no_faces() -> None:
    """Keep isolated points without connecting them across a missing corner."""
    mesh = build_mesh(np.array([[1.0, 0.0], [0.0, 2.0]]))

    assert mesh.vertices.shape == (2, 3)
    assert mesh.faces.shape == (0, 3)
    assert np.count_nonzero(mesh.normals) == 0
    assert np.count_nonzero(mesh.vertex_indices == -1) == 2


def test_zero_samples_are_not_vertices_or_bridges() -> None:
    """Map only valid source pixels and do not bridge diagonal gaps."""
    mesh = build_mesh(np.array([[1.0, 0.0], [0.0, 2.0]]))

    assert mesh.vertex_count == 2
    assert mesh.vertex_indices[0, 1] == -1
    assert mesh.vertex_indices[1, 0] == -1
    assert mesh.faces.size == 0


def test_xy_coordinates_are_centered_and_use_shared_scale() -> None:
    """Center X/Y and preserve aspect ratio for a non-square map."""
    mesh = build_mesh(np.ones((2, 3), dtype=np.float64))

    np.testing.assert_allclose(mesh.vertices[:, 0], [-0.5, 0.0, 0.5, -0.5, 0.0, 0.5])
    np.testing.assert_allclose(mesh.vertices[:, 1], [0.25, 0.25, 0.25, -0.25, -0.25, -0.25])
    assert mesh.xy_scale == pytest.approx(0.5)


def test_z_is_centered_on_nonzero_depth_median_and_range() -> None:
    """Invert and normalize Z relative to the median nonzero depth."""
    mesh = build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]]))

    assert mesh.depth_median == pytest.approx(2.5)
    assert mesh.z_scale == pytest.approx(1.0 / 3.0)
    expected_z = -(np.array([1.0, 2.0, 3.0, 4.0]) - 2.5) / 3.0
    np.testing.assert_allclose(mesh.vertices[:, 2], expected_z)
    assert mesh.vertices[0, 2] > 0
    assert mesh.vertices[3, 2] < 0


def test_inverted_z_keeps_face_winding_and_recalculated_normals_consistent() -> None:
    """Verify normals follow the unchanged triangle winding after Z inversion."""
    mesh = build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]]))
    face_edges_1 = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    face_edges_2 = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 0]]
    face_normals = np.cross(face_edges_1, face_edges_2)
    face_areas = np.linalg.norm(face_normals, axis=1)

    assert np.isfinite(mesh.normals).all()
    assert np.all(face_areas > 0)
    np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1.0)
    assert np.all(np.einsum("ij,ij->i", face_normals, mesh.normals[mesh.faces].mean(axis=1)) > 0)
    # The same CCW faces now have opposite X/Y slope components in their normals.
    assert np.all(mesh.normals[:, 0] > 0)
    assert np.all(mesh.normals[:, 1] < 0)
    assert np.all(mesh.normals[:, 2] > 0)


def test_equal_diagonals_choose_upper_left_to_lower_right() -> None:
    """Resolve a square flat cell's diagonal tie by the specified rule."""
    mesh = build_mesh(np.ones((2, 2), dtype=np.float64))
    upper_left = mesh.vertex_indices[0, 0]
    lower_right = mesh.vertex_indices[1, 1]

    assert any(set(face) == {upper_left, lower_right, mesh.vertex_indices[1, 0]} for face in mesh.faces)
    assert any(set(face) == {upper_left, lower_right, mesh.vertex_indices[0, 1]} for face in mesh.faces)


def test_shorter_spatial_diagonal_is_selected() -> None:
    """Choose the shorter diagonal in normalized XYZ coordinates."""
    mesh = build_mesh(np.array([[1.0, 1.0], [1.0, 10.0]]))
    upper_right = mesh.vertex_indices[0, 1]
    lower_left = mesh.vertex_indices[1, 0]
    upper_left = mesh.vertex_indices[0, 0]
    lower_right = mesh.vertex_indices[1, 1]

    assert any(upper_right in face and lower_left in face for face in mesh.faces)
    assert not any(upper_left in face and lower_right in face for face in mesh.faces)


def test_normals_are_finite_unit_vectors_and_isolated_normals_are_zero() -> None:
    """Normalize normals for connected vertices and leave isolated ones zero."""
    connected_mesh = build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]]))
    isolated_mesh = build_mesh(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

    assert connected_mesh.normals.shape == connected_mesh.vertices.shape
    assert np.isfinite(connected_mesh.normals).all()
    np.testing.assert_allclose(np.linalg.norm(connected_mesh.normals, axis=1), 1.0)
    np.testing.assert_array_equal(isolated_mesh.normals, np.zeros((1, 3)))


@pytest.mark.parametrize(
    "depth_map",
    [
        np.empty((0, 2)),
        np.ones(3),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
    ],
)
def test_rejects_invalid_array_values_or_dimensions(depth_map: np.ndarray) -> None:
    """Reject empty, non-2D, or non-finite input arrays."""
    with pytest.raises(ValueError):
        build_mesh(depth_map)


@pytest.mark.parametrize("depth_map", [[ [1.0] ], np.array([["1"]]), np.array([[1 + 2j]])])
def test_rejects_non_numeric_or_non_array_input(depth_map: object) -> None:
    """Require a real numeric NumPy array as the public input type."""
    with pytest.raises(TypeError):
        build_mesh(depth_map)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("filename", "expected_vertices", "expected_faces"),
    [
        ("DepthMap_Test.dat", 80_492, 159_874),
        ("DepthMap_12.dat", 39_447, 77_443),
    ],
)
def test_builds_mesh_for_supplied_maps(
    filename: str, expected_vertices: int, expected_faces: int
) -> None:
    """Build each supplied map and verify mesh array sizes and indices."""
    depth_map = read_depth_map(PROJECT_ROOT / "data" / filename)

    mesh = build_mesh(depth_map)

    assert mesh.vertex_count == expected_vertices
    assert mesh.face_count == expected_faces
    assert mesh.normals.shape == (expected_vertices, 3)
    assert np.all((mesh.faces >= 0) & (mesh.faces < expected_vertices))
````

## tests/test_vrml1_to_vrml2.py


````python
"""Tests for converting this project's VRML 1.0 exports to VRML 2.0."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.depthmap_converter.core.mesh_builder import build_mesh
from src.depthmap_converter.exporters.vrml_exporter import export_vrml
from tools.convert_vrml1_to_vrml2 import (
    VRMLConversionError,
    _parse_vrml1,
    _parse_vrml2,
    convert_vrml1_to_vrml2,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_converts_small_mesh_and_preserves_all_geometry_values(tmp_path: Path) -> None:
    """Preserve coordinate, index, and normal values across nested VRML nodes."""
    mesh = build_mesh(np.array([[2.0, 4.0], [3.0, 7.0]], dtype=np.float64))
    source = tmp_path / "source.vrml"
    destination = tmp_path / "converted.wrl"
    export_vrml(mesh, source)

    report = convert_vrml1_to_vrml2(source, destination)

    original_text = source.read_text(encoding="ascii")
    converted_text = destination.read_text(encoding="utf-8")
    original = _parse_vrml1(original_text)
    converted = _parse_vrml2(converted_text)
    assert converted_text.startswith("#VRML V2.0 utf8\n")
    assert "Shape {" in converted_text
    assert "Appearance {" in converted_text
    assert "Material {" in converted_text
    assert "geometry IndexedFaceSet {" in converted_text
    assert "coord Coordinate {" in converted_text
    assert "normal Normal {" in converted_text
    assert "normalPerVertex TRUE" in converted_text
    assert "solid FALSE" in converted_text
    assert "coordIndex [" in converted_text
    assert "normalIndex [" in converted_text
    assert report.vertex_count == mesh.vertex_count == original.vertex_count == converted.vertex_count
    assert report.triangle_count == mesh.face_count == original.triangle_count == converted.triangle_count
    assert report.normal_count == mesh.vertex_count == converted.normal_count
    assert original.coordinates == converted.coordinates
    assert original.normals == converted.normals
    assert original.coord_indices == converted.coord_indices
    assert original.normal_indices == converted.normal_indices


@pytest.mark.parametrize(
    ("filename", "vertex_count", "triangle_count"),
    [
        ("DepthMap_Test.vrml", 80_492, 159_874),
        ("DepthMap_12.vrml", 39_447, 77_443),
    ],
)
def test_converts_both_real_exporter_files(
    filename: str, vertex_count: int, triangle_count: int, tmp_path: Path
) -> None:
    """Check counts and geometry equality for the full-size source exports."""
    source = PROJECT_ROOT / "output" / filename
    destination = tmp_path / f"{source.stem}_blender.wrl"

    report = convert_vrml1_to_vrml2(source, destination)

    assert report.vertex_count == vertex_count
    assert report.triangle_count == triangle_count
    assert report.normal_count == vertex_count
    assert destination.stat().st_size > 0
    output = _parse_vrml2(destination.read_text(encoding="utf-8"))
    assert output.vertex_count == vertex_count
    assert output.triangle_count == triangle_count
    assert output.normal_count == vertex_count


def test_rejects_wrong_version_and_unbalanced_nested_groups(tmp_path: Path) -> None:
    """Reject unsupported input versions and malformed nested node structure."""
    source = tmp_path / "invalid.vrml"
    destination = tmp_path / "invalid.wrl"
    source.write_text("#VRML V2.0 utf8\nShape {}\n", encoding="ascii")
    with pytest.raises(VRMLConversionError, match="V1.0"):
        convert_vrml1_to_vrml2(source, destination)

    source.write_text("#VRML V1.0 ascii\nSeparator { Coordinate3 { point [ 0 0 0 ] }\n", encoding="ascii")
    with pytest.raises(VRMLConversionError, match="Не закрыта группа"):
        convert_vrml1_to_vrml2(source, destination)


def test_reports_write_failure(tmp_path: Path) -> None:
    """Propagate a useful error when the destination directory is absent."""
    source = tmp_path / "source.vrml"
    export_vrml(build_mesh(np.ones((2, 2), dtype=np.float64)), source)
    destination = tmp_path / "absent" / "model.wrl"
    with pytest.raises(OSError, match="Не удалось записать VRML 2.0"):
        convert_vrml1_to_vrml2(source, destination)
````

## tests/test_vrml_exporter.py


````python
"""Tests for VRML 1.0 ASCII mesh export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
import pytest

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh
from src.depthmap_converter.exporters.vrml_exporter import VRMLExportError, export_vrml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _small_mesh() -> Mesh:
    """Build a small non-flat surface with identifiable coordinates and normals."""
    return build_mesh(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64))


def _array_block(text: str, node: str, field: str) -> str:
    """Return the body of a bracketed VRML node field."""
    match = re.search(rf"\b{node}\s*\{{.*?\b{field}\s*\[(.*?)\]", text, re.DOTALL)
    assert match, f"Missing {node}.{field} array"
    return match.group(1)


def _parse_vectors(text: str, node: str, field: str) -> np.ndarray:
    """Parse a list of three-component values from a VRML field."""
    values = [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", _array_block(text, node, field))]
    assert len(values) % 3 == 0
    return np.asarray(values).reshape((-1, 3))


def _parse_faces(text: str, field: str = "coordIndex") -> list[tuple[int, int, int]]:
    """Parse -1-delimited triangle index records from IndexedFaceSet."""
    raw = _array_block(text, "IndexedFaceSet", field)
    indices = [int(value) for value in re.findall(r"-?\d+", raw)]
    groups: list[list[int]] = []
    current: list[int] = []
    for index in indices:
        if index == -1:
            assert len(current) == 3, f"Expected a triangle before -1, got {current}"
            groups.append(current)
            current = []
        else:
            current.append(index)
    assert not current
    return [tuple(group) for group in groups]


def test_exports_vrml_10_nodes_coordinates_normals_and_indices(tmp_path: Path) -> None:
    """Preserve a small mesh's coordinate, normal, and face arrays exactly."""
    mesh = _small_mesh()
    output = tmp_path / "small.vrml"

    assert export_vrml(mesh, output) == output
    text = output.read_text(encoding="ascii")

    assert text.startswith("#VRML V1.0 ascii\n")
    assert "Separator {" in text
    assert "Material {" in text
    assert "Coordinate3 {" in text
    assert "Normal {" in text
    assert "NormalBinding {\n    value PER_VERTEX_INDEXED" in text
    assert "IndexedFaceSet {" in text
    assert "shapeType UNKNOWN_SHAPE_TYPE" in text
    assert "shapeType SOLID" not in text
    np.testing.assert_array_equal(_parse_vectors(text, "Coordinate3", "point"), mesh.vertices)
    np.testing.assert_array_equal(_parse_vectors(text, "Normal", "vector"), mesh.normals)
    exported_faces = _parse_faces(text)
    exported_normals = _parse_faces(text, "normalIndex")
    assert exported_faces == [tuple(map(int, face)) for face in mesh.faces]
    assert exported_normals == exported_faces
    assert len(exported_faces) == mesh.face_count
    assert max(max(face) for face in exported_faces) < mesh.vertex_count


@pytest.mark.parametrize(
    ("filename", "vertex_count", "face_count"),
    [
        ("DepthMap_Test.dat", 80_492, 159_874),
        ("DepthMap_12.dat", 39_447, 77_443),
    ],
)
def test_exports_both_source_maps(
    filename: str, vertex_count: int, face_count: int, tmp_path: Path
) -> None:
    """Export the original maps without changing their established meshes."""
    mesh = build_mesh(read_depth_map(PROJECT_ROOT / "data" / filename))
    output = tmp_path / f"{Path(filename).stem}.vrml"
    export_vrml(mesh, output)

    text = output.read_text(encoding="ascii")
    vertices = _parse_vectors(text, "Coordinate3", "point")
    normals = _parse_vectors(text, "Normal", "vector")
    faces = _parse_faces(text)
    normal_faces = _parse_faces(text, "normalIndex")
    assert vertices.shape == (vertex_count, 3)
    assert normals.shape == (vertex_count, 3)
    assert len(faces) == face_count
    assert len(normal_faces) == face_count
    assert all(0 <= index < vertex_count for face in faces for index in face)
    assert all(0 <= index < vertex_count for face in normal_faces for index in face)
    assert np.isfinite(vertices).all()
    assert np.isfinite(normals).all()
    np.testing.assert_array_equal(vertices, mesh.vertices)
    np.testing.assert_array_equal(normals, mesh.normals)


def test_rejects_empty_mesh(tmp_path: Path) -> None:
    """Reject a mesh with no vertices before writing a file."""
    empty = Mesh(
        vertices=np.empty((0, 3)), faces=np.empty((0, 3), dtype=np.int64),
        normals=np.empty((0, 3)), vertex_indices=np.empty((0, 0), dtype=np.int64),
        map_shape=(0, 0), depth_median=0, xy_scale=1, z_scale=1,
    )
    with pytest.raises(VRMLExportError, match="непустой"):
        export_vrml(empty, tmp_path / "empty.vrml")


def test_rejects_out_of_range_face_index(tmp_path: Path) -> None:
    """Reject invalid topology rather than repairing it silently."""
    mesh = _small_mesh()
    invalid = replace(mesh, faces=np.array([[0, 1, mesh.vertex_count]], dtype=np.int64))
    with pytest.raises(VRMLExportError, match="выходит за пределы"):
        export_vrml(invalid, tmp_path / "bad-index.vrml")


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("vertices", np.nan, "Координаты вершин"),
        ("vertices", np.inf, "Координаты вершин"),
        ("normals", np.nan, "Нормали"),
        ("normals", -np.inf, "Нормали"),
    ],
)
def test_rejects_non_finite_values(
    field: str, bad_value: float, message: str, tmp_path: Path
) -> None:
    """Reject NaN and infinity in either coordinates or normals."""
    mesh = _small_mesh()
    array = getattr(mesh, field).copy()
    array[0, 0] = bad_value
    invalid = replace(mesh, **{field: array})
    with pytest.raises(VRMLExportError, match=message):
        export_vrml(invalid, tmp_path / "non-finite.vrml")


def test_rejects_malformed_face_shape_and_normal_count(tmp_path: Path) -> None:
    """Reject non-triangle faces and mismatched normal arrays."""
    mesh = _small_mesh()
    with pytest.raises(VRMLExportError, match="треугольники"):
        export_vrml(replace(mesh, faces=np.array([[0, 1, 2, 3]])), tmp_path / "quad.vrml")
    with pytest.raises(VRMLExportError, match="одна нормаль"):
        export_vrml(replace(mesh, normals=mesh.normals[:-1]), tmp_path / "normals.vrml")


def test_reports_destination_write_failure(tmp_path: Path) -> None:
    """Return a clear filesystem error when the parent directory is absent."""
    with pytest.raises(OSError, match="Не удалось записать VRML-файл"):
        export_vrml(_small_mesh(), tmp_path / "missing" / "model.vrml")
````

## tools/convert_vrml1_to_vrml2.py


````python
"""Convert this project's VRML 1.0 exports to Blender-friendly VRML 2.0."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re


class VRMLConversionError(ValueError):
    """Raised when a VRML file does not match the supported mesh structure."""


@dataclass(frozen=True, slots=True)
class ConversionReport:
    """Describe counts and paths for one completed conversion."""

    input_path: Path
    output_path: Path
    vertex_count: int
    triangle_count: int
    normal_count: int


@dataclass(frozen=True, slots=True)
class _MeshData:
    """Numeric lexemes and indices extracted from the project's VRML export."""

    coordinates: tuple[str, ...]
    normals: tuple[str, ...]
    coord_indices: tuple[int, ...]
    normal_indices: tuple[int, ...]
    ambient_color: tuple[str, str, str]
    diffuse_color: tuple[str, str, str]
    specular_color: tuple[str, str, str]
    shininess: str
    counterclockwise: bool

    @property
    def vertex_count(self) -> int:
        """Return the number of coordinate triples."""
        return len(self.coordinates) // 3

    @property
    def normal_count(self) -> int:
        """Return the number of normal triples."""
        return len(self.normals) // 3

    @property
    def triangle_count(self) -> int:
        """Return the number of -1-delimited triangular faces."""
        return len(self.coord_indices) // 4


_TOKEN_PATTERN = re.compile(
    r'(?P<comment>\#[^\r\n]*)|(?P<string>"(?:\\.|[^"\\])*")|(?P<token>[{}\[\],]|[^\s{}\[\],#]+)'
)


def convert_vrml1_to_vrml2(
    input_path: str | Path, output_path: str | Path
) -> ConversionReport:
    """Convert one exported VRML 1.0 mesh to VRML 2.0 without changing geometry.

    The parser handles nested node braces and array brackets. It accepts the
    Separator/Material/ShapeHints/Coordinate3/Normal/IndexedFaceSet structure
    emitted by this project's VRML 1.0 exporter.

    Args:
        input_path: Source VRML 1.0 ASCII file.
        output_path: Destination VRML 2.0 ``.wrl`` file.

    Returns:
        Counts and paths for the converted model.

    Raises:
        VRMLConversionError: If the version, scene structure, or mesh data is
            unsupported or invalid.
        OSError: If the input cannot be read or output cannot be written.
    """
    source = Path(input_path)
    destination = Path(output_path)
    try:
        source_text = source.read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise OSError(f"Не удалось прочитать VRML 1.0 «{source}»: {error}") from error

    mesh = _parse_vrml1(source_text)
    vrml2_text = _serialize_vrml2(mesh)
    converted_mesh = _parse_vrml2(vrml2_text)
    _verify_conversion(mesh, converted_mesh)

    try:
        destination.write_text(vrml2_text, encoding="utf-8", newline="\n")
    except (OSError, UnicodeError) as error:
        raise OSError(f"Не удалось записать VRML 2.0 «{destination}»: {error}") from error

    return ConversionReport(
        input_path=source,
        output_path=destination,
        vertex_count=mesh.vertex_count,
        triangle_count=mesh.triangle_count,
        normal_count=mesh.normal_count,
    )


def _tokenize_vrml(text: str) -> list[str]:
    """Lex tokens; nested structure is parsed separately using balanced groups."""
    tokens: list[str] = []
    position = 0
    for match in _TOKEN_PATTERN.finditer(text):
        if text[position : match.start()].strip():
            raise VRMLConversionError(f"Неожиданный символ в позиции {position}.")
        position = match.end()
        if match.lastgroup == "token" and match.group() != ",":
            tokens.append(match.group())
    if text[position:].strip():
        raise VRMLConversionError(f"Неожиданный символ в позиции {position}.")
    return tokens


def _consume_group(tokens: list[str], start: int) -> tuple[list[str], int]:
    """Return the contents and end offset of a balanced brace or bracket group."""
    if start >= len(tokens) or tokens[start] not in ("{", "["):
        raise VRMLConversionError("Ожидалась открывающая скобка VRML-группы.")
    matching = {"{": "}", "[": "]"}
    stack = [matching[tokens[start]]]
    cursor = start + 1
    while cursor < len(tokens):
        token = tokens[cursor]
        if token in matching:
            stack.append(matching[token])
        elif token in ("}", "]"):
            if not stack or token != stack[-1]:
                raise VRMLConversionError(f"Несогласованные скобки: {token}.")
            stack.pop()
            if not stack:
                return tokens[start + 1 : cursor], cursor + 1
        cursor += 1
    raise VRMLConversionError("Не закрыта группа VRML.")


def _consume_node(tokens: list[str], start: int) -> tuple[str, list[str], int]:
    """Read a node name followed by its balanced brace group."""
    if start + 1 >= len(tokens) or tokens[start + 1] != "{":
        raise VRMLConversionError("Ожидался узел VRML с блоком в фигурных скобках.")
    body, end = _consume_group(tokens, start + 1)
    return tokens[start], body, end


def _direct_nodes(tokens: list[str]) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Collect direct child nodes, skipping their nested contents safely."""
    nodes: dict[str, list[tuple[str, ...]]] = {}
    cursor = 0
    while cursor < len(tokens):
        name, body, cursor = _consume_node(tokens, cursor)
        nodes.setdefault(name, []).append(tuple(body))
    return {name: tuple(bodies) for name, bodies in nodes.items()}


def _find_field(tokens: list[str], field_name: str) -> int:
    """Find a known field token in a node body.

    Field names used by this converter are unique in each supported node's
    schema. The enclosing node and all nested brackets are parsed separately.
    """
    try:
        return tokens.index(field_name)
    except ValueError as error:
        raise VRMLConversionError(f"В VRML отсутствует обязательное поле {field_name}.") from error


def _read_array(tokens: list[str], field_name: str) -> tuple[str, ...]:
    """Read a flat array field while validating balanced nested syntax."""
    field_index = _find_field(tokens, field_name)
    array_start = field_index + 1
    if array_start >= len(tokens) or tokens[array_start] != "[":
        raise VRMLConversionError(f"Поле {field_name} должно содержать массив в квадратных скобках.")
    values, _ = _consume_group(tokens, array_start)
    if any(token in ("{", "}", "[", "]") for token in values):
        raise VRMLConversionError(f"В массиве {field_name} обнаружена вложенная структура.")
    return tuple(values)


def _read_scalar_values(tokens: list[str], field_name: str, count: int) -> tuple[str, ...]:
    """Read a fixed number of scalar values from a direct node field."""
    field_index = _find_field(tokens, field_name)
    values = tokens[field_index + 1 : field_index + 1 + count]
    if len(values) != count or any(value in ("{", "}", "[", "]") for value in values):
        raise VRMLConversionError(f"Поле {field_name} должно содержать {count} числовых значений.")
    for value in values:
        _finite_float(value, field_name)
    return tuple(values)


def _finite_float(value: str, field_name: str) -> float:
    """Parse and validate one finite floating-point token."""
    try:
        number = float(value)
    except ValueError as error:
        raise VRMLConversionError(f"Поле {field_name} содержит нечисловое значение {value!r}.") from error
    if not math.isfinite(number):
        raise VRMLConversionError(f"Поле {field_name} содержит NaN или Inf.")
    return number


def _parse_index_array(values: tuple[str, ...], field_name: str) -> tuple[int, ...]:
    """Validate -1-separated triangles and return their integer indices."""
    indices: list[int] = []
    current_face: list[int] = []
    for value in values:
        try:
            index = int(value)
        except ValueError as error:
            raise VRMLConversionError(f"Индекс в {field_name} не является целым числом: {value!r}.") from error
        if index == -1:
            if len(current_face) != 3:
                raise VRMLConversionError(f"Поле {field_name} должно содержать только треугольники.")
            current_face.clear()
        elif index < 0:
            raise VRMLConversionError(f"Недопустимый индекс {index} в {field_name}.")
        else:
            current_face.append(index)
            if len(current_face) > 3:
                raise VRMLConversionError(f"Поле {field_name} должно содержать только треугольники.")
        indices.append(index)
    if current_face:
        raise VRMLConversionError(f"Последняя грань в {field_name} не завершена индексом -1.")
    if not indices:
        raise VRMLConversionError(f"Поле {field_name} не должно быть пустым.")
    return tuple(indices)


def _node_field(tokens: list[str], field: str, expected_type: str) -> list[str]:
    """Read a node-valued field, such as ``coord Coordinate { ... }``."""
    field_index = _find_field(tokens, field)
    node_start = field_index + 1
    name, body, _ = _consume_node(tokens, node_start)
    if name != expected_type:
        raise VRMLConversionError(f"Поле {field} должно содержать узел {expected_type}, получен {name}.")
    return body


def _parse_vrml1(text: str) -> _MeshData:
    """Parse the exact nested node layout emitted by ``export_vrml``."""
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if first_line != "#VRML V1.0 ascii":
        raise VRMLConversionError("Ожидался заголовок #VRML V1.0 ascii.")
    tokens = _tokenize_vrml(text)
    if not tokens:
        raise VRMLConversionError("VRML-файл не содержит сцену.")
    root_name, root_body, root_end = _consume_node(tokens, 0)
    if root_name != "Separator" or root_end != len(tokens):
        raise VRMLConversionError("Ожидался единственный корневой узел Separator.")
    root_nodes = _direct_nodes(root_body)

    def required_node(name: str) -> list[str]:
        matches = root_nodes.get(name, ())
        if len(matches) != 1:
            raise VRMLConversionError(f"В Separator должен быть ровно один узел {name}.")
        return list(matches[0])

    material = required_node("Material")
    hints = required_node("ShapeHints")
    coordinate3 = required_node("Coordinate3")
    normal = required_node("Normal")
    normal_binding = required_node("NormalBinding")
    indexed_faces = required_node("IndexedFaceSet")

    binding_index = _find_field(normal_binding, "value")
    if normal_binding[binding_index + 1 : binding_index + 2] != ["PER_VERTEX_INDEXED"]:
        raise VRMLConversionError("Поддерживается только NormalBinding PER_VERTEX_INDEXED.")
    ordering_index = _find_field(hints, "vertexOrdering")
    ordering = hints[ordering_index + 1] if ordering_index + 1 < len(hints) else ""
    if ordering not in ("COUNTERCLOCKWISE", "CLOCKWISE"):
        raise VRMLConversionError("ShapeHints должен задавать CLOCKWISE или COUNTERCLOCKWISE.")

    coordinates = _read_array(coordinate3, "point")
    normals = _read_array(normal, "vector")
    if not coordinates or len(coordinates) % 3:
        raise VRMLConversionError("Coordinate3.point должен содержать непустые тройки координат.")
    if not normals or len(normals) % 3:
        raise VRMLConversionError("Normal.vector должен содержать непустые тройки нормалей.")
    for value in coordinates:
        _finite_float(value, "Coordinate3.point")
    for value in normals:
        _finite_float(value, "Normal.vector")

    coord_indices = _parse_index_array(_read_array(indexed_faces, "coordIndex"), "coordIndex")
    normal_indices = _parse_index_array(_read_array(indexed_faces, "normalIndex"), "normalIndex")
    vertex_count = len(coordinates) // 3
    normal_count = len(normals) // 3
    for index in coord_indices:
        if index >= 0 and index >= vertex_count:
            raise VRMLConversionError(f"coordIndex {index} выходит за пределы массива координат.")
    for index in normal_indices:
        if index >= 0 and index >= normal_count:
            raise VRMLConversionError(f"normalIndex {index} выходит за пределы массива нормалей.")
    if len(coord_indices) != len(normal_indices):
        raise VRMLConversionError("coordIndex и normalIndex должны иметь одинаковую структуру.")

    return _MeshData(
        coordinates=coordinates,
        normals=normals,
        coord_indices=coord_indices,
        normal_indices=normal_indices,
        ambient_color=_read_scalar_values(material, "ambientColor", 3),  # type: ignore[arg-type]
        diffuse_color=_read_scalar_values(material, "diffuseColor", 3),  # type: ignore[arg-type]
        specular_color=_read_scalar_values(material, "specularColor", 3),  # type: ignore[arg-type]
        shininess=_read_scalar_values(material, "shininess", 1)[0],
        counterclockwise=ordering == "COUNTERCLOCKWISE",
    )


def _format_triples(values: tuple[str, ...]) -> list[str]:
    """Format flat value tokens as comma-terminated three-component rows."""
    return ["      " + " ".join(values[index : index + 3]) + "," for index in range(0, len(values), 3)]


def _format_indices(indices: tuple[int, ...]) -> list[str]:
    """Format each triangle as a VRML -1-terminated row."""
    return [
        f"      {indices[index]} {indices[index + 1]} {indices[index + 2]} -1,"
        for index in range(0, len(indices), 4)
    ]


def _serialize_vrml2(mesh: _MeshData) -> str:
    """Write parsed arrays as VRML 2.0 nodes, preserving scalar lexemes."""
    ambient = tuple(_finite_float(value, "ambientColor") for value in mesh.ambient_color)
    ambient_intensity = 0.2126 * ambient[0] + 0.7152 * ambient[1] + 0.0722 * ambient[2]
    lines = [
        "#VRML V2.0 utf8",
        "# Converted from DepthMapConverter VRML 1.0 output",
        "Shape {",
        "  appearance Appearance {",
        "    material Material {",
        f"      ambientIntensity {format(ambient_intensity, '.17g')}",
        f"      diffuseColor {' '.join(mesh.diffuse_color)}",
        f"      specularColor {' '.join(mesh.specular_color)}",
        f"      shininess {mesh.shininess}",
        "    }",
        "  }",
        "  geometry IndexedFaceSet {",
        f"    ccw {'TRUE' if mesh.counterclockwise else 'FALSE'}",
        "    solid FALSE",
        "    convex TRUE",
        "    coord Coordinate {",
        "      point [",
    ]
    lines.extend(_format_triples(mesh.coordinates))
    lines.extend(("      ]", "    }", "    normal Normal {", "      vector ["))
    lines.extend(_format_triples(mesh.normals))
    lines.extend(("      ]", "    }", "    normalPerVertex TRUE", "    coordIndex ["))
    lines.extend(_format_indices(mesh.coord_indices))
    lines.extend(("    ]", "    normalIndex ["))
    lines.extend(_format_indices(mesh.normal_indices))
    lines.extend(("    ]", "  }", "}", ""))
    return "\n".join(lines)


def _parse_vrml2(text: str) -> _MeshData:
    """Parse our generated VRML 2.0 to independently verify resulting counts."""
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if first_line != "#VRML V2.0 utf8":
        raise VRMLConversionError("Ожидался заголовок #VRML V2.0 utf8.")
    tokens = _tokenize_vrml(text)
    root_name, root_body, root_end = _consume_node(tokens, 0)
    if root_name != "Shape" or root_end != len(tokens):
        raise VRMLConversionError("Результат должен содержать один корневой узел Shape.")
    geometry = _node_field(root_body, "geometry", "IndexedFaceSet")
    coordinate = _node_field(geometry, "coord", "Coordinate")
    normal = _node_field(geometry, "normal", "Normal")
    coordinates = _read_array(coordinate, "point")
    normals = _read_array(normal, "vector")
    coord_indices = _parse_index_array(_read_array(geometry, "coordIndex"), "coordIndex")
    normal_indices = _parse_index_array(_read_array(geometry, "normalIndex"), "normalIndex")
    return _MeshData(
        coordinates=coordinates,
        normals=normals,
        coord_indices=coord_indices,
        normal_indices=normal_indices,
        ambient_color=("0", "0", "0"),
        diffuse_color=("0", "0", "0"),
        specular_color=("0", "0", "0"),
        shininess="0",
        counterclockwise=True,
    )


def _verify_conversion(source: _MeshData, converted: _MeshData) -> None:
    """Require exact geometry-token preservation and matching mesh counts."""
    if source.vertex_count != converted.vertex_count:
        raise VRMLConversionError("Количество вершин изменилось при преобразовании.")
    if source.triangle_count != converted.triangle_count:
        raise VRMLConversionError("Количество треугольников изменилось при преобразовании.")
    if source.normal_count != converted.normal_count:
        raise VRMLConversionError("Количество нормалей изменилось при преобразовании.")
    if source.coordinates != converted.coordinates:
        raise VRMLConversionError("Координаты изменились при преобразовании.")
    if source.normals != converted.normals:
        raise VRMLConversionError("Нормали изменились при преобразовании.")
    if source.coord_indices != converted.coord_indices:
        raise VRMLConversionError("Индексы граней изменились при преобразовании.")
    if source.normal_indices != converted.normal_indices:
        raise VRMLConversionError("Индексы нормалей изменились при преобразовании.")


def _default_conversions(project_root: Path) -> tuple[tuple[Path, Path], ...]:
    """Return paths for the project's two provided VRML 1.0 exports."""
    output_directory = project_root / "output"
    return tuple(
        (
            output_directory / f"{stem}.vrml",
            output_directory / f"{stem}_blender.wrl",
        )
        for stem in ("DepthMap_Test", "DepthMap_12")
    )


def main() -> int:
    """Convert both default models or one explicitly supplied input/output pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="optional pair: input.vrml output.wrl")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if len(args.paths) == 0:
        conversions = _default_conversions(project_root)
    elif len(args.paths) == 2:
        conversions = ((Path(args.paths[0]), Path(args.paths[1])),)
    else:
        parser.error("укажите либо ни одного пути, либо пару input.vrml output.wrl")
    try:
        for input_path, output_path in conversions:
            report = convert_vrml1_to_vrml2(input_path, output_path)
            print(
                f"{report.input_path.name} -> {report.output_path.name}: "
                f"{report.vertex_count:,} вершин, {report.triangle_count:,} треугольников, "
                f"{report.normal_count:,} нормалей"
            )
    except (OSError, VRMLConversionError) as error:
        parser.exit(1, f"Ошибка конвертации: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
````

## tools/inspect_depth_maps.py


````python
"""Inspect the supplied depth maps and render data/mesh diagnostic images."""

from __future__ import annotations

import os
import sys
import base64
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh


OUTPUT_DIRECTORY = PROJECT_ROOT / "screenshots" / "diagnostics"
INPUT_MAPS = (
    ("DepthMap_Test.dat", 80_492, 159_874),
    ("DepthMap_12.dat", 39_447, 77_443),
)


@dataclass(slots=True)
class MapDiagnostic:
    """Numerical measurements collected for one map and its generated mesh."""

    filename: str
    depth_map: NDArray[np.float64]
    mesh: Mesh
    valid_mask: NDArray[np.bool_]
    connected_components: int
    horizontal_differences: NDArray[np.float64]
    vertical_differences: NDArray[np.float64]
    edges: NDArray[np.int64]
    edge_lengths: NDArray[np.float64]
    edge_depth_jumps: NDArray[np.float64]
    edge_z_jumps: NDArray[np.float64]
    edge_grid_steps: NDArray[np.int64]
    triangle_areas: NDArray[np.float64]
    nonlocal_edges: int


def main() -> int:
    """Analyze both provided maps, save six images, and write a Markdown report."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])

    diagnostics = [analyze_map(filename) for filename, _, _ in INPUT_MAPS]
    report_lines = [
        "# Диагностика карт глубины",
        "",
        "Скрипт использует существующие `read_depth_map` и `build_mesh`; исходные DAT-файлы и алгоритм сетки не изменяются.",
        "Глубины приведены в исходных условных единицах. Связные области рассчитаны по 4-связности пикселей.",
        "Для распределения рёбер учитываются уникальные неориентированные рёбра треугольных граней.",
        "Выбросы рёбер и площадей определяются правилом Tukey: `Q3 + 1.5 × IQR`.",
        "",
    ]

    for diagnostic, (_, expected_vertices, expected_faces) in zip(diagnostics, INPUT_MAPS):
        save_depth_map_image(diagnostic)
        save_validity_image(diagnostic)
        save_wireframe_image(diagnostic)
        report_lines.extend(
            format_report(diagnostic, expected_vertices=expected_vertices, expected_faces=expected_faces)
        )

    report_path = OUTPUT_DIRECTORY / "diagnostic_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines))
    print(f"\nОтчёт: {report_path}")
    print(f"Изображения: {OUTPUT_DIRECTORY}")
    del app
    return 0


def analyze_map(filename: str) -> MapDiagnostic:
    """Read one map, build its mesh, and calculate data/topology diagnostics."""
    depth_map = read_depth_map(PROJECT_ROOT / "data" / filename)
    mesh = build_mesh(depth_map)
    valid_mask = depth_map != 0
    valid_depths = depth_map[valid_mask]
    height, width = depth_map.shape

    horizontal_mask = valid_mask[:, :-1] & valid_mask[:, 1:]
    vertical_mask = valid_mask[:-1, :] & valid_mask[1:, :]
    horizontal_differences = np.abs(depth_map[:, 1:][horizontal_mask] - depth_map[:, :-1][horizontal_mask])
    vertical_differences = np.abs(depth_map[1:, :][vertical_mask] - depth_map[:-1, :][vertical_mask])

    triangle_edges = np.concatenate(
        (mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]), axis=0
    )
    edges = np.unique(np.sort(triangle_edges, axis=1), axis=0)
    source_rows, source_columns = np.nonzero(valid_mask)
    first_vertices = edges[:, 0]
    second_vertices = edges[:, 1]
    edge_rows = np.column_stack((source_rows[first_vertices], source_rows[second_vertices]))
    edge_columns = np.column_stack((source_columns[first_vertices], source_columns[second_vertices]))
    edge_grid_steps = np.maximum(np.abs(np.diff(edge_rows, axis=1)[:, 0]), np.abs(np.diff(edge_columns, axis=1)[:, 0]))
    nonlocal_edges = int(np.count_nonzero(edge_grid_steps > 1))

    edge_lengths = np.linalg.norm(mesh.vertices[edges[:, 1]] - mesh.vertices[edges[:, 0]], axis=1)
    edge_depth_jumps = np.abs(
        depth_map[source_rows[first_vertices], source_columns[first_vertices]]
        - depth_map[source_rows[second_vertices], source_columns[second_vertices]]
    )
    edge_z_jumps = np.abs(mesh.vertices[edges[:, 1], 2] - mesh.vertices[edges[:, 0], 2])
    triangle_vectors_a = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    triangle_vectors_b = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 0]]
    triangle_areas = np.linalg.norm(np.cross(triangle_vectors_a, triangle_vectors_b), axis=1) * 0.5

    assert valid_depths.size == mesh.vertex_count
    assert np.all(mesh.vertex_indices[~valid_mask] == -1)
    assert nonlocal_edges == 0, "Mesh Builder создал рёбра между несмежными пикселями."

    return MapDiagnostic(
        filename=filename,
        depth_map=depth_map,
        mesh=mesh,
        valid_mask=valid_mask,
        connected_components=_count_four_connected_components(valid_mask),
        horizontal_differences=horizontal_differences,
        vertical_differences=vertical_differences,
        edges=edges,
        edge_lengths=edge_lengths,
        edge_depth_jumps=edge_depth_jumps,
        edge_z_jumps=edge_z_jumps,
        edge_grid_steps=edge_grid_steps,
        triangle_areas=triangle_areas,
        nonlocal_edges=nonlocal_edges,
    )


def _count_four_connected_components(mask: NDArray[np.bool_]) -> int:
    """Count connected foreground regions using horizontal/vertical neighbors."""
    height, width = mask.shape
    visited = np.zeros_like(mask)
    component_count = 0
    for row, column in zip(*np.nonzero(mask)):
        if visited[row, column]:
            continue
        component_count += 1
        visited[row, column] = True
        pending: deque[tuple[int, int]] = deque([(int(row), int(column))])
        while pending:
            current_row, current_column = pending.pop()
            for next_row, next_column in (
                (current_row - 1, current_column),
                (current_row + 1, current_column),
                (current_row, current_column - 1),
                (current_row, current_column + 1),
            ):
                if (
                    0 <= next_row < height
                    and 0 <= next_column < width
                    and mask[next_row, next_column]
                    and not visited[next_row, next_column]
                ):
                    visited[next_row, next_column] = True
                    pending.append((next_row, next_column))
    return component_count


def save_depth_map_image(diagnostic: MapDiagnostic) -> None:
    """Render measured depth values and mark missing pixels with a separate color."""
    height, width = diagnostic.depth_map.shape
    valid_values = diagnostic.depth_map[diagnostic.valid_mask]
    normalized = np.zeros_like(diagnostic.depth_map, dtype=np.float64)
    normalized[diagnostic.valid_mask] = (valid_values - valid_values.min()) / (valid_values.max() - valid_values.min())
    rgb = _depth_colormap(normalized)
    rgb[~diagnostic.valid_mask] = (220, 65, 170)
    source_image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    image_data = _qimage_data_url(source_image)
    plot_x, plot_y, plot_width, plot_height = 100, 100, 760, 570
    svg = _svg_start(1100, 760, f"{diagnostic.filename} - Depth Map")
    svg.append(
        f'<image x="{plot_x}" y="{plot_y}" width="{plot_width}" height="{plot_height}" '
        f'preserveAspectRatio="none" href="{image_data}"/>'
    )
    svg.extend(_svg_axes(plot_x, plot_y, plot_width, plot_height, width, height, "Column (X)", "Row (Y)"))
    svg.append(
        f'<defs><linearGradient id="depth" x1="0" y1="1" x2="0" y2="0">'
        f'<stop offset="0%" stop-color="{_color_css(_depth_colormap(np.array([[0.0]]))[0,0])}"/>'
        f'<stop offset="25%" stop-color="{_color_css(_depth_colormap(np.array([[0.25]]))[0,0])}"/>'
        f'<stop offset="50%" stop-color="{_color_css(_depth_colormap(np.array([[0.5]]))[0,0])}"/>'
        f'<stop offset="75%" stop-color="{_color_css(_depth_colormap(np.array([[0.75]]))[0,0])}"/>'
        f'<stop offset="100%" stop-color="{_color_css(_depth_colormap(np.array([[1.0]]))[0,0])}"/>'
        f'</linearGradient></defs>'
    )
    svg.append('<rect x="910" y="110" width="30" height="540" fill="url(#depth)" stroke="#475569"/>')
    svg.extend(
        (
            '<text x="905" y="98" text-anchor="end" class="small">Depth</text>',
            f'<text x="950" y="122" class="small">{valid_values.max():.4f}</text>',
            f'<text x="950" y="650" class="small">{valid_values.min():.4f}</text>',
            '<rect x="875" y="680" width="14" height="14" fill="#dc41aa"/>',
            '<text x="895" y="692" class="small">Missing measurement (0)</text>',
        )
    )
    _save_svg(svg, diagnostic.filename, "depth")


def save_validity_image(diagnostic: MapDiagnostic) -> None:
    """Render the valid/missing mask and show the valid-pixel percentage."""
    height, width = diagnostic.valid_mask.shape
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[diagnostic.valid_mask] = (40, 190, 125)
    rgb[~diagnostic.valid_mask] = (35, 43, 59)
    source_image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    image_data = _qimage_data_url(source_image)
    fill_percent = float(np.count_nonzero(diagnostic.valid_mask)) * 100.0 / diagnostic.valid_mask.size
    plot_x, plot_y, plot_width, plot_height = 100, 100, 760, 570
    svg = _svg_start(1100, 760, f"{diagnostic.filename} - Validity Mask ({fill_percent:.2f}% filled)")
    svg.append(
        f'<image x="{plot_x}" y="{plot_y}" width="{plot_width}" height="{plot_height}" '
        f'preserveAspectRatio="none" href="{image_data}"/>'
    )
    svg.extend(_svg_axes(plot_x, plot_y, plot_width, plot_height, width, height, "Column (X)", "Row (Y)"))
    svg.extend(
        (
            '<rect x="880" y="240" width="14" height="14" fill="#28be7d"/>',
            '<text x="900" y="252" class="small">Valid pixel</text>',
            '<rect x="880" y="275" width="14" height="14" fill="#232b3b"/>',
            '<text x="900" y="287" class="small">Missing pixel</text>',
            f'<text x="880" y="335" class="large">{fill_percent:.2f}%</text>',
        )
    )
    _save_svg(svg, diagnostic.filename, "validity")


def save_wireframe_image(diagnostic: MapDiagnostic) -> None:
    """Draw every unique Mesh edge in an orthographic top view without interpolation."""
    plot_x, plot_y, plot_width, plot_height = 100, 100, 760, 570
    svg = _svg_start(1100, 760, f"{diagnostic.filename} - 3D Wireframe, Top View")
    svg.append(
        f'<rect x="{plot_x}" y="{plot_y}" width="{plot_width}" height="{plot_height}" fill="#0d1420"/>'
    )

    x_coordinates = diagnostic.mesh.vertices[:, 0]
    y_coordinates = diagnostic.mesh.vertices[:, 1]
    x_min, x_max = float(x_coordinates.min()), float(x_coordinates.max())
    y_min, y_max = float(y_coordinates.min()), float(y_coordinates.max())
    x_span = max(x_max - x_min, np.finfo(np.float64).eps)
    y_span = max(y_max - y_min, np.finfo(np.float64).eps)
    view_aspect = plot_width / plot_height
    data_aspect = x_span / y_span
    if data_aspect > view_aspect:
        visible_y_span = x_span / view_aspect
        y_padding = (visible_y_span - y_span) * 0.5
        y_min -= y_padding
        y_max += y_padding
    else:
        visible_x_span = y_span * view_aspect
        x_padding = (visible_x_span - x_span) * 0.5
        x_min -= x_padding
        x_max += x_padding

    vertices = diagnostic.mesh.vertices
    edge_segments = vertices[diagnostic.edges]
    x0 = plot_x + (edge_segments[:, 0, 0] - x_min) / (x_max - x_min) * plot_width
    x1 = plot_x + (edge_segments[:, 1, 0] - x_min) / (x_max - x_min) * plot_width
    y0 = plot_y + (y_max - edge_segments[:, 0, 1]) / (y_max - y_min) * plot_height
    y1 = plot_y + (y_max - edge_segments[:, 1, 1]) / (y_max - y_min) * plot_height

    commands = (
        f"M{first_x:.2f},{first_y:.2f}L{second_x:.2f},{second_y:.2f}"
        for first_x, first_y, second_x, second_y in zip(x0, y0, x1, y1)
    )
    svg.append(
        f'<path d="{" ".join(commands)}" fill="none" stroke="#73bedc" '
        'stroke-width="0.75" stroke-linecap="butt"/>'
    )
    svg.extend(_svg_axes(plot_x, plot_y, plot_width, plot_height, diagnostic.mesh.map_shape[1], diagnostic.mesh.map_shape[0], "X", "Y"))
    svg.extend(
        (
            '<text x="885" y="145" class="small">Orthographic XY view</text>',
            '<text x="885" y="175" class="small">Mesh coordinates</text>',
            f'<text x="885" y="205" class="small">Edges: {_format_count(diagnostic.edges.shape[0])}</text>',
            f'<text x="885" y="235" class="small">Faces: {_format_count(diagnostic.mesh.face_count)}</text>',
        )
    )
    _save_svg(svg, diagnostic.filename, "wireframe_top")


def format_report(
    diagnostic: MapDiagnostic, expected_vertices: int, expected_faces: int
) -> list[str]:
    """Format numerical statistics and geometry checks as a report section."""
    depth_map = diagnostic.depth_map
    mesh = diagnostic.mesh
    valid_depths = depth_map[diagnostic.valid_mask]
    fill_percent = valid_depths.size * 100.0 / depth_map.size
    bounds = np.column_stack((mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)))
    edge_summary = _distribution_summary(diagnostic.edge_lengths)
    area_summary = _distribution_summary(diagnostic.triangle_areas)
    raw_jump_summary = _distribution_summary(diagnostic.edge_depth_jumps)
    normalized_jump_summary = _distribution_summary(diagnostic.edge_z_jumps)
    horizontal_summary = _difference_summary(diagnostic.horizontal_differences)
    vertical_summary = _difference_summary(diagnostic.vertical_differences)
    edge_fence = edge_summary["upper_fence"]
    area_fence = area_summary["upper_fence"]
    long_edge_count = int(np.count_nonzero(diagnostic.edge_lengths > edge_fence))
    large_area_count = int(np.count_nonzero(diagnostic.triangle_areas > area_fence))
    p95_edge_jump = float(np.percentile(diagnostic.edge_depth_jumps, 95))
    sharp_jump_count = int(np.count_nonzero(diagnostic.edge_depth_jumps > p95_edge_jump))
    map_height, map_width = depth_map.shape
    xy_scale = 1.0 / max(map_width - 1, map_height - 1)
    z_range = float(np.ptp(mesh.vertices[:, 2]))
    xy_ranges = (float(np.ptp(mesh.vertices[:, 0])), float(np.ptp(mesh.vertices[:, 1])))
    xy_max_range = max(xy_ranges)
    z_to_xy_ratio = z_range / xy_max_range if xy_max_range else float("nan")
    expected_match = mesh.vertex_count == expected_vertices and mesh.face_count == expected_faces

    lines = [
        f"## {diagnostic.filename}",
        "",
        f"- Графики: [{diagnostic.filename} Depth Map]({Path(diagnostic.filename).stem}_depth.svg), "
        f"[Validity Mask]({Path(diagnostic.filename).stem}_validity.svg), "
        f"[3D Wireframe Top View]({Path(diagnostic.filename).stem}_wireframe_top.svg).",
        f"- Размер карты: **{map_width} × {map_height}**; значений: **{_format_count(depth_map.size)}**.",
        f"- Ненулевые: **{_format_count(valid_depths.size)} ({fill_percent:.4f}%)**; нулевые: **{_format_count(depth_map.size - valid_depths.size)}**.",
        f"- Глубина (ненулевые): min **{valid_depths.min():.8f}**, max **{valid_depths.max():.8f}**, median **{np.median(valid_depths):.8f}**, mean **{np.mean(valid_depths):.8f}**, std **{np.std(valid_depths):.8f}**.",
        f"- Связные области валидных пикселей (4-связность): **{diagnostic.connected_components}**.",
        f"- Mesh: **{_format_count(mesh.vertex_count)} вершин**, **{_format_count(mesh.face_count)} треугольников**, **{_format_count(mesh.normals.shape[0])} нормалей**; контрольное совпадение: **{expected_match}** (ожидалось {_format_count(expected_vertices)}/{_format_count(expected_faces)}).",
        f"- Диапазон X: `{bounds[0,0]:.8f} … {bounds[0,1]:.8f}`; Y: `{bounds[1,0]:.8f} … {bounds[1,1]:.8f}`; Z: `{bounds[2,0]:.8f} … {bounds[2,1]:.8f}`.",
        f"- Соседние ненулевые по горизонтали: **{_format_count(diagnostic.horizontal_differences.size)}** пар; |Δdepth| median **{horizontal_summary['median']:.8f}**, P95 **{horizontal_summary['p95']:.8f}**.",
        f"- Соседние ненулевые по вертикали: **{_format_count(diagnostic.vertical_differences.size)}** пар; |Δdepth| median **{vertical_summary['median']:.8f}**, P95 **{vertical_summary['p95']:.8f}**.",
        f"- По уникальным рёбрам Mesh: **{_format_count(diagnostic.edges.shape[0])}**; длина 3D median **{edge_summary['median']:.8f}**, P95 **{edge_summary['p95']:.8f}**, P99 **{edge_summary['p99']:.8f}**, max **{edge_summary['max']:.8f}**; выбросов выше Tukey fence **{edge_fence:.8f}**: **{_format_count(long_edge_count)}**.",
        f"- По рёбрам Mesh: исходный |Δdepth| median **{raw_jump_summary['median']:.8f}**, P95 **{raw_jump_summary['p95']:.8f}**, max **{raw_jump_summary['max']:.8f}**; |ΔZ| normalized median **{normalized_jump_summary['median']:.8f}**, P95 **{normalized_jump_summary['p95']:.8f}**, max **{normalized_jump_summary['max']:.8f}**.",
        f"- Соседние по сетке рёбра с |Δdepth| выше P95: **{sharp_jump_count}** (порог **{p95_edge_jump:.8f}**).",
        f"- Площадь треугольника: median **{area_summary['median']:.10g}**, P95 **{area_summary['p95']:.10g}**, P99 **{area_summary['p99']:.10g}**, max **{area_summary['max']:.10g}**; Tukey fence **{area_fence:.10g}**, превышений **{_format_count(large_area_count)}**; нулевых площадей **{np.count_nonzero(diagnostic.triangle_areas == 0)}**.",
        f"- Топологическая локальность: рёбер с шагом по пиксельной сетке больше 1: **{diagnostic.nonlocal_edges}**. Максимальный шаг по сетке: **{diagnostic.edge_grid_steps.max(initial=0)}**.",
        f"- Ссылки на отсутствующие пиксели: **0**; количество вершин совпадает с числом ненулевых измерений: **{mesh.vertex_count == valid_depths.size}**.",
        f"- Нормирование Z: Sxy = **{xy_scale:.10f}**, Sz = **{mesh.z_scale:.10f}**; диапазон Z **{z_range:.8f}**, диапазоны XY **{xy_ranges[0]:.8f} × {xy_ranges[1]:.8f}**; Z-range / max(XY-range) = **{z_to_xy_ratio:.4f}**.",
        "",
        "### Интерпретация",
        "",
        f"- Отверстия в сетке ожидаемо соответствуют нулевым точкам: каждое ненулевое значение стало вершиной, нули не имеют индекса вершины; построитель не соединяет рёбра между несмежными пикселями (нарушений: {diagnostic.nonlocal_edges}).",
        f"- Правило диагоналей создаёт только локальные грани внутри ячейки 2×2. Число граней совпало с контрольным: {mesh.face_count == expected_faces}.",
        f"- Z нормирован на полный диапазон ненулевой глубины до примерно 1 условной единицы; его размах равен {z_range:.4f}, то есть {z_to_xy_ratio:.2f}× размаха большей оси XY. Глобальный масштаб не меняет топологию, но локальные ΔZ влияют на уклон, нормали и выбранную диагональ.",
        f"- Статистические выбросы: {long_edge_count} длинных рёбер и {large_area_count} больших площадей по Tukey fence. Это кандидаты для осмотра, а не сами по себе доказательство ошибки: исходная карта содержит резкие переходы глубины.",
        "",
        "### Наиболее резкие перепады на рёбрах сетки",
        "",
        "| Pixel A (row, col) | Pixel B (row, col) | `|Δdepth|` raw | `|ΔZ|` normalized | 3D edge length |",
        "|---|---|---:|---:|---:|",
    ]
    for edge_index in np.argsort(diagnostic.edge_depth_jumps)[-5:][::-1]:
        first_vertex, second_vertex = diagnostic.edges[edge_index]
        source_rows, source_columns = np.nonzero(diagnostic.valid_mask)
        first_position = (int(source_rows[first_vertex]), int(source_columns[first_vertex]))
        second_position = (int(source_rows[second_vertex]), int(source_columns[second_vertex]))
        lines.append(
            f"| {first_position} | {second_position} | {diagnostic.edge_depth_jumps[edge_index]:.8f} | "
            f"{diagnostic.edge_z_jumps[edge_index]:.8f} | {diagnostic.edge_lengths[edge_index]:.8f} |"
        )
    lines.append("")
    return lines


def _distribution_summary(values: NDArray[np.float64]) -> dict[str, float]:
    """Return common percentiles and Tukey's upper outlier fence."""
    q1, q3 = np.percentile(values, [25, 75])
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
        "upper_fence": float(q3 + 1.5 * (q3 - q1)),
    }


def _difference_summary(values: NDArray[np.float64]) -> dict[str, float]:
    """Return the median and P95 of neighboring absolute depth differences."""
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def _format_count(value: int) -> str:
    """Format an integer with spaces as thousands separators."""
    return f"{value:,}".replace(",", " ")


def _depth_colormap(normalized: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Map normalized depths through a compact blue-green-yellow-red ramp."""
    stops = np.array(
        [
            [0.00, 34, 45, 105],
            [0.25, 27, 125, 170],
            [0.50, 50, 180, 135],
            [0.75, 222, 196, 63],
            [1.00, 226, 84, 45],
        ],
        dtype=np.float64,
    )
    output = np.empty((*normalized.shape, 3), dtype=np.uint8)
    for channel in range(3):
        output[..., channel] = np.interp(
            normalized, stops[:, 0], stops[:, channel + 1]
        ).astype(np.uint8)
    return output


def _qimage_data_url(image: QImage) -> str:
    """Encode a Qt image as an embedded PNG data URL for an SVG plot."""
    byte_array = QByteArray()
    buffer = QBuffer(byte_array)
    if not buffer.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(buffer, "PNG"):
        raise OSError("Не удалось сериализовать исходное изображение в PNG.")
    buffer.close()
    encoded = base64.b64encode(bytes(byte_array)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _color_css(rgb: NDArray[np.uint8]) -> str:
    """Format an RGB triplet as a CSS hexadecimal color."""
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def _svg_start(width: int, height: int, title: str) -> list[str]:
    """Start a standalone SVG plot with basic browser-independent styling."""
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#263244}.small{font-size:13px}.large{font-size:22px;font-weight:bold}</style>',
        f'<text x="550" y="52" text-anchor="middle" font-size="22" font-weight="600">{title}</text>',
    ]


def _svg_axes(
    left: int,
    top: int,
    plot_width: int,
    plot_height: int,
    source_width: int,
    source_height: int,
    x_label: str,
    y_label: str,
) -> list[str]:
    """Return SVG elements for a source-pixel frame, ticks, and axis labels."""
    elements = [
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#475569" stroke-width="1"/>'
    ]
    for tick in np.linspace(0, source_width - 1, 5, dtype=int):
        x = left + int(round((int(tick) / max(source_width - 1, 1)) * plot_width))
        elements.extend(
            (
                f'<line x1="{x}" y1="{top + plot_height}" x2="{x}" y2="{top + plot_height + 6}" stroke="#475569"/>',
                f'<text x="{x}" y="{top + plot_height + 24}" text-anchor="middle" class="small">{int(tick)}</text>',
            )
        )
    for tick in np.linspace(0, source_height - 1, 5, dtype=int):
        y = top + int(round((int(tick) / max(source_height - 1, 1)) * plot_height))
        elements.extend(
            (
                f'<line x1="{left - 6}" y1="{y}" x2="{left}" y2="{y}" stroke="#475569"/>',
                f'<text x="{left - 12}" y="{y + 4}" text-anchor="end" class="small">{int(tick)}</text>',
            )
        )
    elements.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{top + plot_height + 52}" text-anchor="middle" class="small">{x_label}</text>'
    )
    elements.append(
        f'<text x="26" y="{top + plot_height / 2:.1f}" text-anchor="middle" class="small" transform="rotate(-90 26 {top + plot_height / 2:.1f})">{y_label}</text>'
    )
    return elements


def _save_svg(elements: list[str], filename: str, suffix: str) -> None:
    """Save one standalone SVG diagnostic using a predictable filename."""
    stem = Path(filename).stem
    output_path = OUTPUT_DIRECTORY / f"{stem}_{suffix}.svg"
    output_path.write_text("\n".join((*elements, "</svg>", "")), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
````
