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
