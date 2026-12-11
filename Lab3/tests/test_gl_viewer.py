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
