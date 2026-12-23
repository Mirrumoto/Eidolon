"""Auto-rotating 3D preview of a generated model (OpenGL, flat-shaded clay look).

Shading modes ("lit", "clay", "wireframe") switch through one uniform on the existing shader, and
the turntable is a gate on the spin timer: both stay inside PySide6-Essentials' QtOpenGLWidgets, so
no extra packages are needed. Everything works offline.
"""
from __future__ import annotations

import math
from ctypes import CFUNCTYPE, c_int, c_uint, c_void_p
from typing import Optional

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMatrix4x4, QSurfaceFormat
from PySide6.QtOpenGL import (
    QOpenGLBuffer, QOpenGLFunctions_3_3_Core, QOpenGLShader, QOpenGLShaderProgram, QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..runtime.glb import Mesh
from .styles import PANEL

GL_DEPTH_TEST = 0x0B71
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_TRIANGLES = 0x0004
GL_FLOAT = 0x1406
GL_UNSIGNED_SHORT = 0x1403
GL_UNSIGNED_INT = 0x1405
GL_LINE = 0x1B01
GL_FILL = 0x1B02
GL_FRONT_AND_BACK = 0x0408

# The shading switch offered by the 3D tab; "lit" is the default and the fallback for unknown names.
SHADING_MODES = ("lit", "clay", "wireframe")
SHADING_INDEX = {name: i for i, name in enumerate(SHADING_MODES)}

VERTEX = """#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 mv;
uniform mat4 mvp;
out vec3 vpos;
void main() {
    vpos = (mv * vec4(pos, 1.0)).xyz;
    gl_Position = mvp * vec4(pos, 1.0);
}
"""

# Normals come from screen-space derivatives, so the GLB needs no normal data. u_mode picks the
# look: 0 lit (the default clay render), 1 clay/matcap-style for reading neck seams and pitting,
# 2 wireframe (glPolygonMode draws the edges; this branch only colours them).
FRAGMENT = """#version 330 core
in vec3 vpos;
out vec4 color;
uniform int u_mode;
void main() {
    if (u_mode == 2) {
        color = vec4(0.62, 0.72, 0.82, 1.0);
        return;
    }
    vec3 n = normalize(cross(dFdx(vpos), dFdy(vpos)));
    vec3 toEye = -normalize(vpos);
    if (dot(n, toEye) < 0.0) n = -n;
    vec3 key = normalize(vec3(0.45, 0.75, 0.5));
    vec3 fill = normalize(vec3(-0.7, -0.1, 0.4));
    if (u_mode == 1) {
        float wrap = 0.42 + 0.58 * max(dot(n, key), 0.0);
        float spec = pow(max(dot(reflect(-key, n), toEye), 0.0), 24.0) * 0.35;
        vec3 clay = vec3(0.78, 0.74, 0.70);
        color = vec4(clamp(clay * wrap + vec3(spec), 0.0, 1.0), 1.0);
        return;
    }
    float light = 0.28 + 0.72 * max(dot(n, key), 0.0) + 0.28 * max(dot(n, fill), 0.0);
    float rim = pow(1.0 - max(dot(n, toEye), 0.0), 3.0) * 0.3;
    vec3 base = vec3(0.74, 0.78, 0.84);
    color = vec4(clamp(base * light + vec3(0.43, 0.91, 0.98) * rim, 0.0, 1.0), 1.0);
}
"""

FOV = 35.0
SPIN_DEG_PER_TICK = 0.6
DEFAULT_YAW, DEFAULT_PITCH = 25.0, 8.0


class _Gpu:
    def __init__(self, vao: QOpenGLVertexArrayObject, vbo: QOpenGLBuffer, ibo: Optional[QOpenGLBuffer], count: int, index_type: int):
        self.vao, self.vbo, self.ibo, self.count, self.index_type = vao, vbo, ibo, count, index_type

    def destroy(self) -> None:
        for obj in (self.ibo, self.vbo, self.vao):
            if obj is not None:
                obj.destroy()


class ModelView(QOpenGLWidget):
    """Shows a Mesh slowly spinning; drag to turn it, scroll to zoom, double-click to reset.

    The turntable can be paused with :meth:`set_spinning` and the look switched between the
    :data:`SHADING_MODES` with :meth:`set_shading`; both survive tab switches because the timer
    follows visibility and the shader mode is re-applied on every paint.
    """

    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.setMinimumSize(240, 200)
        self.setCursor(Qt.OpenHandCursor)
        self._pending: Optional[Mesh] = None
        self._gpu: list[_Gpu] = []
        self._program: Optional[QOpenGLShaderProgram] = None
        self._gl: Optional[QOpenGLFunctions_3_3_Core] = None
        self._draw_elements = None
        self._center = (0.0, 0.0, 0.0)
        self._scale = 1.0
        self.yaw, self.pitch, self.zoom = DEFAULT_YAW, DEFAULT_PITCH, 1.0
        self._drag_from: Optional[QPoint] = None
        self._spin = True  # the turntable gate; the timer itself only runs while the tab is visible
        self._shading = "lit"
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def set_mesh(self, mesh: Mesh) -> None:
        self._pending = mesh
        self._reset_view()
        self.update()

    def _reset_view(self) -> None:
        self.yaw, self.pitch, self.zoom = DEFAULT_YAW, DEFAULT_PITCH, 1.0

    # -- public viewport controls -------------------------------------------------
    def reset_camera(self) -> None:
        """Return to the default angle; the same action as double-clicking the viewport."""
        self._reset_view()
        self.update()

    def set_shading(self, mode: str) -> None:
        """Switch the lighting look; an unknown name falls back to the default lit render."""
        self._shading = mode if mode in SHADING_INDEX else "lit"
        self.update()

    def shading(self) -> str:
        return self._shading

    def set_spinning(self, on: bool) -> None:
        """Pause or resume the turntable; the timer only ticks while the widget is visible."""
        self._spin = bool(on)
        self._sync_timer()

    def is_spinning(self) -> bool:
        return self._spin

    def _sync_timer(self) -> None:
        if self._spin and self.isVisible():
            self._timer.start()
        else:
            self._timer.stop()

    # -- GL -------------------------------------------------------------------
    def initializeGL(self) -> None:  # noqa: N802 (Qt API)
        ctx = self.context()
        gl = QOpenGLFunctions_3_3_Core()
        if not gl.initializeOpenGLFunctions():
            self.failed.emit("this computer's graphics driver does not support OpenGL 3.3")
            return
        self._gl = gl
        # PySide's glDrawElements wrapper mishandles the offset pointer, so call the driver function directly.
        address = ctx.getProcAddress(b"glDrawElements")
        if address:
            self._draw_elements = CFUNCTYPE(None, c_uint, c_int, c_uint, c_void_p)(address)
        ctx.aboutToBeDestroyed.connect(self._release_gpu)
        program = QOpenGLShaderProgram(self)
        ok = (program.addShaderFromSourceCode(QOpenGLShader.Vertex, VERTEX)
              and program.addShaderFromSourceCode(QOpenGLShader.Fragment, FRAGMENT)
              and program.link())
        if not ok:
            self.failed.emit(f"the graphics driver rejected the preview shader ({program.log().strip()[:200]})")
            return
        self._program = program

    def _release_gpu(self) -> None:
        self.makeCurrent()
        for g in self._gpu:
            g.destroy()
        self._gpu = []
        self.doneCurrent()

    def _upload(self, mesh: Mesh) -> None:
        for g in self._gpu:
            g.destroy()
        self._gpu = []
        lo, hi = mesh.bounds_min, mesh.bounds_max
        self._center = tuple((a + b) / 2 for a, b in zip(lo, hi))
        diagonal = math.dist(lo, hi) or 1.0
        self._scale = 2.0 / diagonal
        for prim in mesh.primitives:
            vao = QOpenGLVertexArrayObject(self)
            vao.create()
            vao.bind()
            vbo = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
            vbo.create()
            vbo.bind()
            vbo.allocate(prim.positions, len(prim.positions))
            self._program.enableAttributeArray(0)
            self._program.setAttributeBuffer(0, GL_FLOAT, 0, 3, 12)
            ibo = None
            if prim.indices is not None:
                ibo = QOpenGLBuffer(QOpenGLBuffer.IndexBuffer)
                ibo.create()
                ibo.bind()
                ibo.allocate(prim.indices, len(prim.indices))
            vao.release()
            vbo.release()
            if ibo is not None:
                ibo.release()
            self._gpu.append(_Gpu(vao, vbo, ibo, prim.count, GL_UNSIGNED_SHORT if prim.index_size == 2 else GL_UNSIGNED_INT))

    def paintGL(self) -> None:  # noqa: N802 (Qt API)
        gl = self._gl
        if gl is None:
            return
        bg = QColor(PANEL)
        gl.glClearColor(bg.redF(), bg.greenF(), bg.blueF(), 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if self._program is None:
            return
        if self._pending is not None:
            mesh, self._pending = self._pending, None
            self._upload(mesh)
        if not self._gpu:
            return
        gl.glEnable(GL_DEPTH_TEST)
        proj = QMatrix4x4()
        proj.perspective(FOV, max(self.width(), 1) / max(self.height(), 1), 0.1, 50.0)
        mv = QMatrix4x4()
        mv.translate(0.0, 0.0, -3.4 / self.zoom)
        mv.rotate(self.pitch, 1.0, 0.0, 0.0)
        mv.rotate(self.yaw, 0.0, 1.0, 0.0)
        mv.scale(self._scale)
        mv.translate(-self._center[0], -self._center[1], -self._center[2])
        mode = SHADING_INDEX.get(self._shading, 0)
        self._program.bind()
        self._program.setUniformValue("mv", mv)
        self._program.setUniformValue("mvp", proj * mv)
        self._program.setUniformValue("u_mode", mode)
        gl.glPolygonMode(GL_LINE if mode == SHADING_INDEX["wireframe"] else GL_FILL, GL_FRONT_AND_BACK)
        for g in self._gpu:
            g.vao.bind()
            if g.ibo is not None and self._draw_elements is not None:
                self._draw_elements(GL_TRIANGLES, g.count, g.index_type, None)
            elif g.ibo is None:
                gl.glDrawArrays(GL_TRIANGLES, 0, g.count)
            g.vao.release()
        self._program.release()

    # -- interaction ----------------------------------------------------------
    def _tick(self) -> None:
        if self._drag_from is None and self._spin:
            self.yaw = (self.yaw + SPIN_DEG_PER_TICK) % 360.0
            self.update()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._timer.stop()  # the tab went away: the turntable must not keep ticking unseen
        super().hideEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.LeftButton:
            self._drag_from = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._drag_from is None:
            return
        pos = event.position().toPoint()
        self.yaw = (self.yaw + (pos.x() - self._drag_from.x()) * 0.5) % 360.0
        self.pitch = max(-89.0, min(89.0, self.pitch + (pos.y() - self._drag_from.y()) * 0.5))
        self._drag_from = pos
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.LeftButton:
            self._drag_from = None
            self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.reset_camera()

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.zoom = max(0.4, min(4.0, self.zoom * 1.0015 ** event.angleDelta().y()))
        self.update()
