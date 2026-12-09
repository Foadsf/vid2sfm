# SPDX-License-Identifier: Apache-2.0
"""
Vid2SfM Studio: the View layer.  Widgets bind to MainViewModel properties/signals and call its
slots; geometry arrives as packed float32 VBOs (SceneGeometryPayload) and is drawn with an
OpenGL 3.3 core-profile renderer (six shading modes, frustums, grid, clip plane, ruler, platter).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
from OpenGL import GL
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QScatterSeries, QValueAxis
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import (QAction, QColor, QFont, QFontDatabase, QKeySequence, QPainter, QPainterPath, QPalette, QPen,
                           QPixmap, QSurfaceFormat)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QMainWindow, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
                               QTabWidget, QVBoxLayout, QWidget)

from .model import ALL_MESH_FORMATS, ALL_PC_FORMATS, WORKFLOW_PRESETS, SceneGeometryPayload
from .sfm import ALGO_CATALOG
from .viewmodel import MainViewModel

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mts", ".m2ts")

# ----------------------------------------------------------------------------- palette
C_BG = "#0b0f14"
C_PANEL = "#111821"
C_CARD = "#151e29"
C_EDGE = "#223041"
C_TEXT = "#d8e1ea"
C_MUTED = "#7f8fa3"
C_ACCENT = "#38bdf8"
C_OK = "#34d399"
C_WARN = "#fbbf24"
C_ERR = "#fb7185"
C_CACHED = "#818cf8"

STATUS_COLORS = {"idle": "#3a4a5e", "running": C_ACCENT, "done": C_OK, "cached": C_CACHED, "error": C_ERR,
                 "skipped": C_WARN}

QSS = f"""
* {{ font-family: 'Segoe UI', 'Inter', 'Noto Sans', sans-serif; font-size: 10pt; color: {C_TEXT}; }}
QMainWindow, QWidget#root {{ background: {C_BG}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: {C_PANEL}; border: none; }}
QFrame#card {{ background: {C_CARD}; border: 1px solid {C_EDGE}; border-radius: 10px; }}
QLabel#cardTitle {{ color: {C_MUTED}; font-size: 8.5pt; font-weight: 600; letter-spacing: 1.2px; }}
QLabel#muted {{ color: {C_MUTED}; }}
QLabel#banner {{ color: {C_TEXT}; padding: 2px 4px; }}
QLabel#drop {{ border: 1.5px dashed #2f4257; border-radius: 10px; color: {C_MUTED}; padding: 14px; }}
QLabel#drop[active="true"] {{ border-color: {C_ACCENT}; color: {C_ACCENT}; }}
QLabel#badgeOk {{ background: rgba(52,211,153,0.12); color: {C_OK}; border: 1px solid rgba(52,211,153,0.4);
                  border-radius: 9px; padding: 3px 8px; font-size: 8.5pt; }}
QLabel#badgeWarn {{ background: rgba(251,191,36,0.12); color: {C_WARN}; border: 1px solid rgba(251,191,36,0.4);
                    border-radius: 9px; padding: 3px 8px; font-size: 8.5pt; }}
QLabel#badgeBad {{ background: rgba(251,113,133,0.14); color: {C_ERR}; border: 1px solid rgba(251,113,133,0.5);
                   border-radius: 9px; padding: 3px 8px; font-size: 8.5pt; }}
QPushButton {{ background: #1b2634; border: 1px solid {C_EDGE}; border-radius: 7px; padding: 6px 10px; }}
QPushButton:hover {{ background: #223143; border-color: #2f4560; }}
QPushButton:pressed {{ background: #18222e; }}
QPushButton:checked {{ background: rgba(56,189,248,0.16); border-color: {C_ACCENT}; color: #e0f4ff; }}
QPushButton:disabled {{ color: #4b5a6b; background: #141c25; border-color: #1a2533; }}
QPushButton#primary {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0ea5e9, stop:1 #10b981);
                       border: none; color: #04121c; font-weight: 700; padding: 9px; }}
QPushButton#primary:hover {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #38bdf8, stop:1 #34d399); }}
QPushButton#primary:disabled {{ background: #1b2634; color: #4b5a6b; }}
QPushButton#danger {{ border-color: rgba(251,113,133,0.5); color: {C_ERR}; }}
QPushButton#danger:disabled {{ border-color: #1a2533; color: #4b5a6b; }}
QPushButton#preset {{ text-align: left; padding: 7px 10px; }}
QPushButton#seg {{ border-radius: 6px; padding: 4px 7px; font-size: 9pt; }}
QComboBox, QDoubleSpinBox, QSpinBox {{ background: #0f1620; border: 1px solid {C_EDGE}; border-radius: 6px;
                                       padding: 4px 6px; }}
QComboBox QAbstractItemView {{ background: #0f1620; selection-background-color: #1e3a52; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid #3a4c62; background: #0f1620; }}
QCheckBox::indicator:checked {{ background: {C_ACCENT}; border-color: {C_ACCENT}; }}
QProgressBar {{ background: #0f1620; border: 1px solid {C_EDGE}; border-radius: 6px; height: 10px; text-align: center;
                font-size: 8pt; }}
QProgressBar::chunk {{ border-radius: 5px; background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0ea5e9,
                       stop:1 #10b981); }}
QSlider::groove:horizontal {{ height: 4px; background: #24344a; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; margin: -6px 0; border-radius: 7px; background: {C_ACCENT}; }}
QTabWidget::pane {{ border: 1px solid {C_EDGE}; border-radius: 8px; background: {C_CARD}; top: -1px; }}
QTabBar::tab {{ background: transparent; padding: 6px 14px; color: {C_MUTED}; }}
QTabBar::tab:selected {{ color: {C_TEXT}; border-bottom: 2px solid {C_ACCENT}; }}
QPlainTextEdit {{ background: #0a0e13; border: none; font-family: 'Cascadia Mono', 'Consolas', monospace;
                  font-size: 9pt; }}
QListWidget {{ background: #0f1620; border: 1px solid {C_EDGE}; border-radius: 6px; }}
QSplitter::handle {{ background: {C_BG}; }}
QStatusBar {{ background: {C_PANEL}; color: {C_MUTED}; }}
QToolTip {{ background: #0f1620; color: {C_TEXT}; border: 1px solid {C_EDGE}; }}
"""

# ----------------------------------------------------------------------------- shaders
BG_VS = """#version 330 core
out vec2 v_uv;
void main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); v_uv = p; gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }
"""
BG_FS = """#version 330 core
in vec2 v_uv; out vec4 o;
void main(){
  vec3 top = vec3(0.090, 0.122, 0.165), bot = vec3(0.027, 0.035, 0.050);
  vec3 c = mix(bot, top, smoothstep(0.0, 1.0, v_uv.y));
  float vig = smoothstep(1.25, 0.35, length(v_uv - vec2(0.5, 0.55)));
  o = vec4(c * (0.72 + 0.28 * vig), 1.0);
}
"""

MESH_VS = """#version 330 core
layout(location=0) in vec3 a_pos; layout(location=1) in vec3 a_nrm; layout(location=2) in vec3 a_col;
layout(location=3) in vec3 a_bary; layout(location=4) in float a_curv;
uniform mat4 u_mvp; uniform mat3 u_base;
out vec3 v_model; out vec3 v_pos; out vec3 v_nrm; out vec3 v_col; out vec3 v_bary; out float v_curv;
void main(){
  v_model = a_pos; v_pos = u_base * a_pos; v_nrm = u_base * a_nrm; v_col = a_col; v_bary = a_bary; v_curv = a_curv;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}
"""
MESH_FS = """#version 330 core
in vec3 v_model; in vec3 v_pos; in vec3 v_nrm; in vec3 v_col; in vec3 v_bary; in float v_curv;
uniform int u_mode; uniform vec3 u_eye; uniform vec4 u_clip; uniform int u_clip_on; uniform float u_curv_scale;
out vec4 o;
vec3 turbo(float x){
  x = clamp(x, 0.0, 1.0);
  vec4 kr = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  vec4 kg = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  vec4 kb = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  vec2 kr2 = vec2(-152.94239396, 59.28637943), kg2 = vec2(4.27729857, 2.82956604), kb2 = vec2(-89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, x, x*x, x*x*x); vec2 v2 = v4.zw * v4.z;
  return vec3(dot(v4,kr)+dot(v2,kr2), dot(v4,kg)+dot(v2,kg2), dot(v4,kb)+dot(v2,kb2));
}
float ggx(float NdH, float a){ float a2=a*a; float d=NdH*NdH*(a2-1.0)+1.0; return a2/(3.14159*d*d); }
void main(){
  if (u_clip_on == 1 && dot(vec4(v_model, 1.0), u_clip) < 0.0) discard;
  vec3 N = normalize(v_nrm); vec3 V = normalize(u_eye - v_pos);
  if (dot(N, V) < 0.0) N = -N;
  vec3 L1 = normalize(V + vec3(0.35, 0.55, 0.0)); vec3 L2 = normalize(vec3(-0.6, 0.3, -0.5));
  float hemi = 0.5 + 0.5 * N.y;
  vec3 amb = mix(vec3(0.10, 0.09, 0.08), vec3(0.20, 0.25, 0.32), hemi);
  vec3 d = fwidth(v_bary); vec3 a3 = smoothstep(vec3(0.0), d * 1.15, v_bary);
  float edge = 1.0 - min(min(a3.x, a3.y), a3.z);
  if (u_mode == 0) {
    vec3 base = mix(vec3(0.70, 0.76, 0.83), v_col, 0.35);
    float diff = max(dot(N, L1), 0.0) * 0.85 + max(dot(N, L2), 0.0) * 0.25;
    float spec = pow(max(dot(N, normalize(L1 + V)), 0.0), 48.0) * 0.35;
    vec3 c = base * (amb + diff) + spec;
    c = mix(c, vec3(0.06, 0.09, 0.13), edge * 0.85);
    o = vec4(pow(c, vec3(0.95)), 1.0);
  } else if (u_mode == 1) {
    vec3 alb = mix(v_col, vec3(0.86, 0.88, 0.91), 0.55); float rough = 0.30, metal = 0.85;
    vec3 F0 = mix(vec3(0.04), alb, metal); vec3 c = vec3(0.0);
    for (int i = 0; i < 2; i++) {
      vec3 L = i == 0 ? L1 : L2; float I = i == 0 ? 2.6 : 0.9; vec3 H = normalize(L + V);
      float NdL = max(dot(N, L), 0.0), NdV = max(dot(N, V), 1e-3), NdH = max(dot(N, H), 0.0);
      vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
      float k = (rough + 1.0) * (rough + 1.0) / 8.0;
      float G = (NdV / (NdV * (1.0 - k) + k)) * (NdL / (NdL * (1.0 - k) + k));
      vec3 spec = ggx(NdH, rough * rough) * G * F / max(4.0 * NdV * NdL, 1e-3);
      c += (((1.0 - F) * (1.0 - metal)) * alb / 3.14159 + spec) * NdL * I;
    }
    vec3 R = reflect(-V, N);
    vec3 env = mix(vec3(0.05, 0.05, 0.06), vec3(0.55, 0.62, 0.72), smoothstep(-0.2, 0.8, R.y));
    env += vec3(1.2) * smoothstep(0.92, 0.99, R.y) + vec3(0.6) * smoothstep(0.97, 1.0, abs(R.x));
    c += env * F0 * 0.9 + amb * alb * 0.25;
    c = c / (c + vec3(1.0));
    o = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
  } else if (u_mode == 2) {
    o = vec4(N * 0.5 + 0.5, 1.0);
  } else if (u_mode == 3) {
    vec3 c = turbo(0.5 + 0.5 * clamp(v_curv / max(u_curv_scale, 1e-12), -1.0, 1.0));
    float diff = 0.55 + 0.45 * max(dot(N, L1), 0.0);
    c = mix(c * diff, vec3(0.03), edge * 0.35);
    o = vec4(c, 1.0);
  } else {
    float fr = pow(1.0 - abs(dot(N, V)), 2.2);
    vec3 c = vec3(0.22, 0.74, 0.97) * (0.10 + 1.25 * fr) + vec3(0.52, 0.95, 1.0) * edge * 0.18;
    o = vec4(c, 0.08 + 0.62 * fr);
  }
}
"""

POINT_VS = """#version 330 core
layout(location=0) in vec3 a_pos; layout(location=1) in vec3 a_col;
uniform mat4 u_mvp; uniform float u_size; uniform vec4 u_clip; uniform int u_clip_on; uniform vec4 u_override;
out vec3 v_col; out float v_clip;
void main(){
  gl_Position = u_mvp * vec4(a_pos, 1.0); gl_PointSize = u_size;
  v_col = u_override.a > 0.0 ? u_override.rgb : a_col;
  v_clip = u_clip_on == 1 ? dot(vec4(a_pos, 1.0), u_clip) : 1.0;
}
"""
POINT_FS = """#version 330 core
in vec3 v_col; in float v_clip; out vec4 o;
void main(){
  if (v_clip < 0.0) discard;
  vec2 q = gl_PointCoord * 2.0 - 1.0; float r2 = dot(q, q);
  if (r2 > 1.0) discard;
  float shade = 0.78 + 0.22 * sqrt(1.0 - r2);
  o = vec4(v_col * shade, smoothstep(1.0, 0.72, r2));
}
"""

LINE_VS = """#version 330 core
layout(location=0) in vec3 a_pos; layout(location=1) in vec4 a_col;
uniform mat4 u_mvp; uniform vec4 u_override;
out vec4 v_col;
void main(){ gl_Position = u_mvp * vec4(a_pos, 1.0); v_col = u_override.a > 0.0 ? u_override : a_col; }
"""
LINE_FS = """#version 330 core
in vec4 v_col; out vec4 o;
void main(){ o = v_col; }
"""

MODE_INDEX = {"cad_lit_wire": 0, "pbr_metallic": 1, "normals": 2, "heatmap": 3, "xray_hologram": 4, "points": 5}
MODE_LABELS = (("cad_lit_wire", "CAD", "1"), ("pbr_metallic", "PBR", "2"), ("normals", "Normals", "3"),
               ("heatmap", "Curvature", "4"), ("xray_hologram", "X-Ray", "5"), ("points", "Points", "6"))


# ----------------------------------------------------------------------------- matrices
def base_rotation(up_axis: str) -> np.ndarray:
    """Model -> display (Y up).  COLMAP frames are y-down; canonical turntable frames are z-up."""
    if up_axis == "+Z":
        return np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)
    if up_axis == "+Y":
        return np.eye(3)
    return np.diag([1.0, -1.0, -1.0])


def mat4(R: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = R
    return M


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= max(np.linalg.norm(s), 1e-12)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    M = np.zeros((4, 4))
    M[0, 0], M[1, 1] = f / aspect, f
    M[2, 2], M[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    M[3, 2] = -1.0
    return M


def ortho(half_h: float, aspect: float, near: float, far: float) -> np.ndarray:
    M = np.eye(4)
    M[0, 0], M[1, 1] = 1.0 / (half_h * aspect), 1.0 / half_h
    M[2, 2], M[2, 3] = -2.0 / (far - near), -(far + near) / (far - near)
    return M


class OrbitCamera:
    def __init__(self) -> None:
        self.target = np.zeros(3)
        self.distance = 5.0
        self.yaw = math.radians(35.0)
        self.pitch = math.radians(22.0)
        self.fovy = 38.0
        self.ortho = False
        self.scene_radius = 2.0

    def eye(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        return self.target + self.distance * np.array([cp * math.sin(self.yaw), math.sin(self.pitch),
                                                       cp * math.cos(self.yaw)])

    def view(self) -> np.ndarray:
        return look_at(self.eye(), self.target, np.array([0.0, 1.0, 0.0]))

    def proj(self, aspect: float) -> np.ndarray:
        near = max(self.distance - 4.0 * self.scene_radius, self.distance * 0.002, 1e-4)
        far = self.distance + 6.0 * self.scene_radius
        if self.ortho:
            return ortho(self.distance * math.tan(math.radians(self.fovy) / 2), aspect, near, far)
        return perspective(self.fovy, aspect, near, far)

    def frame(self, center: np.ndarray, radius: float) -> None:
        self.target = np.asarray(center, np.float64)
        self.scene_radius = max(radius, 1e-6)
        self.distance = self.scene_radius / math.sin(math.radians(self.fovy) / 2) * 1.08

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.008
        self.pitch = max(-1.53, min(1.53, self.pitch + dy * 0.008))

    def pan(self, dx: float, dy: float, height_px: int) -> None:
        V = self.view()
        k = 2.0 * self.distance * math.tan(math.radians(self.fovy) / 2) / max(height_px, 1)
        self.target += (-dx * V[0, :3] + dy * V[1, :3]) * k

    def zoom(self, steps: float) -> None:
        self.distance = max(self.scene_radius * 0.02, min(self.scene_radius * 60, self.distance * (0.88 ** steps)))


def nice_step(span: float) -> float:
    raw = span / 10.0
    p = 10 ** math.floor(math.log10(max(raw, 1e-12)))
    for m in (1, 2, 5, 10):
        if raw <= m * p:
            return m * p
    return 10 * p


# ----------------------------------------------------------------------------- GL helpers
class _Mesh:
    def __init__(self) -> None:
        self.vao = 0
        self.vbo = 0
        self.count = 0

    def upload(self, data: np.ndarray, layout: List[int]) -> None:
        if self.vao == 0:
            self.vao = int(GL.glGenVertexArrays(1))
            self.vbo = int(GL.glGenBuffers(1))
        data = np.ascontiguousarray(data, dtype=np.float32)
        stride = data.shape[1] * 4 if data.ndim == 2 and data.size else sum(layout) * 4
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, max(data.nbytes, 4), data if data.size else None, GL.GL_STATIC_DRAW)
        off = 0
        for loc, n in enumerate(layout):
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, n, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(off))
            off += n * 4
        GL.glBindVertexArray(0)
        self.count = len(data) if data.size else 0

    def draw(self, prim: int, first: int = 0, count: Optional[int] = None) -> None:
        n = self.count if count is None else count
        if n <= 0 or self.vao == 0:
            return
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(prim, first, n)
        GL.glBindVertexArray(0)


def _compile(vs: str, fs: str) -> int:
    def sh(src: str, kind: int) -> int:
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode(errors="replace"))
        return s
    p = GL.glCreateProgram()
    a, b = sh(vs, GL.GL_VERTEX_SHADER), sh(fs, GL.GL_FRAGMENT_SHADER)
    GL.glAttachShader(p, a)
    GL.glAttachShader(p, b)
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode(errors="replace"))
    GL.glDeleteShader(a)
    GL.glDeleteShader(b)
    return int(p)


# ----------------------------------------------------------------------------- viewport
class GeometryViewport(QOpenGLWidget):
    def __init__(self, vm: MainViewModel, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.vm = vm
        self.cam = OrbitCamera()
        self.payload: Optional[SceneGeometryPayload] = None
        self._dirty = False
        self._ready = False
        self._base = np.diag([1.0, -1.0, -1.0])
        self._floor_y = 0.0
        self._curv_scale = 1.0
        self._press = None
        self._last = None
        self._moved = 0.0
        self.gl_info = ""
        self.setMinimumSize(420, 320)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        vm.geometryUpdated.connect(self.set_payload)
        vm.viewportModeChanged.connect(self._on_mode)
        vm.measurementChanged.connect(self.update)
        vm.cameraSelectionChanged.connect(self.update)
        self.hud = ViewportHudCanvas(self)

    # --- payload
    def set_payload(self, payload: SceneGeometryPayload) -> None:
        reframe = self.payload is None or payload.up_axis != self.payload.up_axis or \
            abs(payload.bbox_radius - self.payload.bbox_radius) > 0.25 * self.payload.bbox_radius
        self.payload = payload
        self._base = base_rotation(payload.up_axis)
        ref = payload.mesh_vbo[:, :3] if len(payload.mesh_vbo) else payload.point_vbo[:, :3]
        if len(ref):
            disp_y = ref.astype(np.float64) @ self._base[1]
            self._floor_y = float(np.percentile(disp_y, 1.0))
        if payload.up_axis == "+Z" and payload.platter_radius > 0:
            self._floor_y = 0.0
        if len(payload.mesh_vbo):
            self._curv_scale = float(np.percentile(np.abs(payload.mesh_vbo[:, 12]), 95)) or 1.0
        if reframe:
            self.frame_all()
        self._dirty = True
        self.update()

    def frame_all(self) -> None:
        if self.payload is None:
            return
        self.cam.frame(self._base @ np.asarray(self.payload.bbox_center, np.float64), self.payload.bbox_radius)
        self.update()

    def _on_mode(self) -> None:
        self.cam.ortho = self.vm.orthoProjection
        self.update()

    # --- GL lifecycle
    def initializeGL(self) -> None:
        self.p_bg = _compile(BG_VS, BG_FS)
        self.p_mesh = _compile(MESH_VS, MESH_FS)
        self.p_pts = _compile(POINT_VS, POINT_FS)
        self.p_line = _compile(LINE_VS, LINE_FS)
        self.empty_vao = int(GL.glGenVertexArrays(1))
        self.m_mesh, self.m_pts, self.m_frust = _Mesh(), _Mesh(), _Mesh()
        self.m_grid, self.m_extra, self.m_marks = _Mesh(), _Mesh(), _Mesh()
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        try:
            self.gl_info = (f"{GL.glGetString(GL.GL_RENDERER).decode()} · "
                            f"GL {GL.glGetString(GL.GL_VERSION).decode().split(' ')[0]}")
        except Exception:
            self.gl_info = "OpenGL"
        self._ready = True

    def _upload(self) -> None:
        p = self.payload
        self.m_mesh.upload(p.mesh_vbo, [3, 3, 3, 3, 1])
        self.m_pts.upload(p.point_vbo, [3, 3])
        self.m_frust.upload(p.frustum_vbo, [3, 4])
        self.m_grid.upload(self._grid_lines(), [3, 4])
        self._dirty = False

    def _grid_lines(self) -> np.ndarray:
        p = self.payload
        c = self._base @ np.asarray(p.bbox_center, np.float64)
        span = p.bbox_radius * 3.2
        step = nice_step(span)
        n = int(math.ceil(span / step / 2))
        cx, cz = round(c[0] / step) * step, round(c[2] / step) * step
        y = self._floor_y
        out = []
        for i in range(-n, n + 1):
            for horiz in (True, False):
                major = i % 5 == 0
                a = 0.34 if major else 0.14
                col = [0.42, 0.52, 0.64, a]
                if i == 0 and abs(cx) < 1e-9 and abs(cz) < 1e-9:
                    col = [0.95, 0.35, 0.40, 0.7] if horiz else [0.30, 0.55, 0.98, 0.7]
                if horiz:
                    p0, p1 = [cx - n * step, y, cz + i * step], [cx + n * step, y, cz + i * step]
                else:
                    p0, p1 = [cx + i * step, y, cz - n * step], [cx + i * step, y, cz + n * step]
                out += [p0 + col, p1 + col]
        self.grid_step = step
        return np.asarray(out, np.float32)

    def matrices(self):
        aspect = self.width() / max(self.height(), 1)
        P, V = self.cam.proj(aspect), self.cam.view()
        return P, V, P @ V, P @ V @ mat4(self._base)

    def _u(self, prog: int, name: str) -> int:
        return GL.glGetUniformLocation(prog, name)

    def paintGL(self) -> None:
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, int(self.width() * dpr), int(self.height() * dpr))
        GL.glClearColor(0.04, 0.05, 0.07, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self.p_bg)
        GL.glBindVertexArray(self.empty_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        GL.glBindVertexArray(0)
        if self.payload is None:
            GL.glUseProgram(0)
            return
        if self._dirty:
            self._upload()
        P, V, PV, MVP = self.matrices()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        vm = self.vm
        mode = MODE_INDEX.get(vm.renderStyle, 0)
        clip = self._clip_plane()

        # grid (display coords)
        if vm.showGrid:
            GL.glDepthMask(GL.GL_FALSE)
            self._lines(PV, self.m_grid)
            GL.glDepthMask(GL.GL_TRUE)

        has_mesh = self.m_mesh.count > 0
        draw_points = mode == 5 or not has_mesh
        if has_mesh and mode != 5:
            GL.glUseProgram(self.p_mesh)
            GL.glUniformMatrix4fv(self._u(self.p_mesh, "u_mvp"), 1, GL.GL_TRUE, MVP.astype(np.float32))
            GL.glUniformMatrix3fv(self._u(self.p_mesh, "u_base"), 1, GL.GL_TRUE, self._base.astype(np.float32))
            GL.glUniform1i(self._u(self.p_mesh, "u_mode"), mode)
            GL.glUniform3f(self._u(self.p_mesh, "u_eye"), *self.cam.eye())
            GL.glUniform4f(self._u(self.p_mesh, "u_clip"), *clip)
            GL.glUniform1i(self._u(self.p_mesh, "u_clip_on"), int(vm.clipEnabled))
            GL.glUniform1f(self._u(self.p_mesh, "u_curv_scale"), self._curv_scale)
            if mode == 4:
                GL.glDepthMask(GL.GL_FALSE)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
                self.m_mesh.draw(GL.GL_TRIANGLES)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                GL.glDepthMask(GL.GL_TRUE)
            else:
                self.m_mesh.draw(GL.GL_TRIANGLES)
        if draw_points:
            self._points(MVP, self.m_pts, vm.pointSizePx * self.devicePixelRatioF(), clip, vm.clipEnabled)

        if vm.showFrustums and self.m_frust.count:
            self._lines(MVP, self.m_frust)
            idx = vm.selectedCameraIndex
            if 0 <= idx and (idx + 1) * 20 <= self.payload.camera_count * 20:
                GL.glDisable(GL.GL_DEPTH_TEST)
                self._lines(MVP, self.m_frust, override=(1.0, 0.25, 0.85, 1.0), first=idx * 20, count=20)
                GL.glEnable(GL.GL_DEPTH_TEST)

        extra = self._extra_lines()
        if len(extra):
            self.m_extra.upload(extra, [3, 4])
            GL.glDisable(GL.GL_DEPTH_TEST)
            self._lines(MVP, self.m_extra)
            GL.glEnable(GL.GL_DEPTH_TEST)
        marks = self._marker_points()
        if len(marks):
            self.m_marks.upload(marks, [3, 3])
            GL.glDisable(GL.GL_DEPTH_TEST)
            self._points(MVP, self.m_marks, 13.0 * self.devicePixelRatioF(), (0, 0, 0, 1), False)
            GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(0)

    def _lines(self, mvp, mesh: _Mesh, override=(0, 0, 0, 0), first: int = 0, count: Optional[int] = None) -> None:
        GL.glUseProgram(self.p_line)
        GL.glUniformMatrix4fv(self._u(self.p_line, "u_mvp"), 1, GL.GL_TRUE, mvp.astype(np.float32))
        GL.glUniform4f(self._u(self.p_line, "u_override"), *override)
        mesh.draw(GL.GL_LINES, first, count)

    def _points(self, mvp, mesh: _Mesh, size: float, clip, clip_on: bool) -> None:
        GL.glUseProgram(self.p_pts)
        GL.glUniformMatrix4fv(self._u(self.p_pts, "u_mvp"), 1, GL.GL_TRUE, mvp.astype(np.float32))
        GL.glUniform1f(self._u(self.p_pts, "u_size"), size)
        GL.glUniform4f(self._u(self.p_pts, "u_clip"), *clip)
        GL.glUniform1i(self._u(self.p_pts, "u_clip_on"), int(clip_on))
        GL.glUniform4f(self._u(self.p_pts, "u_override"), 0, 0, 0, 0)
        mesh.draw(GL.GL_POINTS)

    def _clip_plane(self):
        if self.payload is None:
            return (0.0, 0.0, 0.0, 1.0)
        axis = {"X": 0, "Y": 1, "Z": 2}[self.vm.clipAxis]
        n_disp = np.eye(3)[axis]
        n_model = self._base.T @ n_disp
        c = np.asarray(self.payload.bbox_center, np.float64)
        p0 = c + self.vm.clipOffsetNorm * self.payload.bbox_radius * n_model
        sign = -1.0 if self.vm.clipInvert else 1.0
        return tuple(float(x) for x in (sign * n_model[0], sign * n_model[1], sign * n_model[2],
                                        -sign * float(n_model @ p0)))

    def _extra_lines(self) -> np.ndarray:
        out = []
        a, b = self.vm.ruler_points
        if a is not None and b is not None:
            out += [list(a) + [1.0, 0.8, 0.2, 1.0], list(b) + [1.0, 0.8, 0.2, 1.0]]
        p = self.payload
        if p is not None and p.up_axis == "+Z" and p.platter_radius > 0:
            r = p.platter_radius
            col = [0.22, 0.74, 0.97, 0.75]
            th = np.linspace(0, 2 * np.pi, 129)
            for k in range(128):
                out += [[r * math.cos(th[k]), r * math.sin(th[k]), 0.0] + col,
                        [r * math.cos(th[k + 1]), r * math.sin(th[k + 1]), 0.0] + col]
            out += [[0, 0, 0, 0.98, 0.75, 0.15, 0.9], [0, 0, 1.6 * p.bbox_radius, 0.98, 0.75, 0.15, 0.0]]
        if self.vm.platterCutEnabled and p is not None:
            z = self.vm.platterCutZ
            r = max(p.platter_radius, 0.6 * p.bbox_radius)
            col = [0.98, 0.44, 0.52, 0.8]
            corners = [[-r, -r, z], [r, -r, z], [r, r, z], [-r, r, z]]
            if p.up_axis != "+Z":
                corners = []
            for k in range(len(corners)):
                out += [corners[k] + col, corners[(k + 1) % 4] + col]
        return np.asarray(out, np.float32) if out else np.zeros((0, 7), np.float32)

    def _marker_points(self) -> np.ndarray:
        out = []
        a, b = self.vm.ruler_points
        for q in (a, b):
            if q is not None:
                out.append(list(q) + [1.0, 0.8, 0.2])
        rec = self.vm.selected_camera_record
        if rec is not None and self.vm.showFrustums:
            out.append(list(rec.optical_center) + [1.0, 0.25, 0.85])
        return np.asarray(out, np.float32) if out else np.zeros((0, 6), np.float32)

    # --- projection helpers for the HUD and picking
    def project(self, model_pt) -> Optional[QPointF]:
        _P, _V, _PV, MVP = self.matrices()
        h = MVP @ np.append(np.asarray(model_pt, np.float64), 1.0)
        if h[3] <= 1e-9:
            return None
        ndc = h[:3] / h[3]
        return QPointF((ndc[0] * 0.5 + 0.5) * self.width(), (0.5 - ndc[1] * 0.5) * self.height())

    def ray_through(self, x: float, y: float):
        _P, _V, PV, _ = self.matrices()
        inv = np.linalg.inv(PV)
        nx, ny = 2.0 * x / max(self.width(), 1) - 1.0, 1.0 - 2.0 * y / max(self.height(), 1)
        a = inv @ np.array([nx, ny, -1.0, 1.0])
        b = inv @ np.array([nx, ny, 1.0, 1.0])
        a, b = a[:3] / a[3], b[:3] / b[3]
        d = b - a
        d /= np.linalg.norm(d)
        return self._base.T @ a, self._base.T @ d

    # --- input
    def mousePressEvent(self, e) -> None:
        self._press = e.position()
        self._last = e.position()
        self._moved = 0.0

    def mouseMoveEvent(self, e) -> None:
        if self._last is None or not e.buttons():
            return
        d = e.position() - self._last
        self._last = e.position()
        self._moved += abs(d.x()) + abs(d.y())
        if e.buttons() & Qt.LeftButton and not (e.modifiers() & Qt.ShiftModifier):
            self.cam.orbit(d.x(), d.y())
        else:
            self.cam.pan(d.x(), d.y(), self.height())
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._moved < 4 and self.payload is not None:
            o, d = self.ray_through(e.position().x(), e.position().y())
            self.vm.pickViewportRayCommand(o, d)
        self._last = None

    def mouseDoubleClickEvent(self, e) -> None:
        self.frame_all()

    def wheelEvent(self, e) -> None:
        self.cam.zoom(e.angleDelta().y() / 120.0)
        self.update()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.hud.setGeometry(self.rect())


class ViewportHudCanvas(QWidget):
    """Transparent overlay: statistics, axis gizmo, scale bar, ruler label, empty-state hint."""

    def __init__(self, viewport: GeometryViewport) -> None:
        super().__init__(viewport)
        self.vp = viewport
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        viewport.vm.measurementChanged.connect(self.update)
        viewport.vm.viewportModeChanged.connect(self.update)
        viewport.vm.geometryUpdated.connect(lambda _p: self.update())
        viewport.vm.cameraSelectionChanged.connect(self.update)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        vp, vm = self.vp, self.vp.vm
        pl = vp.payload
        if pl is None:
            p.setPen(QColor(C_MUTED))
            f = QFont(self.font())
            f.setPointSizeF(15)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Drop a video anywhere\nShift + drop adds a turntable elevation ring\n\n"
                       "Ctrl+D loads the metrology demo specimen")
            return
        # stats chip
        lines = [f"{pl.camera_count} cameras   {pl.point_count:,} points   {pl.triangle_count:,} triangles",
                 f"BA RMS {pl.rms_reproj_px:.3f} px   ·   {pl.unit_name}"
                 + ("   ·   turntable +Z" if pl.up_axis == "+Z" else "")]
        if vp.gl_info:
            lines.append(vp.gl_info)
        self._chip(p, 14, 12, lines)
        # tool hint
        hint = ("MEASURE · click landmark A then B   (Esc to exit)" if vm.activeTool == "measure_scale"
                else "drag orbit · shift/right-drag pan · wheel zoom · click camera to inspect · F frame")
        p.setPen(QColor(120, 140, 160, 200))
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        p.drawText(QRectF(0, self.height() - 26, self.width() - 14, 20), Qt.AlignRight | Qt.AlignVCenter, hint)
        self._gizmo(p)
        self._scale_bar(p)
        a, b = vm.ruler_points
        if a is not None and b is not None:
            pa, pb = vp.project(a), vp.project(b)
            if pa is not None and pb is not None:
                mid = (pa + pb) / 2
                self._chip(p, mid.x() + 10, mid.y() - 30, [f"{vm.measuredDistance:.4f} {vm.unitName}"],
                           accent=QColor(C_WARN))
        rec = vm.selected_camera_record
        if rec is not None and vm.showFrustums:
            q = vp.project(rec.optical_center)
            if q is not None:
                self._chip(p, q.x() + 12, q.y() + 8, [f"#{rec.index}  {rec.name}"], accent=QColor("#f472d0"))

    def _chip(self, p: QPainter, x: float, y: float, lines: List[str], accent: Optional[QColor] = None) -> None:
        f = QFont(self.font())
        f.setPointSizeF(9)
        p.setFont(f)
        fm = p.fontMetrics()
        w = max(fm.horizontalAdvance(s) for s in lines) + 20
        h = fm.height() * len(lines) + 12
        path = QPainterPath()
        path.addRoundedRect(QRectF(x, y, w, h), 8, 8)
        p.fillPath(path, QColor(10, 15, 22, 190))
        p.setPen(QPen(accent or QColor(40, 58, 78), 1))
        p.drawPath(path)
        for k, s in enumerate(lines):
            p.setPen(QColor(C_TEXT) if k == 0 else QColor(C_MUTED))
            p.drawText(QPointF(x + 10, y + 6 + fm.ascent() + k * fm.height()), s)

    def _gizmo(self, p: QPainter) -> None:
        vp = self.vp
        V = vp.cam.view()[:3, :3] @ vp._base
        cx, cy, L = self.width() - 54, 58, 30
        axes = [("X", V[:, 0], QColor("#f87171")), ("Y", V[:, 1], QColor("#4ade80")), ("Z", V[:, 2], QColor("#60a5fa"))]
        p.setBrush(QColor(10, 15, 22, 150))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(cx, cy), 44, 44)
        for name, v, col in sorted(axes, key=lambda t: t[1][2]):
            end = QPointF(cx + v[0] * L, cy - v[1] * L)
            p.setPen(QPen(col, 2.2))
            p.drawLine(QPointF(cx, cy), end)
            p.setBrush(col)
            p.drawEllipse(end, 7.5, 7.5)
            p.setPen(QColor("#0b0f14"))
            f = QFont(self.font())
            f.setPointSizeF(7.5)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(end.x() - 7, end.y() - 7, 14, 14), Qt.AlignCenter, name)

    def _scale_bar(self, p: QPainter) -> None:
        vp = self.vp
        if vp.payload is None:
            return
        world_per_px = 2.0 * vp.cam.distance * math.tan(math.radians(vp.cam.fovy) / 2) / max(self.height(), 1)
        target = 120 * world_per_px
        step = nice_step(target * 10)
        px = step / world_per_px
        x0, y0 = 18, self.height() - 22
        p.setPen(QPen(QColor(C_TEXT), 1.6))
        p.drawLine(QPointF(x0, y0), QPointF(x0 + px, y0))
        p.drawLine(QPointF(x0, y0 - 5), QPointF(x0, y0 + 1))
        p.drawLine(QPointF(x0 + px, y0 - 5), QPointF(x0 + px, y0 + 1))
        unit = vp.vm.unitName
        p.drawText(QPointF(x0, y0 - 8), f"{step:g} {unit if unit != 'Sim(3)' else 'units (Sim3)'}")


# ----------------------------------------------------------------------------- DAG stepper
class DagStepper(QWidget):
    def __init__(self, vm: MainViewModel) -> None:
        super().__init__()
        self.vm = vm
        self.setMinimumHeight(64)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(60)
        vm.stagesUpdated.connect(self.update)

    def _tick(self) -> None:
        if "running" in self.vm.stage_states:
            self._phase = (self._phase + 0.12) % (2 * math.pi)
            self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        states = self.vm.stage_states
        n = len(states)
        w = self.width()
        xs = [w * (k + 0.5) / n for k in range(n)]
        y = 20
        for k in range(n - 1):
            col = QColor(STATUS_COLORS.get(states[k], "#3a4a5e"))
            if states[k] not in ("done", "cached"):
                col = QColor("#24344a")
            p.setPen(QPen(col, 2))
            p.drawLine(QPointF(xs[k] + 12, y), QPointF(xs[k + 1] - 12, y))
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        for k, st in enumerate(states):
            col = QColor(STATUS_COLORS.get(st, "#3a4a5e"))
            if st == "running":
                halo = QColor(col)
                halo.setAlphaF(0.25 + 0.2 * math.sin(self._phase))
                p.setPen(Qt.NoPen)
                p.setBrush(halo)
                p.drawEllipse(QPointF(xs[k], y), 15, 15)
            p.setPen(QPen(col, 2))
            p.setBrush(QColor(C_BG) if st in ("idle", "running") else col)
            p.drawEllipse(QPointF(xs[k], y), 9.5, 9.5)
            p.setPen(QColor("#04121c") if st not in ("idle", "running") else col)
            p.setFont(f)
            mark = {"done": "✓", "cached": "↺", "error": "!", "skipped": "–"}.get(st, str(k + 1))
            p.drawText(QRectF(xs[k] - 10, y - 10, 20, 20), Qt.AlignCenter, mark)
            p.setPen(QColor(C_TEXT) if st != "idle" else QColor(C_MUTED))
            title = self.vm.STAGE_TITLES[k][3:]
            p.drawText(QRectF(xs[k] - w / n / 2, y + 14, w / n, 18), Qt.AlignCenter,
                       p.fontMetrics().elidedText(title, Qt.ElideRight, int(w / n) - 6))


# ----------------------------------------------------------------------------- telemetry chart
class TelemetryChart(QChartView):
    """Per-candidate sharpness (accepted/rejected) and ΔGRIC; clicking a point selects that camera."""

    def __init__(self, vm: MainViewModel) -> None:
        chart = QChart()
        super().__init__(chart)
        self.vm = vm
        self.setRenderHint(QPainter.Antialiasing)
        chart.setBackgroundBrush(QColor(C_CARD))
        chart.setPlotAreaBackgroundVisible(False)
        chart.legend().setLabelColor(QColor(C_MUTED))
        chart.legend().setAlignment(Qt.AlignTop)
        chart.setMargins(chart.margins().__class__(4, 4, 4, 4))
        self.s_ok, self.s_rej, self.s_sel = QScatterSeries(), QScatterSeries(), QScatterSeries()
        self.s_gric = QLineSeries()
        for s, name, col, size in ((self.s_ok, "accepted (sharpness)", C_OK, 9.0),
                                   (self.s_rej, "rejected", C_ERR, 8.0), (self.s_sel, "selected", "#f472d0", 15.0)):
            s.setName(name)
            s.setColor(QColor(col))
            s.setBorderColor(QColor(col).darker(160))
            s.setMarkerSize(size)
        self.s_gric.setName("ΔGRIC (H − F)")
        self.s_gric.setPen(QPen(QColor(C_WARN), 1.6))
        for s in (self.s_gric, self.s_ok, self.s_rej, self.s_sel):
            chart.addSeries(s)
        self.ax_x, self.ax_s, self.ax_g = QValueAxis(), QValueAxis(), QValueAxis()
        for ax, title in ((self.ax_x, "candidate"), (self.ax_s, "sharpness (norm.)"), (self.ax_g, "ΔGRIC")):
            ax.setTitleText(title)
            tf = ax.titleFont()
            tf.setPointSizeF(7.5)
            ax.setTitleFont(tf)
            ax.setLabelsColor(QColor(C_MUTED))
            ax.setTitleBrush(QColor(C_MUTED))
            ax.setGridLineColor(QColor("#1f2b3a"))
            ax.setLinePenColor(QColor("#2a3a4e"))
            ax.setLabelFormat("%.3g")
        self.ax_x.setLabelFormat("%d")
        self.ax_x.setTitleVisible(False)
        self.ax_x.setTickCount(7)
        chart.addAxis(self.ax_x, Qt.AlignBottom)
        chart.addAxis(self.ax_s, Qt.AlignLeft)
        chart.addAxis(self.ax_g, Qt.AlignRight)
        for s in (self.s_ok, self.s_rej, self.s_sel):
            s.attachAxis(self.ax_x)
            s.attachAxis(self.ax_s)
        self.s_gric.attachAxis(self.ax_x)
        self.s_gric.attachAxis(self.ax_g)
        self.s_ok.clicked.connect(self._clicked)
        self.s_rej.clicked.connect(self._clicked)
        vm.diagnosticsUpdated.connect(self.refresh)
        vm.cameraSelectionChanged.connect(self._sel)
        self.refresh()

    def refresh(self) -> None:
        d = self.vm.diagnostics
        sh = np.array([x.sharpness for x in d], np.float64) if d else np.zeros(0)
        mx = float(np.nanmax(sh)) if len(sh) and np.isfinite(sh).any() else 1.0
        ok, rej, gr = [], [], []
        for k, x in enumerate(d):
            pt = QPointF(k, (x.sharpness / mx) if mx > 0 and math.isfinite(x.sharpness) else 0.0)
            (ok if x.accepted_3d else rej).append(pt)
            if x.delta_gric is not None and math.isfinite(x.delta_gric):
                gr.append(QPointF(k, x.delta_gric))
        self.s_ok.replace(ok)
        self.s_rej.replace(rej)
        self.s_gric.replace(gr)
        self.ax_x.setRange(-0.5, max(len(d) - 0.5, 1.0))
        self.ax_s.setRange(0.0, 1.08)
        if gr:
            ys = [p.y() for p in gr]
            lo, hi = min(ys + [0.0]), max(ys + [1.0])
            pad = 0.08 * (hi - lo or 1.0)
            self.ax_g.setRange(lo - pad, hi + pad)
        self._sel()

    def _sel(self) -> None:
        k = self.vm.selectedDiagnosticIndex
        d = self.vm.diagnostics
        if 0 <= k < len(d):
            sh = [x.sharpness for x in d]
            mx = max([s for s in sh if math.isfinite(s)] + [1e-12])
            self.s_sel.replace([QPointF(k, d[k].sharpness / mx)])
        else:
            self.s_sel.replace([])

    def _clicked(self, pt: QPointF) -> None:
        self.vm.selectCameraByDiagnosticIndexCommand(int(round(pt.x())))


# ----------------------------------------------------------------------------- small widgets
def card(title: str) -> tuple:
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(7)
    t = QLabel(title.upper())
    t.setObjectName("cardTitle")
    lay.addWidget(t)
    return f, lay


def row(label: str, w: QWidget, tip: str = "") -> QWidget:
    box = QWidget()
    h = QHBoxLayout(box)
    h.setContentsMargins(0, 0, 0, 0)
    lb = QLabel(label)
    lb.setObjectName("muted")
    lb.setMinimumWidth(104)
    h.addWidget(lb)
    h.addWidget(w, 1)
    if tip:
        box.setToolTip(tip)
    return box


class MaskPreviewDialog(QDialog):
    def __init__(self, paths: List[str], parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Turntable mask preview")
        lay = QVBoxLayout(self)
        h = QHBoxLayout()
        for p in paths:
            lb = QLabel()
            lb.setPixmap(QPixmap(p).scaled(420, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            h.addWidget(lb)
        lay.addLayout(h)
        leg = QLabel("emerald = kept silhouette · magenta = rejected specular glare · amber = ArUco markers")
        leg.setObjectName("muted")
        lay.addWidget(leg)
        b = QPushButton("Close")
        b.clicked.connect(self.accept)
        lay.addWidget(b, 0, Qt.AlignRight)


# ----------------------------------------------------------------------------- main window
class StudioWindow(QMainWindow):
    def __init__(self, vm: Optional[MainViewModel] = None) -> None:
        super().__init__()
        self.vm = vm or MainViewModel(self, persist_settings=True)
        self.setWindowTitle("Vid2SfM Studio")
        self.resize(1560, 940)
        self.setAcceptDrops(True)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(8, 8, 8, 8)
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split)
        split.addWidget(self._build_sidebar())
        split.addWidget(self._build_center())
        split.addWidget(self._build_inspector())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([400, 880, 290])
        self._build_shortcuts()
        vm_ = self.vm
        vm_.configChanged.connect(self._sync_config)
        vm_.licenseStateChanged.connect(self._sync_license)
        vm_.executionStateChanged.connect(self._sync_exec)
        vm_.mediaProbed.connect(self._sync_media)
        vm_.measurementChanged.connect(self._sync_measure)
        vm_.cameraSelectionChanged.connect(self._sync_inspector)
        vm_.viewportModeChanged.connect(self._sync_viewport_controls)
        vm_.logAppended.connect(self._log)
        vm_.maskPreviewReady.connect(lambda paths: MaskPreviewDialog(paths, self).exec())
        for f in (self._sync_config, self._sync_license, self._sync_exec, self._sync_media, self._sync_measure,
                  self._sync_inspector, self._sync_viewport_controls):
            f()

    # ---------------------------------------------------------------- sidebar
    def _build_sidebar(self) -> QWidget:
        vm = self.vm
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(4, 4, 8, 4)
        lay.setSpacing(10)
        brand = QLabel("<span style='font-size:15pt;font-weight:700;color:#e6f6ff'>Vid2SfM</span>"
                       f"<span style='font-size:15pt;font-weight:300;color:{C_ACCENT}'> Studio</span>"
                       f"<br><span style='color:{C_MUTED};font-size:8.5pt'>monocular video → metric 3D · "
                       "Apache-2.0</span>")
        lay.addWidget(brand)

        c, cl = card("Capture")
        self.drop = QLabel("Drop video here  ·  or click Open")
        self.drop.setObjectName("drop")
        self.drop.setAlignment(Qt.AlignCenter)
        self.drop.setWordWrap(True)
        cl.addWidget(self.drop)
        self.media = QLabel()
        self.media.setObjectName("muted")
        self.media.setWordWrap(True)
        cl.addWidget(self.media)
        h = QHBoxLayout()
        b_open = QPushButton("Open video…")
        b_open.clicked.connect(self._open_video)
        b_demo = QPushButton("Demo specimen")
        b_demo.clicked.connect(vm.loadSyntheticDemoCommand)
        h.addWidget(b_open)
        h.addWidget(b_demo)
        cl.addLayout(h)
        self.out_edit = QLabel()
        self.out_edit.setObjectName("muted")
        self.out_edit.setWordWrap(True)
        cl.addWidget(self.out_edit)
        b_out = QPushButton("Output folder…")
        b_out.clicked.connect(self._choose_out)
        cl.addWidget(b_out)
        lay.addWidget(c)

        c, cl = card("Workflow preset")
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(False)
        self.preset_buttons = {}
        for pid, pr in WORKFLOW_PRESETS.items():
            b = QPushButton(f"{pr.label}\n{pr.subtitle}".replace("&", "&&"))
            b.setObjectName("preset")
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            b.setToolTip(pr.subtitle)
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, p=pid: vm.applyPresetCommand(p))
            self.preset_group.addButton(b)
            self.preset_buttons[pid] = b
            cl.addWidget(b)
        lay.addWidget(c)

        c, cl = card("Engine")
        self.algo = QComboBox()
        self.algo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.algo.setMinimumContentsLength(10)
        for k, m in ALGO_CATALOG.items():
            self.algo.addItem(f"{k}  ·  {m.paradigm}", k)
            self.algo.setItemData(self.algo.count() - 1, f"{m.provider}: {m.summary}", Qt.ToolTipRole)
        self.algo.currentIndexChanged.connect(lambda _i: setattr(vm, "sfmAlgo", self.algo.currentData()))
        cl.addWidget(row("SfM engine", self.algo))
        self.badge = QLabel()
        cl.addWidget(self.badge, 0, Qt.AlignLeft)
        self.nc = QCheckBox("Allow non-commercial weights (research only)")
        self.nc.toggled.connect(lambda v: setattr(vm, "allowNonCommercial", v))
        cl.addWidget(self.nc)
        self.matcher = self._combo(("rootsift", "onnx-lightglue"), "matcher")
        cl.addWidget(row("Matcher", self.matcher))
        self.backend = self._combo(vm.COMPUTE_BACKENDS, "computeBackend")
        cl.addWidget(row("Compute", self.backend, "Vendor-neutral first: OpenCL / Vulkan / WebGPU / DirectML"))
        self.mesher_cb = self._combo(vm.MESHERS, "mesher")
        cl.addWidget(row("Surface", self.mesher_cb))
        self.splat = self._combo(("none", "brush", "opensplat"), "splatAlgo")
        cl.addWidget(row("3D Gaussians", self.splat))
        lay.addWidget(c)

        c, cl = card("Capture physics")
        self.readout = QDoubleSpinBox()
        self.readout.setRange(0.0, 1.0)
        self.readout.setSingleStep(0.05)
        self.readout.valueChanged.connect(lambda v: setattr(vm, "readoutFraction", v))
        cl.addWidget(row("RS readout", self.readout, "Rolling-shutter readout as a fraction of the frame time "
                                                     "(0 = global shutter)"))
        self.fps = QDoubleSpinBox()
        self.fps.setRange(0.5, 60.0)
        self.fps.setSingleStep(0.5)
        self.fps.valueChanged.connect(lambda v: setattr(vm, "fpsCap", v))
        cl.addWidget(row("Sample fps", self.fps))
        self.window = QSpinBox()
        self.window.setRange(1, 30)
        self.window.valueChanged.connect(lambda v: setattr(vm, "keyframeWindow", v))
        cl.addWidget(row("Sharpest of N", self.window))
        self.focal = QDoubleSpinBox()
        self.focal.setRange(0.0, 1e6)
        self.focal.setDecimals(2)
        self.focal.setSingleStep(10.0)
        self.focal.setSuffix(" px")
        self.focal.setSpecialValueText("estimate")
        self.focal.valueChanged.connect(lambda v: setattr(vm, "focalPx", v))
        cl.addWidget(row("Known focal", self.focal, "Focal length in pixels at the video's resolution, held fixed. "
                                                     "Leave at 'estimate' to self-calibrate. Single-ring turntables "
                                                     "without the ArUco mat need it for correct shape."))
        lay.addWidget(c)

        c, cl = card("Turntable")
        self.tt = QCheckBox("Turntable capture (object rotates, camera static)")
        self.tt.toggled.connect(lambda v: setattr(vm, "turntableMode", v))
        cl.addWidget(self.tt)
        self.bg = self._combo(vm.BG_MASKS, "bgMask")
        cl.addWidget(row("Background", self.bg))
        self.rings = QListWidget()
        self.rings.setMaximumHeight(70)
        cl.addWidget(self.rings)
        h = QHBoxLayout()
        b_ring = QPushButton("+ Ring…")
        b_ring.clicked.connect(self._add_ring)
        b_rm = QPushButton("Remove")
        b_rm.clicked.connect(lambda: vm.removeRingCommand(self.rings.currentRow()))
        h.addWidget(b_ring)
        h.addWidget(b_rm)
        cl.addLayout(h)
        h = QHBoxLayout()
        self.cut = QCheckBox("Platter cut z")
        self.cut.toggled.connect(lambda v: setattr(vm, "platterCutEnabled", v))
        self.cut_z = QDoubleSpinBox()
        self.cut_z.setDecimals(4)
        self.cut_z.setRange(-1e6, 1e6)
        self.cut_z.setSingleStep(0.5)
        self.cut_z.valueChanged.connect(lambda v: setattr(vm, "platterCutZ", v))
        h.addWidget(self.cut)
        h.addWidget(self.cut_z, 1)
        cl.addLayout(h)
        g = QGridLayout()
        b_prev = QPushButton("Preview masks")
        b_prev.clicked.connect(vm.previewMasksCommand)
        b_mat = QPushButton("Print A4 mat…")
        b_mat.clicked.connect(self._export_mat)
        self.b_align = QPushButton("Align +Z && trim platter")
        self.b_align.clicked.connect(vm.alignAndCropPlatterCommand)
        g.addWidget(b_prev, 0, 0)
        g.addWidget(b_mat, 0, 1)
        g.addWidget(self.b_align, 1, 0, 1, 2)
        cl.addLayout(g)
        lay.addWidget(c)

        c, cl = card("Export formats")
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        self.fmt_boxes = {}
        lb = QLabel("Point cloud")
        lb.setObjectName("muted")
        g.addWidget(lb, 0, 0, 1, 4)
        for k, f in enumerate(ALL_PC_FORMATS):
            cb = QCheckBox(f.upper())
            cb.toggled.connect(lambda v, f=f: vm.toggleExportFormatCommand("pc", f, v))
            g.addWidget(cb, 1 + k // 4, k % 4)
            self.fmt_boxes[("pc", f)] = cb
        r0 = 2 + (len(ALL_PC_FORMATS) - 1) // 4 + 1
        lb = QLabel("Mesh / CAD")
        lb.setObjectName("muted")
        g.addWidget(lb, r0, 0, 1, 4)
        for k, f in enumerate(ALL_MESH_FORMATS):
            cb = QCheckBox(f.upper())
            cb.toggled.connect(lambda v, f=f: vm.toggleExportFormatCommand("mesh", f, v))
            g.addWidget(cb, r0 + 1 + k // 4, k % 4)
            self.fmt_boxes[("mesh", f)] = cb
        cl.addLayout(g)
        lay.addWidget(c)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setMinimumWidth(392)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return scroll

    def _combo(self, items, prop: str) -> QComboBox:
        cb = QComboBox()
        cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(8)
        for it in items:
            cb.addItem(it, it)
        cb.currentIndexChanged.connect(lambda _i: setattr(self.vm, prop, cb.currentData()))
        cb.setProperty("vmProp", prop)
        return cb

    # ---------------------------------------------------------------- center
    def _build_center(self) -> QWidget:
        vm = self.vm
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        top = QFrame()
        top.setObjectName("card")
        tl = QVBoxLayout(top)
        tl.setContentsMargins(12, 8, 12, 8)
        self.stepper = DagStepper(vm)
        tl.addWidget(self.stepper)
        h = QHBoxLayout()
        self.banner = QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        h.addWidget(self.banner, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(160)
        h.addWidget(self.progress)
        self.run_btn = QPushButton("▶  Reconstruct")
        self.run_btn.setObjectName("primary")
        self.run_btn.setMinimumWidth(150)
        self.run_btn.clicked.connect(vm.startPipelineCommand)
        self.abort_btn = QPushButton("■ Abort")
        self.abort_btn.setObjectName("danger")
        self.abort_btn.clicked.connect(vm.abortPipelineCommand)
        h.addWidget(self.run_btn)
        h.addWidget(self.abort_btn)
        tl.addLayout(h)
        lay.addWidget(top)

        # viewport toolbar
        bar = QFrame()
        bar.setObjectName("card")
        rows = QVBoxLayout(bar)  # two rows: one row clipped every label at 1920 px
        rows.setContentsMargins(8, 5, 8, 5)
        rows.setSpacing(4)
        bl, bl2 = QHBoxLayout(), QHBoxLayout()
        bl.setSpacing(4)
        bl2.setSpacing(4)
        rows.addLayout(bl)
        rows.addLayout(bl2)
        self.mode_buttons = {}
        grp = QButtonGroup(self)
        for mode, label, key in MODE_LABELS:
            b = QPushButton(label)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setToolTip(f"Shading: {mode}  ({key})")
            b.clicked.connect(lambda _c=False, m=mode: setattr(vm, "renderStyle", m))
            grp.addButton(b)
            self.mode_buttons[mode] = b
            bl.addWidget(b)
        bl.addStretch(1)
        self.t_frust = self._toggle("Cameras", "showFrustums", "C")
        self.t_grid = self._toggle("Grid", "showGrid", "G")
        self.t_ortho = self._toggle("Ortho", "orthoProjection", "O")
        self.t_clip = self._toggle("Clip", "clipEnabled", "K")
        for b in (self.t_frust, self.t_grid, self.t_ortho, self.t_clip):
            bl2.addWidget(b)
        self.clip_axis = QComboBox()
        self.clip_axis.addItems(["X", "Y", "Z"])
        self.clip_axis.currentTextChanged.connect(lambda t: setattr(vm, "clipAxis", t))
        self.clip_slider = QSlider(Qt.Horizontal)
        self.clip_slider.setRange(-100, 100)
        self.clip_slider.setMinimumWidth(50)
        self.clip_slider.setMaximumWidth(110)
        self.clip_slider.valueChanged.connect(lambda v: setattr(vm, "clipOffsetNorm", v / 100.0))
        self.clip_inv = QPushButton("⇅")
        self.clip_inv.setObjectName("seg")
        self.clip_inv.setCheckable(True)
        self.clip_inv.setToolTip("Invert clip side")
        self.clip_inv.toggled.connect(lambda v: setattr(vm, "clipInvert", v))
        bl2.addWidget(self.clip_axis)
        bl2.addWidget(self.clip_slider)
        bl2.addWidget(self.clip_inv)
        bl2.addStretch(1)
        lb_pt = QLabel("point size")
        lb_pt.setObjectName("muted")
        bl2.addWidget(lb_pt)
        self.pt_size = QSlider(Qt.Horizontal)
        self.pt_size.setRange(10, 160)
        self.pt_size.setMinimumWidth(60)
        self.pt_size.setMaximumWidth(140)
        self.pt_size.setToolTip("Point size")
        self.pt_size.valueChanged.connect(lambda v: setattr(vm, "pointSizePx", v / 10.0))
        bl2.addWidget(self.pt_size)
        self.measure_btn = QPushButton("Measure")
        self.measure_btn.setObjectName("seg")
        self.measure_btn.setCheckable(True)
        self.measure_btn.setToolTip("Two-point ruler for metric calibration (M)")
        self.measure_btn.toggled.connect(lambda v: setattr(vm, "activeTool", "measure_scale" if v else "orbit"))
        bl.addWidget(self.measure_btn)
        b = QPushButton("Frame")
        b.setObjectName("seg")
        b.setToolTip("Frame all (F)")
        b.clicked.connect(lambda: self.viewport.frame_all())
        bl.addWidget(b)
        b = QPushButton("Snapshot")
        b.setObjectName("seg")
        b.setToolTip("Save viewport image (Ctrl+Shift+S)")
        b.clicked.connect(self._save_shot)
        bl.addWidget(b)
        lay.addWidget(bar)

        vsplit = QSplitter(Qt.Vertical)
        self.viewport = GeometryViewport(vm)
        self.viewport.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        vsplit.addWidget(self.viewport)
        tabs = QTabWidget()
        self.chart = TelemetryChart(vm)
        tabs.addTab(self.chart, "Keyframe telemetry")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(6000)
        tabs.addTab(self.log, "Engine log")
        vsplit.addWidget(tabs)
        vsplit.setStretchFactor(0, 3)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([560, 300])
        lay.addWidget(vsplit, 1)
        return w

    def _toggle(self, label: str, prop: str, key: str) -> QPushButton:
        b = QPushButton(label)
        b.setObjectName("seg")
        b.setCheckable(True)
        b.setToolTip(f"{label} ({key})")
        b.toggled.connect(lambda v: setattr(self.vm, prop, v))
        b.setProperty("vmProp", prop)
        return b

    # ---------------------------------------------------------------- inspector
    def _build_inspector(self) -> QWidget:
        vm = self.vm
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        c, cl = card("Camera inspector")
        self.thumb = QLabel()
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setMinimumHeight(150)
        self.thumb.setStyleSheet("background:#0a0e13;border-radius:8px;")
        cl.addWidget(self.thumb)
        self.cam_info = QLabel()
        self.cam_info.setWordWrap(True)
        self.cam_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cl.addWidget(self.cam_info)
        h = QHBoxLayout()
        b_prev = QPushButton("◀")
        b_prev.clicked.connect(lambda: vm.selectCameraByIndexCommand(max(0, vm.selectedCameraIndex - 1)))
        b_next = QPushButton("▶")
        b_next.clicked.connect(lambda: vm.selectCameraByIndexCommand(vm.selectedCameraIndex + 1))
        h.addWidget(b_prev)
        h.addWidget(b_next)
        cl.addLayout(h)
        lay.addWidget(c)

        c, cl = card("Metric calibration")
        self.measure_info = QLabel()
        self.measure_info.setWordWrap(True)
        cl.addWidget(self.measure_info)
        self.true_len = QDoubleSpinBox()
        self.true_len.setDecimals(3)
        self.true_len.setRange(0.001, 1e7)
        self.true_len.setValue(100.0)
        self.true_len.setSuffix(" mm")
        cl.addWidget(row("True length", self.true_len))
        self.apply_scale = QPushButton("Apply Sim(3) → SE(3)")
        self.apply_scale.setObjectName("primary")
        self.apply_scale.clicked.connect(lambda: vm.applyMetricScaleCommand(self.true_len.value()))
        cl.addWidget(self.apply_scale)
        lay.addWidget(c)

        c, cl = card("Shortcuts")
        sc = QLabel("1–6 shading · F frame · C cameras · G grid · O ortho · K clip · M measure · Esc clear\n"
                    "Ctrl+O open · Ctrl+D demo · Ctrl+R run · Ctrl+. abort · Ctrl+Shift+S image")
        sc.setObjectName("muted")
        sc.setWordWrap(True)
        cl.addWidget(sc)
        lay.addWidget(c)
        lay.addStretch(1)
        w.setMinimumWidth(270)
        return w

    def _build_shortcuts(self) -> None:
        vm = self.vm

        def act(seq, fn):
            a = QAction(self)
            a.setShortcut(QKeySequence(seq))
            a.setShortcutContext(Qt.WindowShortcut)
            a.triggered.connect(fn)
            self.addAction(a)

        for mode, _label, key in MODE_LABELS:
            act(key, lambda m=mode: setattr(vm, "renderStyle", m))
        act("F", lambda: self.viewport.frame_all())
        act("C", lambda: setattr(vm, "showFrustums", not vm.showFrustums))
        act("G", lambda: setattr(vm, "showGrid", not vm.showGrid))
        act("O", lambda: setattr(vm, "orthoProjection", not vm.orthoProjection))
        act("K", lambda: setattr(vm, "clipEnabled", not vm.clipEnabled))
        act("M", lambda: self.measure_btn.toggle())
        act("Esc", vm.clearSelectionAndRulerCommand)
        act("Ctrl+O", self._open_video)
        act("Ctrl+D", vm.loadSyntheticDemoCommand)
        act("Ctrl+R", vm.startPipelineCommand)
        act("Ctrl+.", vm.abortPipelineCommand)
        act("Ctrl+Shift+S", self._save_shot)

    # ---------------------------------------------------------------- sync (VM -> View)
    def _sync_config(self) -> None:
        vm = self.vm
        for pid, b in self.preset_buttons.items():
            with QSignalBlocker(b):
                b.setChecked(pid == vm.presetId)
        with QSignalBlocker(self.algo):
            self.algo.setCurrentIndex(max(0, self.algo.findData(vm.sfmAlgo)))
        for cb in (self.matcher, self.backend, self.mesher_cb, self.splat, self.bg):
            with QSignalBlocker(cb):
                cb.setCurrentIndex(max(0, cb.findData(getattr(vm, cb.property("vmProp")))))
        for wdg, val in ((self.readout, vm.readoutFraction), (self.fps, vm.fpsCap), (self.window, vm.keyframeWindow),
                         (self.focal, vm.focalPx)):
            with QSignalBlocker(wdg):
                wdg.setValue(val)
        with QSignalBlocker(self.tt):
            self.tt.setChecked(vm.turntableMode)
        for (cat, f), cb in self.fmt_boxes.items():
            with QSignalBlocker(cb):
                cb.setChecked(f in (vm.selected_pc_formats if cat == "pc" else vm.selected_mesh_formats))
        self.rings.clear()
        for k, p in enumerate(vm.ringPaths):
            self.rings.addItem(f"ring {k}: {Path(p).name}")
        self.out_edit.setText(f"Output: {vm.outputDir or '—'}")
        self._sync_media()

    def _sync_license(self) -> None:
        vm = self.vm
        with QSignalBlocker(self.nc):
            self.nc.setChecked(vm.allowNonCommercial)
        self.badge.setText(vm.spdxBadgeText)
        self.badge.setObjectName("badgeBad" if vm.isLicenseBlocked else
                                 ("badgeOk" if ALGO_CATALOG[vm.sfmAlgo].commercial_safe else "badgeWarn"))
        self.badge.style().unpolish(self.badge)
        self.badge.style().polish(self.badge)

    def _sync_exec(self) -> None:
        vm = self.vm
        self.banner.setText(vm.statusBanner)
        self.progress.setValue(vm.overallPct)
        self.run_btn.setEnabled(vm.canStart)
        self.abort_btn.setEnabled(vm.isRunning)
        self.statusBar().showMessage(vm.statusBanner)

    def _sync_media(self) -> None:
        self.media.setText(self.vm.mediaSummary)

    def _sync_measure(self) -> None:
        vm = self.vm
        with QSignalBlocker(self.measure_btn):
            self.measure_btn.setChecked(vm.activeTool == "measure_scale")
        if vm.hasTwoRulerPoints:
            txt = f"|AB| = <b>{vm.measuredDistance:.5f}</b> {vm.unitName}"
        elif vm.ruler_points[0] is not None:
            txt = "Landmark A set — click landmark B."
        else:
            txt = "Press <b>M</b>, click two landmarks of known separation, enter the true length."
        state = (f"<span style='color:{C_OK}'>metric ({vm.unitName})</span>" if vm.isMetricCalibrated
                 else f"<span style='color:{C_WARN}'>up-to-scale Sim(3)</span>")
        self.measure_info.setText(f"{txt}<br>Frame: {state}")
        self.apply_scale.setEnabled(vm.hasTwoRulerPoints)
        self.b_align.setEnabled(vm.store is not None)

    def _sync_inspector(self) -> None:
        rec = self.vm.selected_camera_record
        if rec is None:
            self.cam_info.setText(f"<span style='color:{C_MUTED}'>Click a camera frustum or a telemetry point.</span>")
            self.thumb.clear()
            return
        dg = f"{rec.delta_gric:+.1f}" if math.isfinite(rec.delta_gric) else "—"
        self.cam_info.setText(
            f"<b>#{rec.index}</b> {rec.name}<br>"
            f"<span style='color:{C_MUTED}'>f</span> {rec.focal_px[0]:.1f}, {rec.focal_px[1]:.1f} px<br>"
            f"<span style='color:{C_MUTED}'>c</span> {rec.principal_px[0]:.1f}, {rec.principal_px[1]:.1f} px<br>"
            f"<span style='color:{C_MUTED}'>res</span> {rec.resolution[0]}×{rec.resolution[1]}<br>"
            f"<span style='color:{C_MUTED}'>C</span> ({rec.optical_center[0]:.4f}, {rec.optical_center[1]:.4f}, "
            f"{rec.optical_center[2]:.4f})<br>"
            f"<span style='color:{C_MUTED}'>sharpness</span> {rec.sharpness:.4g} · "
            f"<span style='color:{C_MUTED}'>ΔGRIC</span> {dg}")
        if rec.image_path and Path(rec.image_path).is_file():
            pm = QPixmap(rec.image_path)
            self.thumb.setPixmap(pm.scaled(self.thumb.width() - 8, 160, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            self.thumb.setText("no keyframe image")

    def _sync_viewport_controls(self) -> None:
        vm = self.vm
        for mode, b in self.mode_buttons.items():
            with QSignalBlocker(b):
                b.setChecked(mode == vm.renderStyle)
        for b in (self.t_frust, self.t_grid, self.t_ortho, self.t_clip):
            with QSignalBlocker(b):
                b.setChecked(bool(getattr(vm, b.property("vmProp"))))
        with QSignalBlocker(self.clip_axis):
            self.clip_axis.setCurrentText(vm.clipAxis)
        with QSignalBlocker(self.clip_slider):
            self.clip_slider.setValue(int(round(vm.clipOffsetNorm * 100)))
        with QSignalBlocker(self.pt_size):
            self.pt_size.setValue(int(round(vm.pointSizePx * 10)))
        with QSignalBlocker(self.cut):
            self.cut.setChecked(vm.platterCutEnabled)
        with QSignalBlocker(self.cut_z):
            self.cut_z.setValue(vm.platterCutZ)

    def _log(self, line: str) -> None:
        col = C_TEXT
        if line.startswith(("[STOPPED]", "[ERROR]")):
            col = C_ERR
        elif line.startswith(("[WARN]", "[ABORT]")):
            col = C_WARN
        elif line.startswith(("[COMPLETE]", "[METRIC", "[TURNTABLE]")):
            col = C_OK
        esc = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.log.appendHtml(f"<span style='color:{col}'>{esc}</span>")

    # ---------------------------------------------------------------- actions
    def _open_video(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Open capture", "", "Video (*.mp4 *.mkv *.mov *.avi *.webm *.m4v)")
        if p:
            self.vm.loadVideoCommand(p)

    def _add_ring(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Add elevation ring", "",
                                           "Video (*.mp4 *.mkv *.mov *.avi *.webm *.m4v)")
        if p:
            self.vm.addElevationRingCommand(p)

    def _choose_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.vm.outputDir or "")
        if d:
            self.vm.outputDir = d

    def _export_mat(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save printable A4 ArUco mat", "vid2sfm_turntable_mat.svg", "SVG (*.svg)")
        if p:
            self.vm.exportCalibrationMatCommand(p)

    def _save_shot(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save viewport image", "vid2sfm_view.png", "PNG (*.png)")
        if p:
            self.viewport.grab().save(p)

    # ---------------------------------------------------------------- drag & drop
    @staticmethod
    def _video_urls(e) -> List[str]:
        if not e.mimeData().hasUrls():
            return []
        return [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith(VIDEO_EXTS)]

    def dragEnterEvent(self, e) -> None:
        if self._video_urls(e):
            self.drop.setProperty("active", True)
            self.drop.style().polish(self.drop)
            e.acceptProposedAction()

    def dragLeaveEvent(self, _e) -> None:
        self.drop.setProperty("active", False)
        self.drop.style().polish(self.drop)

    def dropEvent(self, e) -> None:
        self.dragLeaveEvent(e)
        urls = self._video_urls(e)
        if not urls:
            return
        if e.modifiers() & Qt.ShiftModifier and self.vm.ringPaths:
            for u in urls:
                self.vm.addElevationRingCommand(u)
        else:
            self.vm.loadVideoCommand(urls[0])
            for u in urls[1:]:
                self.vm.addElevationRingCommand(u)
        e.acceptProposedAction()

    def closeEvent(self, e) -> None:
        self.vm.abortPipelineCommand()
        self.vm.wait_for_pipeline(15000)
        self.vm.wait_for_background(5000)
        super().closeEvent(e)


class StudioControlServer:
    """Opt-in tier-0 automation channel (for desktop drivers and tests).

    A QLocalServer (named pipe / Unix socket) on the name in `--control` or $VID2SFM_STUDIO_CONTROL; one JSON
    object per line in, one per line out.  Every reply carries the resulting `state`, so a caller reads back
    what it changed instead of trusting that a click landed.  The GL viewport is opaque to UI Automation;
    this channel is how it is driven.  Ops: state, open_model{path}, set{prop,value}, select_camera{index},
    frame, view{yaw_deg,pitch_deg,zoom}, grab{path,target:window|viewport}, show{maximized}, quit."""

    SETTABLE = {"renderStyle", "showFrustums", "showGrid", "orthoProjection", "pointSizePx", "clipEnabled",
                "clipAxis", "clipOffsetNorm", "clipInvert", "activeTool", "focalPx"}

    def __init__(self, win: "StudioWindow", name: str) -> None:
        from PySide6.QtNetwork import QLocalServer

        self.win = win
        self.server = QLocalServer(win)
        QLocalServer.removeServer(name)  # stale socket from a crashed run (POSIX)
        if not self.server.listen(name):
            raise RuntimeError(f"control channel {name!r}: {self.server.errorString()}")
        self.server.newConnection.connect(self._accept)
        self._bufs = {}

    def _accept(self) -> None:
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            self._bufs[sock] = b""
            sock.readyRead.connect(lambda s=sock: self._read(s))
            sock.disconnected.connect(lambda s=sock: self._bufs.pop(s, None))

    def _read(self, sock) -> None:
        import json

        self._bufs[sock] = self._bufs.get(sock, b"") + bytes(sock.readAll())
        while b"\n" in self._bufs[sock]:
            line, self._bufs[sock] = self._bufs[sock].split(b"\n", 1)
            try:
                reply = self.handle(json.loads(line.decode("utf-8")))
            except Exception as exc:  # a bad request must not take the GUI down
                reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            sock.write((json.dumps(reply, default=str) + "\n").encode("utf-8"))
            sock.flush()

    def state(self) -> dict:
        vm, vp = self.win.vm, self.win.viewport
        p = vm.latest_payload
        return {"title": self.win.windowTitle(), "visible": self.win.isVisible(), "model_dir": vm.outputDir,
                "camera_count": p.camera_count if p else 0, "point_count": p.point_count if p else 0,
                "triangle_count": p.triangle_count if p else 0, "rms_px": p.rms_reproj_px if p else None,
                "unit": vm.unitName, "up_axis": p.up_axis if p else None, "renderStyle": vm.renderStyle,
                "showFrustums": vm.showFrustums, "showGrid": vm.showGrid, "orthoProjection": vm.orthoProjection,
                "pointSizePx": vm.pointSizePx, "clipEnabled": vm.clipEnabled, "selectedCameraIndex":
                vm.selectedCameraIndex, "banner": vm.statusBanner, "gl": vp.gl_info, "focalPx": vm.focalPx,
                "view": {"yaw_deg": math.degrees(vp.cam.yaw), "pitch_deg": math.degrees(vp.cam.pitch),
                         "distance": vp.cam.distance}}

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        vm, vp, win = self.win.vm, self.win.viewport, self.win
        if op == "state":
            pass
        elif op == "open_model":
            vm.loadResultFolderCommand(str(req["path"]))
        elif op == "set":
            prop = req.get("prop")
            if prop not in self.SETTABLE:
                return {"ok": False, "error": f"not settable: {prop!r}", "settable": sorted(self.SETTABLE)}
            setattr(vm, prop, req.get("value"))
        elif op == "select_camera":
            vm.selectCameraByIndexCommand(int(req["index"]))
        elif op == "frame":
            vp.frame_all()
        elif op == "view":
            if "yaw_deg" in req:
                vp.cam.yaw = math.radians(float(req["yaw_deg"]))
            if "pitch_deg" in req:
                vp.cam.pitch = max(-1.53, min(1.53, math.radians(float(req["pitch_deg"]))))
            if "zoom" in req:
                vp.cam.zoom(float(req["zoom"]))
            vp.update()
        elif op == "grab":
            QApplication.processEvents()
            target = vp if req.get("target") == "viewport" else win
            img = target.grab()
            path = str(req["path"])
            if not img.save(path):
                return {"ok": False, "error": f"could not write {path}", "state": self.state()}
            QApplication.processEvents()
            return {"ok": True, "path": path, "size": [img.width(), img.height()], "state": self.state()}
        elif op == "show":
            win.showMaximized() if req.get("maximized", True) else win.showNormal()
            win.raise_()
            win.activateWindow()
        elif op == "quit":
            QTimer.singleShot(50, win.close)
            return {"ok": True, "quitting": True}
        else:
            return {"ok": False, "error": f"unknown op {op!r}"}
        QApplication.processEvents()
        return {"ok": True, "state": self.state()}


def apply_dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in ((QPalette.Window, C_BG), (QPalette.Base, "#0f1620"), (QPalette.AlternateBase, C_CARD),
                      (QPalette.Text, C_TEXT), (QPalette.WindowText, C_TEXT), (QPalette.Button, "#1b2634"),
                      (QPalette.ButtonText, C_TEXT), (QPalette.Highlight, "#1e3a52"),
                      (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, "#0f1620"),
                      (QPalette.ToolTipText, C_TEXT)):
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    _ = QFontDatabase  # fonts fall back through the QSS family list


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="vid2sfm-studio", description="Vid2SfM Studio (MVVM PySide6 GUI)")
    ap.add_argument("video", nargs="?", help="video to load on start")
    ap.add_argument("--demo", action="store_true", help="load the synthetic metrology specimen")
    ap.add_argument("--model", help="open an existing vid2sfm output folder (reads <dir>/sparse and mesh)")
    ap.add_argument("--style", choices=list(MODE_INDEX), help="initial shading mode")
    ap.add_argument("--screenshot", help="render, save a PNG of the window to this path and exit")
    ap.add_argument("--control", default=os.environ.get("VID2SFM_STUDIO_CONTROL", ""),
                    help="open the JSON automation channel on this local socket / pipe name "
                         "(default: $VID2SFM_STUDIO_CONTROL; off when empty)")
    args = ap.parse_args(argv)

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Vid2SfM Studio")
    apply_dark_palette(app)
    win = StudioWindow()
    if args.style:
        win.vm.renderStyle = args.style
    if args.demo:
        win.vm.loadSyntheticDemoCommand()
    if args.model:
        win.vm.loadResultFolderCommand(args.model)
    if args.video:
        win.vm.loadVideoCommand(args.video)
    if args.control:
        win.control = StudioControlServer(win, args.control)
    win.show()
    if args.screenshot:
        def shoot() -> None:
            win.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(1800, shoot)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
