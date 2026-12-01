"""
Shape Renderer Module

Responsibility: Pure procedural Canvas geometry rendering.
Consumes a ShapeState and draws the appropriate shape with smooth interpolation.

No faces. No eyes. No mouth. No humanoid features.
Nomad is a shape-shifting dot.
"""

import tkinter as tk
import math
import logging

from src.ui.shape.state import ShapeState, Shape
from src.core.presence import PresenceState

logger = logging.getLogger("nomad.ShapeRenderer")

# ── colour helpers ───────────────────────────────────────────────────────────
def _hsv_to_hex(h: float, s: float, v: float) -> str:
    """Convert HSV (h 0–360, s 0–1, v 0–1) to a hex colour string."""
    h = h % 360
    c = v * s
    x = c * (1.0 - abs((h / 60.0) % 2 - 1.0))
    m = v - c
    if h < 60:
        r, g, b = c, x, 0
    elif h < 120:
        r, g, b = x, c, 0
    elif h < 180:
        r, g, b = 0, c, x
    elif h < 240:
        r, g, b = 0, x, c
    elif h < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
    ri = int((r + m) * 255)
    gi = int((g + m) * 255)
    bi = int((b + m) * 255)
    return f"#{ri:02x}{gi:02x}{bi:02x}"


class ShapeRenderer:
    """Lightweight procedural Canvas renderer — no images, no faces, just geometry."""

    BASE_HUE = 190.0  # cyan-ish
    BASE_SAT = 0.75
    CX, CY = 60.0, 60.0  # canvas centre

    def __init__(self, canvas: tk.Canvas):
        self.canvas = canvas
        self.time_elapsed = 0.0

        # Interpolation state
        self._cur_radius = 20.0
        self._cur_rotation = 0.0
        self._cur_deformation = 0.0
        self._cur_aspect = 1.0
        self._cur_brightness = 0.7
        self._cur_opacity = 1.0
        self._cur_scale = 1.0

        # Canvas item ids
        self._shape_id = None
        self._glow_id = None

    # ── public API ───────────────────────────────────────────────────────────
    def render(self, state: ShapeState, dt: float) -> None:
        self.time_elapsed += dt
        lerp = min(1.0, 8.0 * dt)  # smooth factor

        # Interpolate parameters
        self._cur_brightness += (state.brightness - self._cur_brightness) * lerp
        self._cur_opacity += (state.opacity - self._cur_opacity) * lerp
        self._cur_scale += (state.scale - self._cur_scale) * lerp
        self._cur_deformation += (state.deformation - self._cur_deformation) * lerp
        self._cur_aspect += (state.aspect_ratio - self._cur_aspect) * lerp

        # Rotation accumulates
        self._cur_rotation += state.rotation_speed * dt

        # Pulse
        pulse = math.sin(self.time_elapsed * state.pulse_speed * 2.0 * math.pi)
        pulse_offset = pulse * state.pulse_amplitude * state.radius

        # Speaking pulse overlay
        if state.speaking:
            speak_pulse = (math.sin(self.time_elapsed * 12.0) + 1.0) / 2.0
            pulse_offset += speak_pulse * 4.0 * self._cur_scale

        effective_radius = (state.radius + pulse_offset) * self._cur_scale

        # Lateral drift
        drift_x = math.sin(self.time_elapsed * 0.5 * max(state.movement_speed, 0.01)) * state.movement_speed * 3.0
        drift_y = math.cos(self.time_elapsed * 0.3 * max(state.movement_speed, 0.01)) * state.movement_speed * 2.0

        cx = self.CX + drift_x
        cy = self.CY + drift_y

        # Colour
        hue = self.BASE_HUE + state.hue_shift
        fill_color = _hsv_to_hex(hue, self.BASE_SAT, self._cur_brightness)
        outline_color = _hsv_to_hex(hue, self.BASE_SAT * 0.6, min(1.0, self._cur_brightness + 0.15))

        # Hidden when offline
        if self._cur_opacity < 0.05:
            self.canvas.delete("shape")
            self.canvas.delete("glow")
            return

        # Clear previous frame
        self.canvas.delete("shape")
        self.canvas.delete("glow")

        # Draw glow (slightly larger, lower opacity approximation)
        glow_r = effective_radius * 1.3
        glow_color = _hsv_to_hex(hue, self.BASE_SAT * 0.3, self._cur_brightness * 0.4)
        self._draw_shape(state.shape, cx, cy, glow_r, self._cur_deformation,
                         self._cur_aspect, self._cur_rotation, glow_color, "", "glow")

        # Draw main shape
        self._draw_shape(state.shape, cx, cy, effective_radius, self._cur_deformation,
                         self._cur_aspect, self._cur_rotation, fill_color, outline_color, "shape")

    def destroy(self) -> None:
        self.canvas.delete("all")

    # ── shape drawing ────────────────────────────────────────────────────────
    def _draw_shape(self, shape: Shape, cx: float, cy: float, r: float,
                    deform: float, aspect: float, rot: float,
                    fill: str, outline: str, tag: str):
        points = self._shape_points(shape, cx, cy, r, deform, aspect, rot)
        if len(points) == 0:
            return

        if shape in (Shape.CIRCLE, Shape.OVAL, Shape.RING):
            # Use oval for circle/oval, polygon for ring
            if shape == Shape.RING:
                # ring = polygon approximation of a thick circle
                self.canvas.create_polygon(
                    points, fill="", outline=fill, width=max(2, int(r * 0.25)),
                    smooth=True, tag=tag
                )
            else:
                rx = r * aspect
                ry = r
                self.canvas.create_oval(
                    cx - rx, cy - ry, cx + rx, cy + ry,
                    fill=fill, outline=outline, width=1, tag=tag
                )
        else:
            ow = 1 if outline else 0
            self.canvas.create_polygon(
                points, fill=fill, outline=outline, width=ow,
                smooth=(shape == Shape.BLOB or shape == Shape.DROPLET),
                tag=tag
            )

    def _shape_points(self, shape: Shape, cx: float, cy: float, r: float,
                      deform: float, aspect: float, rot: float) -> list:
        """Generate polygon vertex list for a given shape."""
        if shape in (Shape.CIRCLE, Shape.OVAL):
            return []  # handled by create_oval

        rot_rad = math.radians(rot)

        if shape == Shape.ROUNDED_SQUARE:
            n = 8
            pts = []
            for i in range(n):
                angle = (2.0 * math.pi * i / n) + rot_rad
                rr = r * (1.0 + 0.08 * math.cos(4.0 * angle + self.time_elapsed * 0.5 * deform))
                pts.extend([
                    cx + rr * aspect * math.cos(angle),
                    cy + rr * math.sin(angle),
                ])
            return pts

        elif shape == Shape.DIAMOND:
            pts = []
            for i in range(4):
                angle = (math.pi / 2.0 * i) + rot_rad + math.pi / 4.0
                d = 1.0 + deform * 0.15 * math.sin(self.time_elapsed * 3.0 + i)
                pts.extend([
                    cx + r * d * aspect * math.cos(angle),
                    cy + r * d * math.sin(angle),
                ])
            return pts

        elif shape == Shape.HEXAGON:
            pts = []
            for i in range(6):
                angle = (math.pi / 3.0 * i) + rot_rad
                d = 1.0 + deform * 0.1 * math.sin(self.time_elapsed * 2.0 + i)
                pts.extend([
                    cx + r * d * aspect * math.cos(angle),
                    cy + r * d * math.sin(angle),
                ])
            return pts

        elif shape == Shape.STAR:
            pts = []
            spikes = 5
            for i in range(spikes * 2):
                angle = (math.pi * i / spikes) + rot_rad
                rr = r if i % 2 == 0 else r * 0.45
                rr *= 1.0 + deform * 0.1 * math.sin(self.time_elapsed * 4.0 + i)
                pts.extend([
                    cx + rr * aspect * math.cos(angle),
                    cy + rr * math.sin(angle),
                ])
            return pts

        elif shape == Shape.BLOB:
            pts = []
            n = 12
            for i in range(n):
                angle = (2.0 * math.pi * i / n) + rot_rad
                wobble = deform * r * 0.2 * math.sin(
                    self.time_elapsed * 2.5 + i * 1.3
                )
                rr = r + wobble
                pts.extend([
                    cx + rr * aspect * math.cos(angle),
                    cy + rr * math.sin(angle),
                ])
            return pts

        elif shape == Shape.RING:
            pts = []
            n = 24
            for i in range(n):
                angle = (2.0 * math.pi * i / n) + rot_rad
                pts.extend([
                    cx + r * aspect * math.cos(angle),
                    cy + r * math.sin(angle),
                ])
            return pts

        elif shape == Shape.IRREGULAR:
            pts = []
            n = 7
            for i in range(n):
                angle = (2.0 * math.pi * i / n) + rot_rad
                jitter = deform * r * 0.3 * math.sin(
                    self.time_elapsed * 3.0 + i * 2.7
                )
                rr = r + jitter
                pts.extend([
                    cx + rr * aspect * math.cos(angle),
                    cy + rr * math.sin(angle),
                ])
            return pts

        elif shape == Shape.DROPLET:
            pts = []
            n = 12
            for i in range(n):
                angle = (2.0 * math.pi * i / n) + rot_rad
                # Bottom-heavy
                stretch = 1.0 + 0.3 * max(0, math.sin(angle + rot_rad))
                rr = r * stretch
                pts.extend([
                    cx + rr * aspect * math.cos(angle),
                    cy + rr * math.sin(angle),
                ])
            return pts

        return []
