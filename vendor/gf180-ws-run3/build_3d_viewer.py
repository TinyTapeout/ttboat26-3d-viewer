#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
#
# Modified copy of scripts/build_3d_viewer.py from https://github.com/2AMLogic/gf180-ws-run3
# at commit 6fe91d4b45ccf1464d3c089a6e94e1eb68650004. Changes by Tiny Tapeout B.V. (2026):
#   - page title, header link and footer come from SITE_TITLE, SOURCE_LINK_URL,
#     SOURCE_LINK_TEXT and FOOTER_HTML (set by the caller)
#   - die / wire layer labels from DIE_LAYER_LABEL / WIREBOND_LAYER_LABEL; extra layer
#     toggle "layer_die_metal5"; generic In1/In2 copper labels; search placeholder
#   - camera may come to 0.25 mm (was 1.2 mm), near plane 0.05 mm (was 0.12 mm)
#   - anisotropic filtering enabled for all textures
# Diff against upstream: see README ("Vendored viewer").
"""Deterministic pure-Python glTF 2.0 (.glb) & Three.js WebGL 3D Model Browser generator.

Builds interactive 3D hardware browsers for every PCB and mechanical assembly in
``gf180-ws-run3`` using only the Python standard library:
  1. ``models/mated.glb``      — ``board.kicad_pcb`` + upside-down single-sided
                                 ``cal_cob.kicad_pcb`` mated on the 4.0 mm ``J1``
                                 receptacle (with interactive surrogate lift/explode).
  2. ``models/board.glb``      — 240 x 180 mm 4-layer guarded fA/HV main test
                                 motherboard (all 4 copper layers, buried ``In1.Cu``
                                 coaxial guard tunnels + ``GND`` zone, bare-ENIG guard
                                 rings, silkscreen text, and instanced 3D packages).
  3. ``models/cal_cob.glb``    — 66.0 x 57.0 mm true single-sided (50/50 ``F.Cu`` SMD)
                                 upside-down calibration & HIL surrogate mezzanine
                                 with ``B.Cu``-inserted vertical ``J2`` SWD header and
                                 ``D1`` translucent FR-4 optical glow window.
  4. ``models/smu_triax.glb``  — 62.0 x 35.6 mm Keithley 2600B-to-3-lug-triax adapter
                                 PCB inside its 4-piece snap-fit PETG + conductive
                                 Electrifi inner Faraday liner clamshell (explodable).
  5. ``models/bulkhead.glb``   — 144.0 x 57.0 x 1.6 mm bare conductive aluminum
                                 TOJOIN MS4345-C bulkhead plate with 5x passive
                                 ``BJ78`` female-to-female 3-lug PTFE triax passthroughs
                                 and toggleable 3D-printed fit-check witness coupon.

Also generates:
  * ``index.html`` (plus ``.nojekyll``) — full multi-model GitHub Pages Three.js WebGL
    application with layer toggles, X-Ray substrate opacity, explode/lift sliders,
    component search, hover/click BOM raycast inspector, and camera zoom presets.
  * ``offline/<slug>-3d-viewer.html`` — 5 self-contained single-file downloadable HTML
    3D viewers (base64-embedded ``.glb`` parsed in-memory via ``GLTFLoader.parse`` so
    they open directly over ``file://`` from GitHub Release downloads without CORS).
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import html
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BOARD_DIR = REPO_ROOT / "board"
MODELS_WRL_DIR = BOARD_DIR / "lib" / "3dmodels"
VENDOR_THREE_GZ = BOARD_DIR / "lib" / "viewer_vendor" / "three_viewer_deps.min.js.gz"
VENDOR_THREE_LICENSE = VENDOR_THREE_GZ.with_name("LICENSE-three.txt")
A5_DIE_TEXTURE_PNG = BOARD_DIR / "lib" / "viewer_vendor" / "a5_silicon_die_1024.png"
UPSTREAM_COB_PCB = REPO_ROOT / "docs" / "board" / "upstream" / "1x1-mezzanine.kicad_pcb"
PINMAP_CSV = REPO_ROOT / "docs" / "board" / "pinmap.csv"
SMU_FAB_DIR = BOARD_DIR / "fab" / "smu_triax"
BULKHEAD_FAB_DIR = BOARD_DIR / "fab" / "bulkhead"

MM_PER_WRL_UNIT = 2.54
MM_TO_M = 0.001  # Khronos glTF 2.0 §3.4 standard unit: 1 unit = 1 meter
PCB_HALF_THICK_MM = 0.80  # 1.60 mm nominal slab: Y_gltf in [-0.80, +0.80]

# Distinct layer Y elevations (mm in glTF +Y-up frame) — paired with WebGL
# logarithmicDepthBuffer for zero Z-fighting from 0.1 mm to 3000 mm.
Y_F_SILK = +0.826
Y_F_PAD = +0.821
Y_F_ENIG = +0.817
Y_F_CU = +0.811
Y_TOP_FACE = +0.800
Y_IN1_TRACE = +0.535
Y_IN1_ZONE = +0.520
Y_IN2_TRACE = -0.530
Y_BOT_FACE = -0.800
Y_B_CU = -0.811
Y_B_ENIG = -0.817
Y_B_PAD = -0.821
Y_B_SILK = -0.826

# Page settings, set by the caller before render_viewer_html()
SITE_TITLE = "gf180-ws-run3"
SOURCE_LINK_URL = "https://github.com/2AMLogic/gf180-ws-run3/releases/tag/layout-latest"
SOURCE_LINK_TEXT = "Release &amp; Fab Assets"
FOOTER_HTML = ""
DIE_LAYER_LABEL = "Release A.5 Silicon Die (3.93×5.12 mm)"
WIREBOND_LAYER_LABEL = "74× Gold Wirebonds (Ø25 µm)"


# ---------------------------------------------------------------------------
# Minimal Vector Stroke Font (Hershey-style uppercase ASCII + technical glyphs)
# ---------------------------------------------------------------------------
# Coordinates in [0..1] width x [0..1] height (y=0 bottom, y=1 cap-top).
_GLYPH_STROKES: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    "A": (((0.0, 0.0), (0.5, 1.0), (1.0, 0.0)), ((0.18, 0.36), (0.82, 0.36))),
    "B": (
        ((0.08, 0.0), (0.08, 1.0), (0.68, 1.0), (0.88, 0.86), (0.88, 0.64), (0.68, 0.52), (0.08, 0.52)),
        ((0.68, 0.52), (0.92, 0.38), (0.92, 0.14), (0.70, 0.0), (0.08, 0.0)),
    ),
    "C": (((0.92, 0.82), (0.72, 1.0), (0.28, 1.0), (0.08, 0.80), (0.08, 0.20), (0.28, 0.0), (0.72, 0.0), (0.92, 0.18)),),
    "D": (((0.08, 0.0), (0.08, 1.0), (0.62, 1.0), (0.90, 0.78), (0.90, 0.22), (0.62, 0.0), (0.08, 0.0)),),
    "E": (((0.88, 1.0), (0.08, 1.0), (0.08, 0.0), (0.88, 0.0)), ((0.08, 0.52), (0.72, 0.52))),
    "F": (((0.88, 1.0), (0.08, 1.0), (0.08, 0.0)), ((0.08, 0.52), (0.72, 0.52))),
    "G": (
        ((0.92, 0.82), (0.72, 1.0), (0.28, 1.0), (0.08, 0.80), (0.08, 0.20), (0.28, 0.0), (0.76, 0.0), (0.92, 0.18), (0.92, 0.48), (0.54, 0.48)),
    ),
    "H": (((0.10, 0.0), (0.10, 1.0)), ((0.90, 0.0), (0.90, 1.0)), ((0.10, 0.52), (0.90, 0.52))),
    "I": (((0.22, 1.0), (0.78, 1.0)), ((0.50, 1.0), (0.50, 0.0)), ((0.22, 0.0), (0.78, 0.0))),
    "J": (((0.25, 1.0), (0.85, 1.0)), ((0.68, 1.0), (0.68, 0.20), (0.50, 0.0), (0.24, 0.0), (0.08, 0.18))),
    "K": (((0.10, 0.0), (0.10, 1.0)), ((0.88, 1.0), (0.10, 0.46)), ((0.34, 0.62), (0.90, 0.0))),
    "L": (((0.10, 1.0), (0.10, 0.0), (0.88, 0.0)),),
    "M": (((0.06, 0.0), (0.06, 1.0), (0.50, 0.36), (0.94, 1.0), (0.94, 0.0)),),
    "N": (((0.08, 0.0), (0.08, 1.0), (0.92, 0.0), (0.92, 1.0)),),
    "O": (((0.28, 1.0), (0.72, 1.0), (0.92, 0.80), (0.92, 0.20), (0.72, 0.0), (0.28, 0.0), (0.08, 0.20), (0.08, 0.80), (0.28, 1.0)),),
    "P": (((0.08, 0.0), (0.08, 1.0), (0.70, 1.0), (0.90, 0.84), (0.90, 0.62), (0.70, 0.48), (0.08, 0.48)),),
    "Q": (
        ((0.28, 1.0), (0.72, 1.0), (0.92, 0.80), (0.92, 0.20), (0.72, 0.0), (0.28, 0.0), (0.08, 0.20), (0.08, 0.80), (0.28, 1.0)),
        ((0.58, 0.28), (0.96, -0.06)),
    ),
    "R": (
        ((0.08, 0.0), (0.08, 1.0), (0.70, 1.0), (0.90, 0.84), (0.90, 0.62), (0.70, 0.48), (0.08, 0.48)),
        ((0.54, 0.48), (0.90, 0.0)),
    ),
    "S": (
        ((0.88, 0.84), (0.70, 1.0), (0.28, 1.0), (0.10, 0.84), (0.10, 0.66), (0.28, 0.54), (0.72, 0.46), (0.90, 0.32), (0.90, 0.14), (0.70, 0.0), (0.26, 0.0), (0.08, 0.16)),
    ),
    "T": (((0.04, 1.0), (0.96, 1.0)), ((0.50, 1.0), (0.50, 0.0))),
    "U": (((0.08, 1.0), (0.08, 0.20), (0.28, 0.0), (0.72, 0.0), (0.92, 0.20), (0.92, 1.0)),),
    "V": (((0.06, 1.0), (0.50, 0.0), (0.94, 1.0)),),
    "W": (((0.04, 1.0), (0.26, 0.0), (0.50, 0.62), (0.74, 0.0), (0.96, 1.0)),),
    "X": (((0.08, 1.0), (0.92, 0.0)), ((0.92, 1.0), (0.08, 0.0))),
    "Y": (((0.08, 1.0), (0.50, 0.48), (0.92, 1.0)), ((0.50, 0.48), (0.50, 0.0))),
    "Z": (((0.08, 1.0), (0.92, 1.0), (0.08, 0.0), (0.92, 0.0)),),
    "0": (
        ((0.28, 1.0), (0.72, 1.0), (0.90, 0.80), (0.90, 0.20), (0.72, 0.0), (0.28, 0.0), (0.10, 0.20), (0.10, 0.80), (0.28, 1.0)),
        ((0.22, 0.18), (0.78, 0.82)),
    ),
    "1": (((0.24, 0.80), (0.52, 1.0), (0.52, 0.0)), ((0.22, 0.0), (0.82, 0.0))),
    "2": (((0.10, 0.80), (0.28, 1.0), (0.72, 1.0), (0.90, 0.82), (0.90, 0.60), (0.08, 0.0), (0.92, 0.0)),),
    "3": (
        ((0.10, 0.84), (0.28, 1.0), (0.72, 1.0), (0.88, 0.84), (0.88, 0.64), (0.68, 0.52), (0.38, 0.52)),
        ((0.68, 0.52), (0.90, 0.36), (0.90, 0.16), (0.70, 0.0), (0.28, 0.0), (0.08, 0.16)),
    ),
    "4": (((0.74, 0.0), (0.74, 1.0), (0.08, 0.32), (0.94, 0.32)),),
    "5": (((0.86, 1.0), (0.14, 1.0), (0.12, 0.56), (0.68, 0.56), (0.90, 0.40), (0.90, 0.16), (0.70, 0.0), (0.26, 0.0), (0.08, 0.16)),),
    "6": (
        ((0.84, 0.86), (0.68, 1.0), (0.30, 1.0), (0.10, 0.78), (0.10, 0.20), (0.28, 0.0), (0.72, 0.0), (0.90, 0.18), (0.90, 0.42), (0.72, 0.56), (0.12, 0.56)),
    ),
    "7": (((0.08, 1.0), (0.92, 1.0), (0.36, 0.0)),),
    "8": (
        ((0.30, 0.52), (0.12, 0.66), (0.12, 0.86), (0.30, 1.0), (0.70, 1.0), (0.88, 0.86), (0.88, 0.66), (0.70, 0.52), (0.30, 0.52), (0.08, 0.36), (0.08, 0.16), (0.28, 0.0), (0.72, 0.0), (0.92, 0.16), (0.92, 0.36), (0.70, 0.52)),
    ),
    "9": (
        ((0.90, 0.46), (0.30, 0.46), (0.10, 0.60), (0.10, 0.82), (0.28, 1.0), (0.72, 1.0), (0.90, 0.80), (0.90, 0.20), (0.70, 0.0), (0.28, 0.0), (0.14, 0.14)),
    ),
    "-": (((0.16, 0.48), (0.84, 0.48)),),
    "—": (((0.04, 0.48), (0.96, 0.48)),),
    "_": (((0.04, 0.0), (0.96, 0.0)),),
    ".": (((0.42, 0.0), (0.58, 0.0), (0.58, 0.14), (0.42, 0.14), (0.42, 0.0)),),
    ",": (((0.54, 0.16), (0.48, 0.0), (0.36, -0.14)),),
    ":": (((0.44, 0.66), (0.56, 0.66), (0.56, 0.78), (0.44, 0.78), (0.44, 0.66)), ((0.44, 0.12), (0.56, 0.12), (0.56, 0.24), (0.44, 0.24), (0.44, 0.12))),
    "/": (((0.12, 0.0), (0.88, 1.0)),),
    "(": (((0.68, 1.04), (0.38, 0.76), (0.38, 0.24), (0.68, -0.04)),),
    ")": (((0.32, 1.04), (0.62, 0.76), (0.62, 0.24), (0.32, -0.04)),),
    "+": (((0.16, 0.50), (0.84, 0.50)), ((0.50, 0.18), (0.50, 0.82))),
    "=": (((0.16, 0.64), (0.84, 0.64)), ((0.16, 0.34), (0.84, 0.34))),
    ">": (((0.20, 0.84), (0.80, 0.50), (0.20, 0.16)),),
    "<": (((0.80, 0.84), (0.20, 0.50), (0.80, 0.16)),),
    "Ø": (
        ((0.28, 0.94), (0.72, 0.94), (0.90, 0.74), (0.90, 0.24), (0.72, 0.06), (0.28, 0.06), (0.10, 0.24), (0.10, 0.74), (0.28, 0.94)),
        ((0.10, 0.0), (0.90, 1.0)),
    ),
    "Ω": (
        ((0.08, 0.0), (0.34, 0.0), (0.34, 0.18), (0.14, 0.42), (0.14, 0.78), (0.34, 1.0), (0.66, 1.0), (0.86, 0.78), (0.86, 0.42), (0.66, 0.18), (0.66, 0.0), (0.92, 0.0)),
    ),
}


# ---------------------------------------------------------------------------
# Fast S-Expression Parser for KiCad .kicad_pcb
# ---------------------------------------------------------------------------
def parse_sexp(text: str) -> list[Any]:
    """Parse a KiCad S-expression string into nested Python lists of strings."""
    stack: list[list[Any]] = [[]]
    cur = stack[0]
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "(":
            sub: list[Any] = []
            cur.append(sub)
            stack.append(sub)
            cur = sub
            i += 1
        elif c == ")":
            stack.pop()
            cur = stack[-1]
            i += 1
        elif c == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                ch = text[j]
                if ch == "\\":
                    if j + 1 < n:
                        buf.append(text[j + 1])
                        j += 2
                    else:
                        j += 1
                elif ch == '"':
                    j += 1
                    break
                else:
                    buf.append(ch)
                    j += 1
            cur.append("".join(buf))
            i = j
        else:
            j = i
            while j < n and text[j] not in " \t\r\n()\"":
                j += 1
            cur.append(text[i:j])
            i = j
    return stack[0][0] if stack[0] else []


def _find_child(node: list[Any], tag: str) -> list[Any] | None:
    for item in node:
        if isinstance(item, list) and item and item[0] == tag:
            return item
    return None


def _find_children(node: list[Any], tag: str) -> list[list[Any]]:
    return [item for item in node if isinstance(item, list) and item and item[0] == tag]


# ---------------------------------------------------------------------------
# Triangle Mesh Accumulator & Geometry Primitives (glTF +X East, +Y Up, +Z South)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PbrMaterial:
    name: str
    base_color: tuple[float, float, float, float]
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    double_sided: bool = False
    alpha_blend: bool = False
    base_color_texture: int | None = None


MAT_FR4_MASK = PbrMaterial("SolderMaskGreen", (0.042, 0.255, 0.132, 1.0), metallic=0.04, roughness=0.38, double_sided=True)
MAT_FR4_EDGE = PbrMaterial("Fr4CoreEdge", (0.640, 0.550, 0.330, 1.0), metallic=0.00, roughness=0.68, double_sided=True)
MAT_FR4_WINDOW = PbrMaterial("Fr4OpticalWindow", (0.520, 0.790, 0.420, 1.0), metallic=0.02, roughness=0.32, emissive=(0.06, 0.18, 0.05), double_sided=True)
MAT_FR4_CAVITY = PbrMaterial("Fr4WirebondBareCavity", (0.115, 0.108, 0.082, 1.0), metallic=0.02, roughness=0.72, double_sided=True)
MAT_ALU_PLATE = PbrMaterial("Aluminum6061ClearChromate", (0.790, 0.820, 0.855, 1.0), metallic=0.86, roughness=0.25, double_sided=True)
MAT_ALU_ETCH = PbrMaterial("AluminumLaserEtch", (0.130, 0.155, 0.195, 1.0), metallic=0.20, roughness=0.55, double_sided=True)
MAT_CU_MASKED = PbrMaterial("MaskedOuterCopper", (0.115, 0.455, 0.230, 1.0), metallic=0.22, roughness=0.28, double_sided=True)
MAT_ENIG_GOLD = PbrMaterial("EnigGold", (0.945, 0.775, 0.235, 1.0), metallic=0.88, roughness=0.20, double_sided=True)
MAT_WIREBOND_GOLD = PbrMaterial("GoldWirebond25um", (0.985, 0.835, 0.310, 1.0), metallic=0.94, roughness=0.14, double_sided=True)
MAT_AG_EPOXY = PbrMaterial("SilverDieAttachEpoxy", (0.760, 0.785, 0.815, 1.0), metallic=0.78, roughness=0.34, double_sided=True)
MAT_SI_CRYSTAL = PbrMaterial("MonocrystallineSiliconSide", (0.165, 0.195, 0.245, 1.0), metallic=0.65, roughness=0.18, double_sided=True)
MAT_MACRO_HITBOX = PbrMaterial("SiliconMacroHighlight", (0.220, 0.740, 0.970, 0.0), metallic=0.10, roughness=0.30, double_sided=True, alpha_blend=True)
MAT_EPOXY_GLOBTOP = PbrMaterial("EpoxyGlobTopEncapsulant", (0.055, 0.062, 0.076, 0.28), metallic=0.04, roughness=0.20, double_sided=False, alpha_blend=True)
MAT_CAP_CERAMIC = PbrMaterial("Mlcc0201Ceramic", (0.545, 0.365, 0.215, 1.0), metallic=0.04, roughness=0.46, double_sided=True)
MAT_CAP_TIN = PbrMaterial("Mlcc0201TinEndcap", (0.815, 0.835, 0.860, 1.0), metallic=0.84, roughness=0.24, double_sided=True)
MAT_IN1_ZONE = PbrMaterial("In1GroundPlane", (0.580, 0.330, 0.165, 1.0), metallic=0.72, roughness=0.36, double_sided=True)
MAT_IN1_TRACE = PbrMaterial("In1CoaxCopper", (0.920, 0.540, 0.220, 1.0), metallic=0.78, roughness=0.26, double_sided=True)
MAT_IN2_TRACE = PbrMaterial("In2InnerCopper", (0.780, 0.410, 0.640, 1.0), metallic=0.68, roughness=0.30, double_sided=True)
MAT_SILK_WHITE = PbrMaterial("SilkscreenWhite", (0.955, 0.960, 0.940, 1.0), metallic=0.00, roughness=0.52, double_sided=True)
MAT_DRILL_DARK = PbrMaterial("DrillHoleCavity", (0.045, 0.055, 0.050, 1.0), metallic=0.10, roughness=0.85, double_sided=True)
MAT_ELECTRIFI = PbrMaterial("Multi3DElectrifiCopper", (0.620, 0.365, 0.225, 1.0), metallic=0.72, roughness=0.36, double_sided=True)
MAT_PETG_SHELL = PbrMaterial("PetgSnapFitShell", (0.175, 0.205, 0.255, 1.0), metallic=0.05, roughness=0.44, double_sided=True)
MAT_PLA_COUPON = PbrMaterial("PlaFitCheckCoupon", (0.240, 0.560, 0.860, 0.55), metallic=0.02, roughness=0.42, double_sided=True, alpha_blend=True)


class TriMeshBuilder:
    """Accumulates indexed triangles with positions and normals for one glTF primitive."""

    def __init__(self) -> None:
        self.positions: list[float] = []
        self.normals: list[float] = []
        self.uvs: list[float] = []
        self.indices: list[int] = []
        self._vcount = 0

    @property
    def empty(self) -> bool:
        return len(self.indices) == 0

    def add_vertex(
        self,
        x: float,
        y: float,
        z: float,
        nx: float,
        ny: float,
        nz: float,
        uv: tuple[float, float] | None = None,
    ) -> int:
        idx = self._vcount
        self.positions.extend((x, y, z))
        self.normals.extend((nx, ny, nz))
        if uv is not None:
            self.uvs.extend((uv[0], uv[1]))
        self._vcount += 1
        return idx

    def add_tri(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        normal: tuple[float, float, float] | None = None,
    ) -> None:
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        cx_ = uy * vz - uz * vy
        cy_ = uz * vx - ux * vz
        cz_ = ux * vy - uy * vx
        cln = math.sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_)
        if cln < 1e-10:
            return
        if normal is None:
            nx, ny, nz = cx_ / cln, cy_ / cln, cz_ / cln
        else:
            nln = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
            if nln < 1e-12:
                nx, ny, nz = cx_ / cln, cy_ / cln, cz_ / cln
            else:
                nx, ny, nz = normal[0] / nln, normal[1] / nln, normal[2] / nln
        i0 = self.add_vertex(p0[0], p0[1], p0[2], nx, ny, nz)
        i1 = self.add_vertex(p1[0], p1[1], p1[2], nx, ny, nz)
        i2 = self.add_vertex(p2[0], p2[1], p2[2], nx, ny, nz)
        self.indices.extend((i0, i1, i2))

    def add_quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        normal: tuple[float, float, float] | None = None,
    ) -> None:
        self.add_tri(p0, p1, p2, normal)
        self.add_tri(p0, p2, p3, normal)

    def add_flat_rect_xz(self, x0: float, z0: float, x1: float, z1: float, y: float, up: bool = True) -> None:
        """Add a horizontal rectangle at height y in glTF XZ plane."""
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        za, zb = (z0, z1) if z0 <= z1 else (z1, z0)
        if xb - xa < 1e-6 or zb - za < 1e-6:
            return
        if up:
            # +Y normal: (+Z) cross (+X) = +Y -> (xa,za)->(xa,zb)->(xb,zb)->(xb,za)
            self.add_quad((xa, y, za), (xa, y, zb), (xb, y, zb), (xb, y, za), (0.0, 1.0, 0.0))
        else:
            self.add_quad((xa, y, za), (xb, y, za), (xb, y, zb), (xa, y, zb), (0.0, -1.0, 0.0))

    def add_textured_top_rect_xz(self, x0: float, z0: float, x1: float, z1: float, y: float) -> None:
        """Add a +Y horizontal rectangle mapped 1:1 to glTF UV [0..1]x[0..1] (top-left=(x0,z0), bottom-right=(x1,z1))."""
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        za, zb = (z0, z1) if z0 <= z1 else (z1, z0)
        i0 = self.add_vertex(xa, y, za, 0.0, 1.0, 0.0, (0.0, 0.0))
        i1 = self.add_vertex(xa, y, zb, 0.0, 1.0, 0.0, (0.0, 1.0))
        i2 = self.add_vertex(xb, y, zb, 0.0, 1.0, 0.0, (1.0, 1.0))
        i3 = self.add_vertex(xb, y, za, 0.0, 1.0, 0.0, (1.0, 0.0))
        self.indices.extend((i0, i1, i2, i0, i2, i3))

    def add_box(self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, *, include_bottom: bool = True) -> None:
        """Add an axis-aligned 3D box [x0..x1] x [y0..y1] x [z0..z1] with outward normals."""
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        za, zb = (z0, z1) if z0 <= z1 else (z1, z0)
        self.add_flat_rect_xz(xa, za, xb, zb, yb, up=True)
        if include_bottom:
            self.add_flat_rect_xz(xa, za, xb, zb, ya, up=False)
        self.add_quad((xa, ya, za), (xa, yb, za), (xb, yb, za), (xb, ya, za), (0.0, 0.0, -1.0))
        self.add_quad((xb, ya, zb), (xb, yb, zb), (xa, yb, zb), (xa, ya, zb), (0.0, 0.0, 1.0))
        self.add_quad((xa, ya, zb), (xa, yb, zb), (xa, yb, za), (xa, ya, za), (-1.0, 0.0, 0.0))
        self.add_quad((xb, ya, za), (xb, yb, za), (xb, yb, zb), (xb, ya, zb), (1.0, 0.0, 0.0))

    def add_tube_3d(self, centerline: list[tuple[float, float, float]], radius: float, sides: int = 6) -> None:
        """Sweep a smooth 3D cylindrical wire tube along a 3D polyline (for Ø25 µm gold wirebonds)."""
        if len(centerline) < 2 or radius <= 1e-5:
            return
        rings: list[list[int]] = []
        for idx, pt in enumerate(centerline):
            p_prev = centerline[max(0, idx - 1)]
            p_next = centerline[min(len(centerline) - 1, idx + 1)]
            tx, ty, tz = p_next[0] - p_prev[0], p_next[1] - p_prev[1], p_next[2] - p_prev[2]
            tln = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
            tx, ty, tz = tx / tln, ty / tln, tz / tln
            # Stable Frenet-free frame using horizontal radial perpendicular in XZ plane
            hx, hz = -tz, tx
            hln = math.hypot(hx, hz)
            if hln < 1e-4:
                ux, uy, uz = 1.0, 0.0, 0.0
            else:
                ux, uy, uz = hx / hln, 0.0, hz / hln
            vx = ty * uz - tz * uy
            vy = tz * ux - tx * uz
            vz = tx * uy - ty * ux
            vln = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
            vx, vy, vz = vx / vln, vy / vln, vz / vln
            ring: list[int] = []
            for k in range(sides):
                ang = 2.0 * math.pi * k / sides
                ca, sa = math.cos(ang), math.sin(ang)
                nx = ux * ca + vx * sa
                ny = uy * ca + vy * sa
                nz = uz * ca + vz * sa
                ring.append(self.add_vertex(pt[0] + radius * nx, pt[1] + radius * ny, pt[2] + radius * nz, nx, ny, nz))
            rings.append(ring)
        for r0, r1 in zip(rings, rings[1:]):
            for k in range(sides):
                kn = (k + 1) % sides
                self.indices.extend((r0[k], r0[kn], r1[kn], r0[k], r1[kn], r1[k]))

    def add_flat_disk_xz(self, cx: float, cz: float, r: float, y: float, up: bool = True, segs: int = 16) -> None:
        if r < 1e-5:
            return
        ny = 1.0 if up else -1.0
        c_idx = self.add_vertex(cx, y, cz, 0.0, ny, 0.0)
        ring: list[int] = []
        for k in range(segs):
            ang = 2.0 * math.pi * k / segs
            px = cx + r * math.cos(ang)
            pz = cz + r * math.sin(ang)
            ring.append(self.add_vertex(px, y, pz, 0.0, ny, 0.0))
        for k in range(segs):
            a = ring[k]
            b = ring[(k + 1) % segs]
            if up:
                self.indices.extend((c_idx, b, a))
            else:
                self.indices.extend((c_idx, a, b))

    def add_flat_annulus_xz(
        self, cx: float, cz: float, r_in: float, r_out: float, y: float, up: bool = True, segs: int = 18
    ) -> None:
        if r_in <= 1e-4:
            self.add_flat_disk_xz(cx, cz, r_out, y, up=up, segs=segs)
            return
        if r_out <= r_in + 1e-5:
            return
        ny = 1.0 if up else -1.0
        inner: list[int] = []
        outer: list[int] = []
        for k in range(segs):
            ang = 2.0 * math.pi * k / segs
            ca, sa = math.cos(ang), math.sin(ang)
            inner.append(self.add_vertex(cx + r_in * ca, y, cz + r_in * sa, 0.0, ny, 0.0))
            outer.append(self.add_vertex(cx + r_out * ca, y, cz + r_out * sa, 0.0, ny, 0.0))
        for k in range(segs):
            kn = (k + 1) % segs
            i0, i1 = inner[k], inner[kn]
            o0, o1 = outer[k], outer[kn]
            if up:
                self.indices.extend((i0, o1, o0, i0, i1, o1))
            else:
                self.indices.extend((i0, o0, o1, i0, o1, i1))

    def add_cylinder_wall_y(
        self, cx: float, cz: float, r: float, y0: float, y1: float, inward: bool = False, segs: int = 16
    ) -> None:
        if r <= 1e-5 or abs(y1 - y0) <= 1e-6:
            return
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        sign = -1.0 if inward else 1.0
        bot: list[int] = []
        top: list[int] = []
        for k in range(segs):
            ang = 2.0 * math.pi * k / segs
            ca, sa = math.cos(ang), math.sin(ang)
            bot.append(self.add_vertex(cx + r * ca, ya, cz + r * sa, sign * ca, 0.0, sign * sa))
            top.append(self.add_vertex(cx + r * ca, yb, cz + r * sa, sign * ca, 0.0, sign * sa))
        for k in range(segs):
            kn = (k + 1) % segs
            b0, b1 = bot[k], bot[kn]
            t0, t1 = top[k], top[kn]
            if inward:
                self.indices.extend((b0, b1, t1, b0, t1, t0))
            else:
                self.indices.extend((b0, t1, b1, b0, t0, t1))

    def add_stroke_xz(
        self,
        x0: float,
        z0: float,
        x1: float,
        z1: float,
        width: float,
        y: float,
        up: bool = True,
        round_caps: bool = True,
    ) -> None:
        """Add a flat 2D trace/silkscreen stroke of given width on plane Y."""
        w = max(width, 0.04)
        hw = 0.5 * w
        dx = x1 - x0
        dz = z1 - z0
        ln = math.hypot(dx, dz)
        if ln < 1e-5:
            self.add_flat_disk_xz(x0, z0, hw, y, up=up, segs=8)
            return
        ux = dx / ln
        uz = dz / ln
        use_disk_caps = round_caps and hw >= 0.18
        ext = 0.0 if (not round_caps or use_disk_caps) else 0.45 * hw
        sx0, sz0 = x0 - ux * ext, z0 - uz * ext
        sx1, sz1 = x1 + ux * ext, z1 + uz * ext
        px = -uz * hw
        pz = ux * hw
        a = (sx0 + px, y, sz0 + pz)
        b = (sx0 - px, y, sz0 - pz)
        c = (sx1 - px, y, sz1 - pz)
        d = (sx1 + px, y, sz1 + pz)
        if up:
            self.add_quad(a, b, c, d, (0.0, 1.0, 0.0))
        else:
            self.add_quad(a, d, c, b, (0.0, -1.0, 0.0))
        if use_disk_caps:
            segs = 8 if hw < 0.35 else 12
            self.add_flat_disk_xz(x0, z0, hw, y, up=up, segs=segs)
            self.add_flat_disk_xz(x1, z1, hw, y, up=up, segs=segs)

    def add_text_xz(
        self,
        text: str,
        x_center: float,
        z_center: float,
        rot_deg: float,
        char_h: float,
        char_w: float,
        stroke_w: float,
        y: float,
        up: bool = True,
        mirror_x: bool = False,
    ) -> None:
        """Render crisp vector stroke text centered at (x_center, z_center) on plane Y."""
        s = text.strip()
        if not s:
            return
        pitch = char_w * 1.24
        total_w = max(0.0, (len(s) - 1) * pitch + char_w)
        x_start = -0.5 * total_w
        z_base = -0.5 * char_h
        th = math.radians(rot_deg)
        ct, st = math.cos(th), math.sin(th)
        mx = -1.0 if mirror_x else 1.0

        def xform(lx: float, lz: float) -> tuple[float, float]:
            # lx right, lz down (+y_pcb); KiCad CCW rotation th:
            sx = lx * mx
            rx = sx * ct + lz * st
            rz = -sx * st + lz * ct
            return (x_center + rx, z_center + rz)

        for idx, ch in enumerate(s):
            glyph = _GLYPH_STROKES.get(ch) or _GLYPH_STROKES.get(ch.upper())
            if not glyph:
                continue
            ox = x_start + idx * pitch
            for poly in glyph:
                for p_a, p_b in zip(poly, poly[1:]):
                    lx0 = ox + p_a[0] * char_w
                    lz0 = z_base + (1.0 - p_a[1]) * char_h
                    lx1 = ox + p_b[0] * char_w
                    lz1 = z_base + (1.0 - p_b[1]) * char_h
                    wx0, wz0 = xform(lx0, lz0)
                    wx1, wz1 = xform(lx1, lz1)
                    self.add_stroke_xz(wx0, wz0, wx1, wz1, stroke_w, y, up=up, round_caps=False)


# ---------------------------------------------------------------------------
# Perforated Slab Builder (FR-4 PCB or 6061-T6 Aluminum Plate with True 3D Holes)
# ---------------------------------------------------------------------------
def build_perforated_slab(
    width_mm: float,
    height_mm: float,
    y_bot: float,
    y_top: float,
    holes: list[tuple[float, float, float, float | None]],
    face_mesh: TriMeshBuilder,
    wall_mesh: TriMeshBuilder,
) -> None:
    """Build a centered width x height slab [y_bot..y_top] with true 3D circular/D-holes.

    ``holes`` entries are ``(x_mm, y_mm, radius_mm, flat_dx_or_none)`` in [0..W] x [0..H].
    Filtered automatically so overlapping bore cells never collide.
    """
    cx_mid = 0.5 * width_mm
    cy_mid = 0.5 * height_mm

    accepted_holes: list[tuple[float, float, float, float | None]] = []
    accepted_cells: list[tuple[float, float, float, float]] = []
    for hx, hy, hr, flat_dx in holes:
        margin = 0.12
        c0 = (round(hx - hr - margin, 4), round(hy - hr - margin, 4), round(hx + hr + margin, 4), round(hy + hr + margin, 4))
        if not (0.05 < c0[0] < c0[2] < width_mm - 0.05 and 0.05 < c0[1] < c0[3] < height_mm - 0.05):
            continue
        overlap = False
        for ex0, ey0, ex1, ey1 in accepted_cells:
            if not (c0[2] <= ex0 or c0[0] >= ex1 or c0[3] <= ey0 or c0[1] >= ey1):
                overlap = True
                break
        if not overlap:
            accepted_holes.append((hx, hy, hr, flat_dx))
            accepted_cells.append(c0)

    xs = sorted({0.0, round(width_mm, 4)} | {v for x0, _, x1, _ in accepted_cells for v in (x0, x1)})
    ys = sorted({0.0, round(height_mm, 4)} | {v for _, y0, _, y1 in accepted_cells for v in (y0, y1)})

    bore_tiles: set[tuple[int, int]] = set()
    for x0, y0, x1, y1 in accepted_cells:
        i0, i1 = xs.index(x0), xs.index(x1)
        j0, j1 = ys.index(y0), ys.index(y1)
        for i in range(i0, i1):
            for j in range(j0, j1):
                bore_tiles.add((i, j))

    # Solid grid tiles outside bore cells
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if (i, j) in bore_tiles:
                continue
            xa, xb = xs[i] - cx_mid, xs[i + 1] - cx_mid
            za, zb = ys[j] - cy_mid, ys[j + 1] - cy_mid
            face_mesh.add_flat_rect_xz(xa, za, xb, zb, y_top, up=True)
            face_mesh.add_flat_rect_xz(xa, za, xb, zb, y_bot, up=False)

    # Outer perimeter edge walls
    w2, h2 = cx_mid, cy_mid
    wall_mesh.add_quad((-w2, y_bot, -h2), (-w2, y_top, -h2), (w2, y_top, -h2), (w2, y_bot, -h2), (0.0, 0.0, -1.0))
    wall_mesh.add_quad((w2, y_bot, h2), (w2, y_top, h2), (-w2, y_top, h2), (-w2, y_bot, h2), (0.0, 0.0, 1.0))
    wall_mesh.add_quad((-w2, y_bot, h2), (-w2, y_top, h2), (-w2, y_top, -h2), (-w2, y_bot, -h2), (-1.0, 0.0, 0.0))
    wall_mesh.add_quad((w2, y_bot, -h2), (w2, y_top, -h2), (w2, y_top, h2), (w2, y_bot, h2), (1.0, 0.0, 0.0))

    # Stitch each bore cell smoothly to a 32-gon circular / D-hole
    for (hx, hy, hr, flat_dx), (x0, y0, x1, y1) in zip(accepted_holes, accepted_cells):
        x_edge = [v for v in xs if x0 <= v <= x1]
        y_edge = [v for v in ys if y0 <= v <= y1]
        sides = (
            [(x, y0) for x in x_edge],
            [(x1, y) for y in y_edge],
            [(x, y1) for x in reversed(x_edge)],
            [(x0, y) for y in reversed(y_edge)],
        )
        bore: list[tuple[float, float]] = []
        for k in range(32):
            ang = 2.0 * math.pi * k / 32.0
            bx = hx + hr * math.cos(ang)
            by = hy + hr * math.sin(ang)
            if flat_dx is not None:
                bx = min(bx, hx + flat_dx)
            bore.append((bx, by))

        for side_idx, outer in enumerate(sides):
            arc = [bore[(20 + 8 * side_idx + step) % 32] for step in range(9)]
            faces_2d: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = [
                (a, b, arc[4]) for a, b in zip(outer, outer[1:])
            ]
            for step, (a, b) in enumerate(zip(arc, arc[1:])):
                faces_2d.append((outer[0] if step < 4 else outer[-1], b, a))
                ax, az = a[0] - cx_mid, a[1] - cy_mid
                bx_, bz = b[0] - cx_mid, b[1] - cy_mid
                wall_mesh.add_quad((bx_, y_bot, bz), (bx_, y_top, bz), (ax, y_top, az), (ax, y_bot, az))

            for p_a, p_b, p_c in faces_2d:
                ax, az = p_a[0] - cx_mid, p_a[1] - cy_mid
                bx_, bz = p_b[0] - cx_mid, p_b[1] - cy_mid
                cx_, cz = p_c[0] - cx_mid, p_c[1] - cy_mid
                # Note: in (x, y_down), CCW in 2D has cross2d > 0, which in (X, Y_up, Z=y_down) gives -Y normal;
                # flip winding for +Y top face!
                face_mesh.add_tri((ax, y_top, az), (cx_, y_top, cz), (bx_, y_top, bz), (0.0, 1.0, 0.0))
                face_mesh.add_tri((ax, y_bot, az), (bx_, y_bot, bz), (cx_, y_bot, cz), (0.0, -1.0, 0.0))


# ---------------------------------------------------------------------------
# Fast Scanline Rasterizer for KiCad Keyhole Zone `filled_polygon`
# ---------------------------------------------------------------------------
def rasterize_filled_polygon_xz(
    pts_xy: list[tuple[float, float]],
    cx_mid: float,
    cy_mid: float,
    y_gltf: float,
    mesh: TriMeshBuilder,
    dy: float = 0.28,
    *,
    gold_cavity_xz: tuple[float, float, float, float] | None = None,
    gold_mesh: TriMeshBuilder | None = None,
    y_gold: float | None = None,
    single_face_up: bool | None = None,
) -> None:
    """Convert a KiCad keyhole filled_polygon into merged horizontal RLE quads in <15 ms."""
    if len(pts_xy) < 3:
        return
    ys_all = [p[1] for p in pts_xy]
    y_min = min(ys_all)
    y_max = max(ys_all)
    if y_max - y_min < dy * 0.35:
        return

    nrows = max(1, int(math.ceil((y_max - y_min) / dy)))
    row_xints: list[list[float]] = [[] for _ in range(nrows)]
    npts = len(pts_xy)

    for k in range(npts):
        x0, y0 = pts_xy[k]
        x1, y1 = pts_xy[(k + 1) % npts]
        if y0 == y1:
            continue
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        r_start = max(0, int((y0 - y_min) / dy))
        r_end = min(nrows - 1, int((y1 - y_min) / dy))
        inv_dy = (x1 - x0) / (y1 - y0)
        for r in range(r_start, r_end + 1):
            yc = y_min + (r + 0.5) * dy
            if y0 <= yc < y1:
                row_xints[r].append(x0 + (yc - y0) * inv_dy)

    # Merge matching spans vertically across rows to keep triangle count compact
    active: dict[tuple[float, float], tuple[float, float, float]] = {}
    quant_digits = 2 if dy < 0.12 else 1
    min_span = 0.018 if dy < 0.12 else 0.05

    def emit_rect(target: TriMeshBuilder, xa_g: float, za_g: float, xb_g: float, zb_g: float, yp: float) -> None:
        if xb_g - xa_g < 1e-5 or zb_g - za_g < 1e-5:
            return
        if single_face_up is not None:
            target.add_flat_rect_xz(xa_g, za_g, xb_g, zb_g, yp, up=single_face_up)
        else:
            target.add_flat_rect_xz(xa_g, za_g, xb_g, zb_g, yp, up=True)
            target.add_flat_rect_xz(xa_g, za_g, xb_g, zb_g, yp - 0.004, up=False)

    def flush_span(x_a: float, x_b: float, z_a: float, z_b: float) -> None:
        xa_g, xb_g = x_a - cx_mid, x_b - cx_mid
        za_g, zb_g = z_a - cy_mid, z_b - cy_mid
        if gold_cavity_xz is not None and gold_mesh is not None:
            gx0, gz0, gx1, gz1 = gold_cavity_xz
            yp_gold = y_gold if y_gold is not None else y_gltf
            if zb_g > gz0 and za_g < gz1 and xb_g > gx0 and xa_g < gx1:
                # Split Z and X against bare-ENIG F.Mask cavity rectangle
                if za_g < gz0:
                    emit_rect(mesh, xa_g, za_g, xb_g, min(zb_g, gz0), y_gltf)
                if zb_g > gz1:
                    emit_rect(mesh, xa_g, max(za_g, gz1), xb_g, zb_g, y_gltf)
                z_in0, z_in1 = max(za_g, gz0), min(zb_g, gz1)
                if z_in1 > z_in0:
                    if xa_g < gx0:
                        emit_rect(mesh, xa_g, z_in0, min(xb_g, gx0), z_in1, y_gltf)
                    if xb_g > gx1:
                        emit_rect(mesh, max(xa_g, gx1), z_in0, xb_g, z_in1, y_gltf)
                    x_in0, x_in1 = max(xa_g, gx0), min(xb_g, gx1)
                    if x_in1 > x_in0:
                        emit_rect(gold_mesh, x_in0, z_in0, x_in1, z_in1, yp_gold)
                return
        emit_rect(mesh, xa_g, za_g, xb_g, zb_g, y_gltf)

    for r, xlist in enumerate(row_xints):
        z0 = y_min + r * dy
        next_keys: set[tuple[float, float]] = set()
        if len(xlist) >= 2:
            xlist.sort()
            for j in range(0, len(xlist) - 1, 2):
                xa = xlist[j]
                xb = xlist[j + 1]
                if xb - xa < min_span:
                    continue
                key = (round(xa, quant_digits), round(xb, quant_digits))
                next_keys.add(key)
                if key in active:
                    ax0, ax1, az0 = active[key]
                    active[key] = (ax0, ax1, az0)
                else:
                    active[key] = (xa, xb, z0)
        expired = [k for k in active if k not in next_keys]
        for k in expired:
            ax0, ax1, az0 = active.pop(k)
            flush_span(ax0, ax1, az0, z0)

    z_end = y_min + nrows * dy
    for ax0, ax1, az0 in active.values():
        flush_span(ax0, ax1, az0, z_end)


# ---------------------------------------------------------------------------
# VRML 2.0 (.wrl) & Binary STL Loaders -> glTF Local Primitives
# ---------------------------------------------------------------------------
_WRL_SHAPE_RE = re.compile(
    r"Shape\s*\{\s*appearance\s+Appearance\s*\{\s*material\s+Material\s*\{([\s\S]*?)\}\s*\}\s*"
    r"geometry\s+IndexedFaceSet\s*\{([\s\S]*?)\}\s*\}",
    re.MULTILINE,
)


def parse_wrl_primitives(wrl_path: Path) -> list[tuple[PbrMaterial, TriMeshBuilder]]:
    """Parse a board_3dmodels.py VRML 2.0 file into glTF local primitives (in mm)."""
    text = wrl_path.read_text(encoding="utf-8")
    by_mat: dict[PbrMaterial, TriMeshBuilder] = {}

    for m in _WRL_SHAPE_RE.finditer(text):
        mat_blk, geom_blk = m.group(1), m.group(2)

        def _vec3(tag: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
            mm = re.search(rf"{tag}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", mat_blk)
            return (float(mm.group(1)), float(mm.group(2)), float(mm.group(3))) if mm else default

        def _scalar(tag: str, default: float) -> float:
            mm = re.search(rf"{tag}\s+([0-9.eE+-]+)", mat_blk)
            return float(mm.group(1)) if mm else default

        diff = _vec3("diffuseColor", (0.7, 0.7, 0.7))
        spec = _vec3("specularColor", (0.25, 0.25, 0.25))
        emis = _vec3("emissiveColor", (0.0, 0.0, 0.0))
        shin = _scalar("shininess", 0.30)
        transp = _scalar("transparency", 0.0)
        alpha = round(max(0.05, min(1.0, 1.0 - transp)), 3)

        spec_avg = (spec[0] + spec[1] + spec[2]) / 3.0
        metallic = round(min(0.92, max(0.04, (spec_avg - 0.35) * 1.45)) if spec_avg > 0.42 else 0.05, 3)
        roughness = round(max(0.14, min(0.85, 1.0 - 0.85 * shin)), 3)
        pbr = PbrMaterial(
            name=f"wrl_{diff[0]:.2f}_{diff[1]:.2f}_{diff[2]:.2f}_{alpha:.2f}_{metallic:.2f}",
            base_color=(round(diff[0], 3), round(diff[1], 3), round(diff[2], 3), alpha),
            metallic=metallic,
            roughness=roughness,
            emissive=(round(emis[0], 3), round(emis[1], 3), round(emis[2], 3)),
            double_sided=True,
            alpha_blend=(alpha < 0.98),
        )

        m_pts = re.search(r"point\s*\[([\s\S]*?)\]", geom_blk)
        m_idx = re.search(r"coordIndex\s*\[([\s\S]*?)\]", geom_blk)
        if not m_pts or not m_idx:
            continue

        # VRML (X_wrl, Y_wrl, Z_wrl) [1 unit = 2.54 mm] -> glTF local (X_m, Y_m, Z_m):
        # X_m = X_wrl * 2.54, Y_m = Z_wrl * 2.54 (+Up out of F.Cu), Z_m = -Y_wrl * 2.54 (+South).
        # det = (+1)*(+1) - 0 = +1 -> preserves outward CCW triangle winding!
        verts: list[tuple[float, float, float]] = []
        for raw in m_pts.group(1).replace(",", " ").split():
            pass
        nums = [float(tok) for tok in m_pts.group(1).replace(",", " ").split()]
        for k in range(0, len(nums) - 2, 3):
            verts.append((nums[k] * MM_PER_WRL_UNIT, nums[k + 2] * MM_PER_WRL_UNIT, -nums[k + 1] * MM_PER_WRL_UNIT))

        builder = by_mat.setdefault(pbr, TriMeshBuilder())
        face: list[int] = []
        for tok in m_idx.group(1).replace(",", " ").split():
            vi = int(tok)
            if vi == -1:
                if len(face) >= 3:
                    p0 = verts[face[0]]
                    for t in range(1, len(face) - 1):
                        builder.add_tri(p0, verts[face[t]], verts[face[t + 1]])
                face.clear()
            elif 0 <= vi < len(verts):
                face.append(vi)
        if len(face) >= 3:
            p0 = verts[face[0]]
            for t in range(1, len(face) - 1):
                builder.add_tri(p0, verts[face[t]], verts[face[t + 1]])

    return [(mat, b) for mat, b in by_mat.items() if not b.empty]


def load_binary_stl_mesh(
    stl_path: Path,
    coord_fn,
    reverse_winding: bool = False,
) -> TriMeshBuilder:
    """Load a binary STL file and transform its vertices into glTF coordinates (with vertex dedup)."""
    data = stl_path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Invalid binary STL: {stl_path}")
    tri_count = struct.unpack_from("<I", data, 80)[0]
    builder = TriMeshBuilder()
    vmap: dict[tuple[int, int, int, int, int, int], int] = {}
    offset = 84
    for _ in range(tri_count):
        vals = struct.unpack_from("<12fH", data, offset)
        offset += 50
        p0 = coord_fn(vals[3], vals[4], vals[5])
        p1 = coord_fn(vals[6], vals[7], vals[8])
        p2 = coord_fn(vals[9], vals[10], vals[11])
        if reverse_winding:
            p1, p2 = p2, p1
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-12:
            continue
        nx /= ln
        ny /= ln
        nz /= ln
        qn = (int(round(nx * 200)), int(round(ny * 200)), int(round(nz * 200)))
        tri_idx: list[int] = []
        for pt in (p0, p1, p2):
            key = (int(round(pt[0] * 1000)), int(round(pt[1] * 1000)), int(round(pt[2] * 1000)), qn[0], qn[1], qn[2])
            vi = vmap.get(key)
            if vi is None:
                vi = builder.add_vertex(pt[0], pt[1], pt[2], nx, ny, nz)
                vmap[key] = vi
            tri_idx.append(vi)
        if tri_idx[0] != tri_idx[1] and tri_idx[1] != tri_idx[2] and tri_idx[0] != tri_idx[2]:
            builder.indices.extend(tri_idx)
    return builder


# ---------------------------------------------------------------------------
# Binary glTF 2.0 (.glb) Container Writer
# ---------------------------------------------------------------------------
class GlbDocument:
    """Builds a standards-compliant binary glTF 2.0 (.glb) file with instanced meshes."""

    def __init__(self, generator: str = "gf180-ws-run3 build_3d_viewer.py") -> None:
        self.generator = generator
        self.bin_buf = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.samplers: list[dict[str, Any]] = []
        self.textures: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self._mat_index: dict[PbrMaterial, int] = {}
        self.meshes: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.root_nodes: list[int] = []

    def _align4(self) -> None:
        rem = len(self.bin_buf) % 4
        if rem:
            self.bin_buf.extend(b"\x00" * (4 - rem))

    def add_png_texture(self, name: str, png_bytes: bytes) -> int:
        """Embed a PNG image into the binary chunk and return its glTF texture index."""
        self._align4()
        img_off = len(self.bin_buf)
        self.bin_buf.extend(png_bytes)
        img_bv = len(self.buffer_views)
        # Per glTF 2.0 spec, image bufferViews MUST NOT set 'target'
        self.buffer_views.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(png_bytes)})
        img_idx = len(self.images)
        self.images.append({"name": name, "bufferView": img_bv, "mimeType": "image/png"})
        if not self.samplers:
            self.samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    def get_material(self, mat: PbrMaterial) -> int:
        if mat in self._mat_index:
            return self._mat_index[mat]
        pbr_obj: dict[str, Any] = {
            "baseColorFactor": list(mat.base_color),
            "metallicFactor": mat.metallic,
            "roughnessFactor": mat.roughness,
        }
        if mat.base_color_texture is not None:
            pbr_obj["baseColorTexture"] = {"index": mat.base_color_texture}
        m_obj: dict[str, Any] = {
            "name": mat.name,
            "pbrMetallicRoughness": pbr_obj,
            "doubleSided": mat.double_sided,
        }
        if any(c > 0.0 for c in mat.emissive):
            m_obj["emissiveFactor"] = list(mat.emissive)
        if mat.alpha_blend:
            m_obj["alphaMode"] = "BLEND"
        idx = len(self.materials)
        self.materials.append(m_obj)
        self._mat_index[mat] = idx
        return idx

    def _append_primitive(self, mat: PbrMaterial, builder: TriMeshBuilder) -> dict[str, Any]:
        vcount = len(builder.positions) // 3
        icount = len(builder.indices)
        assert vcount > 0 and icount > 0

        # Convert internal mm geometry to Khronos glTF 2.0 standard meters (1 unit = 1 m),
        # pack as IEEE-754 float32, and compute accessor min/max from the EXACT written
        # float32 values so Khronos gltf-validator reports zero bounds mismatches.
        scaled_pos = [p * MM_TO_M for p in builder.positions]
        pos_bytes = struct.pack(f"<{len(scaled_pos)}f", *scaled_pos)
        f32_pos = struct.unpack(f"<{len(scaled_pos)}f", pos_bytes)
        xs = f32_pos[0::3]
        ys = f32_pos[1::3]
        zs = f32_pos[2::3]
        p_min = [min(xs), min(ys), min(zs)]
        p_max = [max(xs), max(ys), max(zs)]

        # POSITION bufferView & accessor
        self._align4()
        pos_off = len(self.bin_buf)
        self.bin_buf.extend(pos_bytes)
        pos_bv = len(self.buffer_views)
        self.buffer_views.append(
            {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes), "target": 34962}
        )
        pos_acc = len(self.accessors)
        self.accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": vcount,
                "type": "VEC3",
                "min": p_min,
                "max": p_max,
            }
        )

        # NORMAL bufferView & accessor (unit-normalized in float32)
        unit_normals: list[float] = []
        raw_n = builder.normals
        for k in range(0, len(raw_n), 3):
            nx, ny, nz = raw_n[k], raw_n[k + 1], raw_n[k + 2]
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln < 1e-12:
                unit_normals.extend((0.0, 1.0, 0.0))
            else:
                unit_normals.extend((nx / ln, ny / ln, nz / ln))
        nrm_bytes = struct.pack(f"<{len(unit_normals)}f", *unit_normals)
        self._align4()
        nrm_off = len(self.bin_buf)
        self.bin_buf.extend(nrm_bytes)
        nrm_bv = len(self.buffer_views)
        self.buffer_views.append(
            {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes), "target": 34962}
        )
        nrm_acc = len(self.accessors)
        self.accessors.append(
            {"bufferView": nrm_bv, "componentType": 5126, "count": vcount, "type": "VEC3"}
        )

        # INDICES bufferView & accessor
        self._align4()
        idx_off = len(self.bin_buf)
        if vcount <= 65535:
            self.bin_buf.extend(struct.pack(f"<{icount}H", *builder.indices))
            idx_len = icount * 2
            comp_type = 5123  # UNSIGNED_SHORT
        else:
            self.bin_buf.extend(struct.pack(f"<{icount}I", *builder.indices))
            idx_len = icount * 4
            comp_type = 5125  # UNSIGNED_INT
        idx_bv = len(self.buffer_views)
        self.buffer_views.append(
            {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963}
        )
        idx_acc = len(self.accessors)
        self.accessors.append(
            {"bufferView": idx_bv, "componentType": comp_type, "count": icount, "type": "SCALAR"}
        )

        attrs: dict[str, int] = {"POSITION": pos_acc, "NORMAL": nrm_acc}
        if mat.base_color_texture is not None and len(builder.uvs) == vcount * 2:
            uv_bytes = struct.pack(f"<{len(builder.uvs)}f", *builder.uvs)
            self._align4()
            uv_off = len(self.bin_buf)
            self.bin_buf.extend(uv_bytes)
            uv_bv = len(self.buffer_views)
            self.buffer_views.append(
                {"buffer": 0, "byteOffset": uv_off, "byteLength": len(uv_bytes), "target": 34962}
            )
            uv_acc = len(self.accessors)
            self.accessors.append(
                {"bufferView": uv_bv, "componentType": 5126, "count": vcount, "type": "VEC2"}
            )
            attrs["TEXCOORD_0"] = uv_acc

        return {
            "attributes": attrs,
            "indices": idx_acc,
            "material": self.get_material(mat),
        }

    def add_mesh(self, name: str, primitives: list[tuple[PbrMaterial, TriMeshBuilder]]) -> int | None:
        prims = [self._append_primitive(mat, b) for mat, b in primitives if not b.empty]
        if not prims:
            return None
        midx = len(self.meshes)
        self.meshes.append({"name": name, "primitives": prims})
        return midx

    def add_node(
        self,
        name: str,
        *,
        mesh: int | None = None,
        children: list[int] | None = None,
        translation: tuple[float, float, float] | None = None,
        rotation: tuple[float, float, float, float] | None = None,
        extras: dict[str, Any] | None = None,
        root: bool = False,
    ) -> int:
        node: dict[str, Any] = {"name": name}
        if mesh is not None:
            node["mesh"] = mesh
        if children:
            node["children"] = list(children)
        if translation is not None:
            # Convert mm translation into Khronos glTF 2.0 standard meters (1 unit = 1 m)
            node["translation"] = [0.0 if abs(v) < 1e-12 else (v * MM_TO_M) for v in translation]
        if rotation is not None:
            qln = math.sqrt(sum(c * c for c in rotation)) or 1.0
            node["rotation"] = [0.0 if abs(c) < 1e-12 else (c / qln) for c in rotation]
        if extras:
            node["extras"] = extras
        nidx = len(self.nodes)
        self.nodes.append(node)
        if root:
            self.root_nodes.append(nidx)
        return nidx

    def to_glb_bytes(self, scene_extras: dict[str, Any] | None = None) -> bytes:
        self._align4()
        scene_obj: dict[str, Any] = {"name": "Scene", "nodes": self.root_nodes}
        if scene_extras:
            scene_obj["extras"] = scene_extras
        gltf: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": self.generator},
            "scene": 0,
            "scenes": [scene_obj],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": len(self.bin_buf)}],
        }
        if self.textures:
            gltf["images"] = self.images
            gltf["samplers"] = self.samplers
            gltf["textures"] = self.textures
        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        j_pad = (4 - (len(json_bytes) % 4)) % 4
        if j_pad:
            json_bytes += b" " * j_pad

        bin_bytes = bytes(self.bin_buf)
        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

        out = bytearray()
        out.extend(struct.pack("<III", 0x46546C67, 2, total_len))
        out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        out.extend(json_bytes)
        out.extend(struct.pack("<II", len(bin_bytes), 0x004E4942))
        out.extend(bin_bytes)
        return bytes(out)


# ---------------------------------------------------------------------------
# KiCad .kicad_pcb -> GlbDocument Assembly Builder
# ---------------------------------------------------------------------------
@dataclass
class PcbAssemblyNodes:
    width_mm: float
    height_mm: float
    group_node: int
    layer_nodes: dict[str, int] = field(default_factory=dict)
    component_count: int = 0
    dnp_count: int = 0


def add_kicad_pcb_to_glb(
    doc: GlbDocument,
    pcb_path: Path,
    board_tag: str,
    wrl_cache: dict[str, int | None],
    *,
    wrap_group_name: str | None = None,
    group_translation: tuple[float, float, float] | None = None,
    group_rotation: tuple[float, float, float, float] | None = None,
    group_extras: dict[str, Any] | None = None,
) -> PcbAssemblyNodes:
    """Parse a KiCad .kicad_pcb and emit layered PCB meshes + instanced 3D components."""
    tree = parse_sexp(pcb_path.read_text(encoding="utf-8"))

    # 1. Board bounding box from Edge.Cuts
    edge_xs: list[float] = []
    edge_ys: list[float] = []
    for item in tree[1:]:
        if not isinstance(item, list) or not item:
            continue
        if item[0] in ("gr_rect", "gr_line"):
            lay = _find_child(item, "layer")
            if lay and len(lay) > 1 and lay[1] == "Edge.Cuts":
                st = _find_child(item, "start")
                en = _find_child(item, "end")
                if st and en:
                    edge_xs.extend((float(st[1]), float(en[1])))
                    edge_ys.extend((float(st[2]), float(en[2])))

    x_min = min(edge_xs) if edge_xs else 0.0
    y_min = min(edge_ys) if edge_ys else 0.0
    width_mm = (max(edge_xs) - x_min) if edge_xs else 100.0
    height_mm = (max(edge_ys) - y_min) if edge_ys else 100.0
    cx = x_min + 0.5 * width_mm
    cy = y_min + 0.5 * height_mm

    # Per-layer mesh builders
    sub_face = TriMeshBuilder()
    sub_wall = TriMeshBuilder()
    sub_win = TriMeshBuilder()
    sub_cavity = TriMeshBuilder()

    f_cu = TriMeshBuilder()
    f_gold = TriMeshBuilder()
    in1_zone = TriMeshBuilder()
    in1_trace = TriMeshBuilder()
    in2_trace = TriMeshBuilder()
    b_cu = TriMeshBuilder()
    b_gold = TriMeshBuilder()
    drill_dark = TriMeshBuilder()
    silk = TriMeshBuilder()
    silk_dark = TriMeshBuilder()

    large_holes: list[tuple[float, float, float, float | None]] = []
    comp_nodes: list[int] = []
    dnp_nodes: list[int] = []
    extra_group_children: list[int] = []

    # Pre-scan footprints for large bare F.Mask wirebonding cavities (e.g. wafer.space 1x1 COB U102)
    fmask_cavity_xz: tuple[float, float, float, float] | None = None
    for item in tree[1:]:
        if not isinstance(item, list) or not item or item[0] != "footprint":
            continue
        at = _find_child(item, "at")
        if not at:
            continue
        fx, fy = float(at[1]), float(at[2])
        frot = float(at[3]) if len(at) > 3 else 0.0
        fct, fst = math.cos(math.radians(frot)), math.sin(math.radians(frot))
        for fpoly in _find_children(item, "fp_poly"):
            flay = _find_child(fpoly, "layer")
            if not (flay and len(flay) > 1 and flay[1] == "F.Mask"):
                continue
            pts_node = _find_child(fpoly, "pts")
            if not pts_node:
                continue
            wpts = [
                ((fx + float(xy[1]) * fct + float(xy[2]) * fst) - cx, (fy - float(xy[1]) * fst + float(xy[2]) * fct) - cy)
                for xy in pts_node[1:]
                if isinstance(xy, list) and xy and xy[0] == "xy"
            ]
            if len(wpts) >= 3:
                xs_c = [p[0] for p in wpts]
                zs_c = [p[1] for p in wpts]
                if (max(xs_c) - min(xs_c)) > 4.0 and (max(zs_c) - min(zs_c)) > 4.0:
                    fmask_cavity_xz = (min(xs_c), min(zs_c), max(xs_c), max(zs_c))
                    sub_cavity.add_flat_rect_xz(min(xs_c), min(zs_c), max(xs_c), max(zs_c), Y_TOP_FACE + 0.004, up=True)

    zone_dy = 0.065 if max(width_mm, height_mm) <= 25.0 else 0.28

    def add_pad_shape(
        builder: TriMeshBuilder,
        px: float,
        pz: float,
        sx: float,
        sz: float,
        rot_deg: float,
        shape: str,
        y_plane: float,
        up: bool,
    ) -> None:
        if shape == "circle":
            builder.add_flat_disk_xz(px, pz, 0.5 * max(sx, sz), y_plane, up=up, segs=14)
            return
        th = math.radians(rot_deg)
        ct, st = math.cos(th), math.sin(th)
        hx, hz = 0.5 * sx, 0.5 * sz
        corners_local = [(-hx, -hz), (-hx, hz), (hx, hz), (hx, -hz)]
        pts3 = [
            (px + (lx * ct + lz * st), y_plane, pz + (-lx * st + lz * ct))
            for lx, lz in corners_local
        ]
        if up:
            builder.add_quad(pts3[0], pts3[1], pts3[2], pts3[3], (0.0, 1.0, 0.0))
        else:
            builder.add_quad(pts3[0], pts3[3], pts3[2], pts3[1], (0.0, -1.0, 0.0))

    # 2. Traverse top-level PCB items
    for item in tree[1:]:
        if not isinstance(item, list) or not item:
            continue
        tag = item[0]

        if tag == "segment":
            st = _find_child(item, "start")
            en = _find_child(item, "end")
            wd = _find_child(item, "width")
            lay = _find_child(item, "layer")
            if not (st and en and wd and lay):
                continue
            x0, z0 = float(st[1]) - cx, float(st[2]) - cy
            x1, z1 = float(en[1]) - cx, float(en[2]) - cy
            w = float(wd[1])
            lname = lay[1]
            if lname == "F.Cu":
                if fmask_cavity_xz is not None:
                    mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                    if fmask_cavity_xz[0] <= mx <= fmask_cavity_xz[2] and fmask_cavity_xz[1] <= mz <= fmask_cavity_xz[3]:
                        f_gold.add_stroke_xz(x0, z0, x1, z1, w, Y_F_ENIG, up=True)
                    else:
                        f_cu.add_stroke_xz(x0, z0, x1, z1, w, Y_F_CU, up=True)
                else:
                    f_cu.add_stroke_xz(x0, z0, x1, z1, w, Y_F_CU, up=True)
            elif lname == "B.Cu":
                b_cu.add_stroke_xz(x0, z0, x1, z1, w, Y_B_CU, up=False)
            elif lname == "In1.Cu":
                in1_trace.add_stroke_xz(x0, z0, x1, z1, w, Y_IN1_TRACE, up=True)
                in1_trace.add_stroke_xz(x0, z0, x1, z1, w, Y_IN1_TRACE - 0.004, up=False)
            elif lname == "In2.Cu":
                in2_trace.add_stroke_xz(x0, z0, x1, z1, w, Y_IN2_TRACE, up=True)
                in2_trace.add_stroke_xz(x0, z0, x1, z1, w, Y_IN2_TRACE - 0.004, up=False)

        elif tag == "via":
            at = _find_child(item, "at")
            sz = _find_child(item, "size")
            dr = _find_child(item, "drill")
            if not (at and sz):
                continue
            vx, vz = float(at[1]) - cx, float(at[2]) - cy
            ro = 0.5 * float(sz[1])
            ri = 0.5 * float(dr[1]) if dr and len(dr) > 1 else 0.45 * ro
            f_gold.add_flat_annulus_xz(vx, vz, ri, ro, Y_F_PAD, up=True, segs=12)
            b_gold.add_flat_annulus_xz(vx, vz, ri, ro, Y_B_PAD, up=False, segs=12)
            if ri > 0.05:
                drill_dark.add_flat_disk_xz(vx, vz, ri, Y_F_PAD - 0.003, up=True, segs=10)
                drill_dark.add_flat_disk_xz(vx, vz, ri, Y_B_PAD + 0.003, up=False, segs=10)

        elif tag == "zone":
            if _find_child(item, "keepout") is not None:
                continue
            lay = _find_child(item, "layer")
            default_zone_layer = lay[1] if lay and len(lay) > 1 else ""
            for fp_poly in _find_children(item, "filled_polygon"):
                fp_lay = _find_child(fp_poly, "layer")
                zone_layer = fp_lay[1] if fp_lay and len(fp_lay) > 1 else default_zone_layer
                pts_node = _find_child(fp_poly, "pts")
                if not pts_node:
                    continue
                pts_xy = [
                    (float(xy[1]), float(xy[2]))
                    for xy in pts_node[1:]
                    if isinstance(xy, list) and xy and xy[0] == "xy"
                ]
                if zone_layer == "In1.Cu":
                    rasterize_filled_polygon_xz(pts_xy, cx, cy, Y_IN1_ZONE, in1_zone, dy=zone_dy)
                elif zone_layer == "In2.Cu" and max(width_mm, height_mm) <= 25.0:
                    rasterize_filled_polygon_xz(pts_xy, cx, cy, Y_IN2_TRACE, in2_trace, dy=zone_dy)
                elif zone_layer == "F.Cu" and max(width_mm, height_mm) <= 25.0:
                    rasterize_filled_polygon_xz(
                        pts_xy,
                        cx,
                        cy,
                        Y_F_CU,
                        f_cu,
                        dy=zone_dy,
                        gold_cavity_xz=fmask_cavity_xz,
                        gold_mesh=f_gold,
                        y_gold=Y_F_ENIG,
                        single_face_up=True,
                    )
                elif zone_layer == "B.Cu" and max(width_mm, height_mm) <= 25.0:
                    rasterize_filled_polygon_xz(
                        pts_xy, cx, cy, Y_B_CU, b_cu, dy=zone_dy, single_face_up=False
                    )

        elif tag == "gr_poly":
            lay = _find_child(item, "layer")
            pts_node = _find_child(item, "pts")
            fill = _find_child(item, "fill")
            if not (lay and len(lay) > 1 and pts_node):
                continue
            lname = lay[1]
            if lname not in ("F.SilkS", "B.SilkS"):
                continue
            pts_xy = [
                (float(xy[1]), float(xy[2]))
                for xy in pts_node[1:]
                if isinstance(xy, list) and xy and xy[0] == "xy"
            ]
            is_filled = fill is None or (len(fill) > 1 and fill[1] in ("solid", "yes"))
            yp = Y_F_SILK if lname == "F.SilkS" else Y_B_SILK
            up = lname == "F.SilkS"
            if is_filled:
                rasterize_filled_polygon_xz(pts_xy, cx, cy, yp, silk, dy=0.05, single_face_up=up)
            else:
                for p_a, p_b in zip(pts_xy, pts_xy[1:] + pts_xy[:1]):
                    silk.add_stroke_xz(p_a[0] - cx, p_a[1] - cy, p_b[0] - cx, p_b[1] - cy, 0.10, yp, up=up)

        elif tag == "gr_line":
            st = _find_child(item, "start")
            en = _find_child(item, "end")
            lay = _find_child(item, "layer")
            stroke = _find_child(item, "stroke")
            wd = _find_child(stroke, "width") if stroke else _find_child(item, "width")
            if not (st and en and lay):
                continue
            x0, z0 = float(st[1]) - cx, float(st[2]) - cy
            x1, z1 = float(en[1]) - cx, float(en[2]) - cy
            w = float(wd[1]) if wd and len(wd) > 1 else 0.15
            lname = lay[1]
            if lname == "F.SilkS":
                silk.add_stroke_xz(x0, z0, x1, z1, w, Y_F_SILK, up=True)
            elif lname == "B.SilkS":
                silk.add_stroke_xz(x0, z0, x1, z1, w, Y_B_SILK, up=False)
            elif lname == "F.Mask":
                f_gold.add_stroke_xz(x0, z0, x1, z1, w, Y_F_ENIG, up=True)
            elif lname == "B.Mask":
                b_gold.add_stroke_xz(x0, z0, x1, z1, w, Y_B_ENIG, up=False)

        elif tag == "gr_rect":
            st = _find_child(item, "start")
            en = _find_child(item, "end")
            lay = _find_child(item, "layer")
            fill = _find_child(item, "fill")
            stroke = _find_child(item, "stroke")
            wd = _find_child(stroke, "width") if stroke else _find_child(item, "width")
            if not (st and en and lay):
                continue
            lname = lay[1]
            if lname == "Edge.Cuts":
                continue
            x0, z0 = float(st[1]) - cx, float(st[2]) - cy
            x1, z1 = float(en[1]) - cx, float(en[2]) - cy
            w = float(wd[1]) if wd and len(wd) > 1 else 0.15
            is_filled = fill is not None and len(fill) > 1 and fill[1] in ("solid", "yes")
            if lname in ("F.SilkS", "B.SilkS"):
                yp = Y_F_SILK if lname == "F.SilkS" else Y_B_SILK
                up = lname == "F.SilkS"
                silk.add_stroke_xz(x0, z0, x1, z0, w, yp, up=up)
                silk.add_stroke_xz(x1, z0, x1, z1, w, yp, up=up)
                silk.add_stroke_xz(x1, z1, x0, z1, w, yp, up=up)
                silk.add_stroke_xz(x0, z1, x0, z0, w, yp, up=up)
            elif lname in ("F.Mask", "B.Mask"):
                is_top = lname == "F.Mask"
                yp = Y_F_ENIG if is_top else Y_B_ENIG
                target = f_gold if is_top else b_gold
                if is_filled:
                    # Small translucent FR-4 LED glow window (e.g. cal_cob D1 1x1 mm B.Mask aperture)
                    if abs(x1 - x0) <= 2.5 and abs(z1 - z0) <= 2.5 and not is_top:
                        sub_win.add_flat_rect_xz(x0, z0, x1, z1, yp, up=False)
                    else:
                        target.add_flat_rect_xz(x0, z0, x1, z1, yp, up=is_top)
                else:
                    target.add_stroke_xz(x0, z0, x1, z0, w, yp, up=is_top)
                    target.add_stroke_xz(x1, z0, x1, z1, w, yp, up=is_top)
                    target.add_stroke_xz(x1, z1, x0, z1, w, yp, up=is_top)
                    target.add_stroke_xz(x0, z1, x0, z0, w, yp, up=is_top)

        elif tag == "gr_circle":
            ce = _find_child(item, "center")
            en = _find_child(item, "end")
            lay = _find_child(item, "layer")
            if not (ce and en and lay):
                continue
            lname = lay[1]
            if lname not in ("F.SilkS", "B.SilkS"):
                continue
            ccx, ccz = float(ce[1]) - cx, float(ce[2]) - cy
            rr = math.hypot(float(en[1]) - float(ce[1]), float(en[2]) - float(ce[2]))
            yp = Y_F_SILK if lname == "F.SilkS" else Y_B_SILK
            up = lname == "F.SilkS"
            silk.add_flat_annulus_xz(ccx, ccz, max(0.02, rr - 0.08), rr + 0.08, yp, up=up, segs=24)

        elif tag == "gr_text":
            if len(item) < 2:
                continue
            txt = str(item[1])
            at = _find_child(item, "at")
            lay = _find_child(item, "layer")
            eff = _find_child(item, "effects")
            if not (at and lay):
                continue
            lname = lay[1]
            if lname not in ("F.SilkS", "B.SilkS"):
                continue
            tx, tz = float(at[1]) - cx, float(at[2]) - cy
            trot = float(at[3]) if len(at) > 3 else 0.0
            ch_h, ch_w, st_w = 0.9, 0.72, 0.14
            mirror = lname == "B.SilkS"
            if eff:
                fnt = _find_child(eff, "font")
                if fnt:
                    sz = _find_child(fnt, "size")
                    thk = _find_child(fnt, "thickness")
                    if sz and len(sz) > 2:
                        ch_h = float(sz[1])
                        ch_w = float(sz[2]) * 0.78
                    if thk and len(thk) > 1:
                        st_w = float(thk[1])
                just = _find_child(eff, "justify")
                if just and "mirror" in just[1:]:
                    mirror = True
            if board_tag == "silicon_cob" and lname == "B.SilkS" and "wafer.space" in txt.lower():
                # Upgrade Run 2 upstream silkscreen legend to Run 3 and include right-side padring legend
                silk.add_text_xz("WAFER.SPACE", -3.95, 0.0, 270.0, 0.92, 0.72, 0.14, Y_B_SILK, up=False, mirror_x=True)
                silk.add_text_xz("GF180MCU RUN 3", -2.65, 0.0, 270.0, 0.92, 0.72, 0.14, Y_B_SILK, up=False, mirror_x=True)
                silk.add_text_xz("70 PIN MEZZANINE", 2.45, 0.0, 270.0, 0.78, 0.60, 0.12, Y_B_SILK, up=False, mirror_x=True)
                silk.add_text_xz("74 PIN PADRING", 3.60, 0.0, 270.0, 0.78, 0.60, 0.12, Y_B_SILK, up=False, mirror_x=True)
                silk.add_text_xz("VERSION: 1X1", 4.75, 0.0, 270.0, 0.78, 0.60, 0.12, Y_B_SILK, up=False, mirror_x=True)
                continue
            silk.add_text_xz(
                txt,
                tx,
                tz,
                trot,
                ch_h,
                ch_w,
                st_w,
                Y_F_SILK if lname == "F.SilkS" else Y_B_SILK,
                up=(lname == "F.SilkS"),
                mirror_x=mirror,
            )

        elif tag == "footprint":
            fp_lib = str(item[1]) if len(item) > 1 else ""
            fp_short = fp_lib.split(":")[-1]
            lay = _find_child(item, "layer")
            side = lay[1] if lay and len(lay) > 1 else "F.Cu"
            at = _find_child(item, "at")
            if not at:
                continue
            fx, fy = float(at[1]), float(at[2])
            frot = float(at[3]) if len(at) > 3 else 0.0
            fth = math.radians(frot)
            fct, fst = math.cos(fth), math.sin(fth)

            attr = _find_child(item, "attr")
            is_dnp = bool(attr and "dnp" in attr[1:])

            props: dict[str, str] = {}
            ref_prop_node: list[Any] | None = None
            for pnode in _find_children(item, "property"):
                if len(pnode) >= 3:
                    pname = str(pnode[1])
                    props[pname] = str(pnode[2])
                    if pname == "Reference":
                        ref_prop_node = pnode

            ref = props.get("Reference", "")
            val = props.get("Value", "")
            lcsc = props.get("LCSC", "")
            desc = props.get("Description", "")

            # Render visible Reference silkscreen label
            if ref and ref_prop_node is not None and _find_child(ref_prop_node, "hide") is None:
                rlay = _find_child(ref_prop_node, "layer")
                rlname = rlay[1] if rlay and len(rlay) > 1 else ""
                rat = _find_child(ref_prop_node, "at")
                reff = _find_child(ref_prop_node, "effects")
                hidden_in_eff = reff is not None and ("hide" in reff or _find_child(reff, "hide") is not None)
                if rlname in ("F.SilkS", "B.SilkS") and rat and not hidden_in_eff:
                    rdx, rdy = float(rat[1]), float(rat[2])
                    rrot = float(rat[3]) if len(rat) > 3 else frot
                    rx = (fx + rdx * fct + rdy * fst) - cx
                    rz = (fy - rdx * fst + rdy * fct) - cy
                    ch_h, ch_w, st_w = 0.80, 0.62, 0.13
                    if reff:
                        fnt = _find_child(reff, "font")
                        if fnt:
                            sz = _find_child(fnt, "size")
                            thk = _find_child(fnt, "thickness")
                            if sz and len(sz) > 2:
                                ch_h = float(sz[1])
                                ch_w = float(sz[2]) * 0.78
                            if thk and len(thk) > 1:
                                st_w = float(thk[1])
                    silk.add_text_xz(
                        ref,
                        rx,
                        rz,
                        rrot,
                        ch_h,
                        ch_w,
                        st_w,
                        Y_F_SILK if rlname == "F.SilkS" else Y_B_SILK,
                        up=(rlname == "F.SilkS"),
                        mirror_x=(rlname == "B.SilkS"),
                    )

            # Footprint silkscreen lines / circles / rects
            for fl in _find_children(item, "fp_line"):
                flay = _find_child(fl, "layer")
                lname = flay[1] if flay and len(flay) > 1 else ""
                if lname not in ("F.SilkS", "B.SilkS"):
                    continue
                st = _find_child(fl, "start")
                en = _find_child(fl, "end")
                stroke = _find_child(fl, "stroke")
                wd = _find_child(stroke, "width") if stroke else _find_child(fl, "width")
                if not (st and en):
                    continue
                dx0, dy0 = float(st[1]), float(st[2])
                dx1, dy1 = float(en[1]), float(en[2])
                wx0 = (fx + dx0 * fct + dy0 * fst) - cx
                wz0 = (fy - dx0 * fst + dy0 * fct) - cy
                wx1 = (fx + dx1 * fct + dy1 * fst) - cx
                wz1 = (fy - dx1 * fst + dy1 * fct) - cy
                w = float(wd[1]) if wd and len(wd) > 1 else 0.12
                silk.add_stroke_xz(
                    wx0,
                    wz0,
                    wx1,
                    wz1,
                    w,
                    Y_F_SILK if lname == "F.SilkS" else Y_B_SILK,
                    up=(lname == "F.SilkS"),
                )

            # Footprint silkscreen / bare-copper polygons & circles (e.g. wafer.space rocket logo, pin-1 dot & wirebond crosses)
            for fc in _find_children(item, "fp_circle"):
                flay = _find_child(fc, "layer")
                lname = flay[1] if flay and len(flay) > 1 else ""
                ce = _find_child(fc, "center")
                en = _find_child(fc, "end")
                fill = _find_child(fc, "fill")
                if not (ce and en):
                    continue
                ccx = (fx + float(ce[1]) * fct + float(ce[2]) * fst) - cx
                ccz = (fy - float(ce[1]) * fst + float(ce[2]) * fct) - cy
                rr = math.hypot(float(en[1]) - float(ce[1]), float(en[2]) - float(ce[2]))
                is_filled = fill is not None and len(fill) > 1 and fill[1] in ("solid", "yes")
                if lname == "F.Cu" and is_filled:
                    f_gold.add_flat_disk_xz(ccx, ccz, rr, Y_F_PAD, up=True, segs=18)
                elif lname in ("F.SilkS", "B.SilkS"):
                    yp = Y_F_SILK if lname == "F.SilkS" else Y_B_SILK
                    if is_filled:
                        silk.add_flat_disk_xz(ccx, ccz, rr, yp, up=(lname == "F.SilkS"), segs=18)
                    else:
                        silk.add_flat_annulus_xz(ccx, ccz, max(0.02, rr - 0.06), rr + 0.06, yp, up=(lname == "F.SilkS"), segs=20)

            for fpoly in _find_children(item, "fp_poly"):
                flay = _find_child(fpoly, "layer")
                lname = flay[1] if flay and len(flay) > 1 else ""
                if lname not in ("F.Cu", "F.SilkS", "B.SilkS"):
                    continue
                pts_node = _find_child(fpoly, "pts")
                if not pts_node:
                    continue
                pts_board = [
                    (fx + float(xy[1]) * fct + float(xy[2]) * fst, fy - float(xy[1]) * fst + float(xy[2]) * fct)
                    for xy in pts_node[1:]
                    if isinstance(xy, list) and xy and xy[0] == "xy"
                ]
                if lname == "F.Cu":
                    rasterize_filled_polygon_xz(pts_board, cx, cy, Y_F_PAD, f_gold, dy=0.035, single_face_up=True)
                else:
                    yp = Y_F_SILK if lname == "F.SilkS" else Y_B_SILK
                    rasterize_filled_polygon_xz(
                        pts_board, cx, cy, yp, silk, dy=0.035, single_face_up=(lname == "F.SilkS")
                    )

            # Pads (ENIG gold pads + large mounting hole bores)
            for pad in _find_children(item, "pad"):
                if len(pad) < 4:
                    continue
                ptype = str(pad[2])
                pshape = str(pad[3])
                pat = _find_child(pad, "at")
                psz = _find_child(pad, "size")
                players = _find_child(pad, "layers")
                pdrill = _find_child(pad, "drill")
                if not (pat and psz):
                    continue
                pdx, pdy = float(pat[1]), float(pat[2])
                prot = float(pat[3]) if len(pat) > 3 else frot
                px_board = fx + pdx * fct + pdy * fst
                py_board = fy - pdx * fst + pdy * fct
                px, pz = px_board - cx, py_board - cy
                sx, sz = float(psz[1]), float(psz[2])
                drill_d = 0.0
                if pdrill and len(pdrill) > 1:
                    try:
                        drill_d = float(pdrill[1])
                    except ValueError:
                        if len(pdrill) > 2:
                            drill_d = float(pdrill[2])

                if drill_d >= 2.2:
                    large_holes.append((px_board - x_min, py_board - y_min, 0.5 * drill_d, None))

                lay_set = set(players[1:]) if players else set()
                has_top = "F.Cu" in lay_set or "*.Cu" in lay_set
                has_bot = "B.Cu" in lay_set or "*.Cu" in lay_set

                if ptype in ("thru_hole", "np_thru_hole") and drill_d > 0.0:
                    ri = 0.5 * drill_d
                    ro = 0.5 * max(sx, sz)
                    if ptype == "thru_hole" and ro > ri + 0.02:
                        f_gold.add_flat_annulus_xz(px, pz, ri, ro, Y_F_PAD, up=True, segs=16)
                        b_gold.add_flat_annulus_xz(px, pz, ri, ro, Y_B_PAD, up=False, segs=16)
                        if drill_d >= 2.2:
                            f_gold.add_cylinder_wall_y(px, pz, ri + 0.01, Y_BOT_FACE, Y_TOP_FACE, inward=True, segs=24)
                    if drill_d < 2.2:
                        drill_dark.add_flat_disk_xz(px, pz, ri, Y_F_PAD + 0.002, up=True, segs=12)
                        drill_dark.add_flat_disk_xz(px, pz, ri, Y_B_PAD - 0.002, up=False, segs=12)
                else:
                    if has_top:
                        add_pad_shape(f_gold, px, pz, sx, sz, prot, pshape, Y_F_PAD, True)
                    if has_bot:
                        add_pad_shape(b_gold, px, pz, sx, sz, prot, pshape, Y_B_PAD, False)

            # 3D VRML model node instancing (with built-in 0201 & 70DP fallbacks for upstream wafer.space COB)
            mod_node = _find_child(item, "model")
            mesh_idx: int | None = None
            if mod_node and len(mod_node) > 1:
                raw_mod = Path(str(mod_node[1])).name
                wrl_file = MODELS_WRL_DIR / raw_mod
                if not wrl_file.is_file() and ("70DP-0.4V-02" in fp_short or "70pin_0-4mm_mezzanine" in raw_mod):
                    wrl_file = MODELS_WRL_DIR / "CONN-SMD_70P-P0.40_HCTL_HC-PBB40C-70DP-0.4V-02.wrl"
                    raw_mod = wrl_file.name
                if wrl_file.is_file():
                    if raw_mod not in wrl_cache:
                        prims = parse_wrl_primitives(wrl_file)
                        wrl_cache[raw_mod] = doc.add_mesh(f"pkg_{wrl_file.stem}", prims)
                    mesh_idx = wrl_cache[raw_mod]
                elif "C_0201_0603Metric" in fp_short or "C_0201_0603Metric" in raw_mod:
                    cache_key = "__proc_C_0201_0603Metric__"
                    if cache_key not in wrl_cache:
                        b_cer = TriMeshBuilder()
                        b_tin = TriMeshBuilder()
                        b_cer.add_box(-0.18, 0.0, -0.15, 0.18, 0.30, 0.15)
                        b_tin.add_box(-0.30, 0.0, -0.155, -0.17, 0.305, 0.155)
                        b_tin.add_box(0.17, 0.0, -0.155, 0.30, 0.305, 0.155)
                        wrl_cache[cache_key] = doc.add_mesh(
                            "pkg_C_0201_0603Metric", [(MAT_CAP_CERAMIC, b_cer), (MAT_CAP_TIN, b_tin)]
                        )
                    mesh_idx = wrl_cache[cache_key]
                    if not desc:
                        desc = "1 uF 0201 X5R decoupling capacitor on wafer.space 1x1 COB supply pad (B.Cu)"

            if board_tag == "silicon_cob" and ref == "U101":
                lcsc = lcsc or "C19089236"
                val = "HC-PBB40C-70DP-0.4V-02"
                desc = "70-pin 0.40 mm pitch wafer.space COB mezzanine plug on B.Cu (mates right-side-up onto motherboard 4.0 mm J1 C19089322)"

            if mesh_idx is not None:
                half = 0.5 * fth
                if side == "B.Cu":
                    # Ry(fth) * Rx(180 deg)
                    quat = (math.cos(half), 0.0, -math.sin(half), 0.0)
                    ty = Y_BOT_FACE
                else:
                    quat = (0.0, math.sin(half), 0.0, math.cos(half))
                    ty = Y_TOP_FACE
                c_idx = doc.add_node(
                    f"comp_{ref or len(comp_nodes)}",
                    mesh=mesh_idx,
                    translation=(fx - cx, ty, fy - cy),
                    rotation=quat,
                    extras={
                        "kind": "component",
                        "board": board_tag,
                        "ref": ref,
                        "value": val,
                        "pkg": fp_short,
                        "lcsc": lcsc,
                        "side": side,
                        "x": round(fx - x_min, 2) if board_tag == "silicon_cob" else round(fx, 2),
                        "y": round(fy - y_min, 2) if board_tag == "silicon_cob" else round(fy, 2),
                        "rot": round(frot, 1),
                        "dnp": is_dnp,
                        "desc": desc,
                    },
                )
                if is_dnp:
                    dnp_nodes.append(c_idx)
                else:
                    comp_nodes.append(c_idx)

    prefix = f"{board_tag}_" if wrap_group_name else ""
    layer_nodes: dict[str, int] = {}

    if board_tag == "silicon_cob":
        # Serialization laser mark centered inside the [164.95..174.95] x [86.96..88.96] front white silkscreen block
        silk_dark.add_text_xz("RUN 3 - A.5", 1.81, 6.48, 0.0, 0.62, 0.38, 0.085, Y_F_SILK + 0.004, up=True)
        die_nodes, die_comps, glob_node = _build_silicon_die_wirebonds_and_globtop(
            doc,
            tree,
            cx,
            cy,
            prefix=prefix,
            root_layers=(wrap_group_name is None),
            include_wirebonds_in_search=(wrap_group_name is None),
        )
        comp_nodes.extend(die_comps)
        layer_nodes.update(die_nodes)
        if glob_node is not None:
            extra_group_children.append(glob_node)

    # 3. Build perforated 1.60 mm FR-4 substrate
    build_perforated_slab(width_mm, height_mm, Y_BOT_FACE, Y_TOP_FACE, large_holes, sub_face, sub_wall)

    # 4. Assemble named glTF layer nodes
    def emit_layer(key: str, prims: list[tuple[PbrMaterial, TriMeshBuilder]]) -> None:
        midx = doc.add_mesh(f"{prefix}{key}_mesh", prims)
        if midx is not None:
            nidx = doc.add_node(
                f"{prefix}{key}" if wrap_group_name else key,
                mesh=midx,
                extras={"layerRole": key, "board": board_tag},
                root=(wrap_group_name is None),
            )
            layer_nodes[key] = nidx

    emit_layer(
        "layer_substrate",
        [(MAT_FR4_MASK, sub_face), (MAT_FR4_EDGE, sub_wall), (MAT_FR4_WINDOW, sub_win), (MAT_FR4_CAVITY, sub_cavity)],
    )
    emit_layer("layer_f_cu", [(MAT_CU_MASKED, f_cu), (MAT_ENIG_GOLD, f_gold), (MAT_DRILL_DARK, drill_dark)])
    emit_layer("layer_in1_cu", [(MAT_IN1_ZONE, in1_zone), (MAT_IN1_TRACE, in1_trace)])
    emit_layer("layer_in2_cu", [(MAT_IN2_TRACE, in2_trace)])
    emit_layer("layer_b_cu", [(MAT_CU_MASKED, b_cu), (MAT_ENIG_GOLD, b_gold)])
    emit_layer("layer_silk", [(MAT_SILK_WHITE, silk), (MAT_ALU_ETCH, silk_dark)])

    if comp_nodes:
        layer_nodes["layer_components"] = doc.add_node(
            f"{prefix}layer_components" if wrap_group_name else "layer_components",
            children=comp_nodes,
            extras={"layerRole": "layer_components", "board": board_tag},
            root=(wrap_group_name is None),
        )
    if dnp_nodes:
        layer_nodes["layer_dnp"] = doc.add_node(
            f"{prefix}layer_dnp" if wrap_group_name else "layer_dnp",
            children=dnp_nodes,
            extras={"layerRole": "layer_dnp", "board": board_tag, "defaultHidden": True},
            root=(wrap_group_name is None),
        )

    if wrap_group_name:
        g_idx = doc.add_node(
            wrap_group_name,
            children=list(layer_nodes.values()) + extra_group_children,
            translation=group_translation,
            rotation=group_rotation,
            extras=group_extras,
            root=True,
        )
    else:
        g_idx = -1

    return PcbAssemblyNodes(
        width_mm=width_mm,
        height_mm=height_mm,
        group_node=g_idx,
        layer_nodes=layer_nodes,
        component_count=len(comp_nodes),
        dnp_count=len(dnp_nodes),
    )


# ---------------------------------------------------------------------------
# Run 3 Silicon Die (Release A.5), 74 Gold Wirebonds & Epoxy Glob-Top Builder
# ---------------------------------------------------------------------------
def _load_pinmap_by_bond_pad() -> dict[int, dict[str, str]]:
    if not PINMAP_CSV.is_file():
        return {}
    with PINMAP_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
    return {int(r["bond_pad"]): r for r in rows if r.get("bond_pad", "").strip().isdigit()}


def _build_silicon_die_wirebonds_and_globtop(
    doc: GlbDocument,
    cob_tree: list[Any],
    cx: float,
    cy: float,
    *,
    prefix: str,
    root_layers: bool,
    include_wirebonds_in_search: bool,
) -> tuple[dict[str, int], list[int], int | None]:
    """Build the 3.932 x 5.122 mm Release A.5 silicon die, 74 Ø25 µm gold wirebonds, and glob-top dome."""
    layer_nodes: dict[str, int] = {}
    comp_nodes: list[int] = []

    # 1. Locate U102 (waferspace_default_padring_v0.2)
    u102 = next(
        (
            fp
            for fp in cob_tree[1:]
            if isinstance(fp, list)
            and fp[:1] == ["footprint"]
            and any(isinstance(c, list) and c[:3] == ["property", "Reference", "U102"] for c in fp)
        ),
        None,
    )
    if u102 is None:
        return layer_nodes, comp_nodes, None

    at = _find_child(u102, "at")
    assert at is not None
    fx, fy = float(at[1]), float(at[2])
    frot = float(at[3]) if len(at) > 3 else 0.0
    fct, fst = math.cos(math.radians(frot)), math.sin(math.radians(frot))

    def to_xz(dx: float, dy: float) -> tuple[float, float]:
        return (fx + dx * fct + dy * fst) - cx, (fy - dx * fst + dy * fct) - cy

    # Exact symmetric center of U102's 74 Dwgs.User silicon die bond pads in glTF XZ (mm)
    die_cx, die_cz = 0.025, -0.055
    die_w, die_h = 3.932, 5.122
    dx0, dx1 = die_cx - 0.5 * die_w, die_cx + 0.5 * die_w
    dz0, dz1 = die_cz - 0.5 * die_h, die_cz + 0.5 * die_h

    y_ag_bot, y_ag_top = Y_F_ENIG + 0.002, Y_F_ENIG + 0.030
    y_si_bot, y_si_top = y_ag_top, y_ag_top + 0.300  # 300 µm thinned GF180MCU CMOS die -> +1.147 mm

    ag_mesh = TriMeshBuilder()
    ag_mesh.add_box(dx0 - 0.11, y_ag_bot, dz0 - 0.11, dx1 + 0.11, y_ag_top, dz1 + 0.11, include_bottom=False)

    si_side = TriMeshBuilder()
    si_side.add_quad((dx0, y_si_bot, dz0), (dx0, y_si_top, dz0), (dx1, y_si_top, dz0), (dx1, y_si_bot, dz0), (0.0, 0.0, -1.0))
    si_side.add_quad((dx1, y_si_bot, dz1), (dx1, y_si_top, dz1), (dx0, y_si_top, dz1), (dx0, y_si_bot, dz1), (0.0, 0.0, 1.0))
    si_side.add_quad((dx0, y_si_bot, dz1), (dx0, y_si_top, dz1), (dx0, y_si_top, dz0), (dx0, y_si_bot, dz0), (-1.0, 0.0, 0.0))
    si_side.add_quad((dx1, y_si_bot, dz0), (dx1, y_si_top, dz0), (dx1, y_si_top, dz1), (dx1, y_si_bot, dz1), (1.0, 0.0, 0.0))

    die_prims: list[tuple[PbrMaterial, TriMeshBuilder]] = [(MAT_AG_EPOXY, ag_mesh), (MAT_SI_CRYSTAL, si_side)]
    if A5_DIE_TEXTURE_PNG.is_file():
        tex_idx = doc.add_png_texture("release_a5_silicon_die", A5_DIE_TEXTURE_PNG.read_bytes())
        mat_die_top = PbrMaterial(
            "ReleaseA5SiliconDieTop",
            (1.0, 1.0, 1.0, 1.0),
            metallic=0.16,
            roughness=0.30,
            double_sided=True,
            base_color_texture=tex_idx,
        )
        si_top = TriMeshBuilder()
        si_top.add_textured_top_rect_xz(dx0, dz0, dx1, dz1, y_si_top)
        die_prims.append((mat_die_top, si_top))
    else:
        si_top_plain = TriMeshBuilder()
        si_top_plain.add_flat_rect_xz(dx0, dz0, dx1, dz1, y_si_top, up=True)
        die_prims.append((MAT_SI_CRYSTAL, si_top_plain))

    # Subtle 3D raised Metal5 sealring rim around die perimeter
    seal_rim = TriMeshBuilder()
    sr = 0.026
    for sx0, sz0, sx1, sz1 in (
        (dx0 + sr, dz0 + sr, dx1 - sr, dz0 + sr),
        (dx1 - sr, dz0 + sr, dx1 - sr, dz1 - sr),
        (dx1 - sr, dz1 - sr, dx0 + sr, dz1 - sr),
        (dx0 + sr, dz1 - sr, dx0 + sr, dz0 + sr),
    ):
        seal_rim.add_stroke_xz(sx0, sz0, sx1, sz1, 0.018, y_si_top + 0.002, up=True, round_caps=False)
    die_prims.append((MAT_ENIG_GOLD, seal_rim))

    die_mesh_idx = doc.add_mesh(f"{prefix}silicon_die_a5_mesh", die_prims)
    if die_mesh_idx is not None:
        layer_nodes["layer_die"] = doc.add_node(
            f"{prefix}layer_die" if prefix else "layer_die",
            mesh=die_mesh_idx,
            extras={"layerRole": "layer_die", "board": "silicon_cob"},
            root=root_layers,
        )

    # 2. Clickable 3D inspection volumes for each certified Release A.5 silicon macro
    # GDS (x_um in [0..3932], y_um in [0..5122]) -> glTF (X = dx0 + x_um/1000, Z = dz1 - y_um/1000)
    macro_specs = [
        (
            "DIE_A5",
            "Slot A Release A.5 (534,904 LVS Devices)",
            "GF180MCU_1x1_3932x5122um",
            (0.0, 0.0, 3932.0, 5122.0),
            0.001,
            "Triple-certified Run 3 tapeout die (90.31% core util, 0/0/0/0/0 --cob precheck, 250/250 Foundry LVS circuits, +4.023 ns setup / +0.076 ns hold)",
        ),
        (
            "CRYO_V2",
            "cryo_char_block v2.2 (386 Kelvin DUTs, 6 FET Flavors)",
            "3048 x 1700 µm Hard Macro",
            (442.4, 2980.5, 3490.4, 4680.5),
            0.005,
            "45/45 device tiles: 373 PDK-modeled FET/resistor/MIM/diode DUTs + 13 DRC-legal 3.3V thin-oxide native-VT NMOS DUTs (codes 368–373, 387–393) + code-511 4-wire Kelvin star short",
        ),
        (
            "RF_V2",
            "rf_char_block v2.2 (34 GHz RF Osc Channels)",
            "1400 x 2200 µm Hard Macro",
            (464.8, 482.2, 1864.8, 2682.2),
            0.005,
            "7 Metal5 LC spiral VCOs with switched +ΔC_ref MIM calibration, 15 poly gate-Rg rings, 9 1-mm T-line delay rings, and Option-B MIM AC-coupled TSPC /2../32 dividers",
        ),
        (
            "ANTIFUSE_1K",
            "antifuse_macro 32×32 (1,024 Gate-Oxide OTP Cells)",
            "896 x 1274 µm Hard Macro",
            (2564.8, 482.2, 3460.8, 1756.2),
            0.005,
            "Priority-1 1,024-cell gate-oxide breakdown array across 12 geometry/isolation splits with 7.5 kΩ ppolyf_u_1k_6p0 ballast resistors (CS_N_AF + VPP)",
        ),
        (
            "CHARGE_PUMP",
            "charge_pump_5v_compact (10v0 Dickson HV Pump)",
            "558 x 978 µm Hard Macro",
            (1949.5, 495.2, 2508.0, 1473.3),
            0.005,
            "On-chip 10 V asymmetric Dickson charge pump with Option-B MIM flying capacitors and PUMP_PGOOD window comparator (monitored via PUMP_OUT)",
        ),
        (
            "EFUSE_64B",
            "efuse_otp 8×8 (64-Bit Poly-Silicide OTP)",
            "1131 x 572 µm Macro Pair",
            (2192.4, 2073.7, 3323.6, 2645.4),
            0.005,
            "64-bit poly-silicide electromigration eFuse array & controller fed by an 11.20 µm 81-cut low-IR-drop VPROG strap (CS_N_EF)",
        ),
        (
            "TRNG_90B",
            "trng_entropy_macro (NIST SP 800-90B Stochastic Source)",
            "246 x 196 µm Hard Macro",
            (1953.3, 1850.2, 2199.7, 2046.2),
            0.006,
            "Coprime 11/13-stage current-starved 06v0 ring oscillators inside a 360° p+ guard ring feeding the Lean-4-proven 2-block FIPS 180-4 SHA-256 conditioner (CS_N_AUX 0x70..0x7F)",
        ),
        (
            "CURR_ADC",
            "current_adc_macro (10 fA..1 µA Sub-nA I→f Digitizer)",
            "224 x 196 µm Hard Macro",
            (1953.3, 1599.4, 2177.3, 1795.4),
            0.006,
            "Dual-range R1/R2 current-to-frequency converter digitizing sub-nanoamp currents into 15-bit pulse counts on freq_counter Ch 3",
        ),
        (
            "ART_OWL",
            "gf180_chip_art__owl_166 (+55% SE 2AM Owl)",
            "166 x 122 µm Padring Art",
            (3737.0, 29.0, 3903.0, 151.0),
            0.006,
            "Zero-core-area bevel-safe padring-corner optical artwork in the South-East corner (paired with NW wafer.space rocket & NE 118-tile marker swatch)",
        ),
    ]
    for m_ref, m_val, m_pkg, (gx0, gy0, gx1, gy1), dy_hit, m_desc in macro_specs:
        mx0, mx1 = dx0 + gx0 * 0.001, dx0 + gx1 * 0.001
        mz0, mz1 = dz1 - gy1 * 0.001, dz1 - gy0 * 0.001
        b_hit = TriMeshBuilder()
        b_hit.add_flat_rect_xz(mx0, mz0, mx1, mz1, y_si_top + dy_hit, up=True)
        hit_midx = doc.add_mesh(f"{prefix}macro_{m_ref}_mesh", [(MAT_MACRO_HITBOX, b_hit)])
        if hit_midx is not None:
            comp_nodes.append(
                doc.add_node(
                    f"{prefix}comp_{m_ref}",
                    mesh=hit_midx,
                    extras={
                        "kind": "component",
                        "board": "silicon_cob",
                        "ref": m_ref,
                        "value": m_val,
                        "pkg": m_pkg,
                        "lcsc": "",
                        "side": "Die Top (Metal5)",
                        "x": round(7.00 + 0.5 * (mx0 + mx1), 2),
                        "y": round(8.00 + 0.5 * (mz0 + mz1), 2),
                        "rot": 0.0,
                        "dnp": False,
                        "desc": m_desc,
                    },
                )
            )

    # 3. All 74 Ø25 µm 3D parabolic gold ultrasonic wirebonds (U102 Cmts.User <-> docs/board/pinmap.csv)
    pinmap_by_bp = _load_pinmap_by_bond_pad()
    raw_wires: list[tuple[tuple[int, float], tuple[float, float], tuple[float, float]]] = []
    for ln in _find_children(u102, "fp_line"):
        lay = _find_child(ln, "layer")
        if not (lay and len(lay) > 1 and lay[1] == "Cmts.User"):
            continue
        st = _find_child(ln, "start")
        en = _find_child(ln, "end")
        if not (st and en):
            continue
        p0 = to_xz(float(st[1]), float(st[2]))
        p1 = to_xz(float(en[1]), float(en[2]))
        d0 = max(abs(p0[0] - die_cx) / 2.0, abs(p0[1] - die_cz) / 2.6)
        d1 = max(abs(p1[0] - die_cx) / 2.0, abs(p1[1] - die_cz) / 2.6)
        p_die, p_pcb = (p0, p1) if d0 < d1 else (p1, p0)
        ddx, ddz = p_die[0] - die_cx, p_die[1] - die_cz
        if abs(ddz) / 2.53 > abs(ddx) / 1.925:
            skey = (0, ddx) if ddz > 0 else (2, -ddx)
        else:
            skey = (1, -ddz) if ddx > 0 else (3, ddz)
        raw_wires.append((skey, p_die, p_pcb))

    raw_wires.sort(key=lambda w: w[0])
    wb_children: list[int] = []
    for idx, (_, (x_d, z_d), (x_p, z_p)) in enumerate(raw_wires, start=1):
        wb_b = TriMeshBuilder()
        # Gold ball bond on 60x60 µm aluminum silicon pad
        wb_b.add_cylinder_wall_y(x_d, z_d, 0.036, y_si_top, y_si_top + 0.028, segs=8)
        wb_b.add_flat_disk_xz(x_d, z_d, 0.036, y_si_top + 0.028, up=True, segs=8)

        # JEDEC parabolic gold bond-wire loop (Kink-1 rise over die sealring + smooth descent to PCB ENIG finger)
        span_mm = math.hypot(x_p - x_d, z_p - z_d)
        y_start = y_si_top + 0.024
        y_end = Y_F_PAD + 0.004
        loop_arch = 0.21 + 0.055 * span_mm
        pts_3d: list[tuple[float, float, float]] = []
        n_segs = 9
        for step in range(n_segs + 1):
            u = step / n_segs
            # Slight initial steep rise near die (u^0.72) so wire clears silicon sealring cleanly
            uh = u ** 0.86
            px = x_d + (x_p - x_d) * uh
            pz = z_d + (z_p - z_d) * uh
            base_y = y_start + (y_end - y_start) * u
            arch_y = loop_arch * math.sin(math.pi * (u ** 0.68))
            pts_3d.append((px, base_y + arch_y, pz))
        wb_b.add_tube_3d(pts_3d, radius=0.017, sides=6)

        # Wedge bond foot on PCB ENIG finger / GND down-bond ring
        wb_b.add_flat_disk_xz(x_p, z_p, 0.038, y_end + 0.008, up=True, segs=8)

        wb_midx = doc.add_mesh(f"{prefix}wb_{idx:02d}_mesh", [(MAT_WIREBOND_GOLD, wb_b)])
        if wb_midx is None:
            continue
        pm = pinmap_by_bp.get(idx, {})
        net_name = pm.get("net") or pm.get("cob_net") or "GND"
        die_pad_lbl = pm.get("die_pad", f"pad {idx}")
        b_pin = pm.get("board_mezzanine_pin", "")
        c_pin = pm.get("cob_mezzanine_pin", "")
        owner = pm.get("owner", "frame")
        pin_str = f"COB U101.{c_pin} → Board J1.{b_pin}" if b_pin else "COB GND Down-Bond Ring (shared 6× J1 GND)"
        wb_extras: dict[str, Any] = {
            "kind": "component" if include_wirebonds_in_search else "wirebond",
            "board": "silicon_cob",
            "ref": f"WB{idx:02d}",
            "value": f"{net_name} ({die_pad_lbl})",
            "pkg": f"Au/Al_25um_Wirebond (L={span_mm:.2f} mm)",
            "lcsc": "",
            "side": "Top Wirebond",
            "x": round(7.00 + 0.5 * (x_d + x_p), 2),
            "y": round(8.00 + 0.5 * (z_d + z_p), 2),
            "rot": 0.0,
            "dnp": False,
            "desc": f"Bond pad #{idx} ({die_pad_lbl}, {pm.get('template_type', 'io')}, owner: {owner}) → {pin_str}; note: {pm.get('note', '74-pad COB bond ring')}",
        }
        wb_children.append(doc.add_node(f"{prefix}wb_{idx:02d}", mesh=wb_midx, extras=wb_extras))

    if wb_children:
        layer_nodes["layer_wirebonds"] = doc.add_node(
            f"{prefix}layer_wirebonds" if prefix else "layer_wirebonds",
            children=wb_children,
            extras={"layerRole": "layer_wirebonds", "board": "silicon_cob"},
            root=root_layers,
        )

    # 4. Protective smooth rounded-rectangle meniscus black epoxy Glob-Top dome
    glob_b = TriMeshBuilder()
    gx_half, gz_half = 4.42, 4.82
    y_glob_base = Y_TOP_FACE + 0.010
    y_glob_peak = Y_TOP_FACE + 1.260  # +2.06 mm glTF Y (clears all wirebonds <= +1.55 mm and 4.0 mm J1 stack)
    n_az, n_rad = 36, 10
    rings_g: list[list[int]] = []

    def dome_pt_and_normal(s: float, ang: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        ca, sa = math.cos(ang), math.sin(ang)
        # Rounded-square superellipse (exponent p=4 -> L4 norm) matching rectangular wirebond cavity
        l4 = (abs(ca) ** 4 + abs(sa) ** 4) ** 0.25
        rx = gx_half * ca / l4
        rz = gz_half * sa / l4
        px = die_cx + s * rx
        pz = die_cz + s * rz
        # Smooth flat-topped meniscus profile: plateau over die (s < 0.45), smooth cosine fillet to dam edge
        profile = math.cos(0.5 * math.pi * (s ** 1.65)) ** 0.62 if s < 1.0 else 0.0
        py = y_glob_base + (y_glob_peak - y_glob_base) * profile
        slope = 0.75 * (s ** 1.1)
        nx, ny, nz = ca * slope, 1.0, sa * slope
        nln = math.sqrt(nx * nx + ny * ny + nz * nz)
        return (px, py, pz), (nx / nln, ny / nln, nz / nln)

    c_v = glob_b.add_vertex(die_cx, y_glob_peak, die_cz, 0.0, 1.0, 0.0)
    for r_i in range(1, n_rad + 1):
        s = r_i / n_rad
        ring_idx: list[int] = []
        for a_i in range(n_az):
            ang = 2.0 * math.pi * a_i / n_az
            (px, py, pz), (nx, ny, nz) = dome_pt_and_normal(s, ang)
            ring_idx.append(glob_b.add_vertex(px, py, pz, nx, ny, nz))
        rings_g.append(ring_idx)

    first_ring = rings_g[0]
    for a_i in range(n_az):
        an = (a_i + 1) % n_az
        glob_b.indices.extend((c_v, first_ring[an], first_ring[a_i]))
    for r0, r1 in zip(rings_g, rings_g[1:]):
        for a_i in range(n_az):
            an = (a_i + 1) % n_az
            glob_b.indices.extend((r0[a_i], r0[an], r1[an], r0[a_i], r1[an], r1[a_i]))

    glob_midx = doc.add_mesh(f"{prefix}globtop_dome_mesh", [(MAT_EPOXY_GLOBTOP, glob_b)])
    glob_node: int | None = None
    if glob_midx is not None:
        glob_node = doc.add_node(
            f"{prefix}globtop_dome" if prefix else "globtop_dome",
            mesh=glob_midx,
            extras={"enclosurePart": "shell_globtop", "board": "silicon_cob"},
            root=root_layers,
        )

    return layer_nodes, comp_nodes, glob_node


# ---------------------------------------------------------------------------
# Individual Model Builders (6 .glb Assemblies)
# ---------------------------------------------------------------------------
def build_board_glb() -> bytes:
    doc = GlbDocument()
    add_kicad_pcb_to_glb(doc, BOARD_DIR / "board.kicad_pcb", "board", {})
    return doc.to_glb_bytes({"modelId": "board", "title": "Main Test Motherboard (240 x 180 mm)"})


def build_cal_cob_glb() -> bytes:
    doc = GlbDocument()
    add_kicad_pcb_to_glb(doc, BOARD_DIR / "cal_cob.kicad_pcb", "cal_cob", {})
    return doc.to_glb_bytes({"modelId": "cal_cob", "title": "Single-Sided Calibration & HIL Surrogate (cal_cob)"})


def build_silicon_cob_glb() -> bytes:
    """Predicted Run 3 wafer.space 1x1 COB: Run 2 14x16 mm 70DP PCB + Release A.5 die + 74 wirebonds + glob-top."""
    doc = GlbDocument()
    add_kicad_pcb_to_glb(doc, UPSTREAM_COB_PCB, "silicon_cob", {})
    return doc.to_glb_bytes(
        {"modelId": "silicon_cob", "title": "Predicted Run 3 wafer.space 1x1 Silicon COB (Release A.5 + 74 Wirebonds)"}
    )


def build_mated_glb() -> bytes:
    """Motherboard + switchable upside-down cal_cob surrogate AND right-side-up Run 3 Silicon COB on 4.0 mm J1."""
    doc = GlbDocument()
    wrl_cache: dict[str, int | None] = {}
    add_kicad_pcb_to_glb(
        doc,
        BOARD_DIR / "board.kicad_pcb",
        "board",
        wrl_cache,
        wrap_group_name="board_assembly",
        group_extras={"assemblyRole": "motherboard"},
    )
    # 1. Exact SO(3) upside-down mating transform for 66.0 x 57.0 mm cal_cob:
    # board centered at (120.0, 90.0), board J1 at (116.0, 74.0), board F.Cu at Y = +0.80 mm.
    # cal_cob centered at (33.0, 28.50), cal_cob J1 at (34.50, 50.50) -> local (+1.50, +0.80, +22.00).
    # Rz_gltf(180 deg) quat=[0,0,1,0] maps (X,Y,Z)->(-X,-Y,+Z), sending J1 to (-1.50, -0.80, +22.00).
    # Mated target on board J1 at 4.00 mm stack height is (-4.00, +4.80, -16.00) ->
    # translation = [-2.50, +5.60, -38.00].
    add_kicad_pcb_to_glb(
        doc,
        BOARD_DIR / "cal_cob.kicad_pcb",
        "cal_cob",
        wrl_cache,
        wrap_group_name="mated_cal_cob",
        group_translation=(-2.50, +5.60, -38.00),
        group_rotation=(0.0, 0.0, 1.0, 0.0),
        group_extras={
            "assemblyRole": "mated_surrogate",
            "baseYM": 5.60 * MM_TO_M,
            "matedStackHeightMm": 4.00,
        },
    )
    # 2. Exact SO(3) right-side-up mating transform for 14.0 x 16.0 mm Run 3 Silicon COB (U101 on B.Cu):
    # COB centered at (169.14, 81.46), U101 at (169.13, 81.455, 90 deg) -> local (-0.010, -0.800, -0.005).
    # Ry_gltf(-90 deg / 270 deg) quat=[0, -sqrt(1/2), 0, sqrt(1/2)] maps (X,Y,Z)->(-Z,+Y,+X),
    # sending U101 to (+0.005, -0.800, -0.010) and matching all 70 pins (71 - n <-> board J1 pin n)
    # onto board J1 (-4.000, +4.800, -16.000) via translation = [-4.005, +5.600, -15.990].
    s2 = math.sqrt(0.5)
    add_kicad_pcb_to_glb(
        doc,
        UPSTREAM_COB_PCB,
        "silicon_cob",
        wrl_cache,
        wrap_group_name="mated_silicon_cob",
        group_translation=(-4.005, +5.60, -15.990),
        group_rotation=(0.0, -s2, 0.0, s2),
        group_extras={
            "assemblyRole": "mated_silicon_cob",
            "baseYM": 5.60 * MM_TO_M,
            "matedStackHeightMm": 4.00,
            "defaultHidden": True,
        },
    )
    return doc.to_glb_bytes({"modelId": "mated", "title": "Mated Motherboard + Run 3 Silicon COB / cal_cob Surrogate"})


def build_smu_triax_glb() -> bytes:
    """Keithley 2600B-to-Triax PCB + 4-part explodable PETG & Electrifi Faraday housing."""
    doc = GlbDocument()
    pcb = add_kicad_pcb_to_glb(doc, BOARD_DIR / "smu_triax.kicad_pcb", "smu_triax", {})
    cx, cy = 0.5 * pcb.width_mm, 0.5 * pcb.height_mm  # 31.0, 17.8

    # Map all 4 fabrication STLs into assembled PCB frame (Y_gltf = Z_pcb_smu - 0.80):
    stl_specs = [
        (
            "enclosure_liner_base",
            SMU_FAB_DIR / "smu-triax-inner-liner-base.stl",
            MAT_ELECTRIFI,
            lambda x, y, z: (x - cx, z - 6.55, y - cy),
            True,  # det = -1 -> reverse triangle winding
            {"enclosurePart": "liner_base", "explodeFactor": -0.55},
        ),
        (
            "enclosure_liner_lid",
            SMU_FAB_DIR / "smu-triax-inner-liner-lid.stl",
            MAT_ELECTRIFI,
            lambda x, y, z: (x - cx, 12.25 - z, y - cy),
            False,  # det = +1 -> preserve triangle winding
            {"enclosurePart": "liner_lid", "explodeFactor": +0.55},
        ),
        (
            "enclosure_shell_base",
            SMU_FAB_DIR / "smu-triax-outer-shell-base.stl",
            MAT_PETG_SHELL,
            lambda x, y, z: (x - cx, z - 10.35, y - cy),
            True,  # det = -1 -> reverse triangle winding
            {"enclosurePart": "shell_base", "explodeFactor": -1.15},
        ),
        (
            "enclosure_shell_lid",
            SMU_FAB_DIR / "smu-triax-outer-shell-lid.stl",
            MAT_PETG_SHELL,
            lambda x, y, z: (x - cx, 14.90 - z, y - cy),
            False,  # det = +1 -> preserve triangle winding
            {"enclosurePart": "shell_lid", "explodeFactor": +1.15},
        ),
    ]
    for node_name, stl_path, mat, fn, rev, extras in stl_specs:
        if stl_path.is_file():
            b = load_binary_stl_mesh(stl_path, fn, reverse_winding=rev)
            midx = doc.add_mesh(f"{node_name}_mesh", [(mat, b)])
            if midx is not None:
                doc.add_node(node_name, mesh=midx, extras=extras, root=True)

    return doc.to_glb_bytes({"modelId": "smu_triax", "title": "Keithley 2600B Triax Adapter + Faraday Housing"})


def build_bulkhead_glb() -> bytes:
    """144 x 57 x 1.6 mm aluminum bulkhead plate + 5x BJ78 triax feedthroughs + fit-check STL."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import bulkhead_plate as bp

    doc = GlbDocument()
    w, h = bp.BULKHEAD_WIDTH_MM, bp.BULKHEAD_HEIGHT_MM  # 144.0, 57.0
    cx, cy = 0.5 * w, 0.5 * h  # 72.0, 28.5

    holes: list[tuple[float, float, float, float | None]] = [
        (hx, hy, bp.MOUNT_HOLE_RADIUS_MM, None) for _, hx, hy in bp.MOUNT_HOLES_MM
    ]
    holes.extend(
        (tx, ty, bp.D3_CUTOUT_RADIUS_MM, bp.D3_CUTOUT_FLAT_X_MM) for _, tx, ty in bp.TRIAX_CENTERS_MM
    )

    plate_face = TriMeshBuilder()
    plate_wall = TriMeshBuilder()
    build_perforated_slab(w, h, Y_BOT_FACE, Y_TOP_FACE, holes, plate_face, plate_wall)
    m_sub = doc.add_mesh("bulkhead_plate_mesh", [(MAT_ALU_PLATE, plate_face), (MAT_ALU_PLATE, plate_wall)])
    if m_sub is not None:
        doc.add_node("layer_substrate", mesh=m_sub, extras={"layerRole": "layer_substrate", "board": "bulkhead"}, root=True)

    # Etched labels & 110 x 25 mm interior aperture keep-in callout
    etch = TriMeshBuilder()
    ax0, ax1 = bp.APERTURE_KEEPIN_X0_MM - cx, bp.APERTURE_KEEPIN_X1_MM - cx
    az0, az1 = bp.APERTURE_KEEPIN_Y0_MM - cy, bp.APERTURE_KEEPIN_Y1_MM - cy
    for p_a, p_b in (((ax0, az0), (ax1, az0)), ((ax1, az0), (ax1, az1)), ((ax1, az1), (ax0, az1)), ((ax0, az1), (ax0, az0))):
        etch.add_stroke_xz(p_a[0], p_a[1], p_b[0], p_b[1], 0.22, Y_BOT_FACE - 0.012, up=False)
    etch.add_text_xz(
        bp.ETCH_TITLE_TEXT,
        0.0,
        bp.ETCH_TITLE_Y_MM - cy,
        0.0,
        1.45,
        1.10,
        0.20,
        Y_TOP_FACE + 0.014,
        up=True,
    )
    for idx, (ch, tx, ty) in enumerate(bp.TRIAX_CENTERS_MM, start=1):
        role = bp.CHANNEL_ROLE_LABELS[ch]
        etch.add_text_xz(f"J{idx} {ch}", tx - cx, (ty - cy) - 11.4, 0.0, 1.35, 1.05, 0.20, Y_TOP_FACE + 0.014, up=True)
        etch.add_text_xz(role, tx - cx, (ty - cy) + 11.6, 0.0, 1.25, 0.96, 0.18, Y_TOP_FACE + 0.014, up=True)
    m_etch = doc.add_mesh("bulkhead_etch_mesh", [(MAT_ALU_ETCH, etch)])
    if m_etch is not None:
        doc.add_node("layer_silk", mesh=m_etch, extras={"layerRole": "layer_silk", "board": "bulkhead"}, root=True)

    # 5x BJ78 passive female-to-female 3-lug PTFE triax bulkhead feedthroughs
    bj78_prims = parse_wrl_primitives(MODELS_WRL_DIR / "Triax_Bulkhead_BJ78.wrl")
    bj78_mesh = doc.add_mesh("pkg_Triax_Bulkhead_BJ78", bj78_prims)
    comp_nodes: list[int] = []
    if bj78_mesh is not None:
        for idx, (ch, tx, ty) in enumerate(bp.TRIAX_CENTERS_MM, start=1):
            role = bp.CHANNEL_ROLE_LABELS[ch]
            comp_nodes.append(
                doc.add_node(
                    f"comp_J{idx}",
                    mesh=bj78_mesh,
                    translation=(tx - cx, Y_TOP_FACE, ty - cy),
                    extras={
                        "kind": "component",
                        "board": "bulkhead",
                        "ref": f"J{idx}",
                        "value": f"BJ78 ({ch}: {role})",
                        "pkg": "Trompeter_BJ78_D3_Bulkhead",
                        "lcsc": "",
                        "side": "Exterior/Through",
                        "x": round(tx, 2),
                        "y": round(ty, 2),
                        "rot": 0.0,
                        "dnp": False,
                        "desc": "Passive female-to-female 3-lug Virgin-PTFE triaxial bulkhead passthrough (D3 12.83mm anti-rotation hole)",
                    },
                )
            )
    if comp_nodes:
        doc.add_node(
            "layer_components",
            children=comp_nodes,
            extras={"layerRole": "layer_components", "board": "bulkhead"},
            root=True,
        )

    # Optional 3D-printed PLA fit-check witness coupon STL
    fit_stl = BULKHEAD_FAB_DIR / "bulkhead-fit-check.stl"
    if fit_stl.is_file():
        b_fit = load_binary_stl_mesh(fit_stl, lambda x, y, z: (x - cx, Y_TOP_FACE - z, y - cy), reverse_winding=False)
        m_fit = doc.add_mesh("fit_check_coupon_mesh", [(MAT_PLA_COUPON, b_fit)])
        if m_fit is not None:
            doc.add_node(
                "fit_check_coupon",
                mesh=m_fit,
                extras={"enclosurePart": "fit_check_coupon", "defaultHidden": True},
                root=True,
            )

    return doc.to_glb_bytes({"modelId": "bulkhead", "title": "Bare-Metal 5-Channel BJ78 Triax Bulkhead Plate"})


# ---------------------------------------------------------------------------
# Interactive Three.js WebGL Application Template (Multi-Model + Offline Single-File)
# ---------------------------------------------------------------------------
MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "mated",
        "offline_slug": "mated-3d-viewer",
        "tab": "Mated Board + COB",
        "title": "Main Motherboard + Swap-able Run 3 Silicon COB (14×16 mm) & cal_cob Surrogate",
        "dims": "240.0 × 180.0 mm + 66×57 mm Surrogate OR 14×16 mm Silicon COB @ 4.0 mm J1",
        "glb": "models/mated.glb",
        "defaultShellAlpha": 0.28,
        "shellLabel": "Glob-Top Epoxy Opacity",
        "cam": [18.0, 95.0, 128.0],
        "target": [-2.5, 4.0, -30.0],
        "presets": [
            {"id": "overview", "label": "Mated cal_cob Surrogate Overview", "cam": [24.0, 145.0, 178.0], "target": [0.0, 2.0, 0.0], "xray": False, "lift": 0.0, "mezzanine": "cal_cob"},
            {"id": "silicon-cob", "label": "Swap to Run 3 Silicon COB (14×16mm)", "cam": [16.0, 32.0, 16.0], "target": [-4.0, 6.2, -16.0], "xray": False, "lift": 0.0, "mezzanine": "silicon_cob", "shellAlpha": 0.28},
            {"id": "silicon-die-j1", "label": "Zoom: Silicon Die & Wirebonds on J1", "cam": [3.5, 16.5, -5.5], "target": [-4.0, 6.6, -16.0], "xray": False, "lift": 0.0, "mezzanine": "silicon_cob", "shellAlpha": 0.0},
            {"id": "j1-clearance", "label": "4.0mm J1 (+0.4mm Relay Air Gap)", "cam": [42.0, 9.5, -6.0], "target": [-2.5, 3.0, -28.0], "xray": False, "lift": 0.0, "mezzanine": "cal_cob"},
            {"id": "exploded-mate", "label": "Exploded Mating Stack (+18mm)", "cam": [48.0, 36.0, 24.0], "target": [-2.5, 11.0, -32.0], "xray": False, "lift": 18.0},
            {"id": "swd-led", "label": "Upward J2 SWD & D1 Glow Window", "cam": [-64.0, 34.0, -10.0], "target": [-32.0, 6.5, -36.0], "xray": False, "lift": 0.0, "mezzanine": "cal_cob"},
            {"id": "coax-xray", "label": "3-Layer Coaxial Guard Bus (X-Ray)", "cam": [18.0, 58.0, -36.0], "target": [18.0, 0.6, -54.0], "xray": True, "lift": 0.0},
            {"id": "usb-a", "label": "Vertical USB-A J18 90Ω Diff Pair", "cam": [-138.0, 28.0, -8.0], "target": [-112.0, 4.0, -31.0], "xray": False, "lift": 0.0},
        ],
    },
    {
        "id": "silicon_cob",
        "offline_slug": "silicon-cob-3d-viewer",
        "tab": "Run 3 Silicon COB (A.5)",
        "title": "Predicted Run 3 wafer.space 1x1 Chip-on-Board — Release A.5 Die & 74 Wirebonds",
        "dims": "14.0 × 16.0 mm 4-Layer COB (Run 2 Baseline) + 3.93 × 5.12 mm A.5 Die + 74× Ø25µm Au Wires",
        "glb": "models/silicon_cob.glb",
        "defaultShellAlpha": 0.28,
        "shellLabel": "Glob-Top Epoxy Opacity",
        "cam": [9.5, 15.5, 15.0],
        "target": [0.0, 1.0, 0.2],
        "presets": [
            {"id": "cutaway", "label": "Smoked Glob-Top + 74 Gold Wirebonds", "cam": [9.5, 15.5, 15.0], "target": [0.0, 1.0, 0.2], "xray": False, "shellAlpha": 0.28},
            {"id": "opaque-glob", "label": "Factory Encapsulated Glob-Top COB", "cam": [11.0, 16.5, 16.5], "target": [0.0, 1.0, 0.3], "xray": False, "shellAlpha": 1.0},
            {"id": "open-cavity", "label": "Open-Cavity Die & Wirebond Ring", "cam": [5.8, 11.2, 9.8], "target": [0.0, 1.1, -0.1], "xray": False, "shellAlpha": 0.0},
            {"id": "die-microscope", "label": "Microscope: Release A.5 Die & RF Spirals", "cam": [0.05, 7.6, 1.4], "target": [0.02, 1.15, -0.05], "xray": False, "shellAlpha": 0.0},
            {"id": "owl-art", "label": "SE Corner 2AM Owl & Bond Ball Pads", "cam": [2.2, 3.6, 3.8], "target": [1.55, 1.15, 2.15], "xray": False, "shellAlpha": 0.0},
            {"id": "bottom-70dp", "label": "Bottom 70DP Plug & 8× 0201 1µF Caps", "cam": [9.0, -16.5, 12.5], "target": [0.0, -1.2, 0.0], "xray": False, "shellAlpha": 0.28},
            {"id": "cob-xray", "label": "4-Layer Teardrop Escape Routing (X-Ray)", "cam": [0.0, 18.0, 4.0], "target": [0.0, 0.2, 0.0], "xray": True, "shellAlpha": 0.0},
        ],
    },
    {
        "id": "board",
        "offline_slug": "test-pcb-3d-viewer",
        "tab": "Main Motherboard",
        "title": "GF180MCU Run 3 Main Guarded fA / HV Test Motherboard",
        "dims": "240.0 × 180.0 × 1.6 mm • 4-Layer Guarded FR-4",
        "glb": "models/board.glb",
        "cam": [0.0, 165.0, 160.0],
        "target": [0.0, 0.0, 0.0],
        "presets": [
            {"id": "iso", "label": "Isometric Bench View", "cam": [20.0, 160.0, 165.0], "target": [0.0, 0.0, 0.0], "xray": False},
            {"id": "j1-keepout", "label": "4.0mm J1 & Poka-Yoke Keepout", "cam": [0.0, 62.0, 10.0], "target": [-1.0, 1.5, -35.0], "xray": False},
            {"id": "triax-xray", "label": "J20–J28 Buried Coax Guard (X-Ray)", "cam": [24.0, 56.0, -35.0], "target": [24.0, 0.5, -62.0], "xray": True},
            {"id": "usb-diff", "label": "J18 Vertical USB-A & U6 STM32G474", "cam": [-126.0, 42.0, -4.0], "target": [-92.0, 2.0, -30.0], "xray": False},
            {"id": "webcam-leds", "label": "11-LED Dark-able Webcam Bar", "cam": [-135.0, 38.0, 68.0], "target": [-110.0, 1.5, 52.0], "xray": False},
        ],
    },
    {
        "id": "cal_cob",
        "offline_slug": "cal-cob-3d-viewer",
        "tab": "cal_cob Surrogate",
        "title": "True Single-Sided (50/50 F.Cu SMD) Calibration & HIL Surrogate Mezzanine",
        "dims": "66.0 × 57.0 × 1.6 mm • 50/50 Top F.Cu SMD + Upward B.Cu THT SWD",
        "glb": "models/cal_cob.glb",
        "cam": [22.0, 68.0, 64.0],
        "target": [0.0, 1.5, 0.0],
        "presets": [
            {"id": "top-smt", "label": "100% Top F.Cu SMD Assembly (50/50)", "cam": [18.0, 66.0, 60.0], "target": [0.0, 1.8, 0.0], "xray": False},
            {"id": "j1-south", "label": "Top-Side J1 70DP Plug & Bare S4 Pad", "cam": [6.0, 26.0, 42.0], "target": [1.5, 1.2, 22.0], "xray": False},
            {"id": "reed-matrix", "label": "18× Non-BGA CRF03-1A Coax Relays", "cam": [-16.0, 52.0, 32.0], "target": [-8.0, 2.0, 0.0], "xray": False},
            {"id": "bottom-up", "label": "Mated-Upward Face (J2 SWD & D1 Glow)", "cam": [16.0, -60.0, 44.0], "target": [0.0, -1.0, 0.0], "xray": False},
            {"id": "guard-xray", "label": "2-Bay Guarded Keepout (X-Ray)", "cam": [0.0, 68.0, 14.0], "target": [-6.0, 0.4, 0.0], "xray": True},
        ],
    },
    {
        "id": "smu_triax",
        "offline_slug": "smu-triax-3d-viewer",
        "tab": "2600B Triax Adapter",
        "title": "Keithley 2600B Rear-Panel Triax Adapter + Dual-Layer Faraday Housing",
        "dims": "62.0 × 35.6 mm 4-Layer PCB + PETG / Electrifi Clamshell",
        "glb": "models/smu_triax.glb",
        "cam": [42.0, 52.0, 68.0],
        "target": [0.0, 2.0, 0.0],
        "presets": [
            {"id": "clamshell", "label": "Assembled Snap-Fit Housing", "cam": [44.0, 48.0, 66.0], "target": [0.0, 2.0, 0.0], "xray": False, "explode": 0.0, "shellAlpha": 1.0},
            {"id": "exploded", "label": "Exploded 4-Piece Faraday Stack", "cam": [56.0, 44.0, 78.0], "target": [0.0, 2.0, 0.0], "xray": False, "explode": 22.0, "shellAlpha": 0.45},
            {"id": "cutaway", "label": "Translucent Shell + PCB View", "cam": [32.0, 42.0, 52.0], "target": [0.0, 2.0, 0.0], "xray": False, "explode": 0.0, "shellAlpha": 0.24},
            {"id": "j5-terminal", "label": "External Bridged J5 LO/SHD Terminal", "cam": [14.0, 26.0, 46.0], "target": [0.0, 4.0, 12.0], "xray": False, "explode": 0.0, "shellAlpha": 0.35},
            {"id": "coax-pcb", "label": "Bare PCB Coaxial Guard Routing (X-Ray)", "cam": [0.0, 54.0, 18.0], "target": [0.0, 0.5, 0.0], "xray": True, "explode": 0.0, "shellAlpha": 0.0},
        ],
    },
    {
        "id": "bulkhead",
        "offline_slug": "bulkhead-plate-3d-viewer",
        "tab": "Bulkhead Plate",
        "title": "TOJOIN MS4345-C 144 × 57 × 1.6 mm Bare-Aluminum 5-Ch BJ78 Triax Plate",
        "dims": "144.0 × 57.0 × 1.6 mm Al 6061-T6 + 5× Passive PTFE BJ78",
        "glb": "models/bulkhead.glb",
        "cam": [24.0, 88.0, 92.0],
        "target": [0.0, 0.0, 0.0],
        "presets": [
            {"id": "exterior", "label": "Exterior Bayonet Face", "cam": [22.0, 84.0, 88.0], "target": [0.0, 0.0, 0.0]},
            {"id": "interior", "label": "Interior 9/16\" Hex Nuts & Aperture", "cam": [22.0, -86.0, 82.0], "target": [0.0, -2.0, 0.0]},
            {"id": "bj78-close", "label": "BJ78 3-Lug PTFE Feedthrough Detail", "cam": [18.0, 28.0, 32.0], "target": [0.0, 2.0, 0.0]},
        ],
    },
]


def render_viewer_html(
    *,
    offline_model_id: str | None = None,
    embedded_b64: str | None = None,
    embedded_three_b64: str | None = None,
) -> str:
    """Render either the full multi-model index.html or a 100% air-gapped single-file offline HTML viewer."""
    if offline_model_id is not None:
        catalog = [m for m in MODEL_CATALOG if m["id"] == offline_model_id]
        page_title = f"{catalog[0]['title']} — Interactive 3D Viewer"
        is_offline = True
    else:
        catalog = MODEL_CATALOG
        page_title = f"{SITE_TITLE} — Interactive 3D Viewer"
        is_offline = False

    three_license_tag = ""
    if is_offline:
        notice = html.escape(VENDOR_THREE_LICENSE.read_text(encoding="utf-8"))
        three_license_tag = f'<template id="three-license"><pre>{notice}</pre></template>'

    catalog_json = json.dumps(catalog, ensure_ascii=False)
    vendor_head_script = (
        ""
        if is_offline
        else '  <script src="vendor/three_viewer_deps.min.js"></script>'
    )
    three_b64_tag = (
        f'<script id="embedded-three-gz" type="application/gzip-base64">{embedded_three_b64}</script>'
        if embedded_three_b64
        else ""
    )
    b64_tag = (
        f'<script id="embedded-glb-gz" type="application/gzip-base64">{embedded_b64}</script>'
        if embedded_b64
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{page_title}</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --panel: rgba(15, 23, 38, 0.90);
      --panel-solid: #0f1726;
      --border: rgba(148, 163, 184, 0.18);
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.16);
      --gold: #facc15;
      --emerald: #34d399;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0; padding: 0; width: 100%; height: 100%;
      overflow: hidden; background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      font-size: 13px;
      user-select: none;
    }}
    #canvas-wrap {{ position: fixed; inset: 0; }}
    canvas {{ display: block; width: 100%; height: 100%; outline: none; }}

    /* Top Navigation Bar */
    .topbar {{
      position: fixed; top: 12px; left: 12px; right: 344px;
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
      background: var(--panel); backdrop-filter: blur(12px);
      border: 1px solid var(--border); border-radius: 12px;
      padding: 8px 12px; z-index: 45;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }}
    .brand {{
      display: flex; flex-direction: column; padding-right: 10px;
      border-right: 1px solid var(--border);
    }}
    .brand-title {{ font-weight: 700; font-size: 13px; letter-spacing: 0.01em; color: #f8fafc; }}
    .brand-sub {{ font-size: 11px; color: var(--muted); }}
    .tabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .tab-btn {{
      background: rgba(30, 41, 59, 0.65); color: var(--muted);
      border: 1px solid var(--border); border-radius: 8px;
      padding: 6px 11px; font-size: 12px; font-weight: 600;
      cursor: pointer; transition: all 0.14s ease;
    }}
    .tab-btn:hover {{ color: #f8fafc; border-color: rgba(56, 189, 248, 0.45); }}
    .tab-btn.active {{
      background: var(--accent-soft); color: var(--accent);
      border-color: var(--accent);
    }}
    .repo-link {{
      margin-left: auto; color: var(--muted); text-decoration: none;
      font-size: 12px; padding: 5px 9px; border-radius: 7px;
      border: 1px solid var(--border);
    }}
    .repo-link:hover {{ color: #fff; border-color: var(--accent); }}

    /* Right Inspector & Layer Sidebar */
    .sidebar {{
      position: fixed; top: 12px; right: 12px; bottom: 12px; width: 320px;
      display: flex; flex-direction: column; gap: 10px;
      background: var(--panel); backdrop-filter: blur(14px);
      border: 1px solid var(--border); border-radius: 12px;
      padding: 12px; z-index: 20; overflow-y: auto;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5);
    }}
    .sec {{
      border: 1px solid var(--border); border-radius: 9px;
      padding: 10px; background: rgba(15, 23, 42, 0.55);
    }}
    .sec-title {{
      font-size: 11px; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.06em; color: var(--muted); margin-bottom: 8px;
      display: flex; justify-content: space-between; align-items: center;
    }}
    .model-heading {{ font-weight: 700; font-size: 13px; color: #f8fafc; line-height: 1.35; }}
    .model-dims {{ font-size: 11.5px; color: var(--emerald); margin-top: 3px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}

    .preset-grid {{ display: flex; flex-wrap: wrap; gap: 5px; }}
    .chip-btn {{
      background: rgba(30, 41, 59, 0.8); color: #cbd5e1;
      border: 1px solid var(--border); border-radius: 6px;
      padding: 5px 8px; font-size: 11.5px; cursor: pointer;
      transition: all 0.12s ease; text-align: left;
    }}
    .chip-btn:hover {{ border-color: var(--accent); color: #fff; background: var(--accent-soft); }}

    .layer-row {{
      display: flex; align-items: center; gap: 8px; padding: 3.5px 0;
      font-size: 12px; cursor: pointer;
    }}
    .layer-row input {{ accent-color: var(--accent); cursor: pointer; }}
    .swatch {{
      width: 10px; height: 10px; border-radius: 3px; display: inline-block;
      border: 1px solid rgba(255,255,255,0.25); flex-shrink: 0;
    }}

    .slider-row {{ margin-top: 8px; }}
    .slider-hdr {{ display: flex; justify-content: space-between; font-size: 11.5px; color: #cbd5e1; margin-bottom: 3px; }}
    .slider-row input[type=range] {{ width: 100%; accent-color: var(--accent); cursor: pointer; }}

    .search-input {{
      width: 100%; padding: 6px 9px; border-radius: 7px;
      border: 1px solid var(--border); background: rgba(2, 6, 23, 0.7);
      color: #f8fafc; font-size: 12px; outline: none;
    }}
    .search-input:focus {{ border-color: var(--accent); }}
    .search-results {{
      max-height: 118px; overflow-y: auto; margin-top: 6px;
      display: flex; flex-direction: column; gap: 3px;
    }}
    .res-item {{
      display: flex; justify-content: space-between; align-items: center;
      padding: 4px 7px; border-radius: 5px; cursor: pointer;
      background: rgba(30, 41, 59, 0.45); font-size: 11.5px;
    }}
    .res-item:hover {{ background: var(--accent-soft); color: #fff; }}
    .res-ref {{ font-weight: 700; color: var(--gold); font-family: ui-monospace, monospace; }}
    .res-val {{ color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 195px; }}

    .insp-card {{
      font-size: 12px; line-height: 1.45; user-select: text;
    }}
    .insp-ref {{ font-size: 14px; font-weight: 700; color: var(--gold); font-family: ui-monospace, monospace; }}
    .insp-kv {{ display: flex; justify-content: space-between; gap: 8px; border-bottom: 1px dashed rgba(148,163,184,0.14); padding: 2.5px 0; }}
    .insp-k {{ color: var(--muted); }}
    .insp-v {{ color: #f1f5f9; font-family: ui-monospace, monospace; text-align: right; word-break: break-all; }}
    .insp-v a {{ color: var(--accent); text-decoration: none; }}
    .insp-v a:hover {{ text-decoration: underline; }}
    .insp-desc {{ margin-top: 6px; font-size: 11.5px; color: #cbd5e1; }}

    /* Floating Hover Pill & Bottom Controls Hint */
    #hover-pill {{
      position: fixed; pointer-events: none; z-index: 30;
      background: rgba(2, 6, 23, 0.92); border: 1px solid var(--accent);
      color: #f8fafc; padding: 5px 9px; border-radius: 7px;
      font-size: 11.5px; font-family: ui-monospace, monospace;
      display: none; white-space: nowrap;
      box-shadow: 0 6px 18px rgba(0, 0, 0, 0.55);
    }}
    .hud-bottom {{
      position: fixed; left: 12px; bottom: 12px; z-index: 15;
      background: var(--panel); backdrop-filter: blur(10px);
      border: 1px solid var(--border); border-radius: 9px;
      padding: 6px 11px; font-size: 11.5px; color: var(--muted);
      display: flex; gap: 12px; align-items: center;
    }}
    #loader-overlay {{
      position: fixed; inset: 0; z-index: 40;
      display: flex; align-items: center; justify-content: center;
      background: rgba(11, 15, 23, 0.72); backdrop-filter: blur(4px);
      font-weight: 600; font-size: 14px; color: var(--accent);
    }}
    @media (max-width: 900px) {{
      .topbar {{ right: 12px; }}
      .sidebar {{ top: auto; left: 12px; right: 12px; width: auto; max-height: 44vh; }}
      .hud-bottom {{ display: none; }}
    }}
  </style>
{vendor_head_script}
</head>
<body>
  <div id="canvas-wrap"></div>
  <div id="hover-pill"></div>
  <div id="loader-overlay">Loading 3D hardware model…</div>

  <div class="topbar">
    <div class="brand">
      <span class="brand-title">{SITE_TITLE} 3D Hardware Browser</span>
      <span class="brand-sub">{'Offline Release Bundle' if is_offline else 'Interactive Three.js WebGL CAD Inspector'}</span>
    </div>
    <div class="tabs" id="model-tabs"></div>
    <a class="repo-link" href="{SOURCE_LINK_URL}" target="_blank" rel="noopener">{SOURCE_LINK_TEXT} ↗</a>
  </div>

  <aside class="sidebar">
    <div class="sec">
      <div class="model-heading" id="info-title"></div>
      <div class="model-dims" id="info-dims"></div>
      <div style="display:flex; gap:5px; margin-top:8px; flex-wrap:wrap;">
        <button class="chip-btn" id="btn-view-iso">Iso</button>
        <button class="chip-btn" id="btn-view-top">Top (+Y)</button>
        <button class="chip-btn" id="btn-view-bot">Bottom (-Y)</button>
        <button class="chip-btn" id="btn-view-side">Side (Z)</button>
        <button class="chip-btn" id="btn-snap">PNG Snapshot</button>
      </div>
    </div>

    <div class="sec">
      <div class="sec-title"><span>Zoom &amp; Inspection Presets</span></div>
      <div class="preset-grid" id="preset-grid"></div>
    </div>

    <div class="sec">
      <div class="sec-title"><span>Layers &amp; Articulation</span></div>
      <div id="layer-toggles"></div>

      <div class="slider-row">
        <div class="slider-hdr"><span>Substrate Opacity (X-Ray)</span><span id="lbl-sub-alpha">100%</span></div>
        <input type="range" id="rng-sub-alpha" min="8" max="100" value="100" />
      </div>

      <div class="slider-row" id="row-lift" style="display:none;">
        <div class="slider-hdr"><span id="title-lift">Lift Mated Mezzanine</span><span id="lbl-lift">0.0 mm (Mated 4.0mm)</span></div>
        <input type="range" id="rng-lift" min="0" max="35" step="0.5" value="0" />
      </div>

      <div class="slider-row" id="row-explode" style="display:none;">
        <div class="slider-hdr"><span>Explode Faraday Clamshell</span><span id="lbl-explode">0.0 mm</span></div>
        <input type="range" id="rng-explode" min="0" max="32" step="0.5" value="0" />
      </div>

      <div class="slider-row" id="row-shell-alpha" style="display:none;">
        <div class="slider-hdr"><span id="title-shell-alpha">Outer PETG Shell Opacity</span><span id="lbl-shell-alpha">100%</span></div>
        <input type="range" id="rng-shell-alpha" min="0" max="100" value="100" />
      </div>
    </div>

    <div class="sec">
      <div class="sec-title"><span>Component Search</span><span id="comp-count"></span></div>
      <input class="search-input" id="comp-search" type="text" placeholder="Filter ref, value or signal (e.g. U4, WB47, ui[0])…" />
      <div class="search-results" id="search-results"></div>
    </div>

    <div class="sec">
      <div class="sec-title"><span>Selected Component</span></div>
      <div class="insp-card" id="insp-card">
        <span style="color:var(--muted);">Click any 3D component (or double-click anywhere to focus orbit target).</span>
      </div>
    </div>
  </aside>

  <div class="hud-bottom">
    <span><b>Left-Drag</b> Orbit</span>
    <span><b>Right-Drag / Shift-Drag</b> Pan</span>
    <span><b>Scroll</b> Zoom (sub-0.1mm)</span>
    <span><b>Click</b> Inspect BOM</span>
    <span><b>Double-Click</b> Focus Point</span>
  </div>

  {three_license_tag}
  {three_b64_tag}
  {b64_tag}

  <script type="module">
    const CATALOG = {catalog_json};
    const IS_OFFLINE = {'true' if is_offline else 'false'};
    const MM = 0.001; // glTF 2.0 models are in meters; UI presets/sliders are in millimeters

    async function decodeGzipBase64(b64Text) {{
      const binStr = atob(b64Text.trim());
      const bytes = new Uint8Array(binStr.length);
      for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
      if (typeof DecompressionStream !== "undefined") {{
        const ds = new DecompressionStream("gzip");
        const stream = new Blob([bytes]).stream().pipeThrough(ds);
        return await new Response(stream).arrayBuffer();
      }}
      throw new Error("Browser lacks DecompressionStream('gzip') support");
    }}

    // In offline single-file HTML bundles, decompress & evaluate vendored Three.js locally (zero network)
    if (!globalThis.__THREE_VIEWER_DEPS__) {{
      const threeGzEl = document.getElementById("embedded-three-gz");
      if (!threeGzEl) {{
        throw new Error("Missing Three.js bundle");
      }}
      const jsBuf = await decodeGzipBase64(threeGzEl.textContent);
      const s = document.createElement("script");
      s.textContent = new TextDecoder().decode(jsBuf);
      document.head.appendChild(s);
    }}
    const {{ THREE, OrbitControls, GLTFLoader, RoomEnvironment }} = globalThis.__THREE_VIEWER_DEPS__;

    const wrap = document.getElementById("canvas-wrap");
    const loaderEl = document.getElementById("loader-overlay");
    const hoverPill = document.getElementById("hover-pill");

    const renderer = new THREE.WebGLRenderer({{
      antialias: true,
      powerPreference: "high-performance",
      logarithmicDepthBuffer: true
    }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    THREE.Texture.DEFAULT_ANISOTROPY = renderer.capabilities.getMaxAnisotropy();
    wrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f17);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

    const hemi = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.75);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(0.11, 0.22, 0.14);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.65);
    rimLight.position.set(-0.14, -0.12, -0.11);
    scene.add(rimLight);

    const grid = new THREE.GridHelper(0.32, 32, 0x1e293b, 0x131c2e);
    grid.position.y = -0.012;
    scene.add(grid);

    const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.00005, 3.5);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.maxDistance = 1.2;
    controls.minDistance = 0.00025;

    const gltfLoader = new GLTFLoader();
    let currentRoot = null;
    let currentMeta = null;
    let roleGroups = {{}};
    let enclosureNodes = [];
    let matedSurrogateNode = null;
    let matedSiliconCobNode = null;
    let chkSurrogateEl = null;
    let chkSiliconCobEl = null;
    let matedBaseYM = 0.0056;
    let matedCobBaseYM = 0.0056;
    let substrateMaterials = [];
    let shellMaterials = [];
    let compEntries = [];
    let animTarget = null;
    let activeLoadSeq = 0;

    function animateCameraToMeters(camVec, tgtVec) {{
      animTarget = {{
        camStart: camera.position.clone(),
        camEnd: camVec.clone(),
        tgtStart: controls.target.clone(),
        tgtEnd: tgtVec.clone(),
        t0: performance.now(),
        dur: 480
      }};
    }}

    function animateCameraToMm(camMmArr, tgtMmArr) {{
      animateCameraToMeters(
        new THREE.Vector3(camMmArr[0] * MM, camMmArr[1] * MM, camMmArr[2] * MM),
        new THREE.Vector3(tgtMmArr[0] * MM, tgtMmArr[1] * MM, tgtMmArr[2] * MM)
      );
    }}

    function setSubstrateOpacity(alpha) {{
      const pct = Math.round(alpha * 100);
      document.getElementById("rng-sub-alpha").value = String(pct);
      document.getElementById("lbl-sub-alpha").textContent = pct + "%";
      for (const mat of substrateMaterials) {{
        mat.transparent = alpha < 0.99;
        mat.opacity = alpha;
        mat.depthWrite = alpha >= 0.99;
        mat.needsUpdate = true;
      }}
    }}

    function setShellOpacity(alpha) {{
      const pct = Math.round(alpha * 100);
      document.getElementById("rng-shell-alpha").value = String(pct);
      document.getElementById("lbl-shell-alpha").textContent = pct + "%";
      for (const n of enclosureNodes) {{
        const p = n.userData?.enclosurePart || "";
        if (p.startsWith("shell_")) {{
          n.visible = alpha > 0.01;
        }}
      }}
      for (const mat of shellMaterials) {{
        mat.transparent = alpha < 0.99;
        mat.opacity = Math.max(0.02, alpha);
        mat.depthWrite = alpha >= 0.99;
        mat.needsUpdate = true;
      }}
    }}

    function setSurrogateLift(mm) {{
      document.getElementById("rng-lift").value = String(mm);
      document.getElementById("lbl-lift").textContent =
        mm === 0 ? "0.0 mm (Mated 4.0mm)" : `+${{mm.toFixed(1)}} mm`;
      if (matedSurrogateNode) {{
        matedSurrogateNode.position.y = matedBaseYM + mm * MM;
      }}
      if (matedSiliconCobNode) {{
        matedSiliconCobNode.position.y = matedCobBaseYM + mm * MM;
      }}
    }}

    function setActiveMezzanine(which) {{
      if (which === "silicon_cob") {{
        if (matedSurrogateNode) matedSurrogateNode.visible = false;
        if (matedSiliconCobNode) matedSiliconCobNode.visible = true;
      }} else if (which === "cal_cob") {{
        if (matedSurrogateNode) matedSurrogateNode.visible = true;
        if (matedSiliconCobNode) matedSiliconCobNode.visible = false;
      }}
      if (chkSurrogateEl && matedSurrogateNode) chkSurrogateEl.checked = matedSurrogateNode.visible;
      if (chkSiliconCobEl && matedSiliconCobNode) chkSiliconCobEl.checked = matedSiliconCobNode.visible;
    }}

    function setEnclosureExplode(mm) {{
      document.getElementById("rng-explode").value = String(mm);
      document.getElementById("lbl-explode").textContent = `${{mm.toFixed(1)}} mm`;
      for (const n of enclosureNodes) {{
        const factor = n.userData?.explodeFactor || 0;
        n.position.y = factor * mm * MM;
      }}
    }}

    function renderInspector(info, focusObj) {{
      const el = document.getElementById("insp-card");
      if (!info) {{
        el.innerHTML = '<span style="color:var(--muted);">Click any 3D component to inspect its BOM &amp; placement.</span>';
        return;
      }}
      const lcscHtml = info.lcsc
        ? `<a href="https://www.lcsc.com/search?q=${{encodeURIComponent(info.lcsc)}}" target="_blank" rel="noopener">${{info.lcsc}} ↗</a>`
        : "— (Manual / THT / Mech)";
      el.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span class="insp-ref">${{info.ref}}${{info.dnp ? " (DNP)" : ""}}</span>
          <button class="chip-btn" id="btn-focus-sel">Zoom To Part</button>
        </div>
        <div class="insp-kv"><span class="insp-k">Assembly</span><span class="insp-v">${{info.board}}</span></div>
        <div class="insp-kv"><span class="insp-k">Value</span><span class="insp-v">${{info.value || "—"}}</span></div>
        <div class="insp-kv"><span class="insp-k">Footprint</span><span class="insp-v">${{info.pkg || "—"}}</span></div>
        <div class="insp-kv"><span class="insp-k">JLCPCB / LCSC</span><span class="insp-v">${{lcscHtml}}</span></div>
        <div class="insp-kv"><span class="insp-k">PCB Coords</span><span class="insp-v">(${{info.x}}, ${{info.y}}) mm • ${{info.side}}</span></div>
        ${{info.desc ? `<div class="insp-desc">${{info.desc}}</div>` : ""}}
      `;
      const btn = document.getElementById("btn-focus-sel");
      if (btn && focusObj) {{
        btn.onclick = () => focusObject3D(focusObj);
      }}
    }}

    function focusObject3D(obj) {{
      const box = new THREE.Box3().setFromObject(obj);
      if (box.isEmpty()) return;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const span = Math.max(size.x, size.y, size.z, 0.0010);
      const dir = camera.position.clone().sub(controls.target);
      if (dir.lengthSq() < 1e-10) dir.set(0.4, 0.8, 0.7);
      dir.normalize();
      const pad = Math.min(0.007, span * 1.4 + 0.0014);
      const newCam = center.clone().addScaledVector(dir, span * 2.5 + pad);
      animateCameraToMeters(newCam, center);
    }}

    function updateSearchList() {{
      const q = document.getElementById("comp-search").value.trim().toLowerCase();
      const box = document.getElementById("search-results");
      box.innerHTML = "";
      const filtered = compEntries.filter(e => {{
        if (!q) return true;
        const i = e.info;
        return (
          (i.ref || "").toLowerCase().includes(q) ||
          (i.value || "").toLowerCase().includes(q) ||
          (i.lcsc || "").toLowerCase().includes(q) ||
          (i.pkg || "").toLowerCase().includes(q) ||
          (i.desc || "").toLowerCase().includes(q)
        );
      }});
      document.getElementById("comp-count").textContent = `${{filtered.length}} / ${{compEntries.length}}`;
      for (const entry of filtered.slice(0, 60)) {{
        const row = document.createElement("div");
        row.className = "res-item";
        const prefixLbl =
          currentMeta.id === "mated"
            ? entry.info.board === "cal_cob"
              ? "cal:"
              : entry.info.board === "silicon_cob"
                ? "cob:"
                : ""
            : "";
        row.innerHTML = `<span class="res-ref">${{prefixLbl}}${{entry.info.ref}}</span><span class="res-val">${{entry.info.value}}</span>`;
        row.onclick = () => {{
          renderInspector(entry.info, entry.node);
          focusObject3D(entry.node);
        }};
        box.appendChild(row);
      }}
    }}
    document.getElementById("comp-search").addEventListener("input", updateSearchList);

    function setupLoadedScene(gltf, meta, initialPresetId) {{
      if (currentRoot) {{
        scene.remove(currentRoot);
      }}
      currentRoot = gltf.scene;
      currentMeta = meta;
      animTarget = null;
      scene.add(currentRoot);

      roleGroups = {{}};
      enclosureNodes = [];
      matedSurrogateNode = null;
      matedSiliconCobNode = null;
      chkSurrogateEl = null;
      chkSiliconCobEl = null;
      substrateMaterials = [];
      shellMaterials = [];
      compEntries = [];

      const addRole = (role, node) => {{
        if (!roleGroups[role]) roleGroups[role] = [];
        roleGroups[role].push(node);
      }};

      currentRoot.traverse(obj => {{
        const ud = obj.userData || {{}};
        if (ud.assemblyRole === "mated_surrogate") {{
          matedSurrogateNode = obj;
          matedBaseYM = typeof ud.baseYM === "number" ? ud.baseYM : obj.position.y;
          if (ud.defaultHidden) obj.visible = false;
        }}
        if (ud.assemblyRole === "mated_silicon_cob") {{
          matedSiliconCobNode = obj;
          matedCobBaseYM = typeof ud.baseYM === "number" ? ud.baseYM : obj.position.y;
          if (ud.defaultHidden) obj.visible = false;
        }}
        if (ud.layerRole) {{
          addRole(ud.layerRole, obj);
          if (ud.defaultHidden) obj.visible = false;
          if (ud.layerRole === "layer_substrate") {{
            obj.traverse(m => {{
              if (m.isMesh && m.material) {{
                m.material = m.material.clone();
                substrateMaterials.push(m.material);
              }}
            }});
          }}
        }}
        if (ud.enclosurePart) {{
          enclosureNodes.push(obj);
          if (ud.defaultHidden) obj.visible = false;
          if (ud.enclosurePart.startsWith("shell_")) {{
            obj.traverse(m => {{
              if (m.isMesh && m.material) {{
                m.material = m.material.clone();
                shellMaterials.push(m.material);
              }}
            }});
          }}
        }}
        if (ud.kind === "component" && ud.ref) {{
          compEntries.push({{ info: ud, node: obj }});
        }}
      }});

      compEntries.sort((a, b) => a.info.ref.localeCompare(b.info.ref, undefined, {{ numeric: true }}));

      // Populate header & presets
      document.getElementById("info-title").textContent = meta.title;
      document.getElementById("info-dims").textContent = meta.dims;

      const pgrid = document.getElementById("preset-grid");
      pgrid.innerHTML = "";
      for (const p of meta.presets || []) {{
        const b = document.createElement("button");
        b.className = "chip-btn";
        b.textContent = p.label;
        b.onclick = () => applyPreset(p);
        pgrid.appendChild(b);
      }}

      // Populate layer checkboxes
      const layerDefs = [
        ["layer_die", {json.dumps(DIE_LAYER_LABEL)}, "#818cf8"],
        ["layer_die_metal5", "Die Metal5 (top metal)", "#cbd5e1"],
        ["layer_wirebonds", {json.dumps(WIREBOND_LAYER_LABEL)}, "#fde047"],
        ["layer_components", "3D Components & Macros", "#38bdf8"],
        ["layer_substrate", meta.id === "bulkhead" ? "Aluminum 6061 Plate" : "FR-4 Solder-Mask Substrate", "#0f7a3a"],
        ["layer_f_cu", "F.Cu Top Copper & ENIG", "#eab308"],
        ["layer_in1_cu", "In1.Cu Inner Copper", "#ea580c"],
        ["layer_in2_cu", "In2.Cu Inner Copper", "#c084fc"],
        ["layer_b_cu", "B.Cu Bottom Copper & ENIG", "#22c55e"],
        ["layer_silk", "Silkscreen & Reference Labels", "#f8fafc"],
        ["layer_dnp", "Optional DNP Footprints", "#64748b"],
      ];
      const ltog = document.getElementById("layer-toggles");
      ltog.innerHTML = "";

      if (matedSurrogateNode) {{
        const lbl = document.createElement("label");
        lbl.className = "layer-row";
        lbl.innerHTML = `<input type="checkbox" ${{matedSurrogateNode.visible ? "checked" : ""}} /><span class="swatch" style="background:#34d399"></span><span>Mated Upside-Down cal_cob (66×57)</span>`;
        chkSurrogateEl = lbl.querySelector("input");
        chkSurrogateEl.onchange = e => {{
          matedSurrogateNode.visible = e.target.checked;
          if (e.target.checked && matedSiliconCobNode) {{
            matedSiliconCobNode.visible = false;
            if (chkSiliconCobEl) chkSiliconCobEl.checked = false;
          }}
        }};
        ltog.appendChild(lbl);
      }}

      if (matedSiliconCobNode) {{
        const lbl = document.createElement("label");
        lbl.className = "layer-row";
        lbl.innerHTML = `<input type="checkbox" ${{matedSiliconCobNode.visible ? "checked" : ""}} /><span class="swatch" style="background:#fde047"></span><span>Mated Run 3 Silicon COB (14×16 A.5)</span>`;
        chkSiliconCobEl = lbl.querySelector("input");
        chkSiliconCobEl.onchange = e => {{
          matedSiliconCobNode.visible = e.target.checked;
          if (e.target.checked && matedSurrogateNode) {{
            matedSurrogateNode.visible = false;
            if (chkSurrogateEl) chkSurrogateEl.checked = false;
          }}
        }};
        ltog.appendChild(lbl);
      }}

      const linerParts = enclosureNodes.filter(n => (n.userData?.enclosurePart || "").startsWith("liner_"));
      if (linerParts.length) {{
        const lbl = document.createElement("label");
        lbl.className = "layer-row";
        lbl.innerHTML = `<input type="checkbox" checked /><span class="swatch" style="background:#b45309"></span><span>Inner Electrifi Faraday Liner</span>`;
        lbl.querySelector("input").onchange = e => {{ linerParts.forEach(n => n.visible = e.target.checked); }};
        ltog.appendChild(lbl);
      }}

      const fitCoupon = enclosureNodes.find(n => n.userData?.enclosurePart === "fit_check_coupon");
      if (fitCoupon) {{
        const lbl = document.createElement("label");
        lbl.className = "layer-row";
        lbl.innerHTML = `<input type="checkbox" /><span class="swatch" style="background:#3b82f6"></span><span>3D-Printed PLA Fit-Check Gauge</span>`;
        lbl.querySelector("input").onchange = e => {{ fitCoupon.visible = e.target.checked; }};
        ltog.appendChild(lbl);
      }}

      for (const [role, label, color] of layerDefs) {{
        const nodes = roleGroups[role];
        if (!nodes || !nodes.length) continue;
        const initVis = nodes.some(n => n.visible);
        const lbl = document.createElement("label");
        lbl.className = "layer-row";
        lbl.innerHTML = `<input type="checkbox" ${{initVis ? "checked" : ""}} /><span class="swatch" style="background:${{color}}"></span><span>${{label}}</span>`;
        lbl.querySelector("input").onchange = e => {{ nodes.forEach(n => n.visible = e.target.checked); }};
        ltog.appendChild(lbl);
      }}

      document.getElementById("row-lift").style.display = (matedSurrogateNode || matedSiliconCobNode) ? "block" : "none";
      document.getElementById("row-explode").style.display = linerParts.length ? "block" : "none";
      document.getElementById("row-shell-alpha").style.display = shellMaterials.length ? "block" : "none";
      document.getElementById("title-shell-alpha").textContent = meta.shellLabel || "Outer PETG Shell Opacity";

      setSubstrateOpacity(1.0);
      if (matedSurrogateNode || matedSiliconCobNode) setSurrogateLift(0.0);
      if (linerParts.length) setEnclosureExplode(0.0);
      if (shellMaterials.length) {{
        setShellOpacity(typeof meta.defaultShellAlpha === "number" ? meta.defaultShellAlpha : 1.0);
      }}

      // Adjust background floor grid below lowest bounding point (in meters)
      const bbox = new THREE.Box3().setFromObject(currentRoot);
      grid.position.y = Math.min(-0.006, bbox.min.y - 0.004);

      camera.position.set(meta.cam[0] * MM, meta.cam[1] * MM, meta.cam[2] * MM);
      controls.target.set(meta.target[0] * MM, meta.target[1] * MM, meta.target[2] * MM);
      controls.update();

      if (initialPresetId) {{
        const found = (meta.presets || []).find(p => p.id === initialPresetId);
        if (found) applyPreset(found, true);
      }}

      renderInspector(null, null);
      updateSearchList();
      loaderEl.style.display = "none";
    }}

    function applyPreset(p, instant = false) {{
      if (typeof p.mezzanine === "string") setActiveMezzanine(p.mezzanine);
      if (typeof p.xray === "boolean") {{
        setSubstrateOpacity(p.xray ? 0.16 : 1.0);
      }}
      if (typeof p.lift === "number") setSurrogateLift(p.lift);
      if (typeof p.explode === "number") setEnclosureExplode(p.explode);
      if (typeof p.shellAlpha === "number") setShellOpacity(p.shellAlpha);
      if (instant) {{
        animTarget = null;
        camera.position.set(p.cam[0] * MM, p.cam[1] * MM, p.cam[2] * MM);
        controls.target.set(p.target[0] * MM, p.target[1] * MM, p.target[2] * MM);
        controls.update();
      }} else {{
        animateCameraToMm(p.cam, p.target);
      }}
    }}

    function loadModel(modelId, presetId = null) {{
      const reqId = ++activeLoadSeq;
      const meta = CATALOG.find(m => m.id === modelId) || CATALOG[0];
      loaderEl.textContent = "Loading 3D hardware model…";
      loaderEl.style.display = "flex";
      document.querySelectorAll(".tab-btn").forEach(b => {{
        b.classList.toggle("active", b.dataset.id === meta.id);
      }});
      if (!IS_OFFLINE && history.replaceState) {{
        const url = new URL(window.location.href);
        url.searchParams.set("model", meta.id);
        if (presetId) url.searchParams.set("preset", presetId);
        else url.searchParams.delete("preset");
        history.replaceState(null, "", url.toString());
      }}

      const embeddedGzEl = document.getElementById("embedded-glb-gz");
      if (embeddedGzEl) {{
        decodeGzipBase64(embeddedGzEl.textContent)
          .then(buf => {{
            if (reqId !== activeLoadSeq) return;
            gltfLoader.parse(
              buf,
              "",
              gltf => {{
                if (reqId !== activeLoadSeq) return;
                setupLoadedScene(gltf, meta, presetId);
              }},
              err => {{
                if (reqId !== activeLoadSeq) return;
                loaderEl.textContent = "Failed to parse embedded 3D model: " + err;
              }}
            );
          }})
          .catch(err => {{
            if (reqId !== activeLoadSeq) return;
            loaderEl.textContent = "Failed to decompress embedded 3D model: " + err;
          }});
      }} else {{
        gltfLoader.load(
          meta.glb,
          gltf => {{
            if (reqId !== activeLoadSeq) return;
            setupLoadedScene(gltf, meta, presetId);
          }},
          undefined,
          err => {{
            if (reqId !== activeLoadSeq) return;
            loaderEl.textContent = "Failed to load " + meta.glb + ": " + err;
          }}
        );
      }}
    }}

    // Build top tabs
    const tabsEl = document.getElementById("model-tabs");
    for (const m of CATALOG) {{
      const btn = document.createElement("button");
      btn.className = "tab-btn";
      btn.dataset.id = m.id;
      btn.textContent = m.tab;
      btn.onclick = () => loadModel(m.id);
      tabsEl.appendChild(btn);
    }}

    // Sliders & quick camera orientation buttons
    document.getElementById("rng-sub-alpha").oninput = e => setSubstrateOpacity(Number(e.target.value) / 100);
    document.getElementById("rng-lift").oninput = e => setSurrogateLift(Number(e.target.value));
    document.getElementById("rng-explode").oninput = e => setEnclosureExplode(Number(e.target.value));
    document.getElementById("rng-shell-alpha").oninput = e => setShellOpacity(Number(e.target.value) / 100);

    document.getElementById("btn-view-iso").onclick = () => {{
      if (currentMeta) animateCameraToMm(currentMeta.cam, currentMeta.target);
    }};
    document.getElementById("btn-view-top").onclick = () => {{
      if (!currentRoot) return;
      const sz = new THREE.Box3().setFromObject(currentRoot).getSize(new THREE.Vector3());
      const h = Math.max(sz.x, sz.z) * 1.42 + 0.004;
      animateCameraToMeters(new THREE.Vector3(0, h, 0.00001), new THREE.Vector3(0, 0, 0));
    }};
    document.getElementById("btn-view-bot").onclick = () => {{
      if (!currentRoot) return;
      const sz = new THREE.Box3().setFromObject(currentRoot).getSize(new THREE.Vector3());
      const h = Math.max(sz.x, sz.z) * 1.42 + 0.004;
      animateCameraToMeters(new THREE.Vector3(0, -h, 0.00001), new THREE.Vector3(0, 0, 0));
    }};
    document.getElementById("btn-view-side").onclick = () => {{
      if (!currentRoot) return;
      const sz = new THREE.Box3().setFromObject(currentRoot).getSize(new THREE.Vector3());
      const d = Math.max(sz.x, sz.z) * 1.15 + 0.005;
      animateCameraToMeters(new THREE.Vector3(0, 0.004, d), new THREE.Vector3(0, 0.001, 0));
    }};
    document.getElementById("btn-snap").onclick = () => {{
      renderer.render(scene, camera);
      const a = document.createElement("a");
      a.href = renderer.domElement.toDataURL("image/png");
      a.download = `${{currentMeta ? currentMeta.id : "pcb"}}-3d-snapshot.png`;
      a.click();
    }};

    // Raycasting for Hover Tooltip, Click BOM Inspection, and Double-Click Focus
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos = {{ x: 0, y: 0 }};

    function findComponentAncestor(obj) {{
      let cur = obj;
      while (cur) {{
        if (cur.userData && (cur.userData.kind === "component" || cur.userData.kind === "wirebond")) return cur;
        cur = cur.parent;
      }}
      return null;
    }}

    renderer.domElement.addEventListener("pointerdown", e => {{
      downPos = {{ x: e.clientX, y: e.clientY }};
    }});

    function isVisibleInScene(obj) {{
      for (let cur = obj; cur; cur = cur.parent) {{
        if (!cur.visible) return false;
      }}
      return true;
    }}

    function visibleHits(e) {{
      pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      return raycaster.intersectObject(currentRoot, true).filter(hit => isVisibleInScene(hit.object));
    }}

    function pickComponent(e) {{
      for (const hit of visibleHits(e)) {{
        const comp = findComponentAncestor(hit.object);
        if (comp) return comp;
      }}
      return null;
    }}

    renderer.domElement.addEventListener("pointermove", e => {{
      if (!currentRoot) return;
      const comp = pickComponent(e);
      if (comp) {{
        const i = comp.userData;
        hoverPill.style.display = "block";
        hoverPill.style.left = (e.clientX + 14) + "px";
        hoverPill.style.top = (e.clientY + 14) + "px";
        hoverPill.textContent = `${{i.ref}} • ${{i.value || i.pkg}}${{i.lcsc ? " (" + i.lcsc + ")" : ""}}`;
      }} else {{
        hoverPill.style.display = "none";
      }}
    }});

    renderer.domElement.addEventListener("pointerup", e => {{
      if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 4 || !currentRoot) return;
      const comp = pickComponent(e);
      if (comp) renderInspector(comp.userData, comp);
    }});

    renderer.domElement.addEventListener("dblclick", e => {{
      if (!currentRoot) return;
      const hits = visibleHits(e);
      if (hits.length) {{
        const pt = hits[0].point;
        const comp = findComponentAncestor(hits[0].object);
        if (comp) {{
          renderInspector(comp.userData, comp);
          focusObject3D(comp);
        }} else {{
          const dir = camera.position.clone().sub(controls.target).normalize();
          animateCameraToMeters(pt.clone().addScaledVector(dir, 0.036), pt);
        }}
      }}
    }});

    globalThis.__VIEWER_STATE__ = {{
      get activeModelId() {{ return currentMeta ? currentMeta.id : null; }},
      get componentCount() {{ return compEntries.length; }},
      loadModel
    }};

    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    const params = new URLSearchParams(window.location.search);
    loadModel(params.get("model") || CATALOG[0].id, params.get("preset"));

    function tick(now) {{
      requestAnimationFrame(tick);
      if (animTarget) {{
        const u = Math.max(0, Math.min(1, (now - animTarget.t0) / animTarget.dur));
        const s = u * u * (3 - 2 * u);
        camera.position.lerpVectors(animTarget.camStart, animTarget.camEnd, s);
        controls.target.lerpVectors(animTarget.tgtStart, animTarget.tgtEnd, s);
        if (u >= 1) animTarget = null;
      }}
      controls.update();
      renderer.render(scene, camera);
    }}
    requestAnimationFrame(tick);
  </script>
{FOOTER_HTML}
</body>
</html>
"""


def build_all(output_dir: Path, *, include_offline: bool = True, quiet: bool = False) -> dict[str, Path]:
    """Build all 5 .glb models, GitHub Pages index.html, and optional offline HTML bundles."""
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "mated": build_mated_glb,
        "silicon_cob": build_silicon_cob_glb,
        "board": build_board_glb,
        "cal_cob": build_cal_cob_glb,
        "smu_triax": build_smu_triax_glb,
        "bulkhead": build_bulkhead_glb,
    }

    written: dict[str, Path] = {}
    glb_payloads: dict[str, bytes] = {}
    for model_id, fn in builders.items():
        glb_bytes = fn()
        glb_payloads[model_id] = glb_bytes
        out_path = models_dir / f"{model_id}.glb"
        out_path.write_bytes(glb_bytes)
        written[f"{model_id}.glb"] = out_path
        if not quiet:
            print(f"  wrote {out_path} ({len(glb_bytes) / 1024:.1f} KiB)")

    vendor_out_dir = output_dir / "vendor"
    vendor_out_dir.mkdir(parents=True, exist_ok=True)
    three_gz_bytes = VENDOR_THREE_GZ.read_bytes()
    three_js_bytes = gzip.decompress(three_gz_bytes)
    vendor_js_path = vendor_out_dir / "three_viewer_deps.min.js"
    vendor_js_path.write_bytes(three_js_bytes)
    written["three_viewer_deps.min.js"] = vendor_js_path

    vendor_license_path = vendor_out_dir / VENDOR_THREE_LICENSE.name
    vendor_license_path.write_bytes(VENDOR_THREE_LICENSE.read_bytes())
    written[vendor_license_path.name] = vendor_license_path

    index_path = output_dir / "index.html"
    index_path.write_text(render_viewer_html(), encoding="utf-8")
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")
    written["index.html"] = index_path
    if not quiet:
        print(f"  wrote {index_path} ({index_path.stat().st_size / 1024:.1f} KiB)")

    if include_offline:
        offline_dir = output_dir / "offline"
        offline_dir.mkdir(parents=True, exist_ok=True)
        three_b64 = base64.b64encode(three_gz_bytes).decode("ascii")
        for meta in MODEL_CATALOG:
            mid = meta["id"]
            slug = meta["offline_slug"]
            gz_bytes = gzip.compress(glb_payloads[mid], compresslevel=6, mtime=0)
            b64 = base64.b64encode(gz_bytes).decode("ascii")
            html_path = offline_dir / f"{slug}.html"
            html_path.write_text(
                render_viewer_html(
                    offline_model_id=mid,
                    embedded_b64=b64,
                    embedded_three_b64=three_b64,
                ),
                encoding="utf-8",
            )
            written[f"{slug}.html"] = html_path
            if not quiet:
                print(f"  wrote {html_path} ({html_path.stat().st_size / 1024:.1f} KiB)")

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build interactive glTF 2.0 (.glb) & Three.js WebGL 3D PCB/fixture viewers."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="target directory for index.html, models/*.glb, and offline/*.html",
    )
    parser.add_argument(
        "--no-offline",
        action="store_true",
        help="skip generating base64-embedded single-file offline/*.html bundles",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    build_all(args.output, include_offline=not args.no_offline, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
