# SPDX-FileCopyrightText: 2026 Tiny Tapeout B.V.
# SPDX-License-Identifier: Apache-2.0
"""TTBOAT26 die, die attach and 74 gold bond wires on the breakout COB footprint.

Geometry comes from data/ttboat26_die.json (bond pad openings of the final layout, see
extract_die.py) and the board's COB footprint. Board landing pad N is bonded to die ring
pad N-1 (pad_raw[N-1]); every power pin of cob.kicad_sym matches a power pad on the die.
The die sits rotated DIE_ROT_DEG counter-clockwise (seen from the top) on the footprint
origin: the only rotation in which every wire reaches its own landing pad without
crossing the die.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

COB_FOOTPRINT = "cob:ttgf0p2_cob"
DIE_ROT_DEG = 90.0
DIE_ATTACH_MM = 0.030
DIE_THICK_MM = 0.300  # estimate; actual thinning for this run not known
WIRE_RADIUS_MM = 0.0125  # 25 um gold wire


def _pin_names(sym_path: Path) -> dict[int, str]:
    text = sym_path.read_text(encoding="utf-8")
    names: dict[int, str] = {}
    for m in re.finditer(r'\(name\s+"([^"]*)"[\s\S]*?\(number\s+"(\d+)"', text):
        names.setdefault(int(m.group(2)), m.group(1))
    return names


def _board_centre(b3d, tree) -> tuple[float, float]:
    """Same board centre as upstream add_kicad_pcb_to_glb (gr_rect / gr_line on Edge.Cuts)."""
    xs, ys = [], []
    for item in tree[1:]:
        if isinstance(item, list) and item and item[0] in ("gr_rect", "gr_line"):
            lay = b3d._find_child(item, "layer")
            if lay and len(lay) > 1 and lay[1] == "Edge.Cuts":
                for tag in ("start", "end"):
                    pt = b3d._find_child(item, tag)
                    xs.append(float(pt[1]))
                    ys.append(float(pt[2]))
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def add_die_and_wires(
    b3d,
    doc,
    pcb_path: Path,
    die_json: Path,
    die_texture: Path,
    metal5_texture: Path,
    sym_path: Path,
) -> dict:
    tree = b3d.parse_sexp(pcb_path.read_text(encoding="utf-8"))
    cx, cy = _board_centre(b3d, tree)
    fp = next(
        (
            i
            for i in tree[1:]
            if isinstance(i, list) and i[:2] == ["footprint", COB_FOOTPRINT]
        ),
        None,
    )
    if fp is None:
        raise SystemExit(f"COB footprint {COB_FOOTPRINT} not found in {pcb_path}")
    at = b3d._find_child(fp, "at")
    fx, fy = float(at[1]), float(at[2])
    fr = math.radians(float(at[3]) if len(at) > 3 else 0.0)
    fc, fs = math.cos(fr), math.sin(fr)

    landing: dict[int, tuple[float, float]] = {}
    for pad in b3d._find_children(fp, "pad"):
        if len(pad) > 3 and pad[3] == "circle" and str(pad[1]).isdigit():
            pa = b3d._find_child(pad, "at")
            lx, ly = float(pa[1]), float(pa[2])
            landing[int(pad[1])] = (
                fx + lx * fc + ly * fs - cx,
                fy - lx * fs + ly * fc - cy,
            )

    die = json.loads(die_json.read_text())
    dw, dh = (v / 1000.0 for v in die["die_um"])
    rot = math.radians(DIE_ROT_DEG)
    rc, rs = math.cos(rot), math.sin(rot)

    def die_to_xz(x_um: float, y_um: float) -> tuple[float, float]:
        """Die layout coords (um, y up) -> glTF XZ (mm, Z = board y down)."""
        dx, dy = x_um / 1000.0 - dw / 2, y_um / 1000.0 - dh / 2
        x, y = dx * rc - dy * rs, dx * rs + dy * rc
        return fx + x - cx, fy - y - cy

    y_attach = b3d.Y_F_ENIG + 0.002
    y_die_bot = y_attach + DIE_ATTACH_MM
    y_die_top = y_die_bot + DIE_THICK_MM
    corners_um = [
        (0.0, 0.0),
        (die["die_um"][0], 0.0),
        (die["die_um"][0], die["die_um"][1]),
        (0.0, die["die_um"][1]),
    ]
    corners = [die_to_xz(x, y) for x, y in corners_um]

    # Die attach (slightly larger than the die) and silicon side walls
    attach = b3d.TriMeshBuilder()
    xs, zs = [c[0] for c in corners], [c[1] for c in corners]
    attach.add_box(
        min(xs) - 0.08,
        y_attach,
        min(zs) - 0.08,
        max(xs) + 0.08,
        y_die_bot,
        max(zs) + 0.08,
        include_bottom=False,
    )
    sides = b3d.TriMeshBuilder()
    sides.add_box(
        min(xs),
        y_die_bot,
        min(zs),
        max(xs),
        y_die_top - 0.001,
        max(zs),
        include_bottom=False,
    )

    # Textured die top: image u -> die x, v -> die top edge (y max) at v = 0
    (ax, az), (bx, bz), (qx, qz) = corners[0], corners[1], corners[2]
    up = ((bz - az) * (qx - ax) - (bx - ax) * (qz - az)) > 0
    tri = (0, 1, 2, 0, 2, 3) if up else (0, 2, 1, 0, 3, 2)

    def textured_top(y: float):
        mesh = b3d.TriMeshBuilder()
        vids = []
        for (xu, yu), (gx, gz) in zip(corners_um, corners):
            uv = (xu / die["die_um"][0], 1.0 - yu / die["die_um"][1])
            vids.append(mesh.add_vertex(gx, y, gz, 0.0, 1.0, 0.0, uv))
        mesh.indices.extend(vids[i] for i in tri)
        return mesh

    top = textured_top(y_die_top)

    tex = doc.add_png_texture("ttboat26_die", die_texture.read_bytes())
    doc.images[-1]["mimeType"] = "image/jpeg"
    mat_top = b3d.PbrMaterial(
        "TTBOAT26DieTop",
        (1.0, 1.0, 1.0, 1.0),
        metallic=0.15,
        roughness=0.30,
        double_sided=True,
        base_color_texture=tex,
    )

    die_mesh = doc.add_mesh(
        "ttboat26_die_mesh",
        [(b3d.MAT_AG_EPOXY, attach), (b3d.MAT_SI_CRYSTAL, sides), (mat_top, top)],
    )
    doc.add_node(
        "layer_die",
        mesh=die_mesh,
        extras={"layerRole": "layer_die", "board": "board"},
        root=True,
    )

    # Metal5 as its own shiny aluminium layer, so the UI can hide it
    m5_tex = doc.add_png_texture("ttboat26_die_metal5", metal5_texture.read_bytes())
    mat_m5 = b3d.PbrMaterial(
        "TTBOAT26DieMetal5",
        (1.0, 1.0, 1.0, 1.0),
        metallic=0.85,
        roughness=0.22,
        double_sided=True,
        alpha_blend=True,
        base_color_texture=m5_tex,
    )
    m5_mesh = doc.add_mesh(
        "ttboat26_die_metal5_mesh", [(mat_m5, textured_top(y_die_top + 0.003))]
    )
    doc.add_node(
        "layer_die_metal5",
        mesh=m5_mesh,
        extras={
            "layerRole": "layer_die_metal5",
            "board": "board",
            "defaultHidden": True,
        },
        root=True,
    )

    die_cx, die_cz = die_to_xz(die["die_um"][0] / 2, die["die_um"][1] / 2)
    hit = b3d.TriMeshBuilder()
    hit.add_flat_rect_xz(min(xs), min(zs), max(xs), max(zs), y_die_top + 0.006, up=True)
    hit_mesh = doc.add_mesh("ttboat26_die_hit", [(b3d.MAT_MACRO_HITBOX, hit)])
    comps = [
        doc.add_node(
            "comp_DIE",
            mesh=hit_mesh,
            extras={
                "kind": "component",
                "board": "board",
                "ref": "DIE",
                "value": "TTBOAT26 (wafer.space G803)",
                "pkg": f"GF180MCU 1x1, {dw:.3f} x {dh:.3f} mm",
                "lcsc": "",
                "side": "F.Cu (chip on board)",
                "x": round(fx, 2),
                "y": round(fy, 2),
                "rot": DIE_ROT_DEG,
                "dnp": False,
                "desc": f"74-pad ring; layout {die['source']} (sha1 {die['sha1'][:10]}); die image rendered from that layout. Orientation on the board inferred (90 deg); thickness {DIE_THICK_MM} mm is an estimate.",
            },
            root=True,
        )
    ]

    names = _pin_names(sym_path)
    wires = []
    lengths = []
    y_end = b3d.Y_F_PAD + 0.004
    for pad in die["pads"]:
        n = pad["ring_index"] + 1
        if n not in landing:
            continue
        x_d, z_d = die_to_xz(pad["x"], pad["y"])
        x_p, z_p = landing[n]
        span = math.hypot(x_p - x_d, z_p - z_d)
        lengths.append(span)
        y_start = y_die_top + 0.024
        arch = 0.21 + 0.055 * span
        pts = []
        for step in range(13):
            u = step / 12
            uh = u**0.86
            pts.append(
                (
                    x_d + (x_p - x_d) * uh,
                    y_start
                    + (y_end - y_start) * u
                    + arch * math.sin(math.pi * (u**0.68)),
                    z_d + (z_p - z_d) * uh,
                )
            )
        wb = b3d.TriMeshBuilder()
        wb.add_cylinder_wall_y(x_d, z_d, 0.030, y_die_top, y_die_top + 0.024, segs=8)
        wb.add_flat_disk_xz(x_d, z_d, 0.030, y_die_top + 0.024, up=True, segs=8)
        wb.add_tube_3d(pts, radius=WIRE_RADIUS_MM, sides=6)
        wb.add_flat_disk_xz(x_p, z_p, 0.035, y_end + 0.008, up=True, segs=8)
        mid = doc.add_mesh(f"wb_{n:02d}_mesh", [(b3d.MAT_WIREBOND_GOLD, wb)])
        signal = names.get(n, "")
        wires.append(
            doc.add_node(
                f"wb_{n:02d}",
                mesh=mid,
                extras={
                    "kind": "component",
                    "board": "board",
                    "ref": f"WB{n:02d}",
                    "value": signal,
                    "pkg": "Au wire 25 um",
                    "lcsc": "",
                    "side": "Die -> PCB",
                    "x": round(x_p + cx, 2),
                    "y": round(z_p + cy, 2),
                    "rot": 0.0,
                    "dnp": False,
                    "desc": f"Board pad {n} ({signal}) to die pad {pad['label'] or 'pad_raw[' + str(n - 1) + ']'} ({pad['cell'].removeprefix('gf180mcu_ocd_io__')}), {span:.2f} mm span. Pad map inferred from pin names, not from a bonding diagram.",
                },
            )
        )
    doc.add_node(
        "layer_wirebonds",
        children=wires,
        extras={"layerRole": "layer_wirebonds", "board": "board"},
        root=True,
    )
    if not lengths:
        raise SystemExit("no die pad matched a COB landing pad")
    return {
        "die_to_xz": die_to_xz,
        "die_centre_xz": (die_cx, die_cz),
        "die_top_y": y_die_top,
        "wires": len(wires),
        "max_span": max(lengths),
        "mean_span": sum(lengths) / len(lengths),
        "comps": comps,
    }
