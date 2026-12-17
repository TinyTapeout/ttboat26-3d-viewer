#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tiny Tapeout B.V.
# SPDX-License-Identifier: Apache-2.0
"""Build the TTBOAT26 breakout 3D viewer site with the upstream gf180-ws-run3 generator.

Usage: build.py <prepared_dir> <site_dir>
  <prepared_dir> is the output of prepare_models.py (board copy + models_wrl/).
Writes <site_dir>/index.html, models/board.glb, vendor/, and offline/<slug>.html.
"""

from __future__ import annotations

import base64
import gzip
import importlib.util
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "gf180-ws-run3"
BOARD_NAME = "breakout-gf-cob"
SOURCE_URL = "https://github.com/TinyTapeout/breakout-pcb/tree/main/breakout-gf-cob"
SHUTTLE_REPO_URL = "https://github.com/TinyTapeout/tinytapeout-boat-26"
OFFLINE_SLUG = "ttboat26-breakout-3d-viewer"
DATA = ROOT / "data"


def viewer_repo_url() -> str:
    """This repo's GitHub URL: $VIEWER_REPO_URL, else derived from the git remote 'origin'."""
    if os.environ.get("VIEWER_REPO_URL"):
        return os.environ["VIEWER_REPO_URL"].rstrip("/")
    try:
        remote = subprocess.run(
            ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("set VIEWER_REPO_URL or add a git remote 'origin'") from None
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", remote)
    if not m:
        raise SystemExit(f"origin is not a GitHub URL ({remote}); set VIEWER_REPO_URL")
    return f"https://github.com/{m.group(1)}"


def load_upstream():
    spec = importlib.util.spec_from_file_location(
        "build_3d_viewer", VENDOR / "build_3d_viewer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_3d_viewer"] = mod
    spec.loader.exec_module(mod)
    mod.VENDOR_THREE_GZ = VENDOR / "three_viewer_deps.min.js.gz"
    mod.VENDOR_THREE_LICENSE = VENDOR / "LICENSE-three.txt"
    return mod


def board_extent(b3d, pcb: Path) -> tuple[float, float]:
    tree = b3d.parse_sexp(pcb.read_text(encoding="utf-8"))
    xs: list[float] = []
    ys: list[float] = []
    for item in tree[1:]:
        if (
            isinstance(item, list)
            and item
            and item[0] in ("gr_rect", "gr_line", "gr_arc")
        ):
            lay = b3d._find_child(item, "layer")
            if lay and lay[1] == "Edge.Cuts":
                for tag in ("start", "end", "mid"):
                    pt = b3d._find_child(item, tag)
                    if pt:
                        xs.append(float(pt[1]))
                        ys.append(float(pt[2]))
    return max(xs) - min(xs), max(ys) - min(ys)


def catalog_entry(w: float, h: float) -> dict:
    d = max(w, h)
    return {
        "id": "board",
        "offline_slug": OFFLINE_SLUG,
        "tab": "TTBOAT26 Breakout",
        "title": "Tiny Tapeout GF COB breakout (TTBOAT26 carrier)",
        "dims": f"{w:.1f} x {h:.1f} x 1.6 mm, 4-layer FR-4",
        "glb": "models/board.glb",
        "cam": [0.25 * d, 1.1 * d, 1.1 * d],
        "target": [0.0, 0.0, 0.0],
        "presets": [
            {
                "id": "iso",
                "label": "Isometric",
                "cam": [0.25 * d, 1.1 * d, 1.1 * d],
                "target": [0, 0, 0],
                "xray": False,
            },
            {
                "id": "top",
                "label": "Top",
                "cam": [0.0, 1.6 * d, 0.01],
                "target": [0, 0, 0],
                "xray": False,
            },
            {
                "id": "bottom",
                "label": "Bottom",
                "cam": [0.0, -1.6 * d, -0.01],
                "target": [0, 0, 0],
                "xray": False,
            },
            {
                "id": "xray",
                "label": "Inner layers (X-ray)",
                "cam": [0.25 * d, 1.1 * d, 1.1 * d],
                "target": [0, 0, 0],
                "xray": True,
            },
        ],
    }


def footer_html(repo_url: str) -> str:
    link = 'style="color:#38bdf8"'
    return (
        '<div style="position:fixed;left:12px;bottom:56px;z-index:30;font-size:11px;color:#cbd5e1;background:rgba(15,23,38,0.88);border:1px solid rgba(148,163,184,0.18);border-radius:8px;padding:5px 10px">'
        f'Modified build of <a {link} href="https://github.com/2AMLogic/gf180-ws-run3">2AMLogic/gf180-ws-run3</a> (Apache-2.0)'
        f' &middot; die: <a {link} href="{SHUTTLE_REPO_URL}">TTBOAT26 project authors</a>'
        f' &middot; <a {link} href="{repo_url}/blob/main/NOTICE">credits &amp; licences</a>'
        f' &middot; <a {link} href="{repo_url}">source</a></div>'
    )


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    prepared, site = Path(argv[1]), Path(argv[2])
    pcb = prepared / f"{BOARD_NAME}.kicad_pcb"

    b3d = load_upstream()
    b3d.MODELS_WRL_DIR = prepared / "models_wrl"
    w, h = board_extent(b3d, pcb)
    b3d.MODEL_CATALOG = [catalog_entry(w, h)]

    doc = b3d.GlbDocument(
        generator="ttboat26-3d-viewer (gf180-ws-run3 build_3d_viewer.py)"
    )
    b3d.add_kicad_pcb_to_glb(doc, pcb, "board", {})
    import die

    info = die.add_die_and_wires(
        b3d,
        doc,
        pcb,
        DATA / "ttboat26_die.json",
        DATA / "ttboat26_die.jpg",
        DATA / "ttboat26_die_metal5.png",
        prepared / "cob.kicad_sym",
    )
    dx, dz = info["die_centre_xz"]
    ty = info["die_top_y"]
    to_xz = info["die_to_xz"]

    def die_top_view(
        pid: str,
        label: str,
        x_um: float,
        y_um: float,
        width_mm: float,
        tilt_deg: float = 2.3,
    ) -> dict:
        """View of a die area from above, die top edge at the top of the screen.

        tilt_deg is the camera angle from vertical, leaning towards the die's bottom edge.
        """
        h = 1.3 * width_mm
        # shift right (die +x) so the area is centred in the canvas part left of the sidebar
        tx, tz = to_xz(x_um + 133.0 * h, y_um)
        # die +y points to glTF -X (die rotated 90 deg), so offset the camera towards +X
        return {
            "id": pid,
            "label": label,
            "cam": [
                tx + h * math.sin(math.radians(tilt_deg)),
                ty + h * math.cos(math.radians(tilt_deg)),
                tz,
            ],
            "target": [tx, ty, tz],
            "xray": False,
        }

    die_preset = {
        "id": "die",
        "label": "Die & bond wires",
        "cam": [dx + 6.0, 9.0, dz + 8.0],
        "target": [dx, ty, dz],
        "xray": False,
    }
    catalog = b3d.MODEL_CATALOG[0]
    catalog["cam"], catalog["target"] = die_preset["cam"], die_preset["target"]
    # Die area coordinates (um) are cell bounding boxes in the final layout:
    # middle row = tt_um_LPCAS_TTGF0P3_TP1 .. tt_art_boat_slot, boat = tt_logo_corner_boat.
    catalog["presets"] = [
        die_preset,
        die_top_view("die-top", "Die (top)", 1966.0, 2561.0, 5.4),
        die_top_view(
            "die-middle-row",
            "Die: skull & logos row",
            1195.0,
            2146.0,
            1.6,
            tilt_deg=35.0,
        ),
        die_top_view("die-boat", "Die: BOAT corner logo", 3796.0, 4986.0, 0.30),
        {
            "id": "wires-side",
            "label": "Bond wire loops (side)",
            "cam": [dx + 2.0, 2.2, dz + 7.5],
            "target": [dx, ty, dz],
            "xray": False,
        },
    ] + catalog["presets"]
    print(
        f"  die + {info['wires']} wires, span mean {info['mean_span']:.2f} mm, max {info['max_span']:.2f} mm"
    )
    glb = doc.to_glb_bytes({"modelId": "board", "title": b3d.MODEL_CATALOG[0]["title"]})

    (site / "models").mkdir(parents=True, exist_ok=True)
    (site / "vendor").mkdir(exist_ok=True)
    (site / "offline").mkdir(exist_ok=True)
    (site / "models" / "board.glb").write_bytes(glb)
    three_gz = b3d.VENDOR_THREE_GZ.read_bytes()
    (site / "vendor" / "three_viewer_deps.min.js").write_bytes(
        gzip.decompress(three_gz)
    )
    (site / "vendor" / "LICENSE-three.txt").write_bytes(
        b3d.VENDOR_THREE_LICENSE.read_bytes()
    )
    (site / ".nojekyll").write_text("")
    b3d.SITE_TITLE = "TTBOAT26"
    b3d.SOURCE_LINK_URL = SOURCE_URL
    b3d.SOURCE_LINK_TEXT = "KiCad source"
    b3d.FOOTER_HTML = footer_html(viewer_repo_url())
    b3d.DIE_LAYER_LABEL = "TTBOAT26 Die (3.93 x 5.12 mm)"
    b3d.WIREBOND_LAYER_LABEL = "74 Gold Bond Wires (25 um)"
    (site / "index.html").write_text(b3d.render_viewer_html(), encoding="utf-8")
    offline = b3d.render_viewer_html(
        offline_model_id="board",
        embedded_b64=base64.b64encode(
            gzip.compress(glb, compresslevel=6, mtime=0)
        ).decode("ascii"),
        embedded_three_b64=base64.b64encode(three_gz).decode("ascii"),
    )
    (site / "offline" / f"{OFFLINE_SLUG}.html").write_text(offline, encoding="utf-8")
    print(
        f"  board {w:.1f} x {h:.1f} mm, board.glb {len(glb) / 1024:.0f} KiB -> {site}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
