#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tiny Tapeout B.V.
# SPDX-License-Identifier: Apache-2.0
"""Render a die-photo style texture of the final TTBOAT26 layout with KLayout.

Usage: uv run --with klayout --with pillow scripts/render_die_texture.py <final.oas> <out_dir> [height_px]

Writes <out_dir>/ttboat26_die.jpg (layers up to Metal4 plus pad openings, blended bottom-up
over a dark field) and <out_dir>/ttboat26_die_metal5.png (Metal5 coverage as alpha), so the
viewer can show or hide the top metal. Metal fill cells are left out so the design structure
shows. Image top = die top edge (layout y max).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# GF180MCU layers, bottom to top: (layer, datatype), RGB, opacity
LAYERS = [
    ((22, 0), (40, 130, 90), 0.40),  # COMP
    ((30, 0), (230, 110, 90), 0.45),  # Poly2
    ((34, 0), (70, 110, 220), 0.32),  # Metal1
    ((36, 0), (80, 170, 210), 0.26),  # Metal2
    ((42, 0), (170, 90, 200), 0.26),  # Metal3
    ((46, 0), (205, 170, 90), 0.24),  # Metal4
    ((37, 0), (240, 205, 120), 0.95),  # Pad opening
]
METAL5 = ((81, 0), (226, 228, 236), 0.85)
CONTRAST = 1.2
BACKGROUND = (14, 19, 28)


def render_mask(
    lay, layout, top_name: str, source: str, path: str, w: int, h: int, bbox
) -> None:
    view = lay.LayoutView()
    view.set_config("background-color", "#000000")
    view.set_config("grid-visible", "false")
    view.set_config("text-visible", "false")
    cv = view.create_layout(False)
    view.cellview(cv).layout().assign(layout)
    view.select_cell(view.cellview(cv).layout().cell(top_name).cell_index(), cv)
    view.clear_layers()
    props = lay.LayerPropertiesNode()
    props.source = f"{source}@{cv + 1}"
    props.fill_color = 0xFFFFFF
    props.frame_color = 0xFFFFFF
    props.dither_pattern = 0
    props.width = 0
    view.insert_layer(view.end_layers(), props)
    view.max_hier()
    view.save_image_with_options(path, w, h, 0, 2, 0, bbox, False)


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(__doc__)
        return 2
    from klayout import db, lay
    from PIL import Image, ImageEnhance

    src, out = argv[1], Path(argv[2])
    height = int(argv[3]) if len(argv) == 4 else 4096
    out.mkdir(parents=True, exist_ok=True)

    ly = db.Layout()
    ly.read(src)
    top = ly.top_cell()
    for ci in {
        i.cell.cell_index() for i in top.each_inst() if i.cell.name.endswith("_FILL")
    }:
        ly.prune_cell(ci, -1)
    bbox = top.dbbox()
    width = round(height * bbox.width() / bbox.height())

    with tempfile.TemporaryDirectory() as tmp:

        def mask(ln: int, dt: int, alpha: float):
            mpath = str(Path(tmp) / f"{ln}_{dt}.png")
            render_mask(lay, ly, top.name, f"{ln}/{dt}", mpath, width, height, bbox)
            return Image.open(mpath).convert("L").point(lambda v: int(v * alpha))

        img = Image.new("RGB", (width, height), BACKGROUND)
        for (ln, dt), rgb, alpha in LAYERS:
            img = Image.composite(
                Image.new("RGB", img.size, rgb), img, mask(ln, dt, alpha)
            )
        img = ImageEnhance.Contrast(img).enhance(CONTRAST)
        img.save(out / "ttboat26_die.jpg", quality=85, optimize=True)

        (ln, dt), rgb, alpha = METAL5
        m5 = Image.new("RGBA", (width, height), (*rgb, 0))
        m5.putalpha(mask(ln, dt, alpha))
        m5.save(out / "ttboat26_die_metal5.png", optimize=True)
    print(f"  {out}: die textures {width}x{height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
