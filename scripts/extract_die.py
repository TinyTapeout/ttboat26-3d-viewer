#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tiny Tapeout B.V.
# SPDX-License-Identifier: Apache-2.0
"""Extract TTBOAT26 die size and bond pads.

Usage (needs klayout):
  uv run --with klayout scripts/extract_die.py <final.oas> data/

Inputs:
  final.oas     the layout the tinytapeout-index points at for ttboat26 (gds_url), i.e. the
                precheck output OAS of release tapeout-ws2612.

Writes data/ttboat26_die.json (pads in ring order, counter-clockwise from pad_raw[0]).
The die textures come from render_die_texture.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

PAD_LAYER = (37, 0)  # GF180MCU Pad (passivation opening)
LABEL_LAYER = (81, 10)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    from klayout import db

    oas, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)

    ly = db.Layout()
    ly.read(str(oas))
    top = ly.top_cell()
    bbox = top.dbbox()
    pad_li = ly.find_layer(*PAD_LAYER)
    label_li = ly.find_layer(*LABEL_LAYER)

    labels = []
    for sh in top.shapes(label_li).each(db.Shapes.STexts):
        labels.append((sh.text.string, sh.text.x * ly.dbu, sh.text.y * ly.dbu))

    pads = []
    for inst in top.each_inst():
        name = inst.cell.name
        if (
            not name.startswith("gf180mcu_ocd_io__")
            or "fill" in name
            or name.endswith("__cor")
        ):
            continue
        reg = db.Region(inst.cell.begin_shapes_rec(pad_li)).transformed(inst.trans)
        if reg.is_empty():
            continue
        b = reg.bbox()
        x0, y0, x1, y1 = (
            b.left * ly.dbu,
            b.bottom * ly.dbu,
            b.right * ly.dbu,
            b.top * ly.dbu,
        )
        lab = next(
            (
                t
                for t, x, y in labels
                if x0 - 1 <= x <= x1 + 1 and y0 - 1 <= y <= y1 + 1
            ),
            None,
        )
        pads.append(
            {
                "cell": name,
                "x": round((x0 + x1) / 2, 3),
                "y": round((y0 + y1) / 2, 3),
                "label": lab,
            }
        )

    cx, cy = (bbox.left + bbox.right) / 2, (bbox.bottom + bbox.top) / 2
    pads.sort(key=lambda p: math.atan2(p["y"] - cy, p["x"] - cx))
    start = next((i for i, p in enumerate(pads) if p["label"] == "pad_raw[0]"), None)
    if start is None:
        raise SystemExit("no bond pad labelled pad_raw[0] on layer 81/10")
    pads = pads[start:] + pads[:start]
    for i, p in enumerate(pads):
        p["ring_index"] = i
        m = re.fullmatch(r"pad_raw\[(\d+)\]", p["label"] or "")
        if m and int(m.group(1)) != i:
            raise SystemExit(f"ring order mismatch: {p['label']} at ring index {i}")

    data = {
        "source": oas.name,
        "sha1": hashlib.sha1(oas.read_bytes()).hexdigest(),
        "die_um": [round(bbox.width(), 3), round(bbox.height(), 3)],
        "pad_opening_layer": list(PAD_LAYER),
        "pads": pads,
    }
    (out / "ttboat26_die.json").write_text(json.dumps(data, indent=1) + "\n")

    print(f"  {len(pads)} pads, die {data['die_um']} um")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
