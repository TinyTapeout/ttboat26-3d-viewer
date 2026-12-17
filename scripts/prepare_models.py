#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tiny Tapeout B.V.
# SPDX-License-Identifier: Apache-2.0
"""Resolve every 3D model of a KiCad board into a VRML file the upstream viewer can read.

The upstream generator (vendor/gf180-ws-run3/build_3d_viewer.py) only loads simple
VRML files from one directory, matched by file name, and ignores the footprint's
model offset / rotate / scale. This script:

  * downloads KiCad stock models as .wrl from kicad-packages3D (tag KICAD_MODELS_TAG),
  * tessellates STEP files embedded in the board (kicad-embed://) with OpenCascade,
  * bakes each footprint's offset / rotate / scale into a per-variant .wrl,
  * writes a copy of the board whose model paths point at those variants.

Usage: prepare_models.py <board.kicad_pcb> <out_dir>
Writes <out_dir>/<board>.kicad_pcb and <out_dir>/models_wrl/*.wrl.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import sys
import urllib.request
from pathlib import Path

KICAD_MODELS_TAG = "14b213e2c0fe2fdfe7669d03963410cd4d056133"  # kicad-packages3D dev; release tags ship STEP only
KICAD_MODELS_URL = (
    "https://gitlab.com/kicad/libraries/kicad-packages3D/-/raw/{tag}/{path}"
)
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "kicad-packages3D"
MM_PER_WRL_UNIT = 2.54

_MODEL_RE = re.compile(
    r'\(model\s+"(?P<path>[^"]+)"(?P<pre>[^()]*(?:\((?:hide|opacity)[^()]*\)\s*)*)'
    r"\(offset\s*\(xyz\s+(?P<off>[^)]*)\)\s*\)\s*"
    r"\(scale\s*\(xyz\s+(?P<scl>[^)]*)\)\s*\)\s*"
    r"\(rotate\s*\(xyz\s+(?P<rot>[^)]*)\)\s*\)",
)
_EMBED_RE = re.compile(
    r'\(name\s+"(?P<name>[^"]+)"\)\s*\(type\s+model\)\s*\(data\s+\|(?P<data>[^|]*)\|'
)

Mesh = list[tuple[dict[str, str], list[tuple[float, float, float]], list[list[int]]]]


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def fetch_stock_wrl(model_path: str) -> str:
    """'${KICAD9_3DMODEL_DIR}/Lib.3dshapes/Name.step' -> VRML text of the stock model."""
    rel = re.sub(r"^\$\{KICAD\d*_3DMODEL_DIR\}/", "", model_path)
    rel = re.sub(r"\.(step|stp|wrl)$", ".wrl", rel, flags=re.IGNORECASE)
    cached = CACHE_DIR / KICAD_MODELS_TAG / rel
    if not cached.is_file():
        url = KICAD_MODELS_URL.format(tag=KICAD_MODELS_TAG, path=rel)
        print(f"  fetch {url}")
        with urllib.request.urlopen(url, timeout=60) as resp:
            data = resp.read()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    return cached.read_text(encoding="utf-8", errors="replace")


def _match_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def _material_fields(block: str) -> dict[str, str]:
    fields = {}
    for key in ("diffuseColor", "specularColor", "emissiveColor"):
        m = re.search(rf"{key}\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)", block)
        if m:
            fields[key] = " ".join(m.groups())
    for key in ("ambientIntensity", "shininess", "transparency"):
        m = re.search(rf"{key}\s+([-0-9.eE+]+)", block)
        if m:
            fields[key] = m.group(1)
    return fields


def parse_kicad_wrl(text: str) -> Mesh:
    """Parse KiCad stock VRML (geometry before appearance, DEF/USE materials)."""
    defs: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"DEF\s+(\S+)\s+Material\s*\{", text):
        end = _match_brace(text, m.end() - 1)
        defs[m.group(1)] = _material_fields(text[m.end() : end])

    shapes: Mesh = []
    for m in re.finditer(r"\bShape\s*\{", text):
        end = _match_brace(text, m.end() - 1)
        blk = text[m.end() : end]
        mat: dict[str, str] = {}
        mu = re.search(r"material\s+USE\s+(\S+?)\s*\}", blk)
        md = re.search(r"material\s+DEF\s+(\S+)\s+Material", blk)
        mp = re.search(r"material\s+Material\s*\{", blk)
        if mu:
            mat = defs.get(mu.group(1), {})
        elif md:
            mat = defs.get(md.group(1), {})
        elif mp:
            mat = _material_fields(blk[mp.end() : _match_brace(blk, mp.end() - 1)])
        pts = re.search(r"point\s*\[([^\]]*)\]", blk)
        idx = re.search(r"coordIndex\s*\[([^\]]*)\]", blk)
        if not pts or not idx:
            continue
        nums = [float(t) for t in pts.group(1).replace(",", " ").split()]
        verts = [
            (nums[k], nums[k + 1], nums[k + 2]) for k in range(0, len(nums) - 2, 3)
        ]
        faces: list[list[int]] = []
        cur: list[int] = []
        for tok in idx.group(1).replace(",", " ").split():
            v = int(tok)
            if v < 0:
                if len(cur) >= 3:
                    faces.append(cur)
                cur = []
            else:
                cur.append(v)
        if len(cur) >= 3:
            faces.append(cur)
        shapes.append((mat, verts, faces))
    return shapes


def extract_embedded(pcb_text: str) -> dict[str, bytes]:
    import zstandard

    out: dict[str, bytes] = {}
    for m in _EMBED_RE.finditer(pcb_text):
        raw = base64.b64decode("".join(m.group("data").split()))
        out[m.group("name")] = (
            zstandard.ZstdDecompressor().decompressobj().decompress(raw)
        )
    return out


HOUSING = {
    "diffuseColor": "0.1500 0.1500 0.1500",
    "specularColor": "0.20 0.20 0.20",
    "shininess": "0.25",
}
CONTACT = {
    "diffuseColor": "0.8500 0.6500 0.2500",
    "specularColor": "0.90 0.80 0.50",
    "shininess": "0.6",
}


def step_to_mesh(step_bytes: bytes, work: Path) -> Mesh:
    """Tessellate a STEP file with OpenCascade.

    Vendor connector STEPs here carry no useful colours, so the largest solid is
    drawn as the plastic housing and every other solid as a gold contact.
    """
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    path = work / "model.step"
    path.write_bytes(step_bytes)
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError("STEP read failed")
    reader.TransferRoots()
    root = reader.OneShape()
    BRepMesh_IncrementalMesh(root, 0.01, False, 0.3, True)

    solids = []
    exp = TopExp_Explorer(root, TopAbs_SOLID)
    while exp.More():
        box = Bnd_Box()
        BRepBndLib.Add_s(exp.Current(), box)
        lo, hi = box.CornerMin(), box.CornerMax()
        solids.append(
            ((hi.X() - lo.X()) * (hi.Y() - lo.Y()) * (hi.Z() - lo.Z()), exp.Current())
        )
        exp.Next()
    solids.sort(key=lambda t: -t[0])

    groups: dict[str, tuple[dict[str, str], list, list]] = {
        "housing": (HOUSING, [], []),
        "contact": (CONTACT, [], []),
    }
    for i, (_, solid) in enumerate(solids):
        _, verts, faces = groups["housing" if i == 0 else "contact"]
        fexp = TopExp_Explorer(solid, TopAbs_FACE)
        while fexp.More():
            face = TopoDS.Face(fexp.Current())
            fexp.Next()
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None:
                continue
            base = len(verts)
            trsf = loc.Transformation()
            for n in range(1, tri.NbNodes() + 1):
                q = tri.Node(n).Transformed(trsf)
                verts.append(
                    (
                        q.X() / MM_PER_WRL_UNIT,
                        q.Y() / MM_PER_WRL_UNIT,
                        q.Z() / MM_PER_WRL_UNIT,
                    )
                )
            rev = face.Orientation() == TopAbs_REVERSED
            for t in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(t).Get()
                faces.append(
                    [base + a - 1, base + c - 1, base + b - 1]
                    if rev
                    else [base + a - 1, base + b - 1, base + c - 1]
                )
    print(f"    {len(solids)} solids")
    return [g for g in groups.values() if g[2]]


# ---------------------------------------------------------------------------
# Transform + write
# ---------------------------------------------------------------------------
def transform(
    mesh: Mesh, off_mm: list[float], scale: list[float], rot_deg: list[float]
) -> Mesh:
    """KiCad model placement: p' = offset + Rz(-rz) Ry(-ry) Rx(-rx) (scale * p), in VRML units."""
    rx, ry, rz = (math.radians(-a) for a in rot_deg)

    def rot(p):
        x, y, z = p
        y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
        x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
        x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
        return x, y, z

    o = [v / MM_PER_WRL_UNIT for v in off_mm]
    out: Mesh = []
    for mat, verts, faces in mesh:
        nv = []
        for v in verts:
            x, y, z = rot((v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]))
            nv.append((x + o[0], y + o[1], z + o[2]))
        out.append((mat, nv, faces))
    return out


def write_wrl(mesh: Mesh, path: Path, note: str) -> None:
    lines = ["#VRML V2.0 utf8", f"# {note}", "# Units: 1 VRML unit = 2.54 mm"]
    for mat, verts, faces in mesh:
        lines.append("Shape {\n  appearance Appearance {\n    material Material {")
        for key, val in mat.items():
            lines.append(f"      {key} {val}")
        lines.append(
            "    }\n  }\n  geometry IndexedFaceSet {\n    coord Coordinate {\n      point ["
        )
        lines.extend(f"        {x:.5f} {y:.5f} {z:.5f}," for x, y, z in verts)
        lines.append("      ]\n    }\n    coordIndex [")
        lines.extend("      " + ", ".join(str(i) for i in f) + ", -1," for f in faces)
        lines.append("    ]\n  }\n}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Board text
# ---------------------------------------------------------------------------
_GR_TEXT_RE = re.compile(r'\n(\s*)\(gr_text\s+"((?:[^"\\]|\\.)*)"')


def _span_end(text: str, start: int) -> int:
    """Index just past the s-expression starting at text[start] == '('."""
    depth, i, in_str = 0, start, False
    while i < len(text):
        c = text[i]
        if in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def normalize_texts(text: str, variables: dict[str, str]) -> str:
    """Rewrite silkscreen gr_text items into single-line, centre-anchored items.

    The upstream renderer centres every string on its anchor, ignores justify and
    does not handle line breaks or ${VARIABLES}. Each line is re-anchored at the
    centre it would have in KiCad, using the upstream glyph advance
    (pitch = 1.24 * 0.78 * font width).
    """
    out, pos = [], 0
    for m in _GR_TEXT_RE.finditer(text):
        start = m.start() + 1 + len(m.group(1))
        if start < pos:
            continue
        end = _span_end(text, start)
        blk = text[start:end]
        layer = re.search(r'\(layer\s+"([^"]+)"', blk)
        at = re.search(r"\(at\s+([-0-9.]+)\s+([-0-9.]+)(?:\s+([-0-9.]+))?\)", blk)
        if not layer or layer.group(1) not in ("F.SilkS", "B.SilkS") or not at:
            continue
        raw = m.group(2)
        for k, v in variables.items():
            raw = raw.replace("${" + k + "}", v)
        lines = [ln.strip() for ln in raw.replace('\\"', '"').split("\\n")]
        size = re.search(r"\(size\s+([-0-9.]+)\s+([-0-9.]+)\)", blk)
        h, w = (float(size.group(1)), float(size.group(2))) if size else (1.0, 1.0)
        thick = re.search(r"\(thickness\s+([-0-9.]+)\)", blk)
        just = re.search(r"\(justify([^)]*)\)", blk)
        jt = just.group(1).split() if just else []
        mirror = "mirror" in jt or layer.group(1) == "B.SilkS"
        ax, ay, rot = float(at.group(1)), float(at.group(2)), float(at.group(3) or 0)
        th = math.radians(rot)
        spacing = 1.62 * h
        n = len(lines)
        items = []
        for i, line in enumerate(lines):
            if not line:
                continue
            cw = w * 0.78
            tw = (len(line) - 1) * cw * 1.24 + cw
            dx = tw / 2 if "left" in jt else -tw / 2 if "right" in jt else 0.0
            if "bottom" in jt:
                dy = -h / 2 - (n - 1 - i) * spacing
            elif "top" in jt:
                dy = h / 2 + i * spacing
            else:
                dy = (i - (n - 1) / 2) * spacing
            if mirror:
                dx = -dx
            x = ax + dx * math.cos(th) + dy * math.sin(th)
            y = ay - dx * math.sin(th) + dy * math.cos(th)
            esc = line.replace("\\", "\\\\").replace('"', '\\"')
            mir = " (justify mirror)" if "mirror" in jt else ""
            items.append(
                f'(gr_text "{esc}" (at {x:.4f} {y:.4f} {rot:g}) (layer "{layer.group(1)}") '
                f"(effects (font (size {h:g} {w:g}) (thickness {float(thick.group(1)) if thick else 0.15:g})){mir}))"
            )
        out.append(text[pos:start])
        out.append(("\n" + m.group(1)).join(items))
        pos = end
    out.append(text[pos:])
    return "".join(out)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    pcb_path, out_dir = Path(argv[1]), Path(argv[2])
    models_dir = out_dir / "models_wrl"
    models_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "tmp"
    work.mkdir(exist_ok=True)

    text = pcb_path.read_text(encoding="utf-8")
    embedded = extract_embedded(text)
    base_cache: dict[str, Mesh] = {}
    written: set[str] = set()

    def replace(m: re.Match) -> str:
        src = m.group("path")
        off, scl, rot = (
            [float(v) for v in m.group(g).split()] for g in ("off", "scl", "rot")
        )
        stem = Path(src).stem
        key = hashlib.sha1(f"{src}|{off}|{scl}|{rot}".encode()).hexdigest()[:8]
        name = f"{stem}__{key}.wrl"
        if name not in written:
            if src not in base_cache:
                if src.startswith("kicad-embed://"):
                    print(f"  tessellate embedded {src}")
                    base_cache[src] = step_to_mesh(
                        embedded[src.removeprefix("kicad-embed://")], work
                    )
                else:
                    base_cache[src] = parse_kicad_wrl(fetch_stock_wrl(src))
            write_wrl(
                transform(base_cache[src], off, scl, rot),
                models_dir / name,
                f"{src} offset={off} scale={scl} rotate={rot}",
            )
            written.add(name)
        return f'(model "{name}"{m.group("pre")}(offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))'

    new_text, n = _MODEL_RE.subn(replace, text)
    rev = re.search(r'\(title_block[\s\S]*?\(rev\s+"([^"]*)"', text)
    new_text = normalize_texts(new_text, {"REVISION": rev.group(1) if rev else ""})
    total = len(re.findall(r"\(model\s", text))
    if n != total:
        print(f"warning: rewrote {n} of {total} model references", file=sys.stderr)
    (out_dir / pcb_path.name).write_text(new_text, encoding="utf-8")
    for sym in pcb_path.parent.glob("*.kicad_sym"):
        (out_dir / sym.name).write_bytes(sym.read_bytes())
    print(
        f"  {n} model references -> {len(written)} variant .wrl files in {models_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
