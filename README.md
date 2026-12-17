# TTBOAT26 breakout 3D viewer

Interactive 3D view of the Tiny Tapeout GF COB breakout board
([`breakout-pcb/breakout-gf-cob`](https://github.com/TinyTapeout/breakout-pcb/tree/main/breakout-gf-cob)),
the carrier for TTBOAT26 chips.

Live: https://tinytapeout.github.io/ttboat26-3d-viewer/ (a single-file offline viewer is in
[`offline/`](https://tinytapeout.github.io/ttboat26-3d-viewer/offline/ttboat26-breakout-3d-viewer.html)).

The viewer and glTF generator are `build_3d_viewer.py` from
[2AMLogic/gf180-ws-run3](https://github.com/2AMLogic/gf180-ws-run3) (Apache-2.0), vendored in
`vendor/gf180-ws-run3/` with small changes (see "Vendored viewer"). This repo adds:

- `scripts/prepare_models.py` - resolves the board's 3D models into the simple VRML the
  generator reads: KiCad stock models are fetched as `.wrl` from kicad-packages3D, the
  embedded Hirose DF12 STEP models are tessellated with OpenCascade (`cadquery-ocp`), and each
  footprint's model offset/rotate/scale is baked in. It also splits multi-line silkscreen text,
  applies justification and expands `${REVISION}`, which the generator does not handle.
- `scripts/build.py` - runs the generator on the prepared board with a one-board catalogue,
  TTBOAT26 labels and presets, then adds the die and bond wires (`scripts/die.py`).
- `scripts/extract_die.py` - writes `data/ttboat26_die.json` (die size, 74 bond pad openings in
  ring order) from the final layout.
- `scripts/render_die_texture.py` - renders the die textures from the final layout with KLayout
  (fill cells left out): `data/ttboat26_die.jpg` (layers up to Metal4 and pad openings on a dark
  field) and `data/ttboat26_die_metal5.png` (Metal5 as alpha). Metal5 is a separate shiny
  aluminium layer in the viewer with its own checkbox, "Die Metal5 (top metal)", off by default.

## Die and bond wires

| Item                | Source                                                                                                                                                                                                            |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Final layout        | The `gds_url` the tinytapeout-index gives for ttboat26: `tt_gf_wrapper.oas.tt_gf_wrapper.precheck.20261211_140331.output.oas` from release `tapeout-ws2612` of TinyTapeout/tinytapeout-boat-26 (sha1 in the JSON) |
| Die size, bond pads | That OAS: 3932 x 5122 um, 74 pad openings (layer 37/0) with `pad_raw[i]` / power labels (layer 81/10)                                                                                                             |
| Die image           | Rendered from that OAS by `render_die_texture.py`                                                                                                                                                                 |
| Wire map            | Board pad N -> die ring pad N-1 (`pad_raw[N-1]`); all power pins of `cob.kicad_sym` land on matching die power pads                                                                                               |
| Die orientation     | Rotated 90 deg on the footprint: the only rotation where every wire reaches its own landing pad (spans 2.5-4.1 mm)                                                                                                |

Die thickness (0.30 mm) and wire loop height are estimates. The map is derived, not taken from the
assembler's bonding diagram.

## Build

Needs [uv](https://docs.astral.sh/uv/), git and network access to github.com and gitlab.com
(KiCad models are downloaded once and cached in `.cache/`). Tested with Python 3.11.

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv -r requirements.txt
git clone https://github.com/TinyTapeout/breakout-pcb ../breakout-pcb
git -C ../breakout-pcb checkout 91a2bf189b53b0523ef83e2edc4d76c770e7d5b4
.venv/bin/python scripts/prepare_models.py ../breakout-pcb/breakout-gf-cob/breakout-gf-cob.kicad_pcb build
.venv/bin/python scripts/build.py build site
```

On every push to `main`, `.github/workflows/pages.yml` runs these steps and deploys `site/` to
GitHub Pages (Pages source: GitHub Actions). The footer links to this repo's GitHub URL,
taken from the git remote `origin` (override with `VIEWER_REPO_URL`).

The die data in `data/` is committed. To regenerate it from the final layout (15 MB):

```bash
curl -LO https://github.com/TinyTapeout/tinytapeout-boat-26/releases/download/tapeout-ws2612/tt_gf_wrapper.oas.tt_gf_wrapper.precheck.20261211_140331.output.oas
uv run --with-requirements requirements-die.txt scripts/extract_die.py tt_gf_wrapper.oas.tt_gf_wrapper.precheck.20261211_140331.output.oas data
uv run --with-requirements requirements-die.txt scripts/render_die_texture.py tt_gf_wrapper.oas.tt_gf_wrapper.precheck.20261211_140331.output.oas data
```

## Vendored viewer

`vendor/gf180-ws-run3/build_3d_viewer.py` is edited in place; the list of changes is at the top of
the file and the upstream commit is in `UPSTREAM_COMMIT`. To see the exact diff:

```bash
curl -sL https://raw.githubusercontent.com/2AMLogic/gf180-ws-run3/$(cat vendor/gf180-ws-run3/UPSTREAM_COMMIT)/scripts/build_3d_viewer.py \
  | diff -u - vendor/gf180-ws-run3/build_3d_viewer.py
```

To take a newer upstream version, apply that diff to the new file and update `UPSTREAM_COMMIT`.

## Known limits

- The DF12 connector STEP is a single merged solid with no colours, so it renders as one dark body.
  Hirose's terms for redistributing models derived from it are not yet checked (see `NOTICE`).
- No glob-top encapsulation is drawn.
- Board outline arcs are not drawn; the board is its bounding rectangle (the generator reads
  only straight Edge.Cuts segments).

## Moving the repository

After transferring it to another account or organisation:

- update the two "Live" links at the top of this README;
- set the repository homepage to the new GitHub Pages URL;
- set Pages to deploy from GitHub Actions and rerun the workflow, so the footer links follow the
  new repository.

## Licence

Apache-2.0, Copyright 2026 Tiny Tapeout B.V. Third-party material and its licences: `NOTICE`.
