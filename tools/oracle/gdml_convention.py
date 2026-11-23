#!/usr/bin/env python3
"""Golden data pinning the GDML transform convention (design.md §5) against ROOT.

Writes, for each case, `<case>.gdml` and `<case>.golden` into the output directory
(default: crates/talaia-gdml/tests/data/convention). The golden file holds, in mm:

    node <path> m00 m01 m02 m10 m11 m12 m20 m21 m22 t0 t1 t2
        ROOT's node matrix (daughter -> mother, LocalToMaster) of every node;
    point x y z <path>
        the node FindNode returns for random points; `-` is the world.

A path is the physvol names below the world, joined by '/'. Every solid is asymmetric
(distinct box sides, off-centre operands) and every angle is distinct and not a multiple of
90 degrees, so a transposed rotation, a wrong axis order or a wrong sign changes the answers.

Run with a ROOT that has PyROOT, e.g. SALOME's:
    source .../SALOME-9.16.0-native-FD44/env_launch.sh
    python3 tools/oracle/gdml_convention.py
"""

import argparse
import pathlib
import random

HEADER = """<?xml version="1.0" encoding="UTF-8"?>
<gdml xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
"""
MATERIALS = """ <materials>
  <material name="Vac" Z="1"><D value="1e-20"/><atom value="1.008"/></material>
 </materials>
"""


def box(name, x, y, z):
    """A box from its full lengths in mm, as GDML writes it."""
    return f'  <box name="{name}" x="{x}" y="{y}" z="{z}" lunit="mm"/>\n'


def volume(name, solid, physvols=""):
    return (f'  <volume name="{name}"><materialref ref="Vac"/><solidref ref="{solid}"/>\n'
            f"{physvols}  </volume>\n")


def physvol(name, vol, pos=None, rot=None, scale=None, extra=""):
    """A physvol with inline position (mm), rotation (deg) and scale; `extra` is raw XML."""
    s = f'   <physvol name="{name}"><volumeref ref="{vol}"/>'
    if pos:
        s += f'<position name="{name}_p" x="{pos[0]}" y="{pos[1]}" z="{pos[2]}" unit="mm"/>'
    if rot:
        s += f'<rotation name="{name}_r" x="{rot[0]}" y="{rot[1]}" z="{rot[2]}" unit="deg"/>'
    if scale:
        s += f'<scale name="{name}_s" x="{scale[0]}" y="{scale[1]}" z="{scale[2]}"/>'
    return s + extra + "</physvol>\n"


def boolean(kind, name, first, second, pos=None, rot=None, fpos=None, frot=None):
    s = f'  <{kind} name="{name}"><first ref="{first}"/><second ref="{second}"/>'
    if pos:
        s += f'<position name="{name}_p" x="{pos[0]}" y="{pos[1]}" z="{pos[2]}" unit="mm"/>'
    if rot:
        s += f'<rotation name="{name}_r" x="{rot[0]}" y="{rot[1]}" z="{rot[2]}" unit="deg"/>'
    if fpos:
        s += (f'<firstposition name="{name}_fp" x="{fpos[0]}" y="{fpos[1]}" z="{fpos[2]}"'
              ' unit="mm"/>')
    if frot:
        s += (f'<firstrotation name="{name}_fr" x="{frot[0]}" y="{frot[1]}" z="{frot[2]}"'
              ' unit="deg"/>')
    return s + f"</{kind}>\n"


def gdml(defines, solids, volumes, world_physvols):
    return (HEADER
            + f" <define>\n{defines} </define>\n"
            + MATERIALS
            + f' <solids>\n{box("WorldBox", 400, 400, 400)}{solids} </solids>\n'
            + f" <structure>\n{volumes}{volume('World', 'WorldBox', world_physvols)}"
            + " </structure>\n"
            + ' <setup name="Default" version="1.0"><world ref="World"/></setup>\n</gdml>\n')


# The asymmetric box used everywhere: full lengths 20 x 40 x 60 mm.
A = box("A", 20, 40, 60)
# A small operand, 8 x 14 x 30 mm, long along z so a rotation of it shows.
B = box("B", 8, 14, 30)
ROT = (30, 40, 50)
POS = (12, -21, 33)

CASES = {
    # One axis at a time: a sign error shows on exactly one of them.
    "physvol_rot_x": gdml("", A, volume("vA", "A"), physvol("pvA", "vA", rot=(35, 0, 0))),
    "physvol_rot_y": gdml("", A, volume("vA", "A"), physvol("pvA", "vA", rot=(0, 35, 0))),
    "physvol_rot_z": gdml("", A, volume("vA", "A"), physvol("pvA", "vA", rot=(0, 0, 35))),
    # All three: the axis order and the transpose.
    "physvol_rot_xyz": gdml("", A, volume("vA", "A"),
                            physvol("pvA", "vA", pos=POS, rot=ROT)),
    # Same placement through <define> refs, in cm and rad.
    "physvol_refs_units": gdml(
        '  <position name="p" x="1.2" y="-2.1" z="3.3" unit="cm"/>\n'
        '  <rotation name="r" x="0.5235987755982988" y="0.6981317007977318"'
        ' z="0.8726646259971648" unit="rad"/>\n',
        A, volume("vA", "A"),
        physvol("pvA", "vA", extra='<positionref ref="p"/><rotationref ref="r"/>')),
    # A mirror: the solid must not be mirror-symmetric, so A gets an off-centre bump.
    "physvol_mirror": gdml(
        "", A + B + boolean("union", "L", "A", "B", pos=(14, 9, 5)),
        volume("vL", "L"),
        physvol("pvL", "vL", pos=POS, rot=ROT, scale=(-1, 1, 1))),
    # Nesting: the composition order of two placements.
    "physvol_nested": gdml(
        "", box("O", 120, 90, 150) + A,
        volume("vA", "A") + volume("vO", "O", physvol("pvA", "vA", pos=(-15, 10, 20),
                                                      rot=(-25, 15, 60))),
        physvol("pvO", "vO", pos=(30, -10, 5), rot=(10, 20, 30))),
    # The second operand of a boolean: R, not inverted.
    "bool_union_second": gdml(
        "", A + B + boolean("union", "U", "A", "B", pos=POS, rot=ROT),
        volume("vU", "U"), physvol("pvU", "vU")),
    "bool_subtraction_second": gdml(
        "", A + B + boolean("subtraction", "S", "A", "B", pos=(6, -9, 14), rot=ROT),
        volume("vS", "S"), physvol("pvS", "vS")),
    # firstposition/firstrotation move the first operand.
    "bool_first": gdml(
        "", A + B + boolean("union", "U", "A", "B", pos=(20, 5, -10), rot=(-20, 35, 15),
                            fpos=(-7, 4, 9), frot=ROT),
        volume("vU", "U"), physvol("pvU", "vU")),
    # Both at once: a boolean with a rotated operand, placed by a rotated physvol.
    "bool_in_rotated_physvol": gdml(
        "", A + B + boolean("union", "U", "A", "B", pos=(14, 9, 5), rot=(-20, 35, 15)),
        volume("vU", "U"), physvol("pvU", "vU", pos=POS, rot=ROT)),
}


# Where the second half of each case's points go: a 20 mm cube around the part a wrong
# convention moves most (the placed solid, or the rotated operand of a boolean, in world
# coordinates; the origin otherwise).
FOCUS = {
    "physvol_rot_xyz": POS,
    "physvol_refs_units": POS,
    "physvol_mirror": POS,
    "bool_in_rotated_physvol": POS,
    "bool_union_second": POS,
    "bool_subtraction_second": (6, -9, 14),
    "bool_first": (20, 5, -10),
}


def node_path(path):
    """`/World_1/pvO/pvA` -> `pvO/pvA`; the world alone -> `-`."""
    parts = path.strip("/").split("/")[1:]
    return "/".join(parts) if parts else "-"


def golden(geo, n_points, half, focus, rng):
    import ROOT  # noqa: PLC0415 (only the oracle needs it)

    lines = [f"# ROOT {ROOT.gROOT.GetVersion()}; lengths in mm"]

    def walk(node, path):
        for i in range(node.GetNdaughters()):
            d = node.GetDaughter(i)
            p = f"{path}/{d.GetName()}" if path else d.GetName()
            m = d.GetMatrix()
            rot = [m.GetRotationMatrix()[k] for k in range(9)]
            tr = [10.0 * m.GetTranslation()[k] for k in range(3)]  # cm -> mm
            lines.append("node " + p + " " + " ".join(f"{v:.17g}" for v in rot + tr))
            walk(d, p)

    walk(geo.GetTopNode(), "")
    for i in range(n_points):
        # Half within `half` of the origin, half within 20 mm of `focus`. Rounded to
        # 0.1 µm first, so the file holds exactly the point ROOT classified.
        c, h = ((0, 0, 0), half) if i % 2 == 0 else (focus, 20.0)
        x, y, z = (round(c[k] + rng.uniform(-h, h), 4) for k in range(3))
        geo.FindNode(x / 10.0, y / 10.0, z / 10.0)
        lines.append(f"point {x} {y} {z} {node_path(geo.GetPath())}")
    return "\n".join(lines) + "\n"


def main():
    root = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=root / "crates/talaia-gdml/tests/data/convention")
    ap.add_argument("--points", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261119)
    args = ap.parse_args()

    import ROOT  # noqa: PLC0415

    ROOT.gErrorIgnoreLevel = ROOT.kError
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for name, text in CASES.items():
        path = args.out / f"{name}.gdml"
        path.write_text(text)
        geo = ROOT.TGeoManager.Import(str(path))
        focus = FOCUS.get(name, (0, 0, 0))
        (args.out / f"{name}.golden").write_text(golden(geo, args.points, 45.0, focus, rng))
        print(f"{name}: written")


if __name__ == "__main__":
    main()
