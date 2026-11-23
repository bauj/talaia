#!/usr/bin/env python3
"""Points located by ROOT's FindNode, for the brute-force locate (design.md §11).

The input is a `.gdml` file (read by ROOT's GDML reader), a `.root` file or a `.C`
macro, loaded as `tools/root-export/export.py` loads it.

Writes `<out>/<stem>.points`, one line per point, lengths in mm:

    point x y z outside
    point x y z <level> <vol_0>/<vol_1>/.../<vol_level> <copy_1>,...,<copy_level> r00 ... r22 t0 t1 t2

`vol_i` is the volume at level i of the path (0 is the top volume), percent-encoded, `copy_i` the copy
number of the node at level i (`-` at level 0), and r, t the deepest
node's matrix to the world (LocalToMaster: rows of the rotation, then the translation).
Half the points are uniform in the top volume's box; the other half are uniform in the
box of a node reached by a random descent, so that every depth is sampled.

Run with a ROOT that has PyROOT, e.g. SALOME's:
    source .../SALOME-9.16.0-native-FD44/env_launch.sh
    python3 tools/oracle/points.py ~/SHAPER_tests/CSG/root_tests/rootgeom.gdml
"""

import argparse
import os
import pathlib
import random
import sys
from urllib.parse import quote

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "root-export"))
from export import load  # noqa: E402


def box_points(ROOT, nav, rng, n):
    """`n` points in the box of a node reached by a random descent, in mm."""
    out = []
    for _ in range(n):
        nav.CdTop()
        while True:
            node = nav.GetCurrentNode()
            nd = node.GetNdaughters()
            if nd == 0 or rng.random() < 0.25:
                break
            nav.CdDown(rng.randrange(nd))
        shape = nav.GetCurrentNode().GetVolume().GetShape()
        o = shape.GetOrigin()
        local = [o[0] + (2 * rng.random() - 1) * shape.GetDX(),
                 o[1] + (2 * rng.random() - 1) * shape.GetDY(),
                 o[2] + (2 * rng.random() - 1) * shape.GetDZ()]
        loc = ROOT.std.vector("double")(local)
        mas = ROOT.std.vector("double")(3)
        nav.GetCurrentMatrix().LocalToMaster(loc.data(), mas.data())
        out.append([round(10.0 * mas[i], 4) for i in range(3)])
    return out


FORGET = """
void talaia_forget_last_node(TGeoNavigator *nav) {
   static TClass *c = TClass::GetClass("TGeoNavigator");
   static Long_t last = c->GetDataMemberOffset("fLastNode");
   static Long_t next = c->GetDataMemberOffset("fNextNode");
   *reinterpret_cast<TGeoNode **>(reinterpret_cast<char *>(nav) + last) = nullptr;
   *reinterpret_cast<TGeoNode **>(reinterpret_cast<char *>(nav) + next) = nullptr;
}
"""


def fresh_state(ROOT, geo, nav, rng):
    """A function that puts the navigator back as it is before its first search.

    Between overlapping MANY nodes of equal depth, FindNode prefers the node it found
    last (TGeoNavigator::FindInCluster gives priority to fLastNode and fNextNode), and
    that choice also outlives ResetState. Measured on tank.C: a point in tp and tp1 is
    in tp (the first defined) on a fresh navigator, in tp1 after any point found in
    tp1. The rule we compare with is the history-free one, so before each point the
    two members are cleared (through TClass offsets: they have no setter) and a point
    of the top volume's own material is searched, which resets the rest.
    """
    if not hasattr(ROOT, "talaia_forget_last_node"):
        ROOT.gInterpreter.Declare(FORGET)
    top = geo.GetTopVolume().GetShape()
    o = top.GetOrigin()
    half = [top.GetDX(), top.GetDY(), top.GetDZ()]
    rest = None
    for k in range(2000):
        if k < 8:
            q = [o[i] + (0.999 if (k >> i) & 1 else -0.999) * half[i] for i in range(3)]
        else:
            q = [o[i] + (2 * rng.random() - 1) * half[i] for i in range(3)]
        nav.CdTop()
        if geo.FindNode(*q) is not None and not geo.IsOutside() and nav.GetLevel() == 0:
            rest = q
            break

    def forget():
        ROOT.talaia_forget_last_node(nav)
        if rest is not None:
            nav.CdTop()
            geo.FindNode(*rest)
            ROOT.talaia_forget_last_node(nav)

    return forget


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=pathlib.Path, help=".gdml, .root or .C")
    ap.add_argument("-n", type=int, default=20000, help="points per file")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("points"),
                    help="output directory (default: ./points)")
    args = ap.parse_args()

    import ROOT
    args.out.mkdir(parents=True, exist_ok=True)
    # One input per run: a macro may not build a second geometry in the same process.
    for path in [args.input]:
        rng = random.Random(f"{args.seed}:{path.name}")
        geo = load(path)
        nav = geo.GetCurrentNavigator()
        top = geo.GetTopVolume().GetShape()
        o = top.GetOrigin()
        half = [top.GetDX(), top.GetDY(), top.GetDZ()]
        pts = [[round(10.0 * (o[i] + (2 * rng.random() - 1) * 1.05 * half[i]), 4)
                for i in range(3)] for _ in range(args.n // 2)]
        pts += box_points(ROOT, nav, rng, args.n - len(pts))
        forget = fresh_state(ROOT, geo, nav, rng)
        lines = [f"# ROOT {ROOT.gROOT.GetVersion()} on {path.name}, seed {args.seed}"]
        for x, y, z in pts:
            # FindNode searches from the navigator's current node: from inside a daughter
            # it would find the daughter's part outside its mother. Start from the top.
            forget()
            nav.CdTop()
            node = geo.FindNode(x / 10.0, y / 10.0, z / 10.0)
            if node is None or geo.IsOutside():
                lines.append(f"point {x} {y} {z} outside")
                continue
            level = nav.GetLevel()
            nodes = [nav.GetMother(level - i) for i in range(level + 1)]
            # Percent-encoded: names may hold spaces or slashes (alice2.root).
            vols = [quote(n.GetVolume().GetName(), safe="") for n in nodes]
            copies = ",".join(str(n.GetNumber()) for n in nodes[1:]) or "-"
            m = nav.GetCurrentMatrix()
            r = m.GetRotationMatrix()
            t = m.GetTranslation()
            nums = [f"{r[i]:.15g}" for i in range(9)] + [f"{10.0 * t[i]:.15g}" for i in range(3)]
            lines.append(f"point {x} {y} {z} {level} {'/'.join(vols)} {copies} {' '.join(nums)}")
        out = args.out / f"{path.stem}.points"
        out.write_text("\n".join(lines) + "\n")
        print(f"{out}: {len(pts)} points")
    sys.stdout.flush()
    # PyROOT and ROOT both own the geometry's objects; skip the teardown that crashes.
    os._exit(0)


if __name__ == "__main__":
    main()
