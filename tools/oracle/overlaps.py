#!/usr/bin/env python3
"""TGeoChecker's overlaps and extrusions of a geometry, as a table to compare with
`talaia check` (design.md, section 7; milestone 4).

    source <SALOME>/env_launch.sh
    python3 tools/oracle/overlaps.py in.{root,gdml,C} [--ovlp 1e-4] [--sample N] -o out.tsv

ROOT's `TGeoManager::CheckOverlaps(ovlp, option)` checks each volume once: its daughters
against each other and against it, from points on their surfaces (the vertices of their
meshes, or N random points per volume with --sample, ROOT's option "s"). `ovlp` is ROOT's
threshold, in cm (ROOT's default 0.1 cm; here 1e-4 cm = 1e-3 mm, talaia's default).

Each row: kind (overlap or extrusion), the mother volume, the two nodes (an extrusion's
first is empty: the mother itself; through assemblies, a path of nodes `A_1/B_2`), the largest distance found (mm), the first point
ROOT marked (mm, in the mother's frame) and ROOT's title. Names are percent-encoded.

ROOT's distance is how far a point of one surface reaches into the other solid (or out
of the mother); talaia's depth is the thickness of the region. They agree for slabs.
"""

import argparse
import os
import pathlib
import sys
import time
from urllib.parse import quote

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "root-export"))
from export import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input")
    ap.add_argument("--ovlp", type=float, default=1e-4, help="threshold, cm")
    ap.add_argument("--sample", type=int, default=0, help="random points per volume")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    import ROOT

    geo = load(a.input)
    geo.SetNsegments(60)
    option = f"s{a.sample}" if a.sample else ""
    t = time.time()
    geo.CheckOverlaps(a.ovlp, option)
    took = time.time() - t
    rows = []
    for ov in geo.GetListOfOverlaps():
        # ROOT's TGeoOverlap: the title is "M extruded by: M/node" or
        # "M/node1 overlapping M/node2"; the first volume is the mother (extrusion) or
        # the first node's volume; the markers are points found, in the mother's frame.
        title = ov.GetTitle()
        if ov.IsExtrusion():
            kind = "extrusion"
            mother, _, b1 = title.partition(" extruded by: ")
            n1, n2 = "", b1.removeprefix(mother + "/")
        else:
            kind = "overlap"
            # Paths go through assemblies: the mother is the first name.
            l1, _, l2 = title.partition(" overlapping ")
            mother = l1.partition("/")[0]
            n1, n2 = l1.removeprefix(mother + "/"), l2.removeprefix(mother + "/")
        pm = ov.GetPolyMarker()
        pt = [10.0 * pm.GetP()[i] for i in range(3)] if pm and pm.GetN() > 0 else [float("nan")] * 3
        rows.append((kind, mother, n1, n2, 10.0 * ov.GetOverlap(), pt, title))
    rows.sort(key=lambda r: -r[4])
    with open(a.out, "w") as f:
        f.write(f"# {a.input} ovlp={a.ovlp} cm option={option!r} {took:.1f} s\n")
        f.write("kind\tmother\tnode1\tnode2\tdepth_mm\tx\ty\tz\ttitle\n")
        for r in rows:
            f.write("\t".join([r[0], quote(r[1], safe=""), quote(r[2], safe=""),
                               quote(r[3], safe=""), repr(r[4])]
                              + [repr(x) for x in r[5]] + [quote(r[6], safe="")]) + "\n")
    print(f"{len(rows)} overlaps and extrusions in {took:.1f} s -> {a.out}", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
