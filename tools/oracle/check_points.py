#!/usr/bin/env python3
"""Confirm the points of `talaia check --format json` with ROOT's own shapes (design.md,
section 11; milestone 4).

    source <SALOME>/env_launch.sh
    python3 tools/oracle/check_points.py in.{root,gdml,C} check.json [-o out.tsv]

For each problem, its point (mm, in the mother's frame) is taken into each daughter's
frame through ROOT's node matrices (the daughters' names below the mother, as talaia
prints them: `A_1[1]/B_2[2]` through assemblies) and asked of ROOT's `Contains`:

- an overlap is confirmed when both daughters contain the point;
- a protrusion when the daughter contains it and the mother's shape does not.

Prints the counts by verdict; with -o, one row per problem.
"""

import argparse
import json
import os
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "root-export"))
from export import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input")
    ap.add_argument("check")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    import ROOT

    geo = load(a.input)
    d = json.load(open(a.check))
    problems = d["problems"] + d.get("many", [])
    # ROOT repeats volume names (d0.root: division cells and copies), and node names
    # within a volume: every one of the name is tried.
    volumes = {}
    for v in geo.GetListOfVolumes():
        volumes.setdefault(v.GetName(), []).append(v)
    master = ROOT.std.vector("double")(3)
    local = ROOT.std.vector("double")(3)

    def to_local(vol, chain, p):
        """Every way of following chain's names from vol: (volume, the point p, cm, in its
        frame)."""
        out = [(vol, p)]
        for step in chain.split("/"):
            name = step.rsplit("[", 1)[0]
            nxt = []
            for v, q in out:
                for k in range(v.GetNdaughters()):
                    node = v.GetNode(k)
                    if node.GetName() != name:
                        continue
                    for i in range(3):
                        master[i] = q[i]
                    node.MasterToLocal(master.data(), local.data())
                    nxt.append((node.GetVolume(), [local[i] for i in range(3)]))
            out = nxt
        return out

    def contains(v, q):
        for i in range(3):
            master[i] = q[i]
        return bool(v.GetShape().Contains(master.data()))

    def verdict_in(mother, pr, p):
        ins = []
        for c in pr["daughters"]:
            ways = to_local(mother, c, p)
            if not ways:
                return "no such node"
            ins.append(any(contains(v, q) for v, q in ways))
        if pr["kind"] == "overlap":
            return "confirmed" if all(ins) else "not in both"
        out = not contains(mother, p)
        return "confirmed" if ins[0] and out else (
            "not in daughter" if not ins[0] else "inside mother")

    verdicts = Counter()
    rows = []
    for pr in problems:
        mothers = volumes.get(pr["volume"], [])
        p = [x / 10.0 for x in pr["point"]]
        if not mothers:
            verdict = "no such volume"
        else:
            # The best verdict over the volumes of that name.
            got = [verdict_in(m, pr, p) for m in mothers]
            verdict = "confirmed" if "confirmed" in got else got[0]
        verdicts[verdict] += 1
        rows.append((verdict, pr["kind"], pr["volume"], " ".join(pr["daughters"]),
                     pr["depth"], *pr["point"]))
    for k, n in verdicts.most_common():
        print(f"{n:8d}  {k}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("verdict\tkind\tvolume\tdaughters\tdepth_mm\tx\ty\tz\n")
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
