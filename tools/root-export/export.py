#!/usr/bin/env python3
"""PyROOT exporter: a ROOT geometry → `.talaia.json`, read by `talaia-root` (design.md §3.2).

The input is a `.root` file, a `.gdml` file (read by ROOT's own GDML reader) or a `.C`
macro that builds `gGeoManager`. The exporter walks the volumes from the top volume
through ROOT's public API and writes ROOT's own values: lengths in cm, angles in
degrees, densities in g/cm3, node matrices as raw local → mother maps. The meaning of
each value is left to the Rust reader.

    source .../SALOME-9.16.0-native-FD44/env_launch.sh
    python3 tools/root-export/export.py geom.root [-o out.talaia.json] [--allow-unsupported]

The file (format "talaia-root", version 1):

    {"format": "talaia-root", "version": 1, "root": "6.40/02", "source": "geom.root",
     "units": {"length": "cm", "angle": "deg", "density": "g/cm3"},
     "top": <volume>, "shapes": [...], "materials": [...], "volumes": [...]}

- A shape is {"name", "root_class", "kind", ...parameters}. `kind` is one of box, tube,
  cone, ctub, sphere, torus, eltu, para, trd1, trd2, arb8, pcon, pgon, xtru, paraboloid,
  hype, halfspace, composite, scaled, unsupported. Tube and cone stand for their
  segmented classes too (phi1 = 0, phi2 = 360 when whole). arb8 stands for TGeoArb8,
  TGeoTrap and TGeoGtra, by their 8 vertices. unsupported keeps the class's box.
- A matrix is null (identity) or {"r": 9 numbers, row by row, "t": 3 numbers}: a point q
  of the daughter (or operand) is at r·q + t in the mother (or composite).
- A shape ROOT resolves from its mother's parameters (a run-time shape, negative
  parameters) has "runtime": true; ROOT gives each node a resolved copy where it can.
- A volume is {"name", "shape" (null for an assembly), "material", "medium", "nodes",
  "division"}; a node {"name", "copy", "volume", "matrix", "many"}, in the mother's
  order. Division copies (TGeoNodeOffset) are written as plain nodes, each with its own
  matrix and volume; "division" keeps the pattern as information.

Shapes and volumes are told apart by object, not by name or number: division cells of a
TGeoVolumeMulti share both.
"""

import sys

if (
    __name__ == "__main__"
    and not getattr(sys.flags, "safe_path", False)
    and not sys.flags.isolated
    and sys.path
):
    # Python < 3.11 ignores PYTHONSAFEPATH; drop the prepended script/cwd entry.
    sys.path.pop(0)

import argparse
import json
import os
import pathlib

FORMAT_VERSION = 1


def load(path):
    """Fill gGeoManager from a .root, .gdml or .C file; returns it."""
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    ROOT.TGeoManager.SetVerboseLevel(0)
    path = pathlib.Path(path)
    if path.suffix == ".C":
        ROOT.gROOT.ProcessLine(f'.x {path.resolve()}')
    else:
        ROOT.TGeoManager.Import(str(path))
    geo = ROOT.gGeoManager
    if not geo or not geo.GetTopVolume():
        raise SystemExit(f"{path}: no geometry")
    if not geo.IsClosed():
        geo.CloseGeometry()
    return geo


class Exporter:
    def __init__(self, ROOT, allow_unsupported):
        self.ROOT = ROOT
        self.allow = allow_unsupported
        self.shapes, self.shape_ids = [], {}
        self.materials, self.material_ids = [], {}
        self.volumes, self.volume_ids = [], {}
        self.unsupported = []
        loc = ROOT.std.vector("double")(3)
        mas = ROOT.std.vector("double")(3)
        self._loc, self._mas = loc, mas

    # -- matrices -------------------------------------------------------------------

    def matrix(self, m):
        if m is None or m.IsIdentity():
            return None
        if not m.IsScale():
            r = m.GetRotationMatrix()
            t = m.GetTranslation()
            return {"r": [r[i] for i in range(9)], "t": [t[i] for i in range(3)]}
        # A scale: take the map navigation uses, from the images of the basis.
        img = []
        for q in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]):
            for i in range(3):
                self._loc[i] = q[i]
            m.LocalToMaster(self._loc.data(), self._mas.data())
            img.append([self._mas[i] for i in range(3)])
        t = img[0]
        r = [img[1 + j][i] - t[i] for i in range(3) for j in range(3)]
        return {"r": r, "t": t}

    # -- shapes ---------------------------------------------------------------------

    def shape(self, s):
        key = self.ROOT.addressof(s)
        if key in self.shape_ids:
            return self.shape_ids[key]
        d = self.describe(s)
        d = {"name": s.GetName(), "root_class": s.IsA().GetName(), **d}
        if s.IsRunTimeShape():
            d["runtime"] = True
        self.shape_ids[key] = len(self.shapes)
        self.shapes.append(d)
        if d["kind"] == "unsupported":
            self.unsupported.append(f"{d['root_class']} {d['name']}")
        return self.shape_ids[key]

    def describe(self, s):
        c = s.IsA().GetName()
        if c == "TGeoBBox":
            o = s.GetOrigin()
            return {"kind": "box", "dx": s.GetDX(), "dy": s.GetDY(), "dz": s.GetDZ(),
                    "origin": [o[0], o[1], o[2]]}
        if c == "TGeoTube":
            return {"kind": "tube", "rmin": s.GetRmin(), "rmax": s.GetRmax(),
                    "dz": s.GetDz(), "phi1": 0.0, "phi2": 360.0}
        if c == "TGeoTubeSeg":
            return {"kind": "tube", "rmin": s.GetRmin(), "rmax": s.GetRmax(),
                    "dz": s.GetDz(), "phi1": s.GetPhi1(), "phi2": s.GetPhi2()}
        if c == "TGeoCtub":
            lo, hi = s.GetNlow(), s.GetNhigh()
            return {"kind": "ctub", "rmin": s.GetRmin(), "rmax": s.GetRmax(),
                    "dz": s.GetDz(), "phi1": s.GetPhi1(), "phi2": s.GetPhi2(),
                    "nlow": [lo[i] for i in range(3)], "nhigh": [hi[i] for i in range(3)]}
        if c in ("TGeoCone", "TGeoConeSeg"):
            seg = c == "TGeoConeSeg"
            return {"kind": "cone", "dz": s.GetDz(),
                    "rmin1": s.GetRmin1(), "rmax1": s.GetRmax1(),
                    "rmin2": s.GetRmin2(), "rmax2": s.GetRmax2(),
                    "phi1": s.GetPhi1() if seg else 0.0,
                    "phi2": s.GetPhi2() if seg else 360.0}
        if c == "TGeoSphere":
            return {"kind": "sphere", "rmin": s.GetRmin(), "rmax": s.GetRmax(),
                    "theta1": s.GetTheta1(), "theta2": s.GetTheta2(),
                    "phi1": s.GetPhi1(), "phi2": s.GetPhi2()}
        if c == "TGeoTorus":
            return {"kind": "torus", "r": s.GetR(), "rmin": s.GetRmin(),
                    "rmax": s.GetRmax(), "phi1": s.GetPhi1(), "dphi": s.GetDphi()}
        if c == "TGeoEltu":
            return {"kind": "eltu", "a": s.GetA(), "b": s.GetB(), "dz": s.GetDz()}
        if c == "TGeoPara":
            return {"kind": "para", "x": s.GetX(), "y": s.GetY(), "z": s.GetZ(),
                    "alpha": s.GetAlpha(), "theta": s.GetTheta(), "phi": s.GetPhi()}
        if c == "TGeoTrd1":
            return {"kind": "trd1", "dx1": s.GetDx1(), "dx2": s.GetDx2(),
                    "dy": s.GetDy(), "dz": s.GetDz()}
        if c == "TGeoTrd2":
            return {"kind": "trd2", "dx1": s.GetDx1(), "dx2": s.GetDx2(),
                    "dy1": s.GetDy1(), "dy2": s.GetDy2(), "dz": s.GetDz()}
        if c == "TGeoTrap":
            return {
                "kind": "trap",
                "dz": s.GetDz(),
                "theta": s.GetTheta(),
                "phi": s.GetPhi(),
                "h1": s.GetH1(),
                "bl1": s.GetBl1(),
                "tl1": s.GetTl1(),
                "alpha1": s.GetAlpha1(),
                "h2": s.GetH2(),
                "bl2": s.GetBl2(),
                "tl2": s.GetTl2(),
                "alpha2": s.GetAlpha2(),
            }
        if c in ("TGeoArb8", "TGeoGtra"):
            v = s.GetVertices()
            return {"kind": "arb8", "dz": s.GetDz(),
                    "vertices": [[v[2 * i], v[2 * i + 1]] for i in range(8)]}
        if c in ("TGeoPcon", "TGeoPgon"):
            n = s.GetNz()
            d = {"kind": "pcon", "phi1": s.GetPhi1(), "dphi": s.GetDphi(),
                 "z": [s.GetZ(i) for i in range(n)],
                 "rmin": [s.GetRmin(i) for i in range(n)],
                 "rmax": [s.GetRmax(i) for i in range(n)]}
            if c == "TGeoPgon":
                d["kind"] = "pgon"
                d["nedges"] = s.GetNedges()
            return d
        if c == "TGeoXtru":
            nv, nz = s.GetNvert(), s.GetNz()
            return {"kind": "xtru",
                    "x": [s.GetX(i) for i in range(nv)], "y": [s.GetY(i) for i in range(nv)],
                    "z": [s.GetZ(i) for i in range(nz)],
                    "x0": [s.GetXOffset(i) for i in range(nz)],
                    "y0": [s.GetYOffset(i) for i in range(nz)],
                    "scale": [s.GetScale(i) for i in range(nz)]}
        if c == "TGeoParaboloid":
            return {"kind": "paraboloid", "rlo": s.GetRlo(), "rhi": s.GetRhi(),
                    "dz": s.GetDz()}
        if c == "TGeoHype":
            return {"kind": "hype", "rmin": s.GetRmin(), "rmax": s.GetRmax(),
                    "stin": s.GetStIn(), "stout": s.GetStOut(), "dz": s.GetDz()}
        if c == "TGeoHalfSpace":
            p, n = s.GetPoint(), s.GetNorm()
            return {"kind": "halfspace", "point": [p[i] for i in range(3)],
                    "normal": [n[i] for i in range(3)]}
        if c == "TGeoCompositeShape":
            b = s.GetBoolNode()
            op = {"TGeoUnion": "union", "TGeoSubtraction": "subtraction",
                  "TGeoIntersection": "intersection"}.get(b.IsA().GetName())
            if op is not None:
                return {"kind": "composite", "op": op,
                        "left": self.shape(b.GetLeftShape()),
                        "right": self.shape(b.GetRightShape()),
                        "left_matrix": self.matrix(b.GetLeftMatrix()),
                        "right_matrix": self.matrix(b.GetRightMatrix())}
        if c == "TGeoScaledShape":
            sc = s.GetScale().GetScale()
            return {"kind": "scaled", "shape": self.shape(s.GetShape()),
                    "scale": [sc[0], sc[1], sc[2]]}
        o = s.GetOrigin()
        return {"kind": "unsupported", "dx": s.GetDX(), "dy": s.GetDY(), "dz": s.GetDZ(),
                "origin": [o[0], o[1], o[2]]}

    # -- materials ------------------------------------------------------------------

    def material(self, m):
        key = self.ROOT.addressof(m)
        if key in self.material_ids:
            return self.material_ids[key]
        d = {"name": m.GetName(), "density": m.GetDensity(), "a": m.GetA(), "z": m.GetZ(),
             "state": int(m.GetState()), "temperature": m.GetTemperature(),
             "elements": []}
        if m.IsMixture():
            w = m.GetWmixt()
            for i in range(m.GetNelements()):
                e = m.GetElement(i)
                d["elements"].append({"name": e.GetName(), "z": e.Z(), "a": e.A(),
                                      "w": w[i]})
        self.material_ids[key] = len(self.materials)
        self.materials.append(d)
        return self.material_ids[key]

    # -- volumes --------------------------------------------------------------------

    def run(self, top):
        """Volumes from the top, each once, in the order they are first reached."""
        self.volume_ids[self.ROOT.addressof(top)] = 0
        self.volumes.append(None)
        todo = [top]
        k = 0
        while k < len(todo):
            v = todo[k]
            k += 1
            nodes = []
            for i in range(v.GetNdaughters()):
                n = v.GetNode(i)
                d = n.GetVolume()
                key = self.ROOT.addressof(d)
                if key not in self.volume_ids:
                    self.volume_ids[key] = len(self.volumes)
                    self.volumes.append(None)
                    todo.append(d)
                nodes.append({"name": n.GetName(), "copy": n.GetNumber(),
                              "volume": self.volume_ids[key],
                              "matrix": self.matrix(n.GetMatrix()),
                              "many": bool(n.IsOverlapping())})
            med = v.GetMedium()
            asm = bool(v.IsAssembly())
            f = v.GetFinder()
            self.volumes[self.volume_ids[self.ROOT.addressof(v)]] = {
                "name": v.GetName(),
                "shape": None if asm else self.shape(v.GetShape()),
                "material": None if asm or not med else self.material(med.GetMaterial()),
                "medium": med.GetName() if med else None,
                "nodes": nodes,
                "division": None if not f else {
                    "finder": f.IsA().GetName(), "axis": f.GetDivAxis(),
                    "ndiv": f.GetNdiv(), "start": f.GetStart(), "step": f.GetStep()},
            }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=pathlib.Path, help=".root, .gdml or .C")
    ap.add_argument("-o", "--output", type=pathlib.Path,
                    help="default: <input stem>.talaia.json in the current directory")
    ap.add_argument("--allow-unsupported", action="store_true",
                    help="write shapes the format does not describe, by their box")
    args = ap.parse_args()

    import ROOT
    geo = load(args.input)
    ex = Exporter(ROOT, args.allow_unsupported)
    ex.run(geo.GetTopVolume())
    if ex.unsupported and not args.allow_unsupported:
        print(f"{args.input}: {len(ex.unsupported)} unsupported shapes "
              f"(--allow-unsupported writes them by their box):", file=sys.stderr)
        for u in ex.unsupported[:20]:
            print(f"  {u}", file=sys.stderr)
        sys.stderr.flush()
        os._exit(1)
    out = args.output or pathlib.Path(args.input.stem + ".talaia.json")
    doc = {"format": "talaia-root", "version": FORMAT_VERSION,
           "root": ROOT.gROOT.GetVersion(), "source": args.input.name,
           "units": {"length": "cm", "angle": "deg", "density": "g/cm3"},
           "top": 0, "shapes": ex.shapes, "materials": ex.materials,
           "volumes": ex.volumes}
    with open(out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    nodes = sum(len(v["nodes"]) for v in ex.volumes)
    print(f"{out}: {len(ex.volumes)} volumes, {nodes} nodes, {len(ex.shapes)} shapes, "
          f"{len(ex.materials)} materials"
          + (f", {len(ex.unsupported)} unsupported" if ex.unsupported else ""))
    sys.stdout.flush()
    # PyROOT and ROOT both own the geometry's objects; skip the teardown that crashes.
    os._exit(0)


if __name__ == "__main__":
    main()
