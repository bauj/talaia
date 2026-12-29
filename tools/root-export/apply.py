#!/usr/bin/env python3
"""Apply a Talaia `.edits.json` placement edit list to a ROOT geometry file.

    source /storage/salome_platform/devel/SALOME-9.16.0-native-FD44/INSTALL/root/bin/thisroot.sh
    python3 tools/root-export/apply.py input.root input.edits.json -o output.root [--force]
"""

import sys

if (
    __name__ == "__main__"
    and not getattr(sys.flags, "safe_path", False)
    and not sys.flags.isolated
    and sys.path
):
    sys.path.pop(0)

import argparse
import array
import json
import os
import pathlib


def load_geo(path):
    import ROOT

    ROOT.gROOT.SetBatch(True)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    ROOT.TGeoManager.SetVerboseLevel(0)
    ROOT.TGeoManager.Import(str(path))
    geo = ROOT.gGeoManager
    if not geo or not geo.GetTopVolume():
        raise SystemExit(f"{path}: no geometry")
    geo.UnlockGeometry()
    return ROOT, geo


def find_node(mother_vol, node_name, copy_num):
    """Find a daughter TGeoNode in `mother_vol` by name and copy number."""
    nodes = mother_vol.GetNodes()
    if not nodes:
        return None
    for i in range(nodes.GetEntriesFast()):
        nd = nodes.At(i)
        if nd and nd.GetName() == node_name and nd.GetNumber() == copy_num:
            return nd
    # Fallback: match by name alone if copy numbers were renumbered.
    matches = []
    for i in range(nodes.GetEntriesFast()):
        nd = nodes.At(i)
        if nd and nd.GetName() == node_name:
            matches.append(nd)
    if len(matches) == 1:
        return matches[0]
    return None


def matrix_from_node(ROOT, node):
    m = node.GetMatrix()
    if m is None or m.IsIdentity():
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]
    if not m.IsScale():
        r = m.GetRotationMatrix()
        t = m.GetTranslation()
        return [r[i] for i in range(9)], [t[i] for i in range(3)]
    loc = ROOT.std.vector("double")(3)
    mas = ROOT.std.vector("double")(3)
    img = []
    for q in ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]):
        for i in range(3):
            loc[i] = q[i]
        m.LocalToMaster(loc.data(), mas.data())
        img.append([mas[i] for i in range(3)])
    t = img[0]
    r = [img[1 + j][i] - t[i] for i in range(3) for j in range(3)]
    return r, t


def matrices_close(r1, t1, r2, t2, r_tol=1e-5, t_tol=1e-4):
    return all(abs(a - b) <= r_tol for a, b in zip(r1, r2)) and all(
        abs(a - b) <= t_tol for a, b in zip(t1, t2)
    )


def make_hmatrix(ROOT, mat_dict, name):
    h = ROOT.TGeoHMatrix(name)
    ROOT.SetOwnership(h, False)
    r_arr = array.array("d", mat_dict["r"])
    t_arr = array.array("d", mat_dict["t"])
    h.SetRotation(r_arr)
    h.SetTranslation(t_arr)
    return h


def clone_volume_deep(ROOT, orig, new_name):
    """Create an independent clone of `orig` with its own daughter TGeoNode objects."""
    if orig.IsAssembly():
        new_vol = ROOT.TGeoVolumeAssembly(new_name)
    else:
        new_vol = ROOT.TGeoVolume(new_name, orig.GetShape(), orig.GetMedium())
    ROOT.SetOwnership(new_vol, False)
    nodes = orig.GetNodes()
    if nodes:
        for i in range(nodes.GetEntriesFast()):
            nd = nodes.At(i)
            if not nd:
                continue
            m = nd.GetMatrix()
            if m is not None and not m.IsIdentity():
                m_copy = ROOT.TGeoHMatrix(m)
                ROOT.SetOwnership(m_copy, False)
            else:
                m_copy = None
            if nd.IsOverlapping():
                if m_copy is None:
                    new_vol.AddNodeOverlap(nd.GetVolume(), nd.GetNumber())
                else:
                    new_vol.AddNodeOverlap(nd.GetVolume(), nd.GetNumber(), m_copy)
            else:
                if m_copy is None:
                    new_vol.AddNode(nd.GetVolume(), nd.GetNumber())
                else:
                    new_vol.AddNode(nd.GetVolume(), nd.GetNumber(), m_copy)
            added = new_vol.GetNodes().Last()
            if added and added.GetName() != nd.GetName():
                added.SetName(nd.GetName())
    return new_vol


def build_shape(ROOT, name, spec):
    """Construct a fresh TGeoShape from a RootSolid dict (cm, degrees)."""
    k = spec["kind"]
    if k == "box":
        sh = ROOT.TGeoBBox(name, spec["dx"], spec["dy"], spec["dz"])
    elif k == "tube":
        phi1, phi2 = spec["phi1"], spec["phi2"]
        if abs((phi2 - phi1) - 360.0) < 1e-6 and abs(phi1) < 1e-6:
            sh = ROOT.TGeoTube(name, spec["rmin"], spec["rmax"], spec["dz"])
        else:
            sh = ROOT.TGeoTubeSeg(name, spec["rmin"], spec["rmax"], spec["dz"], phi1, phi2)
    elif k == "ctub":
        lo, hi = spec["nlow"], spec["nhigh"]
        sh = ROOT.TGeoCtub(
            name,
            spec["rmin"],
            spec["rmax"],
            spec["dz"],
            spec["phi1"],
            spec["phi2"],
            lo[0],
            lo[1],
            lo[2],
            hi[0],
            hi[1],
            hi[2],
        )
    elif k == "cone":
        phi1, phi2 = spec["phi1"], spec["phi2"]
        if abs((phi2 - phi1) - 360.0) < 1e-6 and abs(phi1) < 1e-6:
            sh = ROOT.TGeoCone(
                name, spec["dz"], spec["rmin1"], spec["rmax1"], spec["rmin2"], spec["rmax2"]
            )
        else:
            sh = ROOT.TGeoConeSeg(
                name,
                spec["dz"],
                spec["rmin1"],
                spec["rmax1"],
                spec["rmin2"],
                spec["rmax2"],
                phi1,
                phi2,
            )
    elif k == "sphere":
        sh = ROOT.TGeoSphere(
            name,
            spec["rmin"],
            spec["rmax"],
            spec["theta1"],
            spec["theta2"],
            spec["phi1"],
            spec["phi2"],
        )
    elif k == "torus":
        sh = ROOT.TGeoTorus(
            name, spec["r"], spec["rmin"], spec["rmax"], spec["phi1"], spec["dphi"]
        )
    elif k == "eltu":
        sh = ROOT.TGeoEltu(name, spec["a"], spec["b"], spec["dz"])
    elif k == "trd2":
        sh = ROOT.TGeoTrd2(
            name, spec["dx1"], spec["dx2"], spec["dy1"], spec["dy2"], spec["dz"]
        )
    elif k == "para":
        sh = ROOT.TGeoPara(
            name, spec["x"], spec["y"], spec["z"], spec["alpha"], spec["theta"], spec["phi"]
        )
    elif k == "trap":
        sh = ROOT.TGeoTrap(
            name,
            spec["dz"],
            spec["theta"],
            spec["phi"],
            spec["h1"],
            spec["bl1"],
            spec["tl1"],
            spec["alpha1"],
            spec["h2"],
            spec["bl2"],
            spec["tl2"],
            spec["alpha2"],
        )
    elif k == "arb8":
        flat = array.array("d", [c for v in spec["vertices"] for c in v])
        sh = ROOT.TGeoArb8(name, spec["dz"], flat)
    elif k == "pcon":
        sh = ROOT.TGeoPcon(name, spec["phi1"], spec["dphi"], len(spec["z"]))
        for i, (z, rmin, rmax) in enumerate(zip(spec["z"], spec["rmin"], spec["rmax"])):
            sh.DefineSection(i, z, rmin, rmax)
    elif k == "pgon":
        sh = ROOT.TGeoPgon(
            name, spec["phi1"], spec["dphi"], spec["nedges"], len(spec["z"])
        )
        for i, (z, rmin, rmax) in enumerate(zip(spec["z"], spec["rmin"], spec["rmax"])):
            sh.DefineSection(i, z, rmin, rmax)
    elif k == "xtru":
        sh = ROOT.TGeoXtru(len(spec["z"]))
        sh.SetName(name)
        xs = array.array("d", spec["x"])
        ys = array.array("d", spec["y"])
        sh.DefinePolygon(len(spec["x"]), xs, ys)
        for i, (z, x0, y0, sc) in enumerate(
            zip(spec["z"], spec["x0"], spec["y0"], spec["scale"])
        ):
            sh.DefineSection(i, z, x0, y0, sc)
    elif k == "hype":
        sh = ROOT.TGeoHype(
            name, spec["rmin"], spec["rmax"], spec["stin"], spec["stout"], spec["dz"]
        )
    elif k == "paraboloid":
        sh = ROOT.TGeoParaboloid(name, spec["rlo"], spec["rhi"], spec["dz"])
    else:
        raise SystemExit(f"unsupported ROOT solid kind {k!r}")
    ROOT.SetOwnership(sh, False)
    return sh


def clone_shape(ROOT, orig_shape, new_name):
    """Clone a TGeoShape under `new_name`."""
    sh = orig_shape.Clone(new_name)
    ROOT.SetOwnership(sh, False)
    return sh


def apply_edits(ROOT, geo, edits_data, force=False):
    if edits_data.get("format") != "talaia-edits":
        raise SystemExit(f"unexpected edit file format: {edits_data.get('format')!r}")
    if edits_data.get("version") != 1:
        raise SystemExit(f"unsupported edit file version: {edits_data.get('version')!r}")

    for idx, edit in enumerate(edits_data.get("edits", [])):
        kind = edit.get("kind")
        if kind == "make_unique":
            steps = edit["steps"]
            cloned = edit["cloned"]
            if len(steps) != len(cloned):
                raise SystemExit(f"edit #{idx}: make_unique steps/cloned length mismatch")
            cloned_vols = []
            for pair in cloned:
                orig = geo.GetVolume(pair["from"])
                if not orig:
                    raise SystemExit(
                        f"edit #{idx}: volume {pair['from']!r} not found in ROOT geometry"
                    )
                new_vol = clone_volume_deep(ROOT, orig, pair["to"])
                cloned_vols.append(new_vol)
            for k, step in enumerate(steps):
                mother_name = step["mother"] if k == 0 else cloned[k - 1]["to"]
                mother = geo.GetVolume(mother_name)
                if not mother:
                    raise SystemExit(
                        f"edit #{idx}: mother volume {mother_name!r} not found"
                    )
                nd = find_node(mother, step["node"], step["copy"])
                if not nd:
                    raise SystemExit(
                        f"edit #{idx}: node {step['node']!r} (copy {step['copy']}) "
                        f"not found in {mother_name!r}"
                    )
                nd.SetVolume(cloned_vols[k])
            cs = edit.get("cloned_solid")
            if cs:
                target_vol = cloned_vols[-1] if cloned_vols else geo.GetVolume(cs["owner"])
                if not target_vol:
                    raise SystemExit(f"edit #{idx}: cloned_solid owner not found")
                new_sh = clone_shape(ROOT, target_vol.GetShape(), cs["to"])
                target_vol.SetShape(new_sh)
        elif kind == "move_placement":
            mother = geo.GetVolume(edit["mother"])
            if not mother:
                raise SystemExit(
                    f"edit #{idx}: mother volume {edit['mother']!r} not found"
                )
            nd = find_node(mother, edit["node"], edit["copy"])
            if not nd:
                raise SystemExit(
                    f"edit #{idx}: node {edit['node']!r} (copy {edit['copy']}) "
                    f"not found in {edit['mother']!r}"
                )
            cur_r, cur_t = matrix_from_node(ROOT, nd)
            old_m = edit["old_matrix"]
            if not force and not matrices_close(cur_r, cur_t, old_m["r"], old_m["t"]):
                raise SystemExit(
                    f"edit #{idx}: matrix mismatch on {edit['mother']}/{edit['node']} "
                    f"(use --force to override)\n"
                    f"  expected t={old_m['t']}, found t={cur_t}"
                )
            new_h = make_hmatrix(ROOT, edit["new_matrix"], f"talaia_edit_{idx}")
            new_h.RegisterYourself()
            nd.SetMatrix(new_h)
        elif kind == "set_solid":
            solid_name = edit["solid"]
            spec = edit["new_solid"]
            vols = geo.GetListOfVolumes()
            matched = 0
            if spec.get("kind") == "composite":
                new_left = make_hmatrix(ROOT, spec["left_matrix"], f"talaia_bool_l_{idx}")
                new_right = make_hmatrix(ROOT, spec["right_matrix"], f"talaia_bool_r_{idx}")
                new_left.RegisterYourself()
                new_right.RegisterYourself()
                for i in range(vols.GetEntriesFast()):
                    v = vols.At(i)
                    if not (v and not v.IsAssembly() and v.GetShape()):
                        continue
                    sh = v.GetShape()
                    if sh.GetName() == solid_name and sh.InheritsFrom("TGeoCompositeShape"):
                        bn = sh.GetBoolNode()
                        op_cls = bn.IsA().GetName()
                        ctor = getattr(ROOT, op_cls)
                        new_bn = ctor(bn.GetLeftShape(), bn.GetRightShape(), new_left, new_right)
                        ROOT.SetOwnership(new_bn, False)
                        new_cs = ROOT.TGeoCompositeShape(solid_name, new_bn)
                        ROOT.SetOwnership(new_cs, False)
                        v.SetShape(new_cs)
                        matched += 1
            else:
                new_sh = build_shape(ROOT, solid_name, spec)

                def replace_in_composite(sh):
                    if not sh or not sh.InheritsFrom("TGeoCompositeShape"):
                        return None
                    bn = sh.GetBoolNode()
                    ls = bn.GetLeftShape()
                    rs = bn.GetRightShape()
                    changed = False
                    if ls and ls.GetName() == solid_name:
                        ls = new_sh
                        changed = True
                    else:
                        sub_l = replace_in_composite(ls)
                        if sub_l is not None:
                            ls = sub_l
                            changed = True
                    if rs and rs.GetName() == solid_name:
                        rs = new_sh
                        changed = True
                    else:
                        sub_r = replace_in_composite(rs)
                        if sub_r is not None:
                            rs = sub_r
                            changed = True
                    if not changed:
                        return None
                    ctor = getattr(ROOT, bn.IsA().GetName())
                    new_bn = ctor(ls, rs, bn.GetLeftMatrix(), bn.GetRightMatrix())
                    ROOT.SetOwnership(new_bn, False)
                    new_cs = ROOT.TGeoCompositeShape(sh.GetName(), new_bn)
                    ROOT.SetOwnership(new_cs, False)
                    return new_cs

                for i in range(vols.GetEntriesFast()):
                    v = vols.At(i)
                    if not (v and not v.IsAssembly() and v.GetShape()):
                        continue
                    sh = v.GetShape()
                    if sh.GetName() == solid_name:
                        v.SetShape(new_sh)
                        matched += 1
                    elif sh.InheritsFrom("TGeoCompositeShape"):
                        updated = replace_in_composite(sh)
                        if updated is not None:
                            v.SetShape(updated)
                            matched += 1
            if matched == 0:
                raise SystemExit(
                    f"edit #{idx}: no volume with shape {solid_name!r} found in ROOT geometry"
                )
        else:
            raise SystemExit(f"edit #{idx}: unknown edit kind {kind!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input_root", type=pathlib.Path, help="Original .root geometry file")
    ap.add_argument("edits_json", type=pathlib.Path, help="Talaia .edits.json file")
    ap.add_argument("-o", "--output", type=pathlib.Path, required=True, help="Output .root file")
    ap.add_argument(
        "--force",
        action="store_true",
        help="Apply moves even if old_matrix does not match the input .root file",
    )
    args = ap.parse_args()

    edits_data = json.loads(args.edits_json.read_text(encoding="utf-8"))
    ROOT, geo = load_geo(args.input_root)
    apply_edits(ROOT, geo, edits_data, force=args.force)
    geo.Export(str(args.output))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
