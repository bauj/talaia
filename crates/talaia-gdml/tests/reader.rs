//! The GDML reader: values, defines, names, notices, spans and errors.

use std::f64::consts::PI;

use talaia_gdml::{
    Axis, BoolOp, Component, Composition, Document, ElementKind, Shape, State, VolumeKind, read_str,
};

/// A document around `defines`, `solids` and the world's `physvols`, plus extra volumes.
fn gdml(defines: &str, solids: &str, volumes: &str, physvols: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
 <define>
{defines}
 </define>
 <materials>
  <material name="Vac" Z="1"><D value="1e-20"/><atom value="1.008"/></material>
 </materials>
 <solids>
  <box name="WorldBox" x="1" y="1" z="1" lunit="m"/>
{solids}
 </solids>
 <structure>
{volumes}
  <volume name="World"><materialref ref="Vac"/><solidref ref="WorldBox"/>
{physvols}
  </volume>
 </structure>
 <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#
    )
}

fn read(s: &str) -> Document {
    read_str(s).unwrap_or_else(|e| panic!("{e}\n{s}"))
}

fn shape<'a>(doc: &'a Document, name: &str) -> &'a Shape {
    &doc.solids.iter().find(|s| s.name == name).unwrap().shape
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn every_solid_with_units_and_expressions() {
    let solids = r#"
  <box name="b" x="2*cm" y="LEN" z="LEN/2" lunit="mm"/>
  <tube name="t" rmin="1" rmax="2" z="3" deltaphi="90" aunit="deg" lunit="cm"/>
  <cone name="c" rmin1="1" rmax1="2" rmin2="3" rmax2="4" z="5" startphi="0.5" deltaphi="1"/>
  <sphere name="s" rmax="10" deltaphi="360" starttheta="10" deltatheta="80" aunit="deg"/>
  <torus name="to" rmin="1" rmax="2" rtor="10" deltaphi="pi"/>
  <eltube name="e" dx="1" dy="2" dz="3"/>
  <ellipsoid name="el" ax="1" by="2" cz="3" zcut2="2.5"/>
  <trd name="td" x1="1" x2="2" y1="3" y2="4" z="5"/>
  <para name="pa" x="1" y="2" z="3" alpha="10" theta="20" phi="30" aunit="deg"/>
  <trap name="tp" z="1" theta="0.1" phi="0.2" y1="2" x1="3" x2="4" alpha1="0.3"
        y2="5" x3="6" x4="7" alpha2="0.4"/>
  <arb8 name="a8" v1x="1" v1y="2" v2x="3" v2y="4" v3x="5" v3y="6" v4x="7" v4y="8"
        v5x="9" v5y="10" v6x="11" v6y="12" v7x="13" v7y="14" v8x="15" v8y="16" dz="17"/>
  <intersection name="i"><first ref="b"/><second ref="t"/></intersection>"#;
    let doc = read(&gdml(
        r#"  <constant name="LEN" value="3*mm"/>"#,
        solids,
        "",
        "",
    ));

    assert_eq!(
        *shape(&doc, "b"),
        Shape::Box {
            x: 20.0,
            y: 3.0,
            z: 1.5
        }
    );
    let Shape::Tube {
        rmin,
        rmax,
        z,
        startphi,
        deltaphi,
    } = *shape(&doc, "t")
    else {
        panic!()
    };
    assert_eq!((rmin, rmax, z, startphi), (10.0, 20.0, 30.0, 0.0));
    assert!(close(deltaphi, PI / 2.0));
    assert!(matches!(
        shape(&doc, "c"),
        Shape::Cone {
            rmin2: 3.0,
            startphi: 0.5,
            deltaphi: 1.0,
            ..
        }
    ));
    let Shape::Sphere {
        starttheta,
        deltatheta,
        deltaphi,
        ..
    } = *shape(&doc, "s")
    else {
        panic!()
    };
    assert!(close(starttheta, PI / 18.0) && close(deltatheta, 80.0 * PI / 180.0));
    assert!(close(deltaphi, 2.0 * PI));
    assert!(
        matches!(shape(&doc, "to"), Shape::Torus { rtor: 10.0, deltaphi, .. } if close(*deltaphi, PI))
    );
    assert_eq!(
        *shape(&doc, "e"),
        Shape::Eltube {
            dx: 1.0,
            dy: 2.0,
            dz: 3.0
        }
    );
    assert_eq!(
        *shape(&doc, "el"),
        Shape::Ellipsoid {
            ax: 1.0,
            by: 2.0,
            cz: 3.0,
            zcut1: None,
            zcut2: Some(2.5)
        }
    );
    assert_eq!(
        *shape(&doc, "td"),
        Shape::Trd {
            x1: 1.0,
            x2: 2.0,
            y1: 3.0,
            y2: 4.0,
            z: 5.0
        }
    );
    assert!(matches!(shape(&doc, "pa"), Shape::Para { alpha, .. } if close(*alpha, PI / 18.0)));
    assert!(matches!(
        shape(&doc, "tp"),
        Shape::Trap {
            x4: 7.0,
            alpha2: 0.4,
            ..
        }
    ));
    let Shape::Arb8 { vertices, dz } = shape(&doc, "a8") else {
        panic!()
    };
    assert_eq!(
        (vertices[0], vertices[7], *dz),
        ([1.0, 2.0], [15.0, 16.0], 17.0)
    );
    let Shape::Boolean(b) = shape(&doc, "i") else {
        panic!()
    };
    assert_eq!(b.op, BoolOp::Intersection);
    assert_eq!(doc.solids[b.first].name, "b");
    assert_eq!(doc.solids[b.second].name, "t");
}

#[test]
fn defines_refs_and_spans() {
    let defines = r#"
  <constant name="HALF" value="0.5"/>
  <variable name="n" value="4"/>
  <quantity name="len" type="length" value="2" unit="cm"/>
  <expression name="twice">2*len</expression>
  <position name="p" x="twice" y="-len" z="HALF" unit="mm"/>
  <rotation name="r" x="90" y="0" z="n*10" unit="deg"/>
  <scale name="flip" x="1" y="-1" z="1"/>"#;
    let volumes = r#"  <volume name="v"><materialref ref="Vac"/><solidref ref="b"/></volume>"#;
    let physvols = r#"   <physvol name="pv" copynumber="n+1"><volumeref ref="v"/>
    <positionref ref="p"/><rotationref ref="r"/><scaleref ref="flip"/></physvol>
   <physvol><volumeref ref="v"/><position name="q" x="1" unit="cm"/></physvol>"#;
    let src = gdml(
        defines,
        r#"  <box name="b" x="len" y="len" z="len"/>"#,
        volumes,
        physvols,
    );
    let doc = read(&src);

    let world = &doc.volumes[doc.world];
    assert_eq!(world.name, "World");
    let pv = &world.physvols[0];
    assert_eq!((pv.name.as_deref(), pv.copy_number), (Some("pv"), 5));
    assert_eq!(doc.volumes[pv.volume].name, "v");
    let p = &pv.placement;
    assert_eq!(p.position, [40.0, -20.0, 0.5]);
    assert!(close(p.rotation[0], PI / 2.0) && close(p.rotation[2], 40.0 * PI / 180.0));
    assert_eq!(p.scale, [1.0, -1.0, 1.0]);
    // A ref's source is the <define> entry it names.
    let ps = p.position_src.as_ref().unwrap();
    assert!(src[ps.span.clone()].starts_with(r#"<position name="p""#));
    assert_eq!(&src[ps.attr("x").unwrap().clone()], "twice");
    let pv2 = &world.physvols[1];
    assert_eq!((pv2.name.as_deref(), pv2.copy_number), (None, 0));
    assert_eq!(pv2.placement.position, [10.0, 0.0, 0.0]);
    assert_eq!(
        &src[pv2.placement.position_src.as_ref().unwrap().span.clone()],
        r#"<position name="q" x="1" unit="cm"/>"#
    );
    // Solid and volume spans cover their elements.
    let b = doc.solids.iter().find(|s| s.name == "b").unwrap();
    assert_eq!(
        &src[b.src.span.clone()],
        r#"<box name="b" x="len" y="len" z="len"/>"#
    );
    assert_eq!(&src[b.src.attr("y").unwrap().clone()], "len");
    let v = &doc.volumes[pv.volume];
    assert_eq!(&src[v.src.span.clone()], volumes.trim());
    assert!(matches!(&v.kind, VolumeKind::Volume { material, .. } if material == "Vac"));
}

#[test]
fn names_defined_twice_follow_root() {
    // The same solid name twice: each reference takes the latest definition before it.
    let solids = r#"
  <box name="b" x="1" y="1" z="1"/>
  <box name="b" x="2" y="2" z="2"/>"#;
    let volumes = r#"
  <volume name="v"><materialref ref="Vac"/><solidref ref="b"/></volume>
  <volume name="v"><materialref ref="Vac"/><solidref ref="b"/>
   <physvol name="in"><volumeref ref="v"/></physvol></volume>"#;
    let physvols = r#"   <physvol name="pv"><volumeref ref="v"/></physvol>"#;
    let doc = read(&gdml("", solids, volumes, physvols));
    let names: Vec<_> = doc.solids.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["WorldBox", "b", "b_2"]);
    let vnames: Vec<_> = doc.volumes.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(vnames, ["v", "v_2", "World"]);
    // The second `v` places the first one, and the world the second one.
    assert_eq!(doc.volumes[1].physvols[0].volume, 0);
    assert_eq!(doc.volumes[doc.world].physvols[0].volume, 1);
    let VolumeKind::Volume { solid, .. } = doc.volumes[1].kind else {
        panic!()
    };
    assert_eq!(doc.solids[solid].name, "b_2");
    let notes: Vec<_> = doc.notices.iter().map(|n| n.message.as_str()).collect();
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("solid 'b' is defined 2 times")),
        "{notes:?}"
    );
    assert!(
        notes
            .iter()
            .any(|n| n.starts_with("volume 'v' is defined 2 times")),
        "{notes:?}"
    );
}

#[test]
fn notices_for_what_is_not_taken_as_is() {
    let defines = r#"  <matrix name="m" coldim="1" values="1 2"/>"#;
    let volumes = r#"  <volume name="v"><materialref ref="Vac"/><solidref ref="t"/>
   <auxiliary auxtype="SensDet" auxvalue="x"/></volume>"#;
    let doc = read(&gdml(
        defines,
        r#"  <tube name="t" rmax="1" z="2"/>"#,
        volumes,
        "",
    ));
    let notes: Vec<_> = doc.notices.iter().map(|n| n.message.as_str()).collect();
    assert_eq!(notes.len(), 3, "{notes:?}");
    assert!(notes[0].contains("<matrix name='m'> is read and ignored"));
    assert!(notes[1].contains("<tube name='t'> has no deltaphi: taken as a full turn"));
    assert!(notes[2].contains("<auxiliary> in <volume name='v'>"));
    assert!(matches!(shape(&doc, "t"), Shape::Tube { deltaphi, .. } if close(*deltaphi, 2.0 * PI)));
}

#[test]
fn an_assembly_world_as_root_reads_it() {
    let doc = read(
        &gdml("", "", r#"  <assembly name="as"/>"#, "")
            .replace(r#"<world ref="World"/>"#, r#"<world ref="as"/>"#),
    );
    assert_eq!(doc.volumes[doc.world].kind, VolumeKind::Assembly);
    assert!(
        doc.notices
            .iter()
            .any(|n| n.message.contains("is an <assembly>: read as ROOT does"))
    );
}

#[test]
fn assemblies_have_no_solid() {
    let volumes = r#"
  <volume name="v"><materialref ref="Vac"/><solidref ref="b"/></volume>
  <assembly name="as"><physvol name="a1"><volumeref ref="v"/></physvol>
   <physvol name="a2"><volumeref ref="v"/><position name="d" x="5"/></physvol></assembly>"#;
    let physvols = r#"   <physvol name="pa"><volumeref ref="as"/></physvol>"#;
    let doc = read(&gdml(
        "",
        r#"  <box name="b" x="1" y="1" z="1"/>"#,
        volumes,
        physvols,
    ));
    let a = &doc.volumes[1];
    assert_eq!(
        (a.name.as_str(), &a.kind, a.physvols.len()),
        ("as", &VolumeKind::Assembly, 2)
    );
}

/// The error for a document, with its line.
#[test]
fn polycone_planes_in_file_order() {
    let solids = r#"
  <polycone name="up" startphi="10" deltaphi="90" aunit="deg" lunit="cm">
   <zplane z="-1" rmin="0.5" rmax="2"/>
   <zplane z="LEN/100" rmax="2"/>
   <zplane z="LEN/100" rmin="1" rmax="3"/>
   <zplane z="4" rmin="3" rmax="3"/>
  </polycone>
  <polycone name="down" deltaphi="2*pi">
   <zplane z="5" rmax="1"/>
   <zplane z="-5" rmax="2"/>
  </polycone>"#;
    let src = gdml(r#"  <constant name="LEN" value="200"/>"#, solids, "", "");
    let doc = read(&src);
    let Shape::Polycone {
        startphi,
        deltaphi,
        planes,
    } = shape(&doc, "up")
    else {
        panic!("not a polycone")
    };
    assert!(close(*startphi, PI / 18.0) && close(*deltaphi, PI / 2.0));
    // Lengths in mm, z not halved, rmin 0 when absent, a step at equal z kept.
    let zr: Vec<[f64; 3]> = planes.iter().map(|p| [p.z, p.rmin, p.rmax]).collect();
    let want = [
        [-10.0, 5.0, 20.0],
        [20.0, 0.0, 20.0],
        [20.0, 10.0, 30.0],
        [40.0, 30.0, 30.0],
    ];
    for (g, w) in zr.iter().zip(&want) {
        assert!(g.iter().zip(w).all(|(a, b)| close(*a, *b)), "{zr:?}");
    }
    assert_eq!(zr.len(), 4);
    // Each plane keeps its source, for write-back.
    let p1 = &planes[1];
    assert_eq!(&src[p1.src.attr("z").unwrap().clone()], "LEN/100");
    assert!(src[p1.src.span.clone()].starts_with("<zplane"));
    // Decreasing z is kept as written (ROOT reverses it, Geant4 does not).
    let Shape::Polycone {
        startphi,
        deltaphi,
        planes,
    } = shape(&doc, "down")
    else {
        panic!("not a polycone")
    };
    assert_eq!(*startphi, 0.0);
    assert!(close(*deltaphi, 2.0 * PI));
    assert_eq!((planes[0].z, planes[1].z), (5.0, -5.0));
}

#[test]
fn cut_tube_normals_are_unitless() {
    let solids = r#"
  <cutTube name="ct" rmin="1" rmax="5" z="10" startphi="30" deltaphi="90" aunit="deg" lunit="cm"
    lowX="0" lowY="0.6" lowZ="-0.8" highX="0.3" highZ="NZ"/>
  <cutTube name="plain" rmax="5" z="10"/>"#;
    let doc = read(&gdml(
        r#"  <constant name="NZ" value="0.9"/>"#,
        solids,
        "",
        "",
    ));
    let Shape::CutTube {
        rmin,
        rmax,
        z,
        startphi,
        deltaphi,
        low,
        high,
    } = shape(&doc, "ct")
    else {
        panic!("not a cut tube")
    };
    // Lengths in mm and z the full length; normals as written, not scaled by lunit
    // (ROOT scales them) and not normalised; a missing component is 0.
    assert_eq!((*rmin, *rmax, *z), (10.0, 50.0, 100.0));
    assert!(close(*startphi, PI / 6.0) && close(*deltaphi, PI / 2.0));
    assert_eq!((*low, *high), ([0.0, 0.6, -0.8], [0.3, 0.0, 0.9]));
    // No deltaphi is a full turn, as for a tube; no normals are the z axis, as in Geant4.
    let Shape::CutTube {
        deltaphi,
        low,
        high,
        ..
    } = shape(&doc, "plain")
    else {
        panic!("not a cut tube")
    };
    assert!(close(*deltaphi, 2.0 * PI));
    assert_eq!((*low, *high), ([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]));
    let notices: Vec<&str> = doc.notices.iter().map(|n| n.message.as_str()).collect();
    assert!(
        notices
            .iter()
            .any(|m| m.contains("<cutTube name='plain'> has no deltaphi"))
    );
    assert!(
        notices
            .iter()
            .any(|m| m.contains("has no low normal: taken as (0, 0, -1)"))
    );
    assert!(
        notices
            .iter()
            .any(|m| m.contains("has no high normal: taken as (0, 0, 1)"))
    );
}

/// The division of the volume named `name`, expanded.
fn expand(doc: &Document, name: &str) -> (talaia_gdml::Division, talaia_gdml::Expansion) {
    let v = doc.volumes.iter().find(|v| v.name == name).unwrap();
    let VolumeKind::Volume { solid, .. } = v.kind else {
        panic!("an assembly")
    };
    let d = v.divisions[0].clone();
    let e = d.expand(&doc.solids[solid].shape).unwrap();
    (d, e)
}

/// Where the cell's point `q` lands in the mother.
fn to_mother(c: &talaia_gdml::CellCopy, q: [f64; 3]) -> [f64; 3] {
    c.transform.apply_inv(q)
}

#[test]
fn divisions_as_geant4_and_root_expand_them() {
    let solids = r#"
  <box name="slab" x="10" y="2" z="2" lunit="cm"/>
  <tube name="ring" rmin="1" rmax="5" z="2" deltaphi="360" aunit="deg"/>
  <tube name="cell" rmax="1" z="1" deltaphi="1"/>"#;
    let volumes = r#"
  <volume name="c"><materialref ref="Vac"/><solidref ref="cell"/></volume>
  <volume name="bx"><materialref ref="Vac"/><solidref ref="slab"/>
   <divisionvol axis="kXAxis" number="4" width="2" offset="1" unit="cm"><volumeref ref="c"/></divisionvol>
  </volume>
  <volume name="ph"><materialref ref="Vac"/><solidref ref="ring"/>
   <divisionvol axis="kPhi" number="4" offset="-360" unit="deg"><volumeref ref="c"/></divisionvol>
  </volume>
  <volume name="rh"><materialref ref="Vac"/><solidref ref="ring"/>
   <divisionvol axis="kRho" width="1.5" unit="mm"><volumeref ref="c"/></divisionvol>
  </volume>"#;
    let physvols = r#"
   <physvol><volumeref ref="bx"/></physvol>
   <physvol><volumeref ref="ph"/></physvol>
   <physvol><volumeref ref="rh"/></physvol>"#;
    let doc = read(&gdml("", solids, volumes, physvols));

    // x: offset from -dx, copies centred and translated; numbered from 0.
    let (d, e) = expand(&doc, "bx");
    assert_eq!(
        (d.axis, d.number, d.width, d.offset),
        (Axis::X, 4, 20.0, 10.0)
    );
    assert_eq!(
        e.shapes,
        vec![Shape::Box {
            x: 20.0,
            y: 20.0,
            z: 20.0
        }]
    );
    let centres: Vec<f64> = e.copies.iter().map(|c| to_mother(c, [0.0; 3])[0]).collect();
    assert_eq!(centres, vec![-30.0, -10.0, 10.0, 30.0]);
    assert_eq!(
        e.copies.iter().map(|c| c.number).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );

    // φ: width from the number; -360° is 0°; the cell spans ±45° about x, rotated.
    let (_, e) = expand(&doc, "ph");
    let Shape::Tube {
        rmin,
        rmax,
        startphi,
        deltaphi,
        ..
    } = e.shapes[0]
    else {
        panic!("not a tube")
    };
    assert_eq!((rmin, rmax), (1.0, 5.0));
    assert!(close(startphi, -PI / 4.0) && close(deltaphi, PI / 2.0));
    let p = to_mother(&e.copies[1], [3.0, 0.0, 0.0]);
    assert!(
        close(p[0], -3.0 / 2f64.sqrt()) && close(p[1], 3.0 / 2f64.sqrt()),
        "{p:?}"
    );

    // ρ: the number from the width (⌊4 / 1.5⌋ = 2), one ring per copy, in place.
    let (_, e) = expand(&doc, "rh");
    let radii: Vec<(f64, f64)> = e
        .shapes
        .iter()
        .map(|s| match s {
            Shape::Tube { rmin, rmax, .. } => (*rmin, *rmax),
            _ => panic!("not a tube"),
        })
        .collect();
    assert_eq!(radii, vec![(1.0, 2.5), (2.5, 4.0)]);
    assert!(
        e.copies
            .iter()
            .all(|c| c.transform.is_identity_linear() && c.transform.disp() == [0.0; 3])
    );
}

#[test]
fn polyhedra_and_xtru_as_written() {
    let solids = r#"
  <polyhedra name="ph" startphi="22.5" deltaphi="360" numsides="8" aunit="deg" lunit="cm">
   <zplane z="5" rmin="1" rmax="2"/>
   <zplane z="-5" rmax="3"/>
  </polyhedra>
  <xtru name="x" lunit="cm">
   <twoDimVertex x="0" y="0"/><twoDimVertex x="0" y="1"/><twoDimVertex x="1" y="0"/>
   <section zOrder="0" zPosition="-1" xOffset="0.5" scalingFactor="2"/>
   <section zOrder="1" zPosition="1"/>
   <section zOrder="5" zPosition="1" yOffset="1"/>
  </xtru>
  <xtru name="bow">
   <twoDimVertex x="0" y="0"/><twoDimVertex x="1" y="1"/><twoDimVertex x="1" y="0"/>
   <twoDimVertex x="0" y="1"/>
   <section zPosition="0"/><section zPosition="1"/>
  </xtru>"#;
    let doc = read(&gdml("", solids, "", ""));
    let Shape::Polyhedra {
        startphi,
        deltaphi,
        numsides,
        planes,
    } = shape(&doc, "ph")
    else {
        panic!("not a polyhedra")
    };
    assert!(close(*startphi, PI / 8.0) && close(*deltaphi, 2.0 * PI));
    assert_eq!(*numsides, 8);
    let p: Vec<_> = planes.iter().map(|p| (p.z, p.rmin, p.rmax)).collect();
    assert_eq!(p, vec![(50.0, 10.0, 20.0), (-50.0, 0.0, 30.0)]);

    let Shape::Xtru { vertices, sections } = shape(&doc, "x") else {
        panic!("not an xtru")
    };
    let v: Vec<_> = vertices.iter().map(|v| (v.x, v.y)).collect();
    assert_eq!(v, vec![(0.0, 0.0), (0.0, 10.0), (10.0, 0.0)]);
    let s: Vec<_> = sections.iter().map(|s| (s.z, s.offset, s.scale)).collect();
    assert_eq!(
        s,
        vec![
            (-10.0, [5.0, 0.0], 2.0),
            (10.0, [0.0, 0.0], 1.0),
            (10.0, [0.0, 10.0], 1.0)
        ]
    );
    let notices: Vec<&str> = doc.notices.iter().map(|n| n.message.as_str()).collect();
    for want in [
        "two sections at z 10: kept as a step",
        "section 2 has zOrder 5: file order kept",
        "<xtru name='bow'>: polygon side 0 crosses side 2",
    ] {
        assert!(
            notices.iter().any(|m| m.contains(want)),
            "{want} in {notices:?}"
        );
    }
}

#[test]
fn divisions_of_cones_polycones_and_polyhedra() {
    let solids = r#"
  <cone name="co" rmax1="1" rmax2="3" z="4" deltaphi="360" aunit="deg"/>
  <polycone name="pc" startphi="10" deltaphi="360" aunit="deg">
   <zplane z="2" rmax="5"/><zplane z="0" rmin="1" rmax="3"/><zplane z="-4" rmin="1" rmax="3"/>
  </polycone>
  <polyhedra name="ph" startphi="10" deltaphi="360" numsides="6" aunit="deg">
   <zplane z="0" rmax="2"/><zplane z="4" rmax="4"/>
  </polyhedra>
  <tube name="tu" rmax="2" z="1" startphi="337.5" deltaphi="360" aunit="deg"/>
  <tube name="cell" rmax="1" z="1" deltaphi="1"/>"#;
    let div = |name: &str, solid: &str, d: &str| {
        format!(
            r#"  <volume name="{name}"><materialref ref="Vac"/><solidref ref="{solid}"/>
   {d}<volumeref ref="c"/></divisionvol>
  </volume>"#
        )
    };
    let volumes = [
        r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="cell"/></volume>"#.into(),
        div(
            "coz",
            "co",
            r#"<divisionvol axis="kZAxis" number="2" unit="mm">"#,
        ),
        div(
            "pcz",
            "pc",
            r#"<divisionvol axis="kZAxis" number="2" width="1" offset="1" unit="mm">"#,
        ),
        div(
            "phz",
            "ph",
            r#"<divisionvol axis="kZAxis" number="4" unit="mm">"#,
        ),
        div(
            "php",
            "ph",
            r#"<divisionvol axis="kPhi" number="3" unit="deg">"#,
        ),
        div(
            "tup",
            "tu",
            r#"<divisionvol axis="kPhi" number="16" offset="-360" unit="deg">"#,
        ),
        div(
            "ovr",
            "tu",
            r#"<divisionvol axis="kZAxis" number="3" width="0.34" unit="mm">"#,
        ),
    ]
    .join("\n");
    let physvols: String = ["coz", "pcz", "phz", "php", "tup", "ovr"]
        .iter()
        .map(|v| format!("   <physvol><volumeref ref=\"{v}\"/></physvol>\n"))
        .collect();
    let doc = read(&gdml("", solids, &volumes, &physvols));

    // A cone along z: radii interpolated, each cell its own cone, centred.
    let (_, e) = expand(&doc, "coz");
    let cones: Vec<_> = e
        .shapes
        .iter()
        .map(|s| match s {
            Shape::Cone {
                rmax1, rmax2, z, ..
            } => (*rmax1, *rmax2, *z),
            _ => panic!("not a cone"),
        })
        .collect();
    assert_eq!(cones, vec![(1.0, 2.0, 2.0), (2.0, 3.0, 2.0)]);
    let zs: Vec<f64> = e.copies.iter().map(|c| to_mother(c, [0.0; 3])[2]).collect();
    assert_eq!(zs, vec![-1.0, 1.0]);
    assert_eq!(e.overrun, 0.0);

    // A polycone along z, planes written downwards: z from the lowest plane (-4), the
    // range [-3, -1] within the slab [-4, 0].
    let (_, e) = expand(&doc, "pcz");
    let Shape::Polycone { planes, .. } = &e.shapes[1] else {
        panic!("not a polycone")
    };
    let p: Vec<_> = planes.iter().map(|p| (p.z, p.rmin, p.rmax)).collect();
    assert_eq!(p, vec![(-0.5, 1.0, 3.0), (0.5, 1.0, 3.0)]);
    let zs: Vec<f64> = e.copies.iter().map(|c| to_mother(c, [0.0; 3])[2]).collect();
    assert_eq!(zs, vec![-2.5, -1.5]);

    // A polyhedra along z keeps its sides; along φ, cells of two sides from startphi.
    let (_, e) = expand(&doc, "phz");
    let Shape::Polyhedra {
        numsides, planes, ..
    } = &e.shapes[3]
    else {
        panic!("not a polyhedra")
    };
    assert_eq!(*numsides, 6);
    assert_eq!((planes[0].rmax, planes[1].rmax), (3.5, 4.0));
    let (_, e) = expand(&doc, "php");
    let Shape::Polyhedra {
        startphi,
        deltaphi,
        numsides,
        ..
    } = &e.shapes[0]
    else {
        panic!("not a polyhedra")
    };
    assert_eq!(*numsides, 2);
    assert!(close(*startphi, -PI / 3.0) && close(*deltaphi, 2.0 * PI / 3.0));
    // Copy 0 is centred at 10° + 60° = 70°.
    let p = to_mother(&e.copies[0], [1.0, 0.0, 0.0]);
    assert!(close(p[0], 70f64.to_radians().cos()) && close(p[1], 70f64.to_radians().sin()));

    // A full tube starts at 0 whatever its startphi (Geant4, ROOT): copy 0 at 11.25°.
    let (_, e) = expand(&doc, "tup");
    let p = to_mother(&e.copies[0], [1.0, 0.0, 0.0]);
    assert!(close(p[1].atan2(p[0]), 11.25f64.to_radians()), "{p:?}");

    // Copies running past the end are kept, with a notice.
    let (_, e) = expand(&doc, "ovr");
    assert!(close(e.overrun, 0.02));
    assert!(
        doc.notices
            .iter()
            .any(|n| n.message.contains("<volume name='ovr'>: the copies go"))
    );
}

#[test]
fn the_other_solids_as_geant4_reads_them() {
    let defines = r#"  <scale name="sc" x="2" y="0.5" z="-1"/>"#;
    let solids = r#"
  <orb name="o" r="3" lunit="cm"/>
  <hype name="h" rmin="1" rmax="4" inst="10" outst="20" z="6" aunit="deg" lunit="cm"/>
  <paraboloid name="pa" rlo="5" rhi="1" dz="7"/>
  <elcone name="ec" dx="0.5" dy="0.25" zmax="2" zcut="3" lunit="cm"/>
  <ellipsoid name="e00" ax="1" by="2" cz="3" zcut1="0" zcut2="0"/>
  <genericPolycone name="gp" deltaphi="360" aunit="deg">
   <rzpoint r="1" z="0"/><rzpoint r="2" z="0"/><rzpoint r="1" z="5"/>
  </genericPolycone>
  <scaledSolid name="ss"><solidref ref="o"/><scaleref ref="sc"/></scaledSolid>
  <reflectedSolid name="rs" solid="o" sx="-1" rz="90" dx="1" aunit="deg" lunit="cm"/>"#;
    let doc = read(&gdml(defines, solids, "", ""));
    assert_eq!(shape(&doc, "o"), &Shape::Orb { r: 30.0 });
    let Shape::Hype {
        rmin,
        rmax,
        inst,
        outst,
        z,
    } = *shape(&doc, "h")
    else {
        panic!("not a hype")
    };
    assert_eq!((rmin, rmax, z), (10.0, 40.0, 60.0));
    assert!(close(inst, 10f64.to_radians()) && close(outst, 20f64.to_radians()));
    assert_eq!(
        shape(&doc, "pa"),
        &Shape::Paraboloid {
            rlo: 5.0,
            rhi: 1.0,
            dz: 7.0
        }
    );
    // dx, dy are ratios: lunit leaves them alone.
    assert_eq!(
        shape(&doc, "ec"),
        &Shape::Elcone {
            dx: 0.5,
            dy: 0.25,
            zmax: 20.0,
            zcut: 30.0
        }
    );
    let Shape::GenericPolycone { points, .. } = shape(&doc, "gp") else {
        panic!("not a genericPolycone")
    };
    assert_eq!(points.len(), 3);
    let Shape::Scaled {
        solid,
        scale,
        scale_src,
    } = shape(&doc, "ss")
    else {
        panic!("not a scaledSolid")
    };
    assert_eq!(
        (doc.solids[*solid].name.as_str(), *scale),
        ("o", [2.0, 0.5, -1.0])
    );
    assert!(scale_src.is_some());

    // reflectedSolid: the solid's (1, 0, 0) is mirrored to (-1, 0, 0), turned by +90°
    // about z to (0, -1, 0) and moved by (10, 0, 0) mm, as Geant4 builds it.
    let Shape::Reflected { solid, placement } = shape(&doc, "rs") else {
        panic!("not a reflectedSolid")
    };
    assert_eq!(doc.solids[*solid].name, "o");
    let t = placement.reflected_transform().unwrap();
    let p = t.apply_inv([1.0, 0.0, 0.0]);
    assert!(
        close(p[0], 10.0) && close(p[1], -1.0) && p[2].abs() < 1e-12,
        "{p:?}"
    );

    let notices: Vec<&str> = doc.notices.iter().map(|n| n.message.as_str()).collect();
    for want in [
        "rlo 5 > rhi 1, read as ROOT does",
        "zcut 30 > zmax 20: kept as written",
        "<ellipsoid name='e00'>: zcut1 and zcut2 both 0: no cut",
    ] {
        assert!(
            notices.iter().any(|m| m.contains(want)),
            "{want} in {notices:?}"
        );
    }
}

#[test]
fn replicas_as_geant4_places_them() {
    let solids = r#"
  <box name="slab" x="12" y="4" z="2" lunit="cm"/>
  <tube name="ring" rmin="0" rmax="10" z="2" deltaphi="360" aunit="deg" lunit="cm"/>
  <tube name="any" rmax="1" z="1" deltaphi="360" aunit="deg"/>"#;
    let rep = |name: &str, solid: &str, n: u32, dir: &str, w: &str, off: &str| {
        format!(
            r#"  <volume name="{name}"><materialref ref="Vac"/><solidref ref="{solid}"/>
   <replicavol number="{n}"><volumeref ref="c"/><replicate_along_axis><direction {dir}="1"/>
    <width {w}/><offset {off}/></replicate_along_axis></replicavol>
  </volume>"#
        )
    };
    let volumes = [
        r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="any"/></volume>"#.into(),
        rep(
            "rx",
            "slab",
            3,
            "x",
            r#"value="3" unit="cm""#,
            r#"value="5" unit="cm""#,
        ),
        rep(
            "rr",
            "ring",
            3,
            "rho",
            r#"value="2" unit="cm""#,
            r#"value="1" unit="cm""#,
        ),
        rep(
            "rp",
            "ring",
            6,
            "phi",
            r#"value="60" unit="deg""#,
            r#"value="30" unit="deg""#,
        ),
    ]
    .join("\n");
    let physvols: String = ["rx", "rr", "rp"]
        .iter()
        .map(|v| format!("   <physvol><volumeref ref=\"{v}\"/></physvol>\n"))
        .collect();
    let doc = read(&gdml("", solids, &volumes, &physvols));

    // x: centred in the mother, the offset unused (with a notice).
    let (d, e) = expand(&doc, "rx");
    assert!(d.replica);
    let xs: Vec<f64> = e.copies.iter().map(|c| to_mother(c, [0.0; 3])[0]).collect();
    assert_eq!(xs, vec![-30.0, 0.0, 30.0]);
    assert!(
        doc.notices
            .iter()
            .any(|n| n.message.contains("the offset 50 along X is ignored"))
    );

    // ρ: from r = 0 plus the offset.
    let (_, e) = expand(&doc, "rr");
    let radii: Vec<(f64, f64)> = e
        .shapes
        .iter()
        .map(|s| match s {
            Shape::Tube { rmin, rmax, .. } => (*rmin, *rmax),
            _ => panic!("not a tube"),
        })
        .collect();
    assert_eq!(radii, vec![(10.0, 30.0), (30.0, 50.0), (50.0, 70.0)]);

    // φ: copy i centred at offset + (i + ½)·width = 60°, 120°…
    let (_, e) = expand(&doc, "rp");
    let p = to_mother(&e.copies[0], [1.0, 0.0, 0.0]);
    assert!(close(p[1].atan2(p[0]), PI / 3.0), "{p:?}");
}

fn error(s: &str) -> (String, usize) {
    let e = read_str(s).expect_err("should fail");
    (e.message, e.line)
}

#[test]
fn errors_say_what_and_where() {
    let bad_solid = |solid: &str| gdml("", solid, "", "");
    // In `gdml`: defines on line 4, solids 11, volumes 14, the world 15, its physvols 16,
    // setup 19.
    let cases: Vec<(String, &str, usize)> = vec![
        (
            bad_solid(r#"  <orb name="o" r="0"/>"#),
            "<orb name='o'> r 0 must be > 0",
            11,
        ),
        (
            bad_solid(r#"  <hype name="h" rmin="2" rmax="1" z="1"/>"#),
            "radii must be 0 ≤ rmin < rmax",
            11,
        ),
        (
            bad_solid(r#"  <hype name="h" rmin="1" rmax="2" inst="1.5" z="10"/>"#),
            "the inner surface passes the outer one",
            11,
        ),
        (
            bad_solid(r#"  <paraboloid name="p" rlo="1" rhi="1" dz="1"/>"#),
            "must be ≥ 0 and differ",
            11,
        ),
        (
            bad_solid(
                r#"  <genericPolycone name="g" deltaphi="1"><rzpoint r="0" z="0"/><rzpoint r="1" z="1"/><rzpoint r="1" z="0"/><rzpoint r="0" z="1"/></genericPolycone>"#,
            ),
            "outline side 0 crosses side 2",
            11,
        ),
        (
            bad_solid(
                r#"  <genericPolycone name="g" deltaphi="1"><rzpoint r="-1" z="0"/></genericPolycone>"#,
            ),
            "rzpoint r -1 < 0",
            11,
        ),
        (
            bad_solid(
                r#"  <scaledSolid name="s"><solidref ref="WorldBox"/><scale name="k" x="0"/></scaledSolid>"#,
            ),
            "has a factor 0",
            11,
        ),
        (
            bad_solid(r#"  <reflectedSolid name="r" solid="WorldBox" sx="2"/>"#),
            "sx, sy, sz must be ±1",
            11,
        ),
        (
            bad_solid(r#"  <reflectedSolid name="r" solid="nope"/>"#),
            "solid 'nope' names no solid",
            11,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <replicavol number="2"><volumeref ref="c"/><replicate_along_axis><direction z="1"/><width value="1"/></replicate_along_axis></replicavol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "<width> has no unit",
            16,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <replicavol number="3"><volumeref ref="c"/><replicate_along_axis><direction z="1"/><width value="1" unit="mm"/></replicate_along_axis></replicavol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "3 copies of width 1 start before the axis's low end",
            16,
        ),
        (
            bad_solid(r#"  <tet name="te"/>"#),
            "unsupported solid <tet name='te'>",
            11,
        ),
        (
            bad_solid(r#"  <polyhedra name="ph" deltaphi="1" numsides="3"/>"#),
            "<polyhedra name='ph'> needs at least 2 zplanes, has 0",
            11,
        ),
        (
            bad_solid(
                r#"  <polyhedra name="ph" deltaphi="1"><zplane z="0" rmax="1"/><zplane z="1" rmax="1"/></polyhedra>"#,
            ),
            "<polyhedra name='ph'> has no numsides",
            11,
        ),
        (
            bad_solid(
                r#"  <polyhedra name="ph" deltaphi="1" numsides="2.5"><zplane z="0" rmax="1"/><zplane z="1" rmax="1"/></polyhedra>"#,
            ),
            "numsides 2.5 is not a whole number ≥ 1",
            11,
        ),
        (
            bad_solid(
                r#"  <xtru name="x"><twoDimVertex x="0" y="0"/><twoDimVertex x="1" y="0"/><section zOrder="0" zPosition="0"/><section zOrder="1" zPosition="1"/></xtru>"#,
            ),
            "<xtru name='x'> needs at least 3 twoDimVertex and 2 sections, has 2 and 2",
            11,
        ),
        (
            bad_solid(
                r#"  <xtru name="x"><twoDimVertex x="0" y="0"/><twoDimVertex x="1" y="0"/><twoDimVertex x="0" y="0"/><section zPosition="0"/><section zPosition="1"/></xtru>"#,
            ),
            "twoDimVertex (0, 0) is given twice",
            11,
        ),
        (
            bad_solid(
                r#"  <xtru name="x"><twoDimVertex x="0" y="0"/><twoDimVertex x="1" y="0"/><twoDimVertex x="0" y="1"/><section zPosition="1"/><section zPosition="0"/></xtru>"#,
            ),
            "section z 0 after 1 decreases",
            11,
        ),
        (
            bad_solid(
                r#"  <xtru name="x"><twoDimVertex x="0" y="0"/><twoDimVertex x="1" y="0"/><twoDimVertex x="0" y="1"/><section zPosition="0"/><section zPosition="1" scalingFactor="0"/></xtru>"#,
            ),
            "section scalingFactor 0 ≤ 0",
            11,
        ),
        (
            bad_solid(
                r#"  <polycone name="pc"><zplane z="0" rmax="1"/><zplane z="1" rmax="1"/></polycone>"#,
            ),
            "<polycone name='pc'> has no deltaphi",
            11,
        ),
        (
            bad_solid(r#"  <polycone name="pc" deltaphi="1"><zplane z="0" rmax="1"/></polycone>"#),
            "needs at least 2 zplanes, has 1",
            11,
        ),
        (
            bad_solid(
                r#"  <polycone name="pc" deltaphi="1"><zplane z="0"/><zplane z="1" rmax="1"/></polycone>"#,
            ),
            "<zplane> has no rmax",
            11,
        ),
        (
            bad_solid(
                r#"  <polycone name="pc" deltaphi="1"><zplane z="0" rmin="2" rmax="1"/><zplane z="1" rmax="1"/></polycone>"#,
            ),
            "zplane rmin 2 > rmax 1",
            11,
        ),
        (
            bad_solid(
                r#"  <polycone name="pc" deltaphi="1"><zplane z="0" rmax="1"/><zplane z="0" rmax="2"/></polycone>"#,
            ),
            "all zplanes have the same z",
            11,
        ),
        (
            bad_solid(
                r#"  <polycone name="pc" deltaphi="1"><zplane z="0" rmax="1"/><zplane z="2" rmax="1"/><zplane z="1" rmax="1"/></polycone>"#,
            ),
            "zplane z 1 after 2 turns back",
            11,
        ),
        (
            bad_solid(
                r#"  <polycone name="pc" deltaphi="1"><zplane z="0" rmax="1"/><box name="b" x="1" y="1" z="1"/></polycone>"#,
            ),
            "unsupported <box name='b'> in <polycone name='pc'>",
            11,
        ),
        (
            bad_solid(r#"  <cutTube name="ct" rmax="1" z="1" lowZ="0.5" highZ="1"/>"#),
            "<cutTube name='ct'>: the low normal [0.0, 0.0, 0.5] must point down along z",
            11,
        ),
        (
            bad_solid(r#"  <cutTube name="ct" rmax="1" z="1" lowZ="-1" highX="1"/>"#),
            "the high normal [1.0, 0.0, 0.0] must point up along z",
            11,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <divisionvol axis="kPhi" number="4"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "<divisionvol> has no unit",
            16,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <divisionvol axis="kPhi" number="4" unit="mm"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "is not a unit of angle",
            16,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <divisionvol axis="kW" number="4" unit="mm"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "unknown axis 'kW'",
            16,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <divisionvol axis="kZAxis" unit="mm"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "number 0 and width 0",
            16,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <divisionvol axis="kPhi" number="3" width="180" unit="deg"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "3 copies of width 3.14159",
            16,
        ),
        (
            gdml(
                "",
                r#"  <polycone name="p" deltaphi="360" aunit="deg"><zplane z="0" rmax="1"/><zplane z="1" rmax="2"/><zplane z="3" rmax="2"/></polycone>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="p"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="p"/>
   <divisionvol axis="kZAxis" number="3" unit="mm"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "not between two consecutive planes",
            16,
        ),
        (
            gdml(
                "",
                r#"  <polyhedra name="p" deltaphi="360" numsides="6" aunit="deg"><zplane z="0" rmax="1"/><zplane z="1" rmax="2"/></polyhedra>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="p"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="p"/>
   <divisionvol axis="kPhi" number="4" unit="deg"><volumeref ref="c"/></divisionvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "divides along φ only into whole sides",
            16,
        ),
        (
            gdml(
                "",
                r#"  <tube name="t" rmax="5" z="2" deltaphi="360" aunit="deg"/>"#,
                r#"  <volume name="c"><materialref ref="Vac"/><solidref ref="t"/></volume>
  <volume name="d"><materialref ref="Vac"/><solidref ref="t"/>
   <divisionvol axis="kZAxis" width="1" unit="mm"><volumeref ref="c"/></divisionvol>
   <physvol><volumeref ref="c"/></physvol>
  </volume>"#,
                r#"   <physvol><volumeref ref="d"/></physvol>"#,
            ),
            "has a <divisionvol> or <replicavol> and other content",
            15,
        ),
        (
            bad_solid(r#"  <sphere name="s" rmax="1" deltatheta="1"/>"#),
            "<sphere name='s'> has no deltaphi",
            11,
        ),
        (
            bad_solid(r#"  <box name="b" x="1" y="2*inch" z="1"/>"#),
            "unknown name 'inch'",
            11,
        ),
        (
            bad_solid(r#"  <box name="b" x="1" y="1" z="1" lunit="deg"/>"#),
            "is not a unit of length",
            11,
        ),
        (
            bad_solid(r#"  <box name="b" x="1" y="1"/>"#),
            "<box name='b'> has no z",
            11,
        ),
        (
            bad_solid(r#"  <union name="u"><first ref="nope"/><second ref="WorldBox"/></union>"#),
            "<first ref='nope'> names no solid",
            11,
        ),
        (
            bad_solid(r#"  <union name="u"><first ref="u"/><second ref="WorldBox"/></union>"#),
            "solid 'u' uses itself",
            11,
        ),
        (
            gdml(r#"  <constant name="mm" value="2"/>"#, "", "", ""),
            "built-in name",
            4,
        ),
        (
            gdml(
                "",
                "",
                "",
                r#"   <physvol><volumeref ref="World"/></physvol>"#,
            ),
            "volume 'World' is placed inside itself",
            15,
        ),
        (
            gdml(
                "",
                r#"  <box name="b" x="1" y="1" z="1"/>"#,
                r#"  <volume name="v"><materialref ref="Vac"/><solidref ref="b"/></volume>"#,
                r#"   <physvol><volumeref ref="v"/><scale name="s" x="2"/></physvol>"#,
            ),
            "only 1 or -1 (a mirror) is supported",
            16,
        ),
        (
            gdml(
                "",
                "",
                r#"  <volume name="v"><solidref ref="WorldBox"/></volume>"#,
                "",
            ),
            "has no <materialref>",
            14,
        ),
        (
            gdml("", "", "", "").replace(r#"<world ref="World"/>"#, r#"<world ref="Nope"/>"#),
            "<world ref='Nope'> names no volume",
            19,
        ),
        (
            "<gdml><solids><box name='b' x='1'></solids></gdml>".into(),
            "",
            1,
        ),
    ];
    for (src, want, line) in cases {
        let (message, got_line) = error(&src);
        assert!(
            message.contains(want),
            "{message:?} should contain {want:?}"
        );
        assert_eq!(got_line, line, "{message}");
    }
}

/// The `Vac` material line in [`gdml`], to put more materials before it.
const VAC: &str = r#"  <material name="Vac" Z="1">"#;

/// A document with `materials` before `Vac`, `defines` and extra `volumes`.
fn with_materials(defines: &str, materials: &str, volumes: &str) -> String {
    gdml(defines, "", volumes, "").replace(VAC, &format!("{materials}\n{VAC}"))
}

#[test]
fn materials_with_units_refs_and_compositions() {
    let defines = r#"  <quantity name="rho" type="density" value="1.5" unit="kg/m3"/>"#;
    let materials = r#"
  <isotope name="U235" Z="92" N="235"><atom type="A" value="235.01"/></isotope>
  <isotope name="U238" Z="92" N="238"><atom value="238.03" unit="g/mole"/></isotope>
  <element name="enriched" formula="U"><fraction ref="U235" n="0.9"/><fraction ref="U238" n="0.1"/></element>
  <element name="H" formula="H" Z="1"><atom value="1.008"/></element>
  <element name="O" formula="O" Z="8"><atom value="16"/></element>
  <material name="Water" formula="H2O" state="liquid">
   <T value="293.15"/><P value="1" unit="atmosphere"/><MEE value="78" unit="eV"/>
   <D value="1000" unit="kg/m3"/><composite ref="H" n="2"/><composite ref="O" n="1"/></material>
  <material name="Fe" Z="26"><D value="7.874"/><atom value="55.845"/></material>
  <material name="Mix" state="gas"><Dref ref="rho"/><property name="RINDEX" ref="r"/>
   <fraction ref="Water" n="0.25"/><fraction ref="O" n="0.75"/></material>
  <material name="Bare"><D value="2"/></material>"#;
    let volumes = r#"  <volume name="v1"><materialref ref="Mix"/><solidref ref="WorldBox"/></volume>
  <volume name="v2"><materialref ref="G4_AIR"/><solidref ref="WorldBox"/></volume>"#;
    let doc = read(&with_materials(defines, materials, volumes));

    assert_eq!(doc.isotopes.len(), 2);
    assert_eq!(
        (doc.isotopes[1].z, doc.isotopes[1].n, doc.isotopes[1].a),
        (92.0, 238.0, 238.03)
    );
    assert_eq!(
        doc.elements[0].kind,
        ElementKind::Isotopes(vec![(0, 0.9), (1, 0.1)])
    );
    assert_eq!(doc.elements[0].z, None);
    assert_eq!(doc.elements[2].kind, ElementKind::Simple { a: 16.0 });

    let m: Vec<&str> = doc.materials.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(m, ["Water", "Fe", "Mix", "Bare", "Vac"]);
    let water = &doc.materials[0];
    assert!(close(water.density, 1.0));
    assert_eq!(
        (water.state, water.formula.as_deref()),
        (State::Liquid, Some("H2O"))
    );
    assert!(close(water.temperature.unwrap(), 293.15));
    assert!(close(water.pressure.unwrap(), 101325.0));
    assert!(close(water.mee.unwrap(), 78.0));
    assert_eq!(water.composition, Composition::Atoms(vec![(1, 2), (2, 1)]));
    assert_eq!(
        doc.materials[1].composition,
        Composition::Simple { z: 26.0, a: 55.845 }
    );
    let mix = &doc.materials[2];
    assert!(close(mix.density, 1.5e-3), "{}", mix.density);
    assert_eq!(mix.state, State::Gas);
    assert_eq!(
        mix.composition,
        Composition::Fractions(vec![
            (Component::Material(0), 0.25),
            (Component::Element(2), 0.75)
        ])
    );
    assert_eq!(doc.materials[3].composition, Composition::Unknown);
    assert!(close(doc.materials[4].density, 1e-20));

    let material = |v: usize| match &doc.volumes[v].kind {
        VolumeKind::Volume { material, .. } => material.as_str(),
        VolumeKind::Assembly => panic!(),
    };
    assert_eq!((material(0), material(1)), ("Mix", "G4_AIR"));

    let notes: Vec<_> = doc.notices.iter().map(|n| n.message.as_str()).collect();
    assert_eq!(notes.len(), 3, "{notes:?}");
    assert!(
        notes[0].contains("<property name='RINDEX'> in <material name='Mix'> is read and ignored")
    );
    assert!(notes[1].contains("<material name='Bare'> has no Z, <fraction> or <composite>"));
    assert!(
        notes[2].contains("<materialref ref='G4_AIR'> in <volume name='v2'> names no <material>")
    );
}

#[test]
fn materials_defined_twice() {
    // An element and a material may share a name: a fraction names the element, as in
    // Geant4. A material defined again gets a unique name, and a reference names the
    // latest definition before it.
    let materials = r#"
  <element name="Al" Z="13"><atom value="26.98"/></element>
  <material name="Al" Z="13"><D value="2.7"/><atom value="26.98"/></material>
  <material name="Alloy"><D value="2.8"/><fraction ref="Al" n="1"/></material>
  <material name="Alloy"><D value="2.9"/><fraction ref="Alloy" n="1"/></material>"#;
    let volumes =
        r#"  <volume name="v"><materialref ref="Alloy"/><solidref ref="WorldBox"/></volume>"#;
    let doc = read(&with_materials("", materials, volumes));
    let names: Vec<&str> = doc.materials.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["Al", "Alloy", "Alloy_2", "Vac"]);
    assert_eq!(
        doc.materials[1].composition,
        Composition::Fractions(vec![(Component::Element(0), 1.0)])
    );
    assert_eq!(
        doc.materials[2].composition,
        Composition::Fractions(vec![(Component::Material(1), 1.0)])
    );
    assert!(
        matches!(&doc.volumes[0].kind, VolumeKind::Volume { material, .. } if material == "Alloy_2")
    );
    assert_eq!(doc.notices.len(), 1);
    assert!(
        doc.notices[0]
            .message
            .contains("material 'Alloy' is defined 2 times")
    );
}

#[test]
fn material_errors() {
    let cases = [
        (
            r#"  <material name="m"><fraction ref="e" n="1"/><D value="1"/></material>
  <element name="e" Z="1"><atom value="1"/></element>"#,
            "<fraction ref='e'> in <material name='m'> names no earlier <element> or <material>",
        ),
        (
            r#"  <material name="m" Z="1"><atom value="1"/></material>"#,
            "<material name='m'> has no <D> (density)",
        ),
        (
            r#"  <material name="m" Z="1"><D value="1"/></material>"#,
            "has Z but no <atom>",
        ),
        (
            r#"  <material name="m"><D value="1"/><atom value="1"/></material>"#,
            "has <atom> but no Z",
        ),
        (
            r#"  <element name="e" Z="1"><atom value="1"/></element>
  <material name="m" Z="1"><D value="1"/><atom value="1"/><fraction ref="e" n="1"/></material>"#,
            "mixes ways of giving its composition",
        ),
        (
            r#"  <element name="e" Z="1"><atom value="1"/></element>
  <material name="m"><D value="1"/><composite ref="e" n="1.5"/></material>"#,
            "n = 1.5 is not a positive whole number",
        ),
        (
            r#"  <material name="m" state="plasma"><D value="1"/></material>"#,
            "state 'plasma'",
        ),
        (
            r#"  <material name="m"><D value="1" unit="g/cc"/></material>"#,
            "unknown name 'cc'",
        ),
        (
            r#"  <material name="m"><Dref ref="nope"/></material>"#,
            "<Dref ref='nope'> names nothing in <define>",
        ),
        (
            r#"  <element name="e"><atom value="1"/></element>"#,
            "has <atom> but no Z",
        ),
        (
            r#"  <element name="e" Z="1"/>"#,
            "has neither <atom> nor <fraction>",
        ),
        (
            r#"  <isotope name="i" Z="1" N="1"><atom type="Z" value="1"/></isotope>"#,
            "only type 'A'",
        ),
        (
            r#"  <mixture name="x"/>"#,
            "unsupported <materials> element <mixture name='x'>",
        ),
        (
            r#"  <material name="w" Z="1"><D value="1"/><atom value="1"/></material>
  <material name="m"><D value="1"/><composite ref="w" n="2"/></material>"#,
            "<composite ref='w'> in <material name='m'> names a material",
        ),
    ];
    for (materials, want) in cases {
        let (message, line) = error(&with_materials("", materials, ""));
        assert!(
            message.contains(want),
            "{message:?} should contain {want:?}"
        );
        // The materials start on line 7 of `gdml`.
        assert!((7..=8).contains(&line), "{message}: line {line}");
    }
}

/// Compositions flattened into element mass fractions (design.md, section 4): atom
/// counts by molar mass, isotopes by abundance, fractions of elements and of earlier
/// materials. Unknown when only a density, or a fractional Z, is given, and for whatever
/// is made of an unknown material; the engine's materials carry the result.
#[test]
fn compositions_flatten_to_element_mass_fractions() {
    let materials = r#"
  <isotope name="U235" Z="92" N="235"><atom type="A" value="235.01"/></isotope>
  <isotope name="U238" Z="92" N="238"><atom value="238.03" unit="g/mole"/></isotope>
  <element name="enriched" formula="U"><fraction ref="U235" n="0.9"/><fraction ref="U238" n="0.1"/></element>
  <element name="H" formula="H" Z="1"><atom value="1.008"/></element>
  <element name="O" formula="O" Z="8"><atom value="16"/></element>
  <material name="Water"><D value="1"/><composite ref="H" n="2"/><composite ref="O" n="1"/></material>
  <material name="Mix"><D value="1"/><fraction ref="Water" n="0.25"/><fraction ref="O" n="0.75"/></material>
  <material name="UO2"><D value="10.9"/><composite ref="enriched" n="1"/><composite ref="O" n="2"/></material>
  <material name="Fe" Z="26"><D value="7.874"/><atom value="55.845"/></material>
  <material name="AvgAir" Z="7.3"><D value="0.0012"/><atom value="14.61"/></material>
  <material name="Bare"><D value="2"/></material>
  <material name="OnBare"><D value="2"/><fraction ref="Bare" n="0.5"/><fraction ref="Fe" n="0.5"/></material>"#;
    let volumes =
        r#"  <volume name="v1"><materialref ref="Mix"/><solidref ref="WorldBox"/></volume>"#;
    let doc = read(&with_materials("", materials, volumes));
    let flat = talaia_gdml::build::flatten_materials(&doc);
    let of = |name: &str| {
        let k = doc.materials.iter().position(|m| m.name == name).unwrap();
        flat[k].clone()
    };
    let near = |got: &[(u32, f64)], want: &[(u32, f64)]| {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-4)
    };
    let h = 2.016 / 18.016;
    assert!(
        near(&of("Water"), &[(1, h), (8, 1.0 - h)]),
        "{:?}",
        of("Water")
    );
    let mix_h = 0.25 * h;
    assert!(
        near(&of("Mix"), &[(1, mix_h), (8, 1.0 - mix_h)]),
        "{:?}",
        of("Mix")
    );
    let u = 0.9 * 235.01 + 0.1 * 238.03;
    assert!(
        near(&of("UO2"), &[(8, 32.0 / (u + 32.0)), (92, u / (u + 32.0))]),
        "{:?}",
        of("UO2")
    );
    assert_eq!(of("Fe"), vec![(26, 1.0)]);
    for unknown in ["AvgAir", "Bare", "OnBare"] {
        assert!(of(unknown).is_empty(), "{unknown}: {:?}", of(unknown));
    }
    let (g, _) = talaia_gdml::build(&doc).unwrap();
    let m = g.materials.iter().find(|m| m.name == "Mix").unwrap();
    assert!(
        near(&m.elements, &[(1, mix_h), (8, 1.0 - mix_h)]),
        "{:?}",
        m.elements
    );
}
