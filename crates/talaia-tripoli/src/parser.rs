//! Recursive-descent parser for TRIPOLI-4 v12 `GEOMETRY`, `COMPOSITION`, and `GEOMCOMP` blocks.

use std::path::Path;

use crate::lexer::{Span, Token, resolve_include, tokenize_str};
use crate::model::*;

struct Cursor<'a> {
    toks: &'a [Token],
    pos: usize,
    base_dir: Option<&'a Path>,
}

impl<'a> Cursor<'a> {
    fn new(toks: &'a [Token], base_dir: Option<&'a Path>) -> Self {
        Self {
            toks,
            pos: 0,
            base_dir,
        }
    }

    fn eof(&self) -> bool {
        self.pos >= self.toks.len()
    }

    fn peek(&self) -> Option<&'a Token> {
        self.toks.get(self.pos)
    }

    fn peek_at(&self, offset: usize) -> Option<&'a Token> {
        self.toks.get(self.pos + offset)
    }

    fn next(&mut self) -> Option<&'a Token> {
        let t = self.toks.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn peek_upper(&self) -> Option<String> {
        self.peek().map(|t| t.text.to_ascii_uppercase())
    }

    fn line(&self) -> usize {
        self.peek()
            .or_else(|| self.toks.last())
            .map_or(1, |t| t.line)
    }

    fn err(&self, msg: impl Into<String>) -> String {
        format!("line {}: {}", self.line(), msg.into())
    }

    fn next_i64_spanned(&mut self, ctx: &str) -> Result<(i64, Span), String> {
        let Some(t) = self.next() else {
            return Err(self.err(format!("{ctx}: unexpected end of input")));
        };
        let v = t
            .text
            .parse::<i64>()
            .map_err(|_| format!("line {}: {ctx}: expected integer, got `{}`", t.line, t.text))?;
        Ok((v, t.span.clone()))
    }

    fn next_i64(&mut self, ctx: &str) -> Result<i64, String> {
        self.next_i64_spanned(ctx).map(|(v, _)| v)
    }

    fn next_usize(&mut self, ctx: &str) -> Result<usize, String> {
        let Some(t) = self.next() else {
            return Err(self.err(format!("{ctx}: unexpected end of input")));
        };
        t.text.parse::<usize>().map_err(|_| {
            format!(
                "line {}: {ctx}: expected non-negative integer, got `{}`",
                t.line, t.text
            )
        })
    }

    fn next_f64_spanned(&mut self, ctx: &str) -> Result<(f64, Span), String> {
        let Some(t) = self.next() else {
            return Err(self.err(format!("{ctx}: unexpected end of input")));
        };
        let v = parse_f64(&t.text)
            .ok_or_else(|| format!("line {}: {ctx}: expected number, got `{}`", t.line, t.text))?;
        Ok((v, t.span.clone()))
    }

    fn next_f64(&mut self, ctx: &str) -> Result<f64, String> {
        self.next_f64_spanned(ctx).map(|(v, _)| v)
    }

    fn next_vec3_spanned(&mut self, ctx: &str) -> Result<([f64; 3], [Span; 3]), String> {
        let (x, sx) = self.next_f64_spanned(ctx)?;
        let (y, sy) = self.next_f64_spanned(ctx)?;
        let (z, sz) = self.next_f64_spanned(ctx)?;
        Ok(([x, y, z], [sx, sy, sz]))
    }

    fn next_vec3(&mut self, ctx: &str) -> Result<[f64; 3], String> {
        self.next_vec3_spanned(ctx).map(|(v, _)| v)
    }

    fn next_ivec3(&mut self, ctx: &str) -> Result<[i64; 3], String> {
        Ok([
            self.next_i64(ctx)?,
            self.next_i64(ctx)?,
            self.next_i64(ctx)?,
        ])
    }

    fn read_counted_i64s(&mut self, ctx: &str) -> Result<Vec<i64>, String> {
        let n = self.next_usize(ctx)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next_i64(ctx)?);
        }
        Ok(out)
    }

    fn expect_kw(&mut self, expected: &str, ctx: &str) -> Result<(), String> {
        let Some(t) = self.next() else {
            return Err(self.err(format!("{ctx}: expected `{expected}`, reached EOF")));
        };
        if t.text.eq_ignore_ascii_case(expected) {
            Ok(())
        } else {
            Err(format!(
                "line {}: {ctx}: expected `{expected}`, got `{}`",
                t.line, t.text
            ))
        }
    }
}

fn parse_f64(s: &str) -> Option<f64> {
    // Handle Fortran D/d exponent notation just in case.
    if s.contains(['D', 'd']) {
        s.replace(['D', 'd'], "e").parse::<f64>().ok()
    } else {
        s.parse::<f64>().ok()
    }
}

fn is_geometry_kw(u: &str) -> bool {
    matches!(
        u,
        "TYPE"
            | "SURF"
            | "VOLU"
            | "TRANSFORM"
            | "TRMATRIX"
            | "COPY"
            | "COLOR"
            | "GRAPH"
            | "POSITION"
            | "HASH_TABLE"
            | "TEST_GENERATED_POINTS"
            | "USE_CONNECTIVITY_MAP"
            | "STORE_CONNECTIVITY_MAP"
            | "ENDGEOM"
            | "ENDG"
            | "END_GEOMETRY"
            | "FIN_GEOM"
            | "TITLE"
            | "TITRE"
    )
}

/// Parse tokenized TRIPOLI-4 input into a [`Document`].
pub fn parse_tokens(toks: &[Token], base_dir: Option<&Path>) -> Result<Document, String> {
    let mut cur = Cursor::new(toks, base_dir);
    let mut doc = Document::default();

    while !cur.eof() {
        let kw = cur.next().unwrap().text.to_ascii_uppercase();
        match kw.as_str() {
            "GEOMETRY" | "GEOMETRIE" => parse_geometry(&mut cur, &mut doc)?,
            "COMPOSITION" => parse_composition(&mut cur, &mut doc)?,
            "GEOMCOMP" => parse_geomcomp(&mut cur, &mut doc)?,
            "TITLE" | "TITRE" => {
                // Top-level title before GEOMETRY (used by some decks).
                let mut words = Vec::new();
                while let Some(t) = cur.peek() {
                    let u = t.text.to_ascii_uppercase();
                    if matches!(
                        u.as_str(),
                        "GEOMETRY"
                            | "GEOMETRIE"
                            | "COMPOSITION"
                            | "GEOMCOMP"
                            | "LANG"
                            | "END_TITLE"
                    ) {
                        if u == "END_TITLE" {
                            cur.next();
                        }
                        break;
                    }
                    words.push(cur.next().unwrap().text.clone());
                }
                if !words.is_empty() && doc.title.is_empty() {
                    doc.title = words.join(" ");
                }
            }
            "BOUNDARY_CONDITION" | "LIMITE" => skip_until(
                &mut cur,
                &["END_BOUNDARY_CONDITION", "END_LIMITE"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "SOURCES" | "SOURCES_LIST" => skip_until(
                &mut cur,
                &["END_SOURCES", "END_SOURCES_LIST"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "RESPONSES" => skip_until(
                &mut cur,
                &["END_RESPONSES"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "SCORE" => skip_until(
                &mut cur,
                &["END_SCORE"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "SIMULATION" => skip_until(
                &mut cur,
                &["END_SIMULATION"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "CHECK_GEOM" => skip_until(
                &mut cur,
                &["END_CHECK_GEOM"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "CHECK_TRACKING" => skip_until(
                &mut cur,
                &["END_CHECK_TRACKING"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "SCAN_GEOM_1D" => skip_until(
                &mut cur,
                &["END_SCAN_GEOM_1D"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "SCAN_GEOMCOMP" => skip_until(
                &mut cur,
                &["END_SCAN_GEOMCOMP"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "GEOMCOMP"],
            ),
            "LANG" => {
                cur.next();
            }
            "FILE" => {
                let Some(f) = cur.next() else {
                    return Err(cur.err("FILE missing filename"));
                };
                return Err(format!(
                    "line {}: FILE `{}` requires reading from disk via `read_file`",
                    f.line, f.text
                ));
            }
            _ => {}
        }
    }

    // Minimal shorthand fallback (`TYPE 1 COMBI 1 -1` without explicit `VOLU`).
    if doc.volumes.is_empty() && !doc.types.is_empty() {
        for (&id, st) in &doc.types {
            if let ShapeTypeKind::CombiSurfs(surfs) = &st.kind {
                let mut plus = Vec::new();
                let mut minus = Vec::new();
                for &s in surfs {
                    if s < 0 {
                        minus.push(-s);
                    } else if s > 0 {
                        plus.push(s);
                    }
                }
                doc.volumes.push(Volume {
                    id,
                    name: Some(format!("TYPE_{id}")),
                    body: VolumeBody::Equa { plus, minus },
                    ops: Vec::new(),
                    smash: Vec::new(),
                    fictive: false,
                    vol_except: false,
                    combi_spans: None,
                });
            }
        }
    }

    if doc.volumes.is_empty() {
        return Err("no VOLU geometry definitions found in TRIPOLI-4 input".into());
    }

    Ok(doc)
}

fn skip_until(cur: &mut Cursor<'_>, terminators: &[&str], stop_before: &[&str]) {
    while let Some(t) = cur.peek() {
        let u = t.text.to_ascii_uppercase();
        if terminators.iter().any(|&end| u == end) {
            cur.next();
            return;
        }
        if stop_before.iter().any(|&sb| u == sb) {
            return;
        }
        cur.next();
    }
}

fn parse_geometry(cur: &mut Cursor<'_>, doc: &mut Document) -> Result<(), String> {
    while let Some(t) = cur.next() {
        let kw = t.text.to_ascii_uppercase();
        match kw.as_str() {
            "ENDGEOM" | "ENDG" | "END_GEOMETRY" | "FIN_GEOM" => return Ok(()),
            "TITLE" | "TITRE" => {
                let mut words = Vec::new();
                while let Some(nt) = cur.peek() {
                    let u = nt.text.to_ascii_uppercase();
                    let next_is_int = cur
                        .peek_at(1)
                        .is_some_and(|n| n.text.parse::<i64>().is_ok());
                    if matches!(
                        u.as_str(),
                        "HASH_TABLE"
                            | "END_TITLE"
                            | "ENDGEOM"
                            | "ENDG"
                            | "END_GEOMETRY"
                            | "FIN_GEOM"
                            | "TEST_GENERATED_POINTS"
                            | "COLOR"
                            | "GRAPH"
                            | "POSITION"
                    ) || (next_is_int
                        && matches!(
                            u.as_str(),
                            "TYPE" | "SURF" | "VOLU" | "TRANSFORM" | "TRMATRIX" | "COPY"
                        ))
                    {
                        if u == "END_TITLE" {
                            cur.next();
                        }
                        break;
                    }
                    words.push(cur.next().unwrap().text.clone());
                }
                if !words.is_empty() {
                    doc.title = words.join(" ");
                }
            }
            "HASH_TABLE" => {}
            "TEST_GENERATED_POINTS" => {
                let _ = cur.next_i64("TEST_GENERATED_POINTS")?;
            }
            "USE_CONNECTIVITY_MAP" | "STORE_CONNECTIVITY_MAP" => {
                cur.next();
            }
            "POSITION" => {
                let _ = cur.next_vec3("POSITION")?;
            }
            "COLOR" => {
                let n = cur.next_usize("COLOR")?;
                for _ in 0..n {
                    cur.next(); // color name
                    let _ = cur.read_counted_i64s("COLOR volume list")?;
                }
            }
            "GRAPH" => {
                // 3 (P) + 3 (U) + 3 (V) + 2 (Lu, Lv) + 1 (Flag) = 12 numbers, optional FILE name.
                for _ in 0..12 {
                    let _ = cur.next_f64("GRAPH")?;
                }
                if cur
                    .peek_upper()
                    .is_some_and(|u| u == "FILE")
                {
                    cur.next();
                    cur.next();
                }
            }
            "TRANSFORM" | "TRMATRIX" => {
                let id = cur.next_i64("TRANSFORM")?;
                if cur.peek_upper().is_some_and(|u| u == "MATRIX") {
                    cur.next();
                }
                let origin = cur.next_vec3("TRANSFORM origin")?;
                let r0 = cur.next_vec3("TRANSFORM row 1")?;
                let r1 = cur.next_vec3("TRANSFORM row 2")?;
                let r2 = cur.next_vec3("TRANSFORM row 3")?;
                doc.transforms.insert(
                    id,
                    SurfaceTransform {
                        id,
                        origin,
                        matrix: [r0, r1, r2],
                    },
                );
            }
            "SURF" => {
                let surf = parse_surf(cur)?;
                doc.surfaces.insert(surf.id, surf);
            }
            "TYPE" => {
                let st = parse_type(cur, t.span.clone())?;
                doc.types.insert(st.id, st);
            }
            "VOLU" => {
                let vol = parse_volu(cur, doc)?;
                doc.volumes.push(vol);
            }
            "COPY" => {
                let copy = parse_copy(cur)?;
                doc.copies.push(copy);
            }
            other => {
                return Err(format!(
                    "line {}: unexpected keyword `{other}` inside GEOMETRY",
                    t.line
                ));
            }
        }
    }
    Err(cur.err("unterminated GEOMETRY block (missing ENDGEOM)"))
}

fn parse_surf(cur: &mut Cursor<'_>) -> Result<Surface, String> {
    let id = cur.next_i64("SURF id")?;
    let mut transform_id = None;
    if cur.peek_upper().is_some_and(|u| u == "TRANSFORM") {
        cur.next();
        transform_id = Some(cur.next_i64("SURF TRANSFORM id")?);
    }
    let Some(kt) = cur.next() else {
        return Err(cur.err(format!("SURF {id} missing surface kind")));
    };
    let k = kt.text.to_ascii_uppercase();
    let ctx = format!("SURF {id} {k}");
    let kind = match k.as_str() {
        "PLANEX" | "PLANX" => SurfaceKind::PlaneX(cur.next_f64(&ctx)?),
        "PLANEY" | "PLANY" => SurfaceKind::PlaneY(cur.next_f64(&ctx)?),
        "PLANEZ" | "PLANZ" => SurfaceKind::PlaneZ(cur.next_f64(&ctx)?),
        "PLANE" => SurfaceKind::Plane([
            cur.next_f64(&ctx)?,
            cur.next_f64(&ctx)?,
            cur.next_f64(&ctx)?,
            cur.next_f64(&ctx)?,
        ]),
        "SPHERE" => {
            let a = cur.next_f64(&ctx)?;
            if cur.peek().is_some_and(|t| parse_f64(&t.text).is_some()) {
                let y0 = cur.next_f64(&ctx)?;
                let z0 = cur.next_f64(&ctx)?;
                let r = cur.next_f64(&ctx)?;
                SurfaceKind::Sphere {
                    center: [a, y0, z0],
                    radius: r,
                }
            } else {
                SurfaceKind::Sphere {
                    center: [0.0; 3],
                    radius: a,
                }
            }
        }
        "CYLX" => {
            let a = cur.next_f64(&ctx)?;
            if cur.peek().is_some_and(|t| parse_f64(&t.text).is_some()) {
                let z0 = cur.next_f64(&ctx)?;
                let r = cur.next_f64(&ctx)?;
                SurfaceKind::CylX {
                    y0: a,
                    z0,
                    radius: r,
                }
            } else {
                SurfaceKind::CylX {
                    y0: 0.0,
                    z0: 0.0,
                    radius: a,
                }
            }
        }
        "CYLY" => {
            let a = cur.next_f64(&ctx)?;
            if cur.peek().is_some_and(|t| parse_f64(&t.text).is_some()) {
                let z0 = cur.next_f64(&ctx)?;
                let r = cur.next_f64(&ctx)?;
                SurfaceKind::CylY {
                    x0: a,
                    z0,
                    radius: r,
                }
            } else {
                SurfaceKind::CylY {
                    x0: 0.0,
                    z0: 0.0,
                    radius: a,
                }
            }
        }
        "CYLZ" => {
            let a = cur.next_f64(&ctx)?;
            if cur.peek().is_some_and(|t| parse_f64(&t.text).is_some()) {
                let y0 = cur.next_f64(&ctx)?;
                let r = cur.next_f64(&ctx)?;
                SurfaceKind::CylZ {
                    x0: a,
                    y0,
                    radius: r,
                }
            } else {
                SurfaceKind::CylZ {
                    x0: 0.0,
                    y0: 0.0,
                    radius: a,
                }
            }
        }
        "CYL" => {
            let origin = cur.next_vec3(&ctx)?;
            let radius = cur.next_f64(&ctx)?;
            let axis = cur.next_vec3(&ctx)?;
            SurfaceKind::Cyl {
                origin,
                radius,
                axis,
            }
        }
        "CONEX" => SurfaceKind::ConeX {
            apex: cur.next_vec3(&ctx)?,
            theta_deg: cur.next_f64(&ctx)?,
        },
        "CONEY" => SurfaceKind::ConeY {
            apex: cur.next_vec3(&ctx)?,
            theta_deg: cur.next_f64(&ctx)?,
        },
        "CONEZ" => SurfaceKind::ConeZ {
            apex: cur.next_vec3(&ctx)?,
            theta_deg: cur.next_f64(&ctx)?,
        },
        "CONE" => {
            let apex = cur.next_vec3(&ctx)?;
            let theta_deg = cur.next_f64(&ctx)?;
            let axis = cur.next_vec3(&ctx)?;
            SurfaceKind::Cone {
                apex,
                theta_deg,
                axis,
            }
        }
        "TORUSX" | "TORUSY" | "TORUSZ" => {
            let axis = match k.as_str() {
                "TORUSX" => Axis::X,
                "TORUSY" => Axis::Y,
                _ => Axis::Z,
            };
            let center = cur.next_vec3(&ctx)?;
            let r_major = cur.next_f64(&ctx)?;
            let a = cur.next_f64(&ctx)?;
            let b = if cur.peek().is_some_and(|t| parse_f64(&t.text).is_some()) {
                cur.next_f64(&ctx)?
            } else {
                a
            };
            SurfaceKind::Torus {
                axis,
                center,
                r_major,
                a,
                b,
            }
        }
        "QUAD" => {
            let mut c = [0.0; 10];
            for v in &mut c {
                *v = cur.next_f64(&ctx)?;
            }
            SurfaceKind::Quad(c)
        }
        other => {
            return Err(format!(
                "line {}: unsupported SURF {id} kind `{other}`",
                kt.line
            ));
        }
    };
    Ok(Surface {
        id,
        transform_id,
        kind,
    })
}

fn parse_type(cur: &mut Cursor<'_>, type_kw_span: Span) -> Result<ShapeType, String> {
    let (id, id_span) = cur.next_i64_spanned("TYPE id")?;
    let Some(kt) = cur.next() else {
        return Err(cur.err(format!("TYPE {id} missing shape keyword")));
    };
    let kw_span = kt.span.clone();
    let k = kt.text.to_ascii_uppercase();
    let ctx = format!("TYPE {id} {k}");
    let mut params = Vec::new();
    let mut syntax = TypeSyntax::Standard;
    let kind = match k.as_str() {
        "SPHERE" => {
            let (radius, sr) = cur.next_f64_spanned(&ctx)?;
            params.push(sr);
            ShapeTypeKind::Sphere { radius }
        }
        "BOX" | "BOITE" => {
            let (hx, sx) = cur.next_f64_spanned(&ctx)?;
            let (hy, sy) = cur.next_f64_spanned(&ctx)?;
            let (hz, sz) = cur.next_f64_spanned(&ctx)?;
            params.extend([sx, sy, sz]);
            ShapeTypeKind::Box { hx, hy, hz }
        }
        "CYLX" | "CYLY" | "CYLZ" => {
            let axis = match k.as_str() {
                "CYLX" => Axis::X,
                "CYLY" => Axis::Y,
                _ => Axis::Z,
            };
            let (radius, sr) = cur.next_f64_spanned(&ctx)?;
            let (half_height, sh) = cur.next_f64_spanned(&ctx)?;
            params.extend([sr, sh]);
            ShapeTypeKind::CylAxis {
                axis,
                radius,
                half_height,
            }
        }
        "CYL" => {
            let (radius, sr) = cur.next_f64_spanned(&ctx)?;
            let (half_height, sh) = cur.next_f64_spanned(&ctx)?;
            let (axis, sa) = cur.next_vec3_spanned(&ctx)?;
            params.extend([sr, sh]);
            params.extend(sa);
            ShapeTypeKind::Cyl {
                radius,
                half_height,
                axis,
            }
        }
        "CYLINDRE" | "CYLINDER" => {
            // Legacy alias: radius, full height (converted to half_height).
            syntax = TypeSyntax::CylinderFullHeight;
            let (radius, sr) = cur.next_f64_spanned(&ctx)?;
            let (full_h, sh) = cur.next_f64_spanned(&ctx)?;
            params.extend([sr, sh]);
            ShapeTypeKind::CylAxis {
                axis: Axis::Z,
                radius,
                half_height: 0.5 * full_h,
            }
        }
        "CONE" => {
            let (theta_deg, st) = cur.next_f64_spanned(&ctx)?;
            let (axis, sa) = cur.next_vec3_spanned(&ctx)?;
            params.push(st);
            params.extend(sa);
            ShapeTypeKind::Cone { theta_deg, axis }
        }
        "PARALLELEPIPEDE" => {
            let (lengths, sl) = cur.next_vec3_spanned(&ctx)?;
            let (u, su) = cur.next_vec3_spanned(&ctx)?;
            let (v, sv) = cur.next_vec3_spanned(&ctx)?;
            let (w, sw) = cur.next_vec3_spanned(&ctx)?;
            params.extend(sl);
            params.extend(su);
            params.extend(sv);
            params.extend(sw);
            ShapeTypeKind::Parallelepiped { lengths, u, v, w }
        }
        "HEXAX" | "HEXAY" | "HEXAZ" => {
            let axis = match k.as_str() {
                "HEXAX" => Axis::X,
                "HEXAY" => Axis::Y,
                _ => Axis::Z,
            };
            let (diameter, sd) = cur.next_f64_spanned(&ctx)?;
            let (height, sh) = cur.next_f64_spanned(&ctx)?;
            let (theta_deg, st) = cur.next_f64_spanned(&ctx)?;
            params.extend([sd, sh, st]);
            ShapeTypeKind::Hexa {
                axis,
                diameter,
                height,
                theta_deg,
            }
        }
        "HEXAG" | "HEX" => {
            // Legacy alias: apothem r, height.
            syntax = TypeSyntax::HexaApothem;
            let (r, sr) = cur.next_f64_spanned(&ctx)?;
            let (height, sh) = cur.next_f64_spanned(&ctx)?;
            params.extend([sr, sh]);
            ShapeTypeKind::Hexa {
                axis: Axis::Z,
                diameter: 2.0 * r,
                height,
                theta_deg: 0.0,
            }
        }
        "TORUS" => {
            let (axis, sa) = cur.next_vec3_spanned(&ctx)?;
            let (r_major, smaj) = cur.next_f64_spanned(&ctx)?;
            let (r_minor, smin) = cur.next_f64_spanned(&ctx)?;
            params.extend(sa);
            params.extend([smaj, smin]);
            ShapeTypeKind::Torus {
                axis,
                r_major,
                r_minor,
            }
        }
        "COMBI" => {
            let mut ints = Vec::new();
            while let Some(t) = cur.peek() {
                if let Ok(v) = t.text.parse::<i64>() {
                    ints.push(v);
                    params.push(t.span.clone());
                    cur.next();
                } else {
                    break;
                }
            }
            let surfs = if ints.len() >= 2 && (ints[0] as usize) + 1 == ints.len() {
                ints[1..].to_vec()
            } else {
                ints
            };
            ShapeTypeKind::CombiSurfs(surfs)
        }
        other => {
            return Err(format!(
                "line {}: unsupported TYPE {id} shape `{other}`",
                kt.line
            ));
        }
    };
    let decl_end = params
        .last()
        .map_or(kw_span.range.end, |s| s.range.end);
    let decl = Span::new(type_kw_span.file_id, type_kw_span.range.start..decl_end);
    Ok(ShapeType {
        id,
        kind,
        spans: TypeSpans {
            decl,
            id: id_span,
            keyword: kw_span,
            params,
            syntax,
        },
    })
}

fn parse_volu(cur: &mut Cursor<'_>, doc: &Document) -> Result<Volume, String> {
    let id = cur.next_i64("VOLU id")?;
    let Some(mt) = cur.next() else {
        return Err(cur.err(format!("VOLU {id} missing mode")));
    };
    let mode = mt.text.to_ascii_uppercase();
    let ctx = format!("VOLU {id} {mode}");

    let mut combi_spans = None;
    let mut body = match mode.as_str() {
        "COMBI" => {
            let (type_id, type_id_span) = cur.next_i64_spanned(&ctx)?;
            let center_insert = Span::new(
                type_id_span.file_id,
                type_id_span.range.end..type_id_span.range.end,
            );
            let is_cone = doc
                .types
                .get(&type_id)
                .is_some_and(|st| matches!(st.kind, ShapeTypeKind::Cone { .. }));
            // Coordinates are optional only in legacy shorthand (`VOLU 1 COMBI 1 ENDV`).
            let (center, center_spans) =
                if cur.peek().is_some_and(|t| parse_f64(&t.text).is_some()) {
                    let (c, sp) = cur.next_vec3_spanned(&ctx)?;
                    (c, Some(sp))
                } else {
                    ([0.0; 3], None)
                };
            let (cone_height, cone_height_span) = if is_cone {
                let (h, sp) = cur.next_f64_spanned(&format!("{ctx} cone height"))?;
                (Some(h), Some(sp))
            } else {
                (None, None)
            };
            combi_spans = Some(CombiVolSpans {
                type_id: type_id_span,
                center: center_spans,
                center_insert,
                cone_height: cone_height_span,
                v_origin_id: None,
            });
            VolumeBody::Combi {
                type_id,
                center,
                cone_height,
                origin_ref: OriginRef::Absolute,
            }
        }
        "EQUA" => VolumeBody::Equa {
            plus: Vec::new(),
            minus: Vec::new(),
        },
        "ROTATION" => {
            cur.expect_kw("VOLU", &ctx)?;
            let source_vol = cur.next_i64(&ctx)?;
            let axis = cur.next_vec3(&ctx)?;
            let angle_deg = cur.next_f64(&ctx)?;
            let center = cur.next_vec3(&ctx)?;
            VolumeBody::Rotation {
                source_vol,
                axis,
                angle_deg,
                center,
            }
        }
        "RESC" | "RESH" => {
            let kind = if mode == "RESC" {
                LatticeKind::Resc
            } else {
                LatticeKind::Resh
            };
            cur.expect_kw("VOLU", &ctx)?;
            let ref_vol = cur.next_i64(&ctx)?;
            let counts = match kind {
                LatticeKind::Resc => cur.next_ivec3(&ctx)?,
                LatticeKind::Resh => {
                    let ni = cur.next_i64(&ctx)?;
                    let nk = cur.next_i64(&ctx)?;
                    [ni, ni, nk]
                }
            };
            VolumeBody::Lattice {
                kind,
                ref_vol,
                counts,
                basis: [1, 1, 1],
                except: Vec::new(),
                keep: None,
                hex_match: false,
            }
        }
        "CELL" => {
            let cell = cur.next_ivec3(&ctx)?;
            cur.expect_kw("LATTICE", &ctx)?;
            let lattice = cur.next_i64(&ctx)?;
            cur.expect_kw("REPLACE", &ctx)?;
            let replace_vol = cur.next_i64(&ctx)?;
            VolumeBody::CellReplace {
                cell,
                lattice,
                replace_vol,
            }
        }
        "LOWER_CELL" => {
            cur.expect_kw("DEPTH", &ctx)?;
            let depth = cur.next_usize(&ctx)?;
            let mut levels = Vec::with_capacity(depth);
            for _ in 0..depth {
                cur.expect_kw("LATTICE", &ctx)?;
                let lattice = cur.next_i64(&ctx)?;
                cur.expect_kw("VOLU", &ctx)?;
                let volu = cur.next_i64(&ctx)?;
                cur.expect_kw("CELL", &ctx)?;
                let cell = cur.next_ivec3(&ctx)?;
                levels.push(LowerCellLevel {
                    lattice,
                    volu,
                    cell,
                });
            }
            VolumeBody::LowerCell { levels }
        }
        other => {
            return Err(format!(
                "line {}: unsupported VOLU {id} mode `{other}`",
                mt.line
            ));
        }
    };

    let mut ops = Vec::new();
    let mut smash = Vec::new();
    let mut fictive = false;
    let mut vol_except = false;
    let mut name = None;

    while let Some(t) = cur.peek() {
        let sub = t.text.to_ascii_uppercase();
        if matches!(sub.as_str(), "ENDV" | "FINV" | "FIN_VOLU") {
            cur.next();
            break;
        }
        if is_geometry_kw(&sub) {
            break;
        }
        cur.next();
        match sub.as_str() {
            "PLUS" => {
                let ids = cur.read_counted_i64s(&format!("VOLU {id} PLUS"))?;
                if let VolumeBody::Equa { plus, .. } = &mut body {
                    plus.extend(ids);
                } else {
                    return Err(format!("line {}: PLUS only valid in EQUA", t.line));
                }
            }
            "MINUS" | "MOINS" => {
                let ids = cur.read_counted_i64s(&format!("VOLU {id} MINUS"))?;
                if let VolumeBody::Equa { minus, .. } = &mut body {
                    minus.extend(ids);
                } else {
                    return Err(format!("line {}: MINUS only valid in EQUA", t.line));
                }
            }
            "V_ORIGIN" => {
                let (orig_v, orig_span) = cur.next_i64_spanned(&format!("VOLU {id} V_ORIGIN"))?;
                if let VolumeBody::Combi { origin_ref, .. } = &mut body {
                    *origin_ref = OriginRef::Volume(orig_v);
                    if let Some(cs) = &mut combi_spans {
                        cs.v_origin_id = Some(orig_span);
                    }
                } else {
                    return Err(format!("line {}: V_ORIGIN only valid in COMBI", t.line));
                }
            }
            "M_ORIGIN" => {
                let cell = cur.next_ivec3(&format!("VOLU {id} M_ORIGIN"))?;
                cur.expect_kw("LATTICE", &format!("VOLU {id} M_ORIGIN"))?;
                let lattice = cur.next_i64(&format!("VOLU {id} M_ORIGIN LATTICE"))?;
                if let VolumeBody::Combi { origin_ref, .. } = &mut body {
                    *origin_ref = OriginRef::LatticeCell { lattice, cell };
                } else {
                    return Err(format!("line {}: M_ORIGIN only valid in COMBI", t.line));
                }
            }
            "BASIS" => {
                let b = cur.next_ivec3(&format!("VOLU {id} BASIS"))?;
                if let VolumeBody::Lattice { basis, .. } = &mut body {
                    *basis = b;
                } else {
                    return Err(format!("line {}: BASIS only valid in RESC/RESH", t.line));
                }
            }
            "EXCEPT" => {
                let n = cur.next_usize(&format!("VOLU {id} EXCEPT"))?;
                let mut cells = Vec::with_capacity(n);
                for _ in 0..n {
                    cells.push(cur.next_ivec3(&format!("VOLU {id} EXCEPT cell"))?);
                }
                if let VolumeBody::Lattice { except, .. } = &mut body {
                    except.extend(cells);
                } else {
                    return Err(format!("line {}: EXCEPT only valid in RESC/RESH", t.line));
                }
            }
            "KEEP" => {
                let n = cur.next_usize(&format!("VOLU {id} KEEP"))?;
                let mut cells = Vec::with_capacity(n);
                for _ in 0..n {
                    cells.push(cur.next_ivec3(&format!("VOLU {id} KEEP cell"))?);
                }
                if let VolumeBody::Lattice { keep, .. } = &mut body {
                    keep.get_or_insert_with(Vec::new).extend(cells);
                } else {
                    return Err(format!("line {}: KEEP only valid in RESC/RESH", t.line));
                }
            }
            "MATCH" => {
                if let VolumeBody::Lattice { hex_match, .. } = &mut body {
                    *hex_match = true;
                } else {
                    return Err(format!("line {}: MATCH only valid in RESH", t.line));
                }
            }
            "INTE" | "INTERSECTION" => {
                let ids = cur.read_counted_i64s(&format!("VOLU {id} INTE"))?;
                ops.push(VolOp::Inte(ids));
            }
            "UNION" => {
                let ids = cur.read_counted_i64s(&format!("VOLU {id} UNION"))?;
                ops.push(VolOp::Union(ids));
            }
            "VMINUS" | "VMOINS" => {
                let ids = cur.read_counted_i64s(&format!("VOLU {id} VMINUS"))?;
                ops.push(VolOp::VMinus(ids));
            }
            "SMASH" | "ECRASE" => {
                let ids = cur.read_counted_i64s(&format!("VOLU {id} SMASH"))?;
                smash.extend(ids);
            }
            "FICTIVE" | "FICTIF" => {
                fictive = true;
            }
            "VOL_EXCEPT" => {
                vol_except = true;
            }
            "NAME" => {
                if let Some(nt) = cur.next() {
                    name = Some(nt.text.clone());
                }
            }
            other => {
                return Err(format!(
                    "line {}: unexpected keyword `{other}` inside VOLU {id}",
                    t.line
                ));
            }
        }
    }

    Ok(Volume {
        id,
        name,
        body,
        ops,
        smash,
        fictive,
        vol_except,
        combi_spans,
    })
}

fn parse_copy(cur: &mut Cursor<'_>) -> Result<CopyDirective, String> {
    let source_vol = cur.next_i64("COPY source volume")?;
    let mut copies = Vec::new();
    while let Some(t) = cur.peek() {
        let u = t.text.to_ascii_uppercase();
        if u == "ENDC" {
            cur.next();
            break;
        }
        let (center, center_spans) = cur.next_vec3_spanned("COPY center")?;
        cur.expect_kw("PLUS", "COPY")?;
        let increment = cur.next_i64("COPY increment")?;
        copies.push(CopyTarget {
            center,
            increment,
            center_spans,
        });
    }
    Ok(CopyDirective { source_vol, copies })
}

fn parse_composition(cur: &mut Cursor<'_>, doc: &mut Document) -> Result<(), String> {
    // Optional composition count integer.
    if cur.peek().is_some_and(|t| t.text.parse::<usize>().is_ok()) {
        cur.next();
    }
    while let Some(t) = cur.peek() {
        let kw = t.text.to_ascii_uppercase();
        if matches!(kw.as_str(), "END_COMPOSITION" | "END_COMPO") {
            cur.next();
            return Ok(());
        }
        if matches!(kw.as_str(), "GEOMCOMP" | "GEOMETRY" | "GEOMETRIE" | "END") {
            return Ok(());
        }
        cur.next();
        if let Some(comp) = parse_one_composition(cur, &kw, doc)? {
            doc.compositions
                .insert(comp.name.to_ascii_uppercase(), comp);
        }
    }
    Ok(())
}

fn skip_electronic_properties(cur: &mut Cursor<'_>) {
    if cur.peek_upper().is_some_and(|u| {
        matches!(
            u.as_str(),
            "GASNTP" | "CONDUCTOR" | "NONPOLARIZABLE"
        )
    }) {
        cur.next();
    }
}

fn parse_one_composition(
    cur: &mut Cursor<'_>,
    kw: &str,
    doc: &mut Document,
) -> Result<Option<Composition>, String> {
    match kw {
        "POINT_WISE" | "PONCTUELLE" => {
            skip_electronic_properties(cur);
            let temperature_k = cur.next_f64("COMPOSITION POINT_WISE temperature")?;
            let Some(nt) = cur.next() else {
                return Err(cur.err("COMPOSITION POINT_WISE missing name"));
            };
            let name = nt.text.clone();
            let n = cur.next_usize("COMPOSITION POINT_WISE nuclide count")?;
            let mut nuclides = Vec::with_capacity(n);
            for _ in 0..n {
                let Some(iso) = cur.next() else {
                    return Err(cur.err("COMPOSITION POINT_WISE unexpected EOF"));
                };
                let val = cur.next_f64("COMPOSITION POINT_WISE nuclide density")?;
                nuclides.push((iso.text.clone(), val));
            }
            Ok(Some(Composition {
                name,
                temperature_k,
                kind: CompositionKind::PointWise { nuclides },
            }))
        }
        "DENSITY" | "DENSITE" => {
            skip_electronic_properties(cur);
            let temperature_k = cur.next_f64("COMPOSITION DENSITY temperature")?;
            let Some(nt) = cur.next() else {
                return Err(cur.err("COMPOSITION DENSITY missing name"));
            };
            let name = nt.text.clone();
            let density = cur.next_f64("COMPOSITION DENSITY value")?;
            let mut nb_atom = false;
            if let Some(u) = cur.peek_upper() {
                if matches!(u.as_str(), "NB_ATOM" | "NB_ATOMES") {
                    nb_atom = true;
                    cur.next();
                } else if matches!(u.as_str(), "POURCENTAGE_MASSIQUE" | "MASS_FRACTION") {
                    cur.next();
                }
            }
            let n = cur.next_usize("COMPOSITION DENSITY nuclide count")?;
            let mut nuclides = Vec::with_capacity(n);
            for _ in 0..n {
                let Some(iso) = cur.next() else {
                    return Err(cur.err("COMPOSITION DENSITY unexpected EOF"));
                };
                let val = cur.next_f64("COMPOSITION DENSITY nuclide fraction")?;
                nuclides.push((iso.text.clone(), val));
            }
            Ok(Some(Composition {
                name,
                temperature_k,
                kind: CompositionKind::Density {
                    density,
                    nb_atom,
                    nuclides,
                },
            }))
        }
        "MULTIGROUP_HOMOGENEOUS" => {
            let temperature_k = cur.next_f64("MULTIGROUP_HOMOGENEOUS temperature")?;
            let Some(nt) = cur.next() else {
                return Err(cur.err("MULTIGROUP_HOMOGENEOUS missing name"));
            };
            let name = nt.text.clone();
            cur.next(); // APOLLO2 or T4HOMOT4
            cur.next(); // burnup
            cur.next(); // filename
            doc.notices.push(Notice {
                message: format!(
                    "composition `{name}` uses MULTIGROUP_HOMOGENEOUS (no isotopic fractions in deck)"
                ),
            });
            Ok(Some(Composition {
                name,
                temperature_k,
                kind: CompositionKind::Homogeneous,
            }))
        }
        "MULTIGROUP" => {
            let is_density = cur.peek_upper().is_some_and(|u| u == "DENSITY" || u == "DENSITE");
            if is_density {
                cur.next();
                parse_one_composition(cur, "DENSITY", doc)
            } else {
                parse_one_composition(cur, "POINT_WISE", doc)
            }
        }
        "FILE" => {
            skip_electronic_properties(cur);
            let temperature_k = cur.next_f64("COMPOSITION FILE temperature")?;
            let Some(nt) = cur.next() else {
                return Err(cur.err("COMPOSITION FILE missing name"));
            };
            let name = nt.text.clone();
            let Some(ft) = cur.next() else {
                return Err(cur.err("COMPOSITION FILE missing filename"));
            };
            let fname = ft.text.clone();
            if let Some(base_dir) = cur.base_dir {
                let p = resolve_include(base_dir, &fname);
                if let Ok(text) = std::fs::read_to_string(&p)
                    && let Ok(sub_toks) = tokenize_str(&text)
                {
                    let mut sub_cur = Cursor::new(&sub_toks, p.parent());
                    while !sub_cur.eof() {
                        let skw = sub_cur.next().unwrap().text.to_ascii_uppercase();
                        if let Ok(Some(c)) = parse_one_composition(&mut sub_cur, &skw, doc)
                            && c.name.eq_ignore_ascii_case(&name)
                        {
                            return Ok(Some(c));
                        }
                    }
                }
            }
            doc.notices.push(Notice {
                message: format!(
                    "composition `{name}` references external file `{fname}` (not loaded)"
                ),
            });
            Ok(Some(Composition {
                name,
                temperature_k,
                kind: CompositionKind::Homogeneous,
            }))
        }
        _ => Ok(None),
    }
}

fn parse_geomcomp(cur: &mut Cursor<'_>, doc: &mut Document) -> Result<(), String> {
    let mut map = match std::mem::take(&mut doc.geomcomp) {
        GeomComp::ByVolume(m) => m,
        _ => Default::default(),
    };
    while let Some(t) = cur.peek() {
        let kw = t.text.to_ascii_uppercase();
        if matches!(kw.as_str(), "END_GEOMCOMP" | "END") {
            if kw == "END_GEOMCOMP" {
                cur.next();
            }
            break;
        }
        if matches!(kw.as_str(), "GEOMETRY" | "GEOMETRIE" | "COMPOSITION") {
            break;
        }
        let comp_name = cur.next().unwrap().text.clone();
        if cur.peek_upper().is_some_and(|u| u == "ALL_VOLUMES") {
            cur.next();
            doc.geomcomp = GeomComp::AllVolumes(comp_name);
            // Consume until END_GEOMCOMP.
            skip_until(
                cur,
                &["END_GEOMCOMP"],
                &["GEOMETRY", "GEOMETRIE", "COMPOSITION", "END"],
            );
            return Ok(());
        }
        let ids = cur.read_counted_i64s(&format!("GEOMCOMP `{comp_name}`"))?;
        for vid in ids {
            map.insert(vid, comp_name.clone());
        }
    }
    doc.geomcomp = GeomComp::ByVolume(map);
    Ok(())
}
