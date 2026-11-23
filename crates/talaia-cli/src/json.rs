//! The shapes every `--format json` output shares: a label and a box (design.md, section
//! 7.3). Each has one builder here, so the commands cannot drift apart. Lengths are in
//! mm; a missing value is `null`, never `""`.

use serde_json::{Value, json};
use talaia::reference::Label;
use talaia::{Aabb, Geometry, describe};

/// A placement as `{"placement", "copy", "volume"}`.
fn step(g: &Geometry, p: u32) -> Value {
    let pl = &g.placements[p as usize];
    json!({
        "placement": pl.name,
        "copy": pl.copy_number,
        "volume": g.volumes[pl.volume as usize].name,
    })
}

/// Where a point (or a segment) is: `status`, `path` (placements from the world down),
/// `volume` and `material` holding it (inside only), `density` (g/cm3, null when the
/// input does not give it) and `instance` (its id, [`talaia::instance`]), all inside
/// only (else `null`); `involved` (for overlaps, on-surface and unsupported points: the
/// chains of placements from the end of `path` to each daughter involved), and `text`
/// (as text output prints it).
pub(crate) fn label(g: &Geometry, l: &Label) -> Value {
    json!({
        "status": l.status.name(),
        "path": l.path.iter().map(|&p| step(g, p)).collect::<Vec<_>>(),
        "volume": l.volume(g).map(|v| &g.volumes[v as usize].name),
        "material": g.material_of(l).map(|m| &g.materials[m as usize].name),
        "density": g.material_of(l).and_then(|m| g.materials[m as usize].density),
        "instance": g.instance_of(l),
        "involved": l
            .involved
            .iter()
            .map(|c| c.iter().map(|&p| step(g, p)).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        "text": describe(g, l),
    })
}

/// A surface as `{"solid", "face"}`: the primitive solid it bounds and the face's
/// number in that solid's lowering (design.md, section 5); `null` at a line's ends.
pub(crate) fn surface(g: &Geometry, shape: Option<u32>) -> Value {
    match shape {
        None => Value::Null,
        Some(s) => {
            let f = g.faces[s as usize];
            json!({"solid": g.solids[f.solid as usize].name, "face": f.face})
        }
    }
}

/// A box as `{"lo": [x, y, z], "hi": [x, y, z]}` in mm; `null` if empty.
pub(crate) fn bbox(b: &Aabb) -> Value {
    if b.is_empty() {
        Value::Null
    } else {
        json!({"lo": b.lo, "hi": b.hi})
    }
}
