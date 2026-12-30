//! Build a [`talaia::Geometry`] from a parsed TRIPOLI-4 [`Document`].
//!
//! Converts cm → mm and degrees → radians, lowers all 8 `TYPE` shapes and all 15 `SURF`
//! types (with `TRANSFORM MATRIX`), resolves `COPY`, `V_ORIGIN`/`M_ORIGIN`, `ROTATION`,
//! two-pass `INTE`/`UNION`/`VMINUS` + `SMASH`/`FICTIVE`, and `RESC`/`RESH` lattices
//! (including `BASIS`, `EXCEPT`, `KEEP`, `MATCH`, `CELL`, `LOWER_CELL`, `VOL_EXCEPT`)
//! using shared logical volumes and placements.

use std::collections::{HashMap, HashSet};
use std::f64::consts::{FRAC_PI_6, TAU};

use talaia::bbox::Aabb;
use talaia::geometry::{Builder, Geometry, Placement, Volume as GeomVolume, VolumeKind};
use talaia::solid::{BoolOp, Phi, Solid, ZPlane};
use talaia::surface::{Quadric, Shape};
use talaia::transform::Affine;
use talaia::vec3::{Vec3, add, cross, dot, norm, normalize, scale, sub};

use crate::materials::flatten_composition;
use crate::model::*;

const CM_TO_MM: f64 = 10.0;

/// Non-fatal notice produced while building a TRIPOLI-4 geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildNotice {
    pub message: String,
}

/// Build a [`Geometry`] from `doc`.
pub fn build(doc: &Document) -> Result<(Geometry, Vec<BuildNotice>), String> {
    build_against(doc, None)
}

/// Build a [`Geometry`] from `doc`, reusing unchanged search structures from `prev` when given.
pub fn build_against(
    doc: &Document,
    prev: Option<&Geometry>,
) -> Result<(Geometry, Vec<BuildNotice>), String> {
    let mut ctx = BuildCtx::new(doc);
    let world = ctx.run()?;
    let g = match prev {
        Some(p) => ctx.builder.build_against(world, p)?.0,
        None => ctx.builder.build(world)?,
    };
    Ok((g, ctx.notices))
}

struct LatticeInfo {
    /// Center of the reference cell in cm.
    ref_center_cm: Vec3,
    /// Pitch vectors in cm: `(pu, pv, pw)`.
    pitch_cm: [Vec3; 3],
    counts: [i64; 3],
    basis: [i64; 3],
    /// Direct + transitive member volume IDs (including `ref_vol`) repeated by this lattice.
    members: Vec<i64>,
    /// Outer bounding solid in world coordinates (mm), used for `RESH` clipping and `L SMASH M`.
    outer_solid: u32,
    outer_bbox: Aabb,
    /// Bounding box of one reference cell in world coordinates (mm).
    ref_cell_bbox: Aabb,
    /// Built reusable logical volume ID of this lattice assembly (in world coordinates at ref_center).
    lattice_vol_id: Option<u32>,
}

type CellReplacements = HashMap<[i64; 3], Vec<(i64, i64)>>;

struct BuildCtx<'a> {
    doc: &'a Document,
    builder: Builder,
    notices: Vec<BuildNotice>,
    /// Expanded volumes (original + `COPY` clones) in declaration order.
    volumes: Vec<Volume>,
    vol_index: HashMap<i64, usize>,
    /// Material name (uppercase) → Talaia material ID.
    mat_ids: HashMap<String, u32>,
    void_mat_id: u32,
    /// Resolved surface shapes in world mm coordinates.
    surf_shapes: HashMap<i64, Shape>,
    /// Resolved center (or cone apex) of each `COMBI` / `CELL` / `LOWER_CELL` volume in cm.
    centers_cm: HashMap<i64, Vec3>,
    /// Pass 1: `raw_solid(vol_id)` (after `INTE`/`UNION`/`VMINUS`, before `SMASH`).
    raw_solids: HashMap<i64, u32>,
    /// Pass 2: `effective_solid(vol_id)` (after `SMASH` subtractions).
    eff_solids: HashMap<i64, u32>,
    /// Whether volume `v` was directly carved by at least one `FICTIVE` volume via `SMASH`.
    carved_by_fictive: HashSet<i64>,
    /// Lattice metadata keyed by lattice volume ID.
    lattices: HashMap<i64, LatticeInfo>,
    /// Volumes consumed as members of a lattice (not placed directly in World).
    in_lattice: HashSet<i64>,
    /// Volumes placed as daughters of a mother volume (e.g., contained `L SMASH M`).
    placed_in_mother: HashSet<i64>,
    /// Extra daughter placements attached to a mother volume ID (mother T4 ID → Vec<(vol_id, Affine)>).
    mother_daughters: HashMap<i64, Vec<(u32, Affine)>>,
    /// Per-lattice `CELL` replacements: `lattice_id -> cell -> (new_vol_id, replaced_vol_id)`.
    cell_replacements: HashMap<i64, CellReplacements>,
    /// `LOWER_CELL` replacements keyed by outermost lattice ID.
    lower_cell_replacements: HashMap<i64, Vec<(i64, Vec<LowerCellLevel>)>>,
    /// Unique solid counter for synthetic helper solids.
    synth_counter: usize,
}

impl<'a> BuildCtx<'a> {
    fn new(doc: &'a Document) -> Self {
        let mut builder = Builder::new();
        let void_mat_id = builder.add_material("VOID");
        builder.set_density(void_mat_id, Some(0.0));
        let mut mat_ids = HashMap::new();
        mat_ids.insert("VOID".to_string(), void_mat_id);
        mat_ids.insert("VIDE".to_string(), void_mat_id);

        Self {
            doc,
            builder,
            notices: Vec::new(),
            volumes: doc.volumes.clone(),
            vol_index: HashMap::new(),
            mat_ids,
            void_mat_id,
            surf_shapes: HashMap::new(),
            centers_cm: HashMap::new(),
            raw_solids: HashMap::new(),
            eff_solids: HashMap::new(),
            carved_by_fictive: HashSet::new(),
            lattices: HashMap::new(),
            in_lattice: HashSet::new(),
            placed_in_mother: HashSet::new(),
            mother_daughters: HashMap::new(),
            cell_replacements: HashMap::new(),
            lower_cell_replacements: HashMap::new(),
            synth_counter: 0,
        }
    }

    fn next_synth_name(&mut self, prefix: &str) -> String {
        let n = self.synth_counter;
        self.synth_counter += 1;
        format!("{prefix}_{n}")
    }

    fn add_solid(&mut self, name: impl Into<String>, solid: Solid) -> Result<u32, String> {
        Ok(self.builder.add_solid(name, &solid))
    }

    fn solid_bbox(&self, id: u32) -> Aabb {
        self.builder.solid(id).bbox
    }

    fn run(&mut self) -> Result<u32, String> {
        // 1. Register materials from COMPOSITION.
        self.build_materials();
        // 2. Lower all SURF declarations (with TRANSFORM MATRIX) into world-mm Shapes.
        self.build_surfaces()?;
        // 3. Expand COPY directives into cloned Volume entries.
        self.expand_copies()?;
        // Index volumes by ID.
        for (i, v) in self.volumes.iter().enumerate() {
            self.vol_index.insert(v.id, i);
        }
        // Index CELL and LOWER_CELL replacements before building lattices.
        for v in &self.volumes {
            match &v.body {
                VolumeBody::CellReplace {
                    cell,
                    lattice,
                    replace_vol,
                } => {
                    self.cell_replacements
                        .entry(*lattice)
                        .or_default()
                        .entry(*cell)
                        .or_default()
                        .push((v.id, *replace_vol));
                }
                VolumeBody::LowerCell { levels } if !levels.is_empty() => {
                    let outer_lat = levels.last().unwrap().lattice;
                    self.lower_cell_replacements
                        .entry(outer_lat)
                        .or_default()
                        .push((v.id, levels.clone()));
                }
                _ => {}
            }
        }

        // 4. Pass 1: resolve centers, raw_solids, and lattice geometry specs in declaration order.
        let n_vols = self.volumes.len();
        for idx in 0..n_vols {
            let vol = self.volumes[idx].clone();
            match &vol.body {
                VolumeBody::Lattice { .. } => {
                    self.prepare_lattice(&vol)?;
                }
                _ => {
                    self.build_raw_volume(&vol)?;
                }
            }
        }

        // 4b. Propagate inherited SMASH targets from reference cells onto lattices,
        // nested lattices, CELL/LOWER_CELL replacements, and M_ORIGIN refill lattices (§7.10.4).
        self.propagate_lattice_smashes();

        // 5. Pass 2: apply SMASH / ECRASE in topological order over non-lattice volumes.
        self.apply_smashes()?;

        // 6. Build lattice assemblies (bottom-up: declaration order guarantees inner before outer).
        let lattice_ids: Vec<i64> = self
            .volumes
            .iter()
            .filter(|v| matches!(v.body, VolumeBody::Lattice { .. }))
            .map(|v| v.id)
            .collect();
        for lid in lattice_ids {
            self.build_lattice_assembly(lid)?;
        }

        // 7. Create World assembly and place all top-level physical volumes and lattices.
        self.assemble_world()
    }

    fn build_materials(&mut self) {
        for comp in self.doc.compositions.values() {
            let key = comp.name.to_ascii_uppercase();
            if self.mat_ids.contains_key(&key) {
                continue;
            }
            let flat = flatten_composition(comp);
            let id = self.builder.add_material(&comp.name);
            if let Some(rho) = flat.density {
                self.builder.set_density(id, Some(rho));
            }
            if !flat.elements.is_empty() {
                self.builder
                    .set_elements(id, flat.elements.into_iter().map(|(z, w)| (z as u32, w)));
            }
            self.mat_ids.insert(key, id);
        }
    }

    fn material_for_volume(&mut self, vol_id: i64) -> u32 {
        let name = match &self.doc.geomcomp {
            GeomComp::AllVolumes(n) => Some(n.as_str()),
            GeomComp::ByVolume(m) => m.get(&vol_id).map(|s| s.as_str()),
            GeomComp::Empty => None,
        };
        let Some(name) = name else {
            return self.void_mat_id;
        };
        let key = name.to_ascii_uppercase();
        if let Some(&id) = self.mat_ids.get(&key) {
            return id;
        }
        let id = self.builder.add_material(name);
        self.mat_ids.insert(key, id);
        id
    }

    fn build_surfaces(&mut self) -> Result<(), String> {
        for surf in self.doc.surfaces.values() {
            let mut sh = lower_surface_kind(&surf.kind)?;
            if let Some(tid) = surf.transform_id {
                let tr = self.doc.transforms.get(&tid).ok_or_else(|| {
                    format!("SURF {} references undefined TRANSFORM {tid}", surf.id)
                })?;
                let aff = surface_transform_affine(tr)?;
                sh = sh.to_parent(&aff).ok_or_else(|| {
                    format!("SURF {} TRANSFORM {tid} cannot be applied to this surface", surf.id)
                })?;
            }
            self.surf_shapes.insert(surf.id, sh);
        }
        Ok(())
    }

    fn expand_copies(&mut self) -> Result<(), String> {
        if self.doc.copies.is_empty() {
            return Ok(());
        }
        let copies = self.doc.copies.clone();
        for copy in copies {
            let Some(src_idx) = self.volumes.iter().position(|v| v.id == copy.source_vol) else {
                return Err(format!("COPY references undefined VOLU {}", copy.source_vol));
            };
            let src_center = match &self.volumes[src_idx].body {
                VolumeBody::Combi { center, .. } => *center,
                _ => {
                    return Err(format!(
                        "COPY only supports COMBI source volumes (VOLU {})",
                        copy.source_vol
                    ));
                }
            };
            // Collect all volumes that directly or transitively SMASH source_vol.
            let mut group_ids: Vec<i64> = vec![copy.source_vol];
            let mut group_set: HashSet<i64> = [copy.source_vol].into_iter().collect();
            let mut changed = true;
            while changed {
                changed = false;
                for v in &self.volumes {
                    if !group_set.contains(&v.id) && v.smash.iter().any(|t| group_set.contains(t)) {
                        group_set.insert(v.id);
                        group_ids.push(v.id);
                        changed = true;
                    }
                }
            }
            // Preserve declaration order.
            let group: Vec<Volume> = self
                .volumes
                .iter()
                .filter(|v| group_set.contains(&v.id))
                .cloned()
                .collect();
            let _ = group_ids;

            for target in &copy.copies {
                let delta = sub(target.center, src_center);
                for orig in &group {
                    let mut cloned = orig.clone();
                    cloned.id = orig.id + target.increment;
                    cloned.name = orig
                        .name
                        .as_ref()
                        .map(|n| format!("{n}_copy_{}", cloned.id));
                    match &mut cloned.body {
                        VolumeBody::Combi {
                            center, origin_ref, ..
                        } => match origin_ref {
                            OriginRef::Absolute => {
                                *center = add(*center, delta);
                            }
                            OriginRef::Volume(ov) => {
                                if group_set.contains(ov) {
                                    *ov += target.increment;
                                } else {
                                    *center = add(*center, delta);
                                }
                            }
                            OriginRef::LatticeCell { .. } => {
                                *center = add(*center, delta);
                            }
                        },
                        VolumeBody::Rotation {
                            source_vol, center, ..
                        } => {
                            if group_set.contains(source_vol) {
                                *source_vol += target.increment;
                            }
                            *center = add(*center, delta);
                        }
                        _ => {}
                    }
                    for s in &mut cloned.smash {
                        if group_set.contains(s) {
                            *s += target.increment;
                        }
                    }
                    for op in &mut cloned.ops {
                        let list = match op {
                            VolOp::Inte(l) | VolOp::Union(l) | VolOp::VMinus(l) => l,
                        };
                        for id in list {
                            if group_set.contains(id) {
                                *id += target.increment;
                            }
                        }
                    }
                    self.volumes.push(cloned);
                }
            }
        }
        Ok(())
    }

    fn resolve_origin_cm(&self, origin_ref: OriginRef) -> Result<Vec3, String> {
        match origin_ref {
            OriginRef::Absolute => Ok([0.0; 3]),
            OriginRef::Volume(v) => self
                .centers_cm
                .get(&v)
                .copied()
                .ok_or_else(|| format!("V_ORIGIN references volume {v} with no known center")),
            OriginRef::LatticeCell { lattice, cell } => {
                let lat = self
                    .lattices
                    .get(&lattice)
                    .ok_or_else(|| format!("M_ORIGIN references unknown lattice {lattice}"))?;
                Ok(lattice_cell_center_cm(lat, cell))
            }
        }
    }

    fn build_raw_volume(&mut self, vol: &Volume) -> Result<(), String> {
        let base_solid = match &vol.body {
            VolumeBody::Combi {
                type_id,
                center,
                cone_height,
                origin_ref,
            } => {
                let orig = self.resolve_origin_cm(*origin_ref)?;
                let abs_center_cm = add(*center, orig);
                self.centers_cm.insert(vol.id, abs_center_cm);
                let st = self
                    .doc
                    .types
                    .get(type_id)
                    .ok_or_else(|| format!("VOLU {} references undefined TYPE {type_id}", vol.id))?
                    .clone();
                self.lower_combi_shape(vol.id, &st.kind, abs_center_cm, *cone_height)?
            }
            VolumeBody::Equa { plus, minus } => {
                let mut surfaces = Vec::with_capacity(plus.len() + minus.len());
                for &sid in plus {
                    let sh = self.surf_shapes.get(&sid).ok_or_else(|| {
                        format!("VOLU {} EQUA references undefined SURF {sid}", vol.id)
                    })?;
                    surfaces.push((sh.clone(), true));
                }
                for &sid in minus {
                    let sh = self.surf_shapes.get(&sid).ok_or_else(|| {
                        format!("VOLU {} EQUA references undefined SURF {sid}", vol.id)
                    })?;
                    surfaces.push((sh.clone(), false));
                }
                if surfaces.is_empty() {
                    return Err(format!("VOLU {} EQUA has no PLUS/MINUS surfaces", vol.id));
                }
                self.add_solid(format!("V{}_equa", vol.id), Solid::SurfaceRegion { surfaces })?
            }
            VolumeBody::Rotation {
                source_vol,
                axis,
                angle_deg,
                center,
            } => {
                let src_solid = *self.raw_solids.get(source_vol).ok_or_else(|| {
                    format!(
                        "VOLU {} ROTATION references undefined or later VOLU {source_vol}",
                        vol.id
                    )
                })?;
                let c_mm = scale(*center, CM_TO_MM);
                let r_l2p = axis_angle_rotation(*axis, angle_deg.to_radians())?;
                // Object rotation: p_world = c + R * (p_local - c) => p_local = R^T * (p_world - c) + c.
                let r_p2l = transpose3(r_l2p);
                let disp = sub(c_mm, mat_vec(r_p2l, c_mm));
                let aff = Affine::new(r_p2l, disp)
                    .map_err(|e| format!("VOLU {} ROTATION invalid transform: {e}", vol.id))?;
                if let Some(&sc) = self.centers_cm.get(source_vol) {
                    let rc = add(*center, mat_vec(r_l2p, sub(sc, *center)));
                    self.centers_cm.insert(vol.id, rc);
                }
                self.add_solid(
                    format!("V{}_rot", vol.id),
                    Solid::Transformed {
                        solid: src_solid,
                        transform: aff,
                    },
                )?
            }
            VolumeBody::CellReplace {
                cell,
                lattice,
                replace_vol,
            } => {
                let lat = self.lattices.get(lattice).ok_or_else(|| {
                    format!("VOLU {} CELL references unknown LATTICE {lattice}", vol.id)
                })?;
                let shift_cm = sub(lattice_cell_center_cm(lat, *cell), lat.ref_center_cm);
                let shift_mm = scale(shift_cm, CM_TO_MM);
                let rep_raw = *self.raw_solids.get(replace_vol).ok_or_else(|| {
                    format!(
                        "VOLU {} CELL REPLACE references unknown VOLU {replace_vol}",
                        vol.id
                    )
                })?;
                if let Some(&rc) = self.centers_cm.get(replace_vol) {
                    self.centers_cm.insert(vol.id, add(rc, shift_cm));
                }
                self.add_solid(
                    format!("V{}_cell", vol.id),
                    Solid::Transformed {
                        solid: rep_raw,
                        transform: Affine::translation(scale(shift_mm, -1.0)),
                    },
                )?
            }
            VolumeBody::LowerCell { levels } => {
                if levels.is_empty() {
                    return Err(format!("VOLU {} LOWER_CELL has depth 0", vol.id));
                }
                // Accumulate cell shifts from innermost to outermost lattice.
                let mut total_shift_cm = [0.0; 3];
                for lvl in levels {
                    let lat = self.lattices.get(&lvl.lattice).ok_or_else(|| {
                        format!(
                            "VOLU {} LOWER_CELL references unknown LATTICE {}",
                            vol.id, lvl.lattice
                        )
                    })?;
                    let shift = sub(lattice_cell_center_cm(lat, lvl.cell), lat.ref_center_cm);
                    total_shift_cm = add(total_shift_cm, shift);
                }
                let inner_vol = levels[0].volu;
                let base_solid_id = if let Some(&s) = self.raw_solids.get(&inner_vol) {
                    s
                } else if let Some(lat) = self.lattices.get(&inner_vol) {
                    lat.outer_solid
                } else {
                    return Err(format!(
                        "VOLU {} LOWER_CELL references unknown VOLU {inner_vol}",
                        vol.id
                    ));
                };
                if let Some(&rc) = self.centers_cm.get(&inner_vol) {
                    self.centers_cm.insert(vol.id, add(rc, total_shift_cm));
                } else if let Some(lat) = self.lattices.get(&inner_vol) {
                    self.centers_cm
                        .insert(vol.id, add(lat.ref_center_cm, total_shift_cm));
                }
                let shift_mm = scale(total_shift_cm, CM_TO_MM);
                self.add_solid(
                    format!("V{}_lowercell", vol.id),
                    Solid::Transformed {
                        solid: base_solid_id,
                        transform: Affine::translation(scale(shift_mm, -1.0)),
                    },
                )?
            }
            VolumeBody::Lattice { .. } => unreachable!(),
        };

        // Apply INTE, UNION, VMINUS strictly left-to-right (§7.9.1).
        let mut cur = base_solid;
        for (op_idx, op) in vol.ops.iter().enumerate() {
            match op {
                VolOp::Inte(ids) => {
                    for &other in ids {
                        let rhs = self.lookup_operand_solid(vol.id, other, "INTE")?;
                        cur = self.add_solid(
                            format!("V{}_inte_{op_idx}_{other}", vol.id),
                            Solid::Boolean {
                                op: BoolOp::Intersection,
                                a: cur,
                                b: rhs,
                                ta: Affine::IDENTITY,
                                tb: Affine::IDENTITY,
                            },
                        )?;
                    }
                }
                VolOp::Union(ids) => {
                    let mut nodes = vec![(cur, Affine::IDENTITY)];
                    for &other in ids {
                        let rhs = self.lookup_operand_solid(vol.id, other, "UNION")?;
                        nodes.push((rhs, Affine::IDENTITY));
                    }
                    cur = self.add_solid(
                        format!("V{}_union_{op_idx}", vol.id),
                        Solid::MultiUnion(nodes),
                    )?;
                }
                VolOp::VMinus(ids) => {
                    for &other in ids {
                        let rhs = self.lookup_operand_solid(vol.id, other, "VMINUS")?;
                        cur = self.add_solid(
                            format!("V{}_vminus_{op_idx}_{other}", vol.id),
                            Solid::Boolean {
                                op: BoolOp::Subtraction,
                                a: cur,
                                b: rhs,
                                ta: Affine::IDENTITY,
                                tb: Affine::IDENTITY,
                            },
                        )?;
                    }
                }
            }
        }

        self.raw_solids.insert(vol.id, cur);
        Ok(())
    }

    fn lookup_operand_solid(&self, vol_id: i64, other: i64, op: &str) -> Result<u32, String> {
        if let Some(&s) = self.raw_solids.get(&other) {
            Ok(s)
        } else if let Some(lat) = self.lattices.get(&other) {
            Ok(lat.outer_solid)
        } else {
            Err(format!(
                "VOLU {vol_id} {op} references undefined or later VOLU {other}"
            ))
        }
    }

    fn lower_combi_shape(
        &mut self,
        vol_id: i64,
        kind: &ShapeTypeKind,
        center_cm: Vec3,
        cone_height: Option<f64>,
    ) -> Result<u32, String> {
        let c_mm = scale(center_cm, CM_TO_MM);
        let placed = |this: &mut Self, solid: Solid, rot_l2p: [Vec3; 3], pos_mm: Vec3| -> Result<u32, String> {
            let prim_name = this.next_synth_name(&format!("V{vol_id}_prim"));
            let base = this.add_solid(prim_name, solid)?;
            let aff = Affine::from_local_to_parent(rot_l2p, pos_mm)
                .map_err(|e| format!("VOLU {vol_id}: invalid placement transform: {e}"))?;
            if aff == Affine::IDENTITY {
                Ok(base)
            } else {
                this.add_solid(
                    format!("V{vol_id}_base"),
                    Solid::Transformed {
                        solid: base,
                        transform: aff,
                    },
                )
            }
        };

        match kind {
            ShapeTypeKind::Sphere { radius } => {
                let s = Solid::orb(radius * CM_TO_MM);
                placed(self, s, I3, c_mm)
            }
            ShapeTypeKind::Box { hx, hy, hz } => {
                let s = Solid::Box {
                    dx: 0.5 * hx * CM_TO_MM,
                    dy: 0.5 * hy * CM_TO_MM,
                    dz: 0.5 * hz * CM_TO_MM,
                };
                placed(self, s, I3, c_mm)
            }
            ShapeTypeKind::CylAxis {
                axis,
                radius,
                half_height,
            } => {
                let s = Solid::Tube {
                    rmin: 0.0,
                    rmax: radius * CM_TO_MM,
                    dz: half_height * CM_TO_MM,
                    phi: Phi::FULL,
                };
                placed(self, s, axis_rotation_l2p(*axis), c_mm)
            }
            ShapeTypeKind::Cyl {
                radius,
                half_height,
                axis,
            } => {
                let s = Solid::Tube {
                    rmin: 0.0,
                    rmax: radius * CM_TO_MM,
                    dz: half_height * CM_TO_MM,
                    phi: Phi::FULL,
                };
                let rot = basis_for_z(*axis)?;
                placed(self, s, rot, c_mm)
            }
            ShapeTypeKind::Cone { theta_deg, axis } => {
                let h_cm = cone_height.ok_or_else(|| {
                    format!("VOLU {vol_id} uses CONE type without height")
                })?;
                let h_mm = h_cm * CM_TO_MM;
                let r_base = h_mm * theta_deg.to_radians().tan();
                let s = Solid::Cone {
                    rmin1: 0.0,
                    rmax1: 0.0,
                    rmin2: 0.0,
                    rmax2: r_base,
                    dz: 0.5 * h_mm,
                    phi: Phi::FULL,
                };
                let u = normalize(*axis);
                let mid_mm = add(c_mm, scale(u, 0.5 * h_mm));
                let rot = basis_for_z(*axis)?;
                placed(self, s, rot, mid_mm)
            }
            ShapeTypeKind::Parallelepiped { lengths, u, v, w } => {
                let s = parallelepiped_region(c_mm, *lengths, *u, *v, *w)?;
                self.add_solid(format!("V{vol_id}_para"), s)
            }
            ShapeTypeKind::Hexa {
                axis,
                diameter,
                height,
                theta_deg,
            } => {
                let rmax = 0.5 * diameter * CM_TO_MM;
                let hz = 0.5 * height * CM_TO_MM;
                // §7.4.7: theta=0 has flat normals along local ±X (phi.start = -30°);
                // theta=90 has flat normals along local ±Y (phi.start = 0°).
                let phi_start = if (theta_deg.rem_euclid(180.0) - 90.0).abs() < 1e-3 {
                    0.0
                } else {
                    -FRAC_PI_6
                };
                let s = Solid::Polyhedra {
                    phi: Phi {
                        start: phi_start,
                        delta: TAU,
                    },
                    sides: 6,
                    planes: vec![
                        ZPlane {
                            z: -hz,
                            rmin: 0.0,
                            rmax,
                        },
                        ZPlane {
                            z: hz,
                            rmin: 0.0,
                            rmax,
                        },
                    ],
                };
                placed(self, s, axis_rotation_l2p(*axis), c_mm)
            }
            ShapeTypeKind::Torus {
                axis,
                r_major,
                r_minor,
            } => {
                let s = Solid::Torus {
                    rmin: 0.0,
                    rmax: r_minor * CM_TO_MM,
                    rtor: r_major * CM_TO_MM,
                    phi: Phi::FULL,
                };
                let rot = basis_for_z(*axis)?;
                placed(self, s, rot, c_mm)
            }
            ShapeTypeKind::CombiSurfs(surfs) => {
                let mut surfaces = Vec::with_capacity(surfs.len());
                for &s in surfs {
                    let pos = s > 0;
                    let sid = s.abs();
                    let sh = self.surf_shapes.get(&sid).ok_or_else(|| {
                        format!("VOLU {vol_id} COMBI references undefined SURF {sid}")
                    })?;
                    surfaces.push((sh.clone(), pos));
                }
                self.add_solid(format!("V{vol_id}_combi"), Solid::SurfaceRegion { surfaces })
            }
        }
    }

    fn prepare_lattice(&mut self, vol: &Volume) -> Result<(), String> {
        let VolumeBody::Lattice {
            kind,
            ref_vol,
            counts,
            basis,
            ..
        } = &vol.body
        else {
            unreachable!();
        };

        // Determine reference cell center, pitch vectors, and outer bounding solid.
        let (ref_center_cm, pitch_cm, ref_cell_bbox, outer_solid) =
            if let Some(inner_lat) = self.lattices.get(ref_vol) {
                // Lattice of lattices (§7.10.6): pitch is inner lattice's span along its axes.
                let ref_c = inner_lat.ref_center_cm;
                let p = [
                    scale(inner_lat.pitch_cm[0], inner_lat.counts[0] as f64),
                    scale(inner_lat.pitch_cm[1], inner_lat.counts[1] as f64),
                    scale(inner_lat.pitch_cm[2], inner_lat.counts[2] as f64),
                ];
                let bbox = inner_lat.outer_bbox;
                let outer = self.build_resc_outer_box(vol.id, ref_c, p, *counts, *basis)?;
                (ref_c, p, bbox, outer)
            } else {
                let Some(&ridx) = self.vol_index.get(ref_vol) else {
                    return Err(format!(
                        "LATTICE {} references undefined VOLU {ref_vol}",
                        vol.id
                    ));
                };
                let rvol = self.volumes[ridx].clone();
                let ref_c = *self.centers_cm.get(ref_vol).ok_or_else(|| {
                    format!("LATTICE {} reference VOLU {ref_vol} has no center", vol.id)
                })?;
                let ref_bbox = self.solid_bbox(self.raw_solids[ref_vol]);
                let (type_id, _) = match &rvol.body {
                    VolumeBody::Combi { type_id, .. } => (*type_id, ()),
                    VolumeBody::CellReplace {
                        lattice,
                        replace_vol,
                        ..
                    } => {
                        let _ = lattice;
                        let ridx2 = *self.vol_index.get(replace_vol).ok_or_else(|| {
                            format!("CELL REPLACE references unknown VOLU {replace_vol}")
                        })?;
                        match &self.volumes[ridx2].body {
                            VolumeBody::Combi { type_id, .. } => (*type_id, ()),
                            _ => {
                                return Err(format!(
                                    "LATTICE {} reference VOLU {ref_vol} must be COMBI",
                                    vol.id
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(format!(
                            "LATTICE {} reference VOLU {ref_vol} must be COMBI or LATTICE",
                            vol.id
                        ));
                    }
                };
                let st = self.doc.types.get(&type_id).ok_or_else(|| {
                    format!("LATTICE {} references unknown TYPE {type_id}", vol.id)
                })?;
                match (kind, &st.kind) {
                    (LatticeKind::Resc, ShapeTypeKind::Box { hx, hy, hz }) => {
                        let p = [[*hx, 0.0, 0.0], [0.0, *hy, 0.0], [0.0, 0.0, *hz]];
                        let outer = self.build_resc_outer_box(vol.id, ref_c, p, *counts, *basis)?;
                        (ref_c, p, ref_bbox, outer)
                    }
                    (
                        LatticeKind::Resc,
                        ShapeTypeKind::Parallelepiped { lengths, u, v, w },
                    ) => {
                        let p = [
                            scale(normalize(*u), lengths[0]),
                            scale(normalize(*v), lengths[1]),
                            scale(normalize(*w), lengths[2]),
                        ];
                        let outer = self.build_resc_outer_box(vol.id, ref_c, p, *counts, *basis)?;
                        (ref_c, p, ref_bbox, outer)
                    }
                    (
                        LatticeKind::Resh,
                        ShapeTypeKind::Hexa {
                            axis,
                            diameter,
                            height,
                            theta_deg,
                        },
                    ) => {
                        let p = hex_pitch_vectors(*axis, *diameter, *height, *theta_deg);
                        let outer = self.build_resh_outer_prism(
                            vol.id,
                            *axis,
                            *diameter,
                            *height,
                            *theta_deg,
                            ref_c,
                            p,
                            *counts,
                            *basis,
                        )?;
                        (ref_c, p, ref_bbox, outer)
                    }
                    _ => {
                        return Err(format!(
                            "LATTICE {} kind {:?} incompatible with reference TYPE {type_id}",
                            vol.id, kind
                        ));
                    }
                }
            };

        // Collect all volumes defined before this lattice that directly or transitively
        // SMASH `ref_vol` (they are repeated as part of the reference cell, §7.10.1).
        let lat_decl_idx = self.vol_index[&vol.id];
        let mut members = vec![*ref_vol];
        let mut member_set: HashSet<i64> = [*ref_vol].into_iter().collect();
        let mut changed = true;
        while changed {
            changed = false;
            for v in &self.volumes[..lat_decl_idx] {
                if !member_set.contains(&v.id) && v.smash.iter().any(|t| member_set.contains(t)) {
                    member_set.insert(v.id);
                    members.push(v.id);
                    changed = true;
                }
            }
        }
        // Mark members as belonging to this lattice so they aren't placed directly in World.
        for &m in &members {
            self.in_lattice.insert(m);
        }

        let outer_bbox = self.solid_bbox(outer_solid);
        self.centers_cm.insert(vol.id, ref_center_cm);
        self.lattices.insert(
            vol.id,
            LatticeInfo {
                ref_center_cm,
                pitch_cm,
                counts: *counts,
                basis: *basis,
                members,
                outer_solid,
                outer_bbox,
                ref_cell_bbox,
                lattice_vol_id: None,
            },
        );
        Ok(())
    }

    fn build_resc_outer_box(
        &mut self,
        lat_id: i64,
        ref_center_cm: Vec3,
        pitch_cm: [Vec3; 3],
        counts: [i64; 3],
        basis: [i64; 3],
    ) -> Result<u32, String> {
        // Center of lattice = ref_center + sum_k (0.5*(n_k + 1) - basis_k) * pitch_k.
        let mut c_cm = ref_center_cm;
        for k in 0..3 {
            let off = 0.5 * (counts[k] as f64 + 1.0) - basis[k] as f64;
            c_cm = add(c_cm, scale(pitch_cm[k], off));
        }
        let lengths = [
            norm(pitch_cm[0]) * counts[0] as f64,
            norm(pitch_cm[1]) * counts[1] as f64,
            norm(pitch_cm[2]) * counts[2] as f64,
        ];
        let s = parallelepiped_region(
            scale(c_cm, CM_TO_MM),
            lengths,
            pitch_cm[0],
            pitch_cm[1],
            pitch_cm[2],
        )?;
        self.add_solid(format!("L{lat_id}_outer"), s)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_resh_outer_prism(
        &mut self,
        lat_id: i64,
        axis: Axis,
        diameter: f64,
        height: f64,
        theta_deg: f64,
        ref_center_cm: Vec3,
        pitch_cm: [Vec3; 3],
        counts: [i64; 3],
        basis: [i64; 3],
    ) -> Result<u32, String> {
        // §7.10.5: when MATCH is omitted, the outer boundary is a regular hexagonal prism
        // rotated by 90° relative to the cell orientation, centered on the lattice center.
        let mut c_cm = ref_center_cm;
        for k in 0..3 {
            let off = 0.5 * (counts[k] as f64 + 1.0) - basis[k] as f64;
            c_cm = add(c_cm, scale(pitch_cm[k], off));
        }
        // Flat-to-flat diameter of the outer hex prism spanning `ni` cells (rotated 90°):
        // Distance between opposite flats of the outer hex equals `(ni - 1) * D * sqrt(3)/2 + D * 2/sqrt(3)`?
        // Per Fig. 7.17/7.18: for ni=2 (3×3 grid with corners cut), the dashed outer hex passes
        // through the outer cell centers' midpoints: apothem = (ni * sqrt(3) / 2) * D / 2?
        // Actually in Fig. 7.17, cell 111..311 spans 2*D along X (3 cells, centers at -D, 0, +D),
        // and the dashed hex flat perpendicular to Y is at y = ±(ni) * D * sqrt(3)/2 / 2?
        // For ni=2 (3 cells along each side, wait: Fig 7.17 caption says `ni = nj = 2` and shows 3 cells
        // on the middle row: 121, 221, 321, so 2*ni - 1 = 3? No, cells are indexed 1..3 = 1..ni+1?
        // In Fig 7.17, indices are 1..3, so radius of outer hex = (counts[0] as f64) * 0.5 * diameter * 3.0_f64.sqrt() / 2.0).
        // Let's use the exact inscribed diameter spanning `counts[0]` cells:
        let outer_rmax = 0.5 * diameter * (counts[0] as f64) * (3.0_f64.sqrt() * 0.5) * CM_TO_MM;
        let outer_hz = 0.5 * height * (counts[2] as f64) * CM_TO_MM;
        let outer_theta: f64 = if (theta_deg.rem_euclid(180.0) - 90.0).abs() < 1e-3 {
            0.0
        } else {
            90.0
        };
        let phi_start = if (outer_theta - 90.0).abs() < 1e-3 {
            0.0
        } else {
            -FRAC_PI_6
        };
        let prim = self.add_solid(
            format!("L{lat_id}_hex_prim"),
            Solid::Polyhedra {
                phi: Phi {
                    start: phi_start,
                    delta: TAU,
                },
                sides: 6,
                planes: vec![
                    ZPlane {
                        z: -outer_hz,
                        rmin: 0.0,
                        rmax: outer_rmax,
                    },
                    ZPlane {
                        z: outer_hz,
                        rmin: 0.0,
                        rmax: outer_rmax,
                    },
                ],
            },
        )?;
        let aff = Affine::from_local_to_parent(axis_rotation_l2p(axis), scale(c_cm, CM_TO_MM))
            .map_err(|e| format!("LATTICE {lat_id}: invalid hex prism transform: {e}"))?;
        self.add_solid(
            format!("L{lat_id}_outer"),
            Solid::Transformed {
                solid: prim,
                transform: aff,
            },
        )
    }

    fn propagate_lattice_smashes(&mut self) {
        // Propagate in declaration order so chains (ref_vol -> inner lattice -> outer lattice,
        // or lattice -> CELL/M_ORIGIN -> refill lattice) inherit all external SMASH targets.
        // FICTIVE helper volumes (e.g. M_ORIGIN/V_ORIGIN virtual cells in Case 4) forward
        // inherited targets along the chain without themselves carving the mother volume.
        let n = self.volumes.len();
        let mut forwarded: HashMap<i64, Vec<i64>> = HashMap::new();
        for idx in 0..n {
            let vid = self.volumes[idx].id;
            let body = self.volumes[idx].body.clone();
            let mut inherited: Vec<i64> = Vec::new();
            let collect_from = |id: i64, vols: &[Volume], vidx: &HashMap<i64, usize>, fwd: &HashMap<i64, Vec<i64>>, out: &mut Vec<i64>| {
                if let Some(&i) = vidx.get(&id) {
                    out.extend_from_slice(&vols[i].smash);
                }
                if let Some(f) = fwd.get(&id) {
                    out.extend_from_slice(f);
                }
            };
            match &body {
                VolumeBody::Lattice { ref_vol, .. } => {
                    collect_from(*ref_vol, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                    if let Some(lat) = self.lattices.get(&vid) {
                        for &m in &lat.members {
                            collect_from(m, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                        }
                    }
                }
                VolumeBody::CellReplace {
                    lattice,
                    replace_vol,
                    ..
                } => {
                    collect_from(*lattice, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                    collect_from(*replace_vol, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                }
                VolumeBody::LowerCell { levels } => {
                    if let Some(outer) = levels.last() {
                        collect_from(outer.lattice, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                    }
                }
                VolumeBody::Combi { origin_ref, .. } => match origin_ref {
                    OriginRef::LatticeCell { lattice, .. } => {
                        collect_from(*lattice, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                    }
                    OriginRef::Volume(ov) => {
                        if let Some(&oi) = self.vol_index.get(ov)
                            && self.volumes[oi].fictive
                        {
                            collect_from(*ov, &self.volumes, &self.vol_index, &forwarded, &mut inherited);
                        }
                    }
                    OriginRef::Absolute => {}
                },
                _ => {}
            }
            if inherited.is_empty() {
                continue;
            }
            let own_members: HashSet<i64> = self
                .lattices
                .get(&vid)
                .map(|l| l.members.iter().copied().collect())
                .unwrap_or_default();
            let v = &mut self.volumes[idx];
            let mut kept = Vec::new();
            for target in inherited {
                if target != vid
                    && !own_members.contains(&target)
                    && !self.in_lattice.contains(&target)
                    && !self.lattices.contains_key(&target)
                    && !kept.contains(&target)
                {
                    kept.push(target);
                }
            }
            if v.fictive {
                forwarded.insert(vid, kept);
            } else {
                for target in kept {
                    if !v.smash.contains(&target) {
                        v.smash.push(target);
                    }
                }
            }
        }
    }

    fn apply_smashes(&mut self) -> Result<(), String> {
        // Build reverse-SMASH adjacency: target -> list of crushers (non-lattice volumes).
        let mut crushers_of: HashMap<i64, Vec<i64>> = HashMap::new();
        for v in &self.volumes {
            if matches!(v.body, VolumeBody::Lattice { .. }) {
                continue;
            }
            for &target in &v.smash {
                if self.lattices.contains_key(&target) {
                    // External volume smashing a lattice is handled in `build_lattice_assembly`.
                    continue;
                }
                // A volume that is repeated inside a lattice does not separately carve out an
                // external mother volume — its enclosing top-level lattice handles that SMASH.
                if self.in_lattice.contains(&v.id) && !self.in_lattice.contains(&target) {
                    continue;
                }
                crushers_of.entry(target).or_default().push(v.id);
                if v.fictive {
                    self.carved_by_fictive.insert(target);
                }
            }
        }

        // Resolve `effective_solid` recursively with cycle detection (§7.8.2.1).
        let non_lat_ids: Vec<i64> = self
            .volumes
            .iter()
            .filter(|v| !matches!(v.body, VolumeBody::Lattice { .. }))
            .map(|v| v.id)
            .collect();
        let mut visiting = HashSet::new();
        for vid in non_lat_ids {
            self.resolve_effective(vid, &crushers_of, &mut visiting)?;
        }

        // Handle `L SMASH M` (top-level lattice smashing a non-lattice surrounding volume M).
        let lat_smashes: Vec<(i64, Vec<i64>)> = self
            .volumes
            .iter()
            .filter(|v| {
                matches!(v.body, VolumeBody::Lattice { .. })
                    && !self.in_lattice.contains(&v.id)
                    && !v.smash.is_empty()
            })
            .map(|v| (v.id, v.smash.clone()))
            .collect();
        for (lid, targets) in lat_smashes {
            let lat_bbox = self.lattices[&lid].outer_bbox;
            let lat_outer = self.lattices[&lid].outer_solid;
            for target in targets {
                if self.lattices.contains_key(&target) {
                    continue;
                }
                let Some(&target_eff) = self.eff_solids.get(&target) else {
                    continue;
                };
                let target_bbox = self.solid_bbox(target_eff);
                if bbox_contains(&target_bbox, &lat_bbox, 1e-3) {
                    // Contained lattice: will be placed as daughter of `target` (O(1) boolean cost).
                    self.placed_in_mother.insert(lid);
                } else {
                    // Protruding lattice: subtract its outer bounding solid from `target`.
                    self.notices.push(BuildNotice {
                        message: format!(
                            "lattice VOLU {lid} SMASHes VOLU {target} while extending outside its bounds; subtracting lattice outer box"
                        ),
                    });
                    let sub_id = self.add_solid(
                        format!("V{target}_minus_L{lid}"),
                        Solid::Boolean {
                            op: BoolOp::Subtraction,
                            a: target_eff,
                            b: lat_outer,
                            ta: Affine::IDENTITY,
                            tb: Affine::IDENTITY,
                        },
                    )?;
                    self.eff_solids.insert(target, sub_id);
                }
            }
        }

        Ok(())
    }

    fn resolve_effective(
        &mut self,
        vid: i64,
        crushers_of: &HashMap<i64, Vec<i64>>,
        visiting: &mut HashSet<i64>,
    ) -> Result<u32, String> {
        if let Some(&eff) = self.eff_solids.get(&vid) {
            return Ok(eff);
        }
        if !visiting.insert(vid) {
            return Err(format!("cyclic SMASH dependency involving VOLU {vid}"));
        }
        let mut cur = self.raw_solids[&vid];
        if let Some(crushers) = crushers_of.get(&vid) {
            for &cid in crushers {
                // Ensure crusher is resolved first so we detect cycles and know if it was
                // carved by a FICTIVE volume (§7.8.1.2).
                let c_eff = self.resolve_effective(cid, crushers_of, visiting)?;
                let c_vol = &self.volumes[self.vol_index[&cid]];
                let cutter = if !c_vol.fictive && self.carved_by_fictive.contains(&cid) {
                    // `cid` was carved by a FICTIVE volume: that FICTIVE gap returns to `vid`,
                    // while any REAL volumes that smashed `cid` stay carved out of `vid`.
                    let mut parts = vec![(c_eff, Affine::IDENTITY)];
                    if let Some(sub_crushers) = crushers_of.get(&cid) {
                        for &sc in sub_crushers {
                            if !self.volumes[self.vol_index[&sc]].fictive {
                                parts.push((self.raw_solids[&sc], Affine::IDENTITY));
                            }
                        }
                    }
                    if parts.len() == 1 {
                        c_eff
                    } else {
                        let uname = self.next_synth_name(&format!("V{cid}_occ"));
                        self.add_solid(uname, Solid::MultiUnion(parts))?
                    }
                } else {
                    self.raw_solids[&cid]
                };
                cur = self.add_solid(
                    format!("V{vid}_smashed_by_{cid}"),
                    Solid::Boolean {
                        op: BoolOp::Subtraction,
                        a: cur,
                        b: cutter,
                        ta: Affine::IDENTITY,
                        tb: Affine::IDENTITY,
                    },
                )?;
            }
        }
        visiting.remove(&vid);
        self.eff_solids.insert(vid, cur);
        Ok(cur)
    }

    fn build_lattice_assembly(&mut self, lid: i64) -> Result<(), String> {
        // Collect any LOWER_CELL omission paths rooted at this lattice (outermost -> innermost).
        let omit_paths: Vec<Vec<[i64; 3]>> = self
            .lower_cell_replacements
            .get(&lid)
            .map(|reps| {
                reps.iter()
                    .map(|(_, levels)| levels.iter().rev().map(|l| l.cell).collect())
                    .collect()
            })
            .unwrap_or_default();

        let lat_vol_id = self.build_lattice_with_omissions(lid, &omit_paths)?;
        self.lattices.get_mut(&lid).unwrap().lattice_vol_id = Some(lat_vol_id);

        // If this lattice is placed inside a mother volume (L SMASH M), register it now.
        if self.placed_in_mother.contains(&lid) {
            let vol = self.volumes[self.vol_index[&lid]].clone();
            for &target in &vol.smash {
                if !self.lattices.contains_key(&target) {
                    self.mother_daughters
                        .entry(target)
                        .or_default()
                        .push((lat_vol_id, Affine::IDENTITY));
                }
            }
        }
        Ok(())
    }

    fn build_lattice_with_omissions(
        &mut self,
        lid: i64,
        omit_paths: &[Vec<[i64; 3]>],
    ) -> Result<u32, String> {
        // Fast path: if no omissions apply and we already built the shared lattice volume, reuse it.
        if omit_paths.is_empty()
            && let Some(existing) = self.lattices.get(&lid).and_then(|l| l.lattice_vol_id)
        {
            return Ok(existing);
        }

        let vol = self.volumes[self.vol_index[&lid]].clone();
        let VolumeBody::Lattice {
            kind,
            ref_vol,
            counts,
            basis,
            except,
            keep,
            hex_match,
        } = &vol.body
        else {
            unreachable!();
        };

        let ref_center_cm = self.lattices[&lid].ref_center_cm;
        let ref_center_mm = scale(ref_center_cm, CM_TO_MM);
        let pitch_cm = self.lattices[&lid].pitch_cm;
        let members = self.lattices[&lid].members.clone();
        let outer_solid = self.lattices[&lid].outer_solid;
        let outer_bbox = self.lattices[&lid].outer_bbox;
        let ref_cell_bbox = self.lattices[&lid].ref_cell_bbox;

        // Collect external volumes that SMASH this lattice.
        let ext_crushers: Vec<(i64, u32, Aabb)> = self
            .volumes
            .iter()
            .filter(|v| !matches!(v.body, VolumeBody::Lattice { .. }) && v.smash.contains(&lid))
            .filter_map(|v| {
                let s = *self.raw_solids.get(&v.id)?;
                Some((v.id, s, self.solid_bbox(s)))
            })
            .collect();

        // Build reusable cell-local logical assembly (full) and optional vol_except variant.
        let has_vol_except = members
            .iter()
            .any(|m| self.vol_index.get(m).is_some_and(|&i| self.volumes[i].vol_except));
        let full_cell_lv = self.build_cell_assembly(lid, "cell", &members, ref_center_mm, false)?;
        let except_cell_lv = if has_vol_except {
            Some(self.build_cell_assembly(lid, "cell_except", &members, ref_center_mm, true)?)
        } else {
            None
        };

        let except_set: HashSet<[i64; 3]> = except.iter().copied().collect();
        let keep_set: Option<HashSet<[i64; 3]>> = keep.as_ref().map(|k| k.iter().copied().collect());
        let cell_reps = self.cell_replacements.get(&lid).cloned().unwrap_or_default();

        // Build the lattice assembly volume (placed in world coordinates).
        let lat_name = if omit_paths.is_empty() {
            vol.name
                .clone()
                .unwrap_or_else(|| format!("LATTICE_{lid}"))
        } else {
            self.next_synth_name(&format!("LATTICE_{lid}_sub"))
        };
        let lat_vol_id = self.builder.add_volume(GeomVolume {
            name: lat_name,
            kind: VolumeKind::Assembly,
            placements: 0..0,
        });

        let mut placements = Vec::new();
        for i in 1..=counts[0] {
            for j in 1..=counts[1] {
                for k in 1..=counts[2] {
                    let cell = [i, j, k];
                    if let Some(ks) = &keep_set
                        && !ks.contains(&cell)
                    {
                        continue;
                    }
                    // Check LOWER_CELL omissions at this cell.
                    let mut sub_omits: Vec<Vec<[i64; 3]>> = Vec::new();
                    let mut omit_whole_cell = false;
                    for path in omit_paths {
                        if path.first() == Some(&cell) {
                            if path.len() == 1 {
                                omit_whole_cell = true;
                            } else {
                                sub_omits.push(path[1..].to_vec());
                            }
                        }
                    }
                    if omit_whole_cell {
                        continue;
                    }

                    let is_except = except_set.contains(&cell);
                    let cell_reps_here = cell_reps.get(&cell);
                    if is_except && !has_vol_except && cell_reps_here.is_none() {
                        // Entire cell excluded and not replaced in-place.
                        continue;
                    }

                    let mut offset_cm = [0.0; 3];
                    for ax in 0..3 {
                        offset_cm = add(
                            offset_cm,
                            scale(pitch_cm[ax], (cell[ax] - basis[ax]) as f64),
                        );
                    }
                    let offset_mm = scale(offset_cm, CM_TO_MM);
                    let cell_world_pos = add(ref_center_mm, offset_mm);
                    let cell_bbox = Aabb {
                        lo: add(ref_cell_bbox.lo, offset_mm),
                        hi: add(ref_cell_bbox.hi, offset_mm),
                    };

                    // If a LOWER_CELL omits a deeper sub-cell inside this nested lattice cell,
                    // build a specialized sub-lattice with the remaining tail paths.
                    if !sub_omits.is_empty() && self.lattices.contains_key(ref_vol) {
                        let sub_lv = self.build_lattice_with_omissions(*ref_vol, &sub_omits)?;
                        placements.push(Placement {
                            name: format!("cell_{i}_{j}_{k}"),
                            volume: sub_lv,
                            transform: Affine::translation(scale(offset_mm, -1.0)),
                            copy_number: i * 10_000 + j * 100 + k,
                            many: false,
                        });
                        continue;
                    }

                    // Determine if this cell needs clipping (RESH without MATCH) or external SMASH.
                    let needs_hex_clip = *kind == LatticeKind::Resh
                        && !*hex_match
                        && !bbox_contains(&outer_bbox, &cell_bbox, 1e-3);
                    let hitting_crushers: Vec<(i64, u32)> = ext_crushers
                        .iter()
                        .filter(|(_, _, cb)| bboxes_overlap(&cell_bbox, cb))
                        .map(|&(cid, cs, _)| (cid, cs))
                        .collect();

                    // Check if any CELL replacement overrides part or all of this cell.
                    if let Some(reps) = cell_reps_here {
                        // Omit replaced volumes (and their transitively smashing daughters).
                        let mut omitted = HashSet::new();
                        for &(_, rep_target) in reps {
                            omitted.insert(rep_target);
                        }
                        let mut ch = true;
                        while ch {
                            ch = false;
                            for &m in &members {
                                if !omitted.contains(&m)
                                    && let Some(&mi) = self.vol_index.get(&m)
                                    && self.volumes[mi].smash.iter().any(|t| omitted.contains(t))
                                {
                                    omitted.insert(m);
                                    ch = true;
                                }
                            }
                        }
                        let remaining: Vec<i64> = members
                            .iter()
                            .copied()
                            .filter(|m| !omitted.contains(m))
                            .collect();
                        if !remaining.is_empty() {
                            let partial_lv = self.build_cell_assembly(
                                lid,
                                &format!("cell_{i}_{j}_{k}"),
                                &remaining,
                                ref_center_mm,
                                is_except && has_vol_except,
                            )?;
                            placements.push(Placement {
                                name: format!("cell_{i}_{j}_{k}"),
                                volume: partial_lv,
                                transform: Affine::translation(scale(cell_world_pos, -1.0)),
                                copy_number: i * 10_000 + j * 100 + k,
                                many: false,
                            });
                        }
                        continue;
                    }

                    if !needs_hex_clip && hitting_crushers.is_empty() {
                        // Fast path: reuse shared cell logical assembly!
                        let lv = if is_except && has_vol_except {
                            except_cell_lv.unwrap()
                        } else {
                            full_cell_lv
                        };
                        placements.push(Placement {
                            name: format!("cell_{i}_{j}_{k}"),
                            volume: lv,
                            transform: Affine::translation(scale(cell_world_pos, -1.0)),
                            copy_number: i * 10_000 + j * 100 + k,
                            many: false,
                        });
                    } else {
                        // Specialize only this boundary/smashed cell.
                        let clip = needs_hex_clip.then_some(outer_solid);
                        let spec_lv = self.build_specialized_cell(
                            lid,
                            cell,
                            &members,
                            offset_mm,
                            is_except && has_vol_except,
                            clip,
                            &hitting_crushers,
                        )?;
                        placements.push(Placement {
                            name: format!("cell_{i}_{j}_{k}"),
                            volume: spec_lv,
                            transform: Affine::IDENTITY,
                            copy_number: i * 10_000 + j * 100 + k,
                            many: false,
                        });
                    }
                }
            }
        }

        let range = self.builder.add_placements(placements);
        self.builder.set_placements(lat_vol_id, range);
        Ok(lat_vol_id)
    }

    fn build_cell_assembly(
        &mut self,
        lid: i64,
        tag: &str,
        members: &[i64],
        ref_center_mm: Vec3,
        skip_vol_except: bool,
    ) -> Result<u32, String> {
        let cell_name = self.next_synth_name(&format!("L{lid}_{tag}"));
        let cell_lv = self.builder.add_volume(GeomVolume {
            name: cell_name,
            kind: VolumeKind::Assembly,
            placements: 0..0,
        });
        let mut cell_places = Vec::new();
        for &m in members {
            if let Some(sub_lat) = self.lattices.get(&m) {
                if let Some(sub_lv) = sub_lat.lattice_vol_id {
                    cell_places.push(Placement {
                        name: format!("LATTICE_{m}"),
                        volume: sub_lv,
                        // Shift inner lattice (built in world coords) into cell-local coords.
                        transform: Affine::translation(ref_center_mm),
                        copy_number: m,
                        many: false,
                    });
                }
                continue;
            }
            let mv = self.volumes[self.vol_index[&m]].clone();
            if mv.fictive || (skip_vol_except && mv.vol_except) {
                continue;
            }
            let eff = self.eff_solids[&m];
            // Shift member solid from world coords to cell-local coords (origin at ref_center_mm).
            let sname = self.next_synth_name(&format!("L{lid}_{tag}_V{m}"));
            let local_solid = self.add_solid(
                sname,
                Solid::Transformed {
                    solid: eff,
                    transform: Affine::translation(ref_center_mm),
                },
            )?;
            let mat = self.material_for_volume(m);
            let mv_name = mv.name.clone().unwrap_or_else(|| format!("VOLU_{m}"));
            let lv = self.builder.add_volume(GeomVolume {
                name: mv_name.clone(),
                kind: VolumeKind::Solid {
                    solid: local_solid,
                    material: mat,
                },
                placements: 0..0,
            });
            cell_places.push(Placement {
                name: mv_name,
                volume: lv,
                transform: Affine::IDENTITY,
                copy_number: m,
                many: false,
            });
        }
        let range = self.builder.add_placements(cell_places);
        self.builder.set_placements(cell_lv, range);
        Ok(cell_lv)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_specialized_cell(
        &mut self,
        lid: i64,
        cell: [i64; 3],
        members: &[i64],
        offset_mm: Vec3,
        skip_vol_except: bool,
        clip_solid: Option<u32>,
        crushers: &[(i64, u32)],
    ) -> Result<u32, String> {
        let spec_name = self.next_synth_name(&format!("L{lid}_spec_{}_{}_{}", cell[0], cell[1], cell[2]));
        let cell_lv = self.builder.add_volume(GeomVolume {
            name: spec_name,
            kind: VolumeKind::Assembly,
            placements: 0..0,
        });
        let mut places = Vec::new();
        for &m in members {
            if let Some(sub_lat) = self.lattices.get(&m) {
                if let Some(sub_lv) = sub_lat.lattice_vol_id {
                    places.push(Placement {
                        name: format!("LATTICE_{m}"),
                        volume: sub_lv,
                        transform: Affine::translation(scale(offset_mm, -1.0)),
                        copy_number: m,
                        many: false,
                    });
                }
                continue;
            }
            let mv = self.volumes[self.vol_index[&m]].clone();
            if mv.fictive || (skip_vol_except && mv.vol_except) {
                continue;
            }
            let eff = self.eff_solids[&m];
            let sname = self.next_synth_name(&format!("L{lid}_s_V{m}"));
            let mut s = self.add_solid(
                sname,
                Solid::Transformed {
                    solid: eff,
                    transform: Affine::translation(scale(offset_mm, -1.0)),
                },
            )?;
            if let Some(clip) = clip_solid {
                let cname = self.next_synth_name(&format!("L{lid}_clip_V{m}"));
                s = self.add_solid(
                    cname,
                    Solid::Boolean {
                        op: BoolOp::Intersection,
                        a: s,
                        b: clip,
                        ta: Affine::IDENTITY,
                        tb: Affine::IDENTITY,
                    },
                )?;
            }
            for &(cid, cs) in crushers {
                let subname = self.next_synth_name(&format!("L{lid}_sub_{cid}_V{m}"));
                s = self.add_solid(
                    subname,
                    Solid::Boolean {
                        op: BoolOp::Subtraction,
                        a: s,
                        b: cs,
                        ta: Affine::IDENTITY,
                        tb: Affine::IDENTITY,
                    },
                )?;
            }
            let mat = self.material_for_volume(m);
            let mv_name = mv.name.clone().unwrap_or_else(|| format!("VOLU_{m}"));
            let lv = self.builder.add_volume(GeomVolume {
                name: mv_name.clone(),
                kind: VolumeKind::Solid {
                    solid: s,
                    material: mat,
                },
                placements: 0..0,
            });
            places.push(Placement {
                name: mv_name,
                volume: lv,
                transform: Affine::IDENTITY,
                copy_number: m,
                many: false,
            });
        }
        let range = self.builder.add_placements(places);
        self.builder.set_placements(cell_lv, range);
        Ok(cell_lv)
    }

    fn assemble_world(&mut self) -> Result<u32, String> {
        let world_id = self.builder.add_volume(GeomVolume {
            name: "World".to_string(),
            kind: VolumeKind::Assembly,
            placements: 0..0,
        });

        let mut world_places = Vec::new();
        let vols = self.volumes.clone();
        for v in &vols {
            if self.in_lattice.contains(&v.id) || self.placed_in_mother.contains(&v.id) {
                continue;
            }
            if matches!(v.body, VolumeBody::Lattice { .. }) {
                if let Some(lv) = self.lattices.get(&v.id).and_then(|l| l.lattice_vol_id) {
                    let pname = v.name.clone().unwrap_or_else(|| format!("LATTICE_{}", v.id));
                    world_places.push(Placement {
                        name: pname,
                        volume: lv,
                        transform: Affine::IDENTITY,
                        copy_number: v.id,
                        many: false,
                    });
                }
                continue;
            }
            if v.fictive {
                continue;
            }
            let eff = self.eff_solids[&v.id];
            let mat = self.material_for_volume(v.id);
            let name = v.name.clone().unwrap_or_else(|| format!("VOLU_{}", v.id));
            let lv = self.builder.add_volume(GeomVolume {
                name: name.clone(),
                kind: VolumeKind::Solid {
                    solid: eff,
                    material: mat,
                },
                placements: 0..0,
            });
            if let Some(daughters) = self.mother_daughters.remove(&v.id) {
                let dplaces: Vec<Placement> = daughters
                    .into_iter()
                    .enumerate()
                    .map(|(i, (dv, tr))| Placement {
                        name: format!("daughter_{i}"),
                        volume: dv,
                        transform: tr,
                        copy_number: i as i64,
                        many: false,
                    })
                    .collect();
                let dr = self.builder.add_placements(dplaces);
                self.builder.set_placements(lv, dr);
            }
            world_places.push(Placement {
                name,
                volume: lv,
                transform: Affine::IDENTITY,
                copy_number: v.id,
                many: false,
            });
        }
        let wr = self.builder.add_placements(world_places);
        self.builder.set_placements(world_id, wr);
        Ok(world_id)
    }
}

// ---------------------------------------------------------------------------
// Surface & Geometry Math Helpers
// ---------------------------------------------------------------------------

const I3: [Vec3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn lower_surface_kind(kind: &SurfaceKind) -> Result<Shape, String> {
    Ok(match *kind {
        SurfaceKind::PlaneX(x0) => Shape::plane([1.0, 0.0, 0.0], x0 * CM_TO_MM),
        SurfaceKind::PlaneY(y0) => Shape::plane([0.0, 1.0, 0.0], y0 * CM_TO_MM),
        SurfaceKind::PlaneZ(z0) => Shape::plane([0.0, 0.0, 1.0], z0 * CM_TO_MM),
        SurfaceKind::Plane([a, b, c, d]) => {
            if norm([a, b, c]) == 0.0 {
                return Err("PLANE with zero normal".into());
            }
            Shape::plane([a, b, c], -d * CM_TO_MM)
        }
        SurfaceKind::Sphere { center, radius } => {
            Shape::Quadric(Quadric::sphere(scale(center, CM_TO_MM), radius * CM_TO_MM))
        }
        SurfaceKind::CylX { y0, z0, radius } => Shape::Quadric(Quadric::cylinder(
            [0.0, y0 * CM_TO_MM, z0 * CM_TO_MM],
            [1.0, 0.0, 0.0],
            radius * CM_TO_MM,
        )),
        SurfaceKind::CylY { x0, z0, radius } => Shape::Quadric(Quadric::cylinder(
            [x0 * CM_TO_MM, 0.0, z0 * CM_TO_MM],
            [0.0, 1.0, 0.0],
            radius * CM_TO_MM,
        )),
        SurfaceKind::CylZ { x0, y0, radius } => Shape::Quadric(Quadric::cylinder(
            [x0 * CM_TO_MM, y0 * CM_TO_MM, 0.0],
            [0.0, 0.0, 1.0],
            radius * CM_TO_MM,
        )),
        SurfaceKind::Cyl {
            origin,
            radius,
            axis,
        } => {
            if norm(axis) == 0.0 {
                return Err("CYL surface with zero axis".into());
            }
            Shape::Quadric(Quadric::cylinder(
                scale(origin, CM_TO_MM),
                axis,
                radius * CM_TO_MM,
            ))
        }
        SurfaceKind::ConeX { apex, theta_deg } => Shape::Quadric(Quadric::double_cone(
            scale(apex, CM_TO_MM),
            [1.0, 0.0, 0.0],
            theta_deg.to_radians().tan(),
        )),
        SurfaceKind::ConeY { apex, theta_deg } => Shape::Quadric(Quadric::double_cone(
            scale(apex, CM_TO_MM),
            [0.0, 1.0, 0.0],
            theta_deg.to_radians().tan(),
        )),
        SurfaceKind::ConeZ { apex, theta_deg } => Shape::Quadric(Quadric::double_cone(
            scale(apex, CM_TO_MM),
            [0.0, 0.0, 1.0],
            theta_deg.to_radians().tan(),
        )),
        SurfaceKind::Cone {
            apex,
            theta_deg,
            axis,
        } => {
            if norm(axis) == 0.0 {
                return Err("CONE surface with zero axis".into());
            }
            Shape::Quadric(Quadric::double_cone(
                scale(apex, CM_TO_MM),
                axis,
                theta_deg.to_radians().tan(),
            ))
        }
        SurfaceKind::Torus {
            axis,
            center,
            r_major,
            a,
            b,
        } => {
            let ax = match axis {
                Axis::X => 0,
                Axis::Y => 1,
                Axis::Z => 2,
            };
            // §7.5.14: `a` is perpendicular to R (along axis -> Shape::torus `b`),
            // `b` is parallel to R (across axis -> Shape::torus `c`).
            Shape::torus(
                scale(center, CM_TO_MM),
                ax,
                r_major * CM_TO_MM,
                a * CM_TO_MM,
                b * CM_TO_MM,
            )?
        }
        SurfaceKind::Quad([a, b, c, d, e, f, g, h, i, j]) => Shape::Quadric(Quadric {
            origin: [0.0; 3],
            a: [a, b, c, 0.5 * d, 0.5 * e, 0.5 * f],
            b: [g * CM_TO_MM, h * CM_TO_MM, i * CM_TO_MM],
            c: j * CM_TO_MM * CM_TO_MM,
        }),
    })
}

/// §7.5.16 & `t4_geom_convert`: `p_local = M^T * (p_world - t) + t`.
fn surface_transform_affine(tr: &SurfaceTransform) -> Result<Affine, String> {
    let t_mm = scale(tr.origin, CM_TO_MM);
    let mt = transpose3(tr.matrix);
    let disp = sub(t_mm, mat_vec(mt, t_mm));
    Affine::new(mt, disp).map_err(|e| format!("TRANSFORM {}: {e}", tr.id))
}

fn parallelepiped_region(
    center_mm: Vec3,
    lengths_cm: [f64; 3],
    u: Vec3,
    v: Vec3,
    w: Vec3,
) -> Result<Solid, String> {
    if norm(u) == 0.0 || norm(v) == 0.0 || norm(w) == 0.0 {
        return Err("PARALLELEPIPEDE has a zero direction vector".into());
    }
    let hu = scale(normalize(u), 0.5 * lengths_cm[0] * CM_TO_MM);
    let hv = scale(normalize(v), 0.5 * lengths_cm[1] * CM_TO_MM);
    let hw = scale(normalize(w), 0.5 * lengths_cm[2] * CM_TO_MM);

    let mut surfaces = Vec::with_capacity(6);
    for (dir, other1, other2) in [(hu, hv, hw), (hv, hw, hu), (hw, hu, hv)] {
        let mut n = cross(other1, other2);
        let nl = norm(n);
        if nl <= 1e-12 {
            return Err("PARALLELEPIPEDE has coplanar direction vectors".into());
        }
        n = scale(n, 1.0 / nl);
        if dot(n, dir) < 0.0 {
            n = scale(n, -1.0);
        }
        let d_pos = dot(n, add(center_mm, dir));
        let d_neg = dot(n, sub(center_mm, dir));
        // Inside: n·p <= d_pos (neg side of Plane(n, d_pos)) and n·p >= d_neg (pos side of Plane(n, d_neg)).
        surfaces.push((Shape::plane(n, d_pos), false));
        surfaces.push((Shape::plane(n, d_neg), true));
    }
    Ok(Solid::SurfaceRegion { surfaces })
}

/// Circular permutation rotation (local -> world) aligning local Z with `axis`.
fn axis_rotation_l2p(axis: Axis) -> [Vec3; 3] {
    match axis {
        // Local (X, Y, Z) -> World (Y, Z, X)
        Axis::X => [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        // Local (X, Y, Z) -> World (Z, X, Y)
        Axis::Y => [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        Axis::Z => I3,
    }
}

/// Right-handed rotation matrix (local -> world) whose 3rd column is `normalize(z_axis)`.
fn basis_for_z(z_axis: Vec3) -> Result<[Vec3; 3], String> {
    if norm(z_axis) == 0.0 {
        return Err("zero axis vector".into());
    }
    let ez = normalize(z_axis);
    let helper = if ez[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let ex = normalize(cross(helper, ez));
    let ey = cross(ez, ex);
    Ok([
        [ex[0], ey[0], ez[0]],
        [ex[1], ey[1], ez[1]],
        [ex[2], ey[2], ez[2]],
    ])
}

/// Pitch vectors in cm for a hexagonal `RESH` lattice (§7.10.5 Figs. 7.17–7.18).
fn hex_pitch_vectors(axis: Axis, diameter: f64, height: f64, theta_deg: f64) -> [Vec3; 3] {
    let s32 = 0.5 * 3.0_f64.sqrt();
    // In local frame where Z is the prism axis:
    // theta = 0 (Fig. 7.17): axis 1 = (D, 0, 0), axis 2 = (D/2, D*sqrt(3)/2, 0).
    // theta = 90 (Fig. 7.18): axis 1 = (D*sqrt(3)/2, D/2, 0), axis 2 = (0, D, 0).
    let (p1_loc, p2_loc) = if (theta_deg.rem_euclid(180.0) - 90.0).abs() < 1e-3 {
        ([diameter * s32, 0.5 * diameter, 0.0], [0.0, diameter, 0.0])
    } else {
        ([diameter, 0.0, 0.0], [0.5 * diameter, diameter * s32, 0.0])
    };
    let p3_loc = [0.0, 0.0, height];
    let r = axis_rotation_l2p(axis);
    [mat_vec(r, p1_loc), mat_vec(r, p2_loc), mat_vec(r, p3_loc)]
}

fn lattice_cell_center_cm(lat: &LatticeInfo, cell: [i64; 3]) -> Vec3 {
    let mut c = lat.ref_center_cm;
    for k in 0..3 {
        c = add(c, scale(lat.pitch_cm[k], (cell[k] - lat.basis[k]) as f64));
    }
    c
}

fn bbox_contains(outer: &Aabb, inner: &Aabb, tol: f64) -> bool {
    (0..3).all(|k| outer.lo[k] <= inner.lo[k] + tol && outer.hi[k] >= inner.hi[k] - tol)
}

fn bboxes_overlap(a: &Aabb, b: &Aabb) -> bool {
    (0..3).all(|k| a.lo[k] <= b.hi[k] && b.lo[k] <= a.hi[k])
}

fn axis_angle_rotation(axis: Vec3, angle_rad: f64) -> Result<[Vec3; 3], String> {
    if norm(axis) == 0.0 {
        return Err("ROTATION with zero axis vector".into());
    }
    let u = normalize(axis);
    let (s, c) = angle_rad.sin_cos();
    let t = 1.0 - c;
    let (x, y, z) = (u[0], u[1], u[2]);
    Ok([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])
}

fn transpose3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn mat_vec(m: [[f64; 3]; 3], v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}
