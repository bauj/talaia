//! Volume instances: each place a volume occupies in the geometry, numbered (after
//! llevant's `instance.rs`; design.md, section 4, "Identity").
//!
//! A volume placed in a mother that is itself placed twenty times is one volume but
//! twenty pieces of geometry. An *instance* is one such piece: a node of the placement
//! tree, named by its path from the world. Here each gets a dense id in `0 .. total`, so
//! that values can be kept per instance in a plain array (scores, colours), and a
//! descent can compute it as it goes.
//!
//! # Numbering
//!
//! - A *site* is a place a volume is put: a placement of it in a mother volume. Volumes
//!   that share their daughters (division cells) each give their own sites, so a site is
//!   a (mother, placement) pair.
//! - Every instance of the mother gives one instance of the volume at that site, so a
//!   volume's instances are a block per site, the sites in order of their mother and
//!   then of their placement, each block as long as the mother's instance count:
//!   `instance(v) = offset(site) + instance(mother)`.
//! - Volumes are numbered in order, so volume `v`'s instances are the ids
//!   `base(v) .. base(v + 1)`, and an instance's id is `base(v) + instance(v)`.
//!
//! The world has one instance. A volume nothing places below the world has none. If the
//! counts outgrow 64 bits, nothing gets an id.

use crate::geometry::Geometry;

/// The instance numbering of a geometry ([`Geometry::instance_ids`]).
#[derive(Clone, Debug, Default)]
pub struct Instances {
    /// Per volume: its first id; one more entry holds the total.
    base: Vec<u64>,
    /// Per volume: where its sites' offsets start in `offsets`, one per daughter.
    site_start: Vec<u32>,
    /// Offset of each site (mother, daughter placement) in the daughter's block.
    offsets: Vec<u64>,
    /// False when the counts overflow.
    valid: bool,
}

impl Instances {
    /// Number the instances of `g` below its world.
    pub fn new(g: &Geometry) -> Instances {
        let nv = g.volumes.len();
        // Volumes in an order where mothers come before daughters (from the world).
        let mut order = Vec::with_capacity(nv);
        let mut indegree = vec![0u32; nv];
        let mut seen = vec![false; nv];
        let mut stack = vec![g.world];
        seen[g.world as usize] = true;
        while let Some(v) = stack.pop() {
            for p in g.placements_of(v) {
                indegree[p.volume as usize] += 1;
                if !seen[p.volume as usize] {
                    seen[p.volume as usize] = true;
                    stack.push(p.volume);
                }
            }
        }
        let mut ready = vec![g.world];
        while let Some(v) = ready.pop() {
            order.push(v);
            for p in g.placements_of(v) {
                let d = &mut indegree[p.volume as usize];
                *d -= 1;
                if *d == 0 {
                    ready.push(p.volume);
                }
            }
        }
        // Instance counts, mothers first.
        let mut count = vec![0u64; nv];
        count[g.world as usize] = 1;
        let mut valid = true;
        for &v in &order {
            for p in g.placements_of(v) {
                match count[p.volume as usize].checked_add(count[v as usize]) {
                    Some(c) => count[p.volume as usize] = c,
                    None => valid = false,
                }
            }
        }
        let mut base = Vec::with_capacity(nv + 1);
        let mut total = 0u64;
        for &c in &count {
            base.push(total);
            match total.checked_add(c) {
                Some(t) => total = t,
                None => valid = false,
            }
        }
        base.push(total);
        // Site offsets: mothers in index order, then their placements.
        let mut site_start = Vec::with_capacity(nv);
        let mut offsets = Vec::new();
        let mut running = vec![0u64; nv];
        for v in 0..nv as u32 {
            site_start.push(offsets.len() as u32);
            for p in g.placements_of(v) {
                let r = &mut running[p.volume as usize];
                offsets.push(*r);
                // Unreachable mothers count 0: their sites take no ids.
                *r = r.saturating_add(count[v as usize]);
            }
        }
        Instances {
            base,
            site_start,
            offsets,
            valid,
        }
    }

    /// Instances in all.
    pub fn total(&self) -> Option<u64> {
        self.valid.then(|| *self.base.last().unwrap_or(&0))
    }

    /// The ids of volume `v`'s instances.
    pub fn of_volume(&self, v: u32) -> Option<std::ops::Range<u64>> {
        self.valid
            .then(|| self.base[v as usize]..self.base[v as usize + 1])
    }

    /// The id of the instance at `path` (placements from the world, as a label's), or
    /// `None` when the path does not go through the placement tree or ids overflow.
    pub fn of_path(&self, g: &Geometry, path: &[u32]) -> Option<u64> {
        if !self.valid {
            return None;
        }
        let (mut v, mut i) = (g.world, 0u64);
        for &p in path {
            let r = &g.volumes[v as usize].placements;
            if !(r.start <= p && p < r.end) {
                return None;
            }
            let site = self.site_start[v as usize] + (p - r.start);
            i += self.offsets[site as usize];
            v = g.placements[p as usize].volume;
        }
        Some(self.base[v as usize] + i)
    }

    /// The path of instance `id` ([`Instances::of_path`]'s inverse).
    pub fn path(&self, g: &Geometry, id: u64) -> Option<Vec<u32>> {
        if !self.valid || id >= *self.base.last()? {
            return None;
        }
        // The volume: the last base at or below id (volumes with no instance are empty
        // ranges, skipped).
        let mut v = self.base.partition_point(|&b| b <= id) - 1;
        while self.base[v] == self.base[v + 1] {
            v -= 1;
        }
        let mut i = id - self.base[v];
        let mut path = Vec::new();
        let mut v = v as u32;
        // Up to the world: the site whose block holds i.
        while v != g.world {
            let (mut found, mut best) = (None, 0u64);
            for m in 0..g.volumes.len() as u32 {
                let r = &g.volumes[m as usize].placements;
                for p in r.clone() {
                    if g.placements[p as usize].volume != v {
                        continue;
                    }
                    let off = self.offsets[(self.site_start[m as usize] + p - r.start) as usize];
                    let len = self.base[m as usize + 1] - self.base[m as usize];
                    if off <= i && i < off + len && (found.is_none() || off >= best) {
                        found = Some((m, p));
                        best = off;
                    }
                }
            }
            let (m, p) = found?;
            i -= best;
            path.push(p);
            v = m;
        }
        path.reverse();
        Some(path)
    }
}

#[cfg(test)]
mod tests;
