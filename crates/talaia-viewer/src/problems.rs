//! Problems panel (3rd sidebar tab) and 3D problem overlay (`llevant` `panels/problems.rs`
//! and `overlay::problems`, adapted to Talaia's per-volume overlap/protrusion checks).

use talaia::check::{CheckOptions, LocalProblemKind, Problem, ProblemKind, REPORT_DEPTH};
use talaia::view::short_name;
use talaia::{Aabb, Geometry, Label, Status, Vec3};

use crate::document::Document;
use crate::handles::Proj;

/// Pink highlight for overlaps (matches llevant `PROBLEM_MARK`).
pub const OVERLAP_COLOUR: egui::Color32 = egui::Color32::from_rgb(255, 90, 170);
/// Amber highlight for protrusions.
pub const PROTRUSION_COLOUR: egui::Color32 = egui::Color32::from_rgb(245, 165, 50);

/// Maximum number of problems listed in the panel.
const MAX_LISTED: usize = 500;
/// Maximum number of MANY protrusions listed in the collapsible section.
const MAX_MANY_LISTED: usize = 200;
/// Maximum number of problem boxes drawn in the 3D overlay (deepest first).
const MAX_OVERLAY_BOXES: usize = 200;
/// Subdivisions per wireframe box edge in the 3D overlay (avoids extreme projections near eye).
const EDGE_PIECES: usize = 8;

/// Persistent UI state for the Problems tab.
pub struct ProblemsState {
    pub scope_selected: bool,
    pub h: f64,
    pub edges: bool,
    pub min_depth: f64,
}

impl Default for ProblemsState {
    fn default() -> Self {
        Self {
            scope_selected: false,
            h: 100.0,
            edges: true,
            min_depth: REPORT_DEPTH,
        }
    }
}

/// Action requested by the Problems tab.
pub enum ProblemsAction {
    ToggleOnTop(bool),
    StartCheck {
        scope_selected: bool,
        opts: CheckOptions,
    },
    CancelCheck,
    GoTo {
        point: Vec3,
        bbox: Option<Aabb>,
        volumes: Vec<String>,
    },
    IsolateVolumes(Vec<String>),
}

/// Total number of active problems to badge on the Problems tab (check problems + slice-seen).
pub fn badge_count(doc: &Document) -> usize {
    let check_n = doc.check_run.as_ref().map_or(0, |r| r.check.problems.len());
    check_n + doc.slice.seen.len()
}

fn fmt_mm(v: f64) -> String {
    if v == 0.0 {
        "0 mm".to_string()
    } else if (0.01..1e5).contains(&v) {
        format!("{v:.2} mm")
    } else {
        format!("{v:.2e} mm")
    }
}

fn problem_daughter_volumes(g: &Geometry, p: &Problem) -> Vec<String> {
    let mut names = Vec::new();
    for chain in &p.chains {
        if let Some(&pl) = chain.last() {
            let v = g.placements[pl as usize].volume;
            let name = g.volumes[v as usize].name.clone();
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names
}

fn label_involved_volumes(g: &Geometry, l: &Label) -> Vec<String> {
    let mut names = Vec::new();
    for chain in &l.involved {
        if let Some(&pl) = chain.last() {
            let v = g.placements[pl as usize].volume;
            let name = g.volumes[v as usize].name.clone();
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    if names.is_empty()
        && let Some(v) = l.volume(g)
    {
        names.push(g.volumes[v as usize].name.clone());
    }
    names
}

fn problem_row(
    ui: &mut egui::Ui,
    g: &Geometry,
    idx: usize,
    p: &Problem,
    world_box: Option<Aabb>,
    action: &mut Option<ProblemsAction>,
) {
    let fill = if idx % 2 == 1 {
        ui.visuals().faint_bg_color
    } else {
        egui::Color32::TRANSPARENT
    };
    let (kind_str, colour) = match p.kind {
        ProblemKind::Overlap { .. } => ("overlap", OVERLAP_COLOUR),
        ProblemKind::Protrusion { .. } => {
            if p.many {
                ("MANY protrusion", PROTRUSION_COLOUR)
            } else {
                ("protrusion", PROTRUSION_COLOUR)
            }
        }
    };
    let mother_short = short_name(&g.volumes[p.volume as usize].name);
    let daughters = problem_daughter_volumes(g, p);
    let daughter_display: Vec<&str> = daughters.iter().map(|s| short_name(s)).collect();
    let tip = format!(
        "{kind_str} in {mother_short}\n\
         depth: {}\n\
         reach: {}\n\
         volume: {:.2e} ± {:.1e} mm³\n\
         found by: {}\n\
         instances: {}",
        fmt_mm(p.depth),
        fmt_mm(p.reach),
        p.estimate,
        p.sigma,
        p.found_by.name(),
        p.instances
    );

    egui::Frame::new()
        .fill(fill)
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(4, 3))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let can_go = p.world.is_some();
                if ui
                    .add_enabled(can_go, egui::Button::new("Go").small())
                    .on_hover_text(if can_go {
                        "Frame in 3D, slice through point, and select involved volumes"
                    } else {
                        "Volume is not placed below the world"
                    })
                    .clicked()
                    && let Some((_, wpt)) = &p.world
                {
                    *action = Some(ProblemsAction::GoTo {
                        point: *wpt,
                        bbox: world_box,
                        volumes: daughters.clone(),
                    });
                }
                if !daughters.is_empty()
                    && ui
                        .small_button("Iso")
                        .on_hover_text("Isolate involved volume(s) in 3D")
                        .clicked()
                {
                    *action = Some(ProblemsAction::IsolateVolumes(daughters.clone()));
                }
                ui.colored_label(colour, kind_str)
                    .on_hover_text(tip.clone());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(fmt_mm(p.depth)).monospace().small())
                        .on_hover_text(tip);
                });
            });
            ui.horizontal_wrapped(|ui| {
                let mut line = format!("{mother_short}: {}", daughter_display.join(" · "));
                if p.instances > 1 {
                    line.push_str(&format!("  (×{})", p.instances));
                }
                ui.label(egui::RichText::new(line).small().weak());
            });
        });
}

pub fn ui(ui: &mut egui::Ui, state: &mut ProblemsState, doc: &Document) -> Option<ProblemsAction> {
    let mut action = None;

    // 1. Display options.
    let mut on_top = doc.problems_on_top;
    if ui
        .checkbox(&mut on_top, "Show problems in 3D")
        .on_hover_text("Draw found problem boxes and slice-seen markers over everything in 3D")
        .changed()
    {
        action = Some(ProblemsAction::ToggleOnTop(on_top));
    }
    ui.separator();

    // 2. Check controls.
    ui.strong("Check overlaps & protrusions");
    let has_selection = doc
        .selection
        .as_ref()
        .is_some_and(|s| !s.volume_list.is_empty());
    if !has_selection {
        state.scope_selected = false;
    }
    ui.horizontal(|ui| {
        ui.radio_value(&mut state.scope_selected, false, "All volumes");
        ui.add_enabled(
            has_selection,
            egui::RadioButton::new(state.scope_selected, "Selection"),
        )
        .on_hover_text("Check only volumes matching the current Find selection")
        .clicked()
        .then(|| state.scope_selected = true);
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("h");
        ui.add(
            egui::DragValue::new(&mut state.h)
                .speed(1.0)
                .range(0.01..=1e5)
                .suffix(" mm"),
        )
        .on_hover_text("Line lattice spacing (100 mm recommended with edges)");
        ui.checkbox(&mut state.edges, "Edges")
            .on_hover_text("Trace solid edges to catch thin corners missed by coarse lines");
    });
    ui.horizontal(|ui| {
        ui.label("Min depth");
        ui.add(
            egui::DragValue::new(&mut state.min_depth)
                .speed(1e-4)
                .range(0.0..=1e3)
                .max_decimals(4)
                .suffix(" mm"),
        )
        .on_hover_text("Problems shallower than this are counted below threshold");
    });

    if let Some((step, secs)) = doc.check_running() {
        ui.horizontal(|ui| {
            ui.spinner();
            if ui.small_button("Cancel").clicked() {
                action = Some(ProblemsAction::CancelCheck);
            }
            let text = if step.is_empty() {
                format!("checking… ({secs:.1} s)")
            } else {
                format!("{step} ({secs:.1} s)")
            };
            ui.label(egui::RichText::new(text).small().weak());
        });
    } else if ui
        .button("Check")
        .on_hover_text("Run overlap and protrusion check in the background")
        .clicked()
    {
        let mut opts = CheckOptions::new(state.h);
        opts.edges = state.edges;
        opts.min_depth = state.min_depth;
        action = Some(ProblemsAction::StartCheck {
            scope_selected: state.scope_selected,
            opts,
        });
    }

    ui.separator();

    // Scrollable results area (check results, seen in slice, input notices).
    egui::ScrollArea::vertical().show(ui, |ui| {
        // Check results.
        if let Some(run) = &doc.check_run {
            let n = run.check.problems.len();
            let mut summary = format!(
                "{}: {n} problem{} (h = {} mm, {:.1} s)",
                run.scope,
                if n == 1 { "" } else { "s" },
                run.h,
                run.seconds
            );
            if !run.check.below.is_empty() {
                summary.push_str(&format!(", {} below", run.check.below.len()));
            }
            if !run.check.unmet.is_empty() {
                summary.push_str(&format!(", {} unmet seeds", run.check.unmet.len()));
            }
            ui.label(egui::RichText::new(summary).small().weak());

            if run.check.problems.is_empty() {
                ui.label(egui::RichText::new("No overlaps or ONLY protrusions found.").weak());
            } else {
                for (i, p) in run.check.problems.iter().take(MAX_LISTED).enumerate() {
                    let wb = run.world_boxes.get(i).copied().flatten();
                    problem_row(ui, &doc.g, i, p, wb, &mut action);
                }
                if run.check.problems.len() > MAX_LISTED {
                    ui.label(
                        egui::RichText::new(format!(
                            "… and {} smaller ones",
                            run.check.problems.len() - MAX_LISTED
                        ))
                        .small()
                        .weak(),
                    );
                }
            }

            if !run.check.many.is_empty() {
                ui.add_space(4.0);
                egui::CollapsingHeader::new(format!(
                    "MANY protrusions ({})",
                    run.check.many.len()
                ))
                .default_open(false)
                .show(ui, |ui| {
                    for (i, p) in run.check.many.iter().take(MAX_MANY_LISTED).enumerate() {
                        let wb = run.many_boxes.get(i).copied().flatten();
                        problem_row(ui, &doc.g, i, p, wb, &mut action);
                    }
                    if run.check.many.len() > MAX_MANY_LISTED {
                        ui.label(
                            egui::RichText::new(format!(
                                "… and {} more",
                                run.check.many.len() - MAX_MANY_LISTED
                            ))
                            .small()
                            .weak(),
                        );
                    }
                });
            }
            ui.separator();
        }

        // Seen in slice.
        let seen = &doc.slice.seen;
        egui::CollapsingHeader::new(format!("Seen in slice ({})", seen.len()))
            .default_open(!seen.is_empty())
            .show(ui, |ui| {
                if seen.is_empty() {
                    ui.label(egui::RichText::new("None so far.").weak());
                    return;
                }
                for (i, (label, pt)) in seen.iter().enumerate() {
                    let fill = if i % 2 == 1 {
                        ui.visuals().faint_bg_color
                    } else {
                        egui::Color32::TRANSPARENT
                    };
                    let desc = talaia::describe(&doc.g, label);
                    let vols = label_involved_volumes(&doc.g, label);
                    egui::Frame::new()
                        .fill(fill)
                        .corner_radius(3.0)
                        .inner_margin(egui::Margin::symmetric(4, 3))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                if ui
                                    .small_button("Go")
                                    .on_hover_text("Frame around point, slice through it, and select involved volumes")
                                    .clicked()
                                {
                                    action = Some(ProblemsAction::GoTo {
                                        point: *pt,
                                        bbox: None,
                                        volumes: vols.clone(),
                                    });
                                }
                                let (tag, col) = match label.status {
                                    Status::Overlap => ("overlap", OVERLAP_COLOUR),
                                    Status::Unsupported => ("unsupported", PROTRUSION_COLOUR),
                                    _ => ("problem", OVERLAP_COLOUR),
                                };
                                ui.colored_label(col, tag);
                            });
                            ui.label(egui::RichText::new(desc).small().weak());
                        });
                }
            });

        ui.separator();

        // Input notices & unsupported solids.
        let unsupported: Vec<(&str, &str)> = doc
            .g
            .solids
            .iter()
            .filter_map(|s| {
                s.unsupported
                    .as_deref()
                    .map(|why| (s.name.as_str(), why))
            })
            .collect();
        let total_input = doc.notices.len() + unsupported.len();
        egui::CollapsingHeader::new(format!("Input ({total_input})"))
            .default_open(false)
            .show(ui, |ui| {
                if total_input == 0 {
                    ui.label(egui::RichText::new("No reader notices or unsupported solids.").weak());
                    return;
                }
                if !unsupported.is_empty() {
                    ui.strong(format!("Unsupported solids ({})", unsupported.len()));
                    for (name, why) in unsupported.iter().take(200) {
                        ui.label(
                            egui::RichText::new(format!("{}: {why}", short_name(name)))
                                .small()
                                .color(PROTRUSION_COLOUR),
                        );
                    }
                    if unsupported.len() > 200 {
                        ui.label(
                            egui::RichText::new(format!(
                                "… and {} more",
                                unsupported.len() - 200
                            ))
                            .small()
                            .weak(),
                        );
                    }
                }
                if !doc.notices.is_empty() {
                    if !unsupported.is_empty() {
                        ui.add_space(4.0);
                    }
                    ui.strong(format!("Reader notices ({})", doc.notices.len()));
                    for n in doc.notices.iter().take(500) {
                        ui.label(egui::RichText::new(n).small().weak());
                    }
                    if doc.notices.len() > 500 {
                        ui.label(
                            egui::RichText::new(format!(
                                "… and {} more",
                                doc.notices.len() - 500
                            ))
                            .small()
                            .weak(),
                        );
                    }
                }
            });
    });

    action
}

/// Draw found problem boxes, live local-check problem boxes, and slice-seen overlap
/// markers over the 3D view.
pub fn draw_overlay(proj: &Proj<'_>, doc: &Document, painter: &egui::Painter) {
    let has_local = doc
        .local_check
        .as_ref()
        .is_some_and(|c| !c.problems.is_empty());
    if !doc.problems_on_top && !has_local {
        return;
    }
    let rect = proj.rect;
    let painter = painter.with_clip_rect(rect);
    let halo = egui::Stroke::new(3.5, egui::Color32::from_black_alpha(160));
    let near = rect.expand(2.0 * rect.width().max(rect.height()));

    let draw_box = |b: Aabb, colour: egui::Color32, width: f32| {
        let line = egui::Stroke::new(width, colour);
        let corner =
            |k: usize| [0, 1, 2].map(|a| if (k >> a) & 1 == 1 { b.hi[a] } else { b.lo[a] });
        let mut pieces = Vec::new();
        for k in 0..8usize {
            for a in 0..3 {
                if (k >> a) & 1 == 1 {
                    continue;
                }
                let (p0, p1) = (corner(k), corner(k | (1 << a)));
                let at = |s: f64| {
                    let x = [0, 1, 2].map(|d| p0[d] + s * (p1[d] - p0[d]));
                    proj.to_screen(x).filter(|o| near.contains(*o))
                };
                for n in 0..EDGE_PIECES {
                    let s0 = n as f64 / EDGE_PIECES as f64;
                    let s1 = (n + 1) as f64 / EDGE_PIECES as f64;
                    if let (Some(a_pt), Some(b_pt)) = (at(s0), at(s1)) {
                        pieces.push([a_pt, b_pt]);
                    }
                }
            }
        }
        for stroke in [halo, line] {
            for &seg in &pieces {
                painter.line_segment(seg, stroke);
            }
        }
    };

    // Always highlight the edited/picked placement's live local-check problems:
    // cyan wireframe for the conflicting partner volume(s), magenta/orange for the
    // overlap/protrusion region itself.
    const PARTNER_COLOUR: egui::Color32 = egui::Color32::from_rgb(70, 210, 240);
    if let Some(chk) = &doc.local_check {
        let edit_path = doc.picked.as_ref().map(|pk| pk.edit_path());
        for prob in &chk.problems {
            if let Some(ep) = &edit_path {
                let partner_path = match prob.kind {
                    LocalProblemKind::Overlap {
                        other_placement, ..
                    } => prefix_to_vol(&doc.g, ep, prob.mother).and_then(|mut base| {
                        base.extend_from_slice(&doc.g.entry_chain(prob.mother, other_placement)?);
                        Some(base)
                    }),
                    LocalProblemKind::Protrusion => prefix_to_vol(&doc.g, ep, prob.mother),
                    LocalProblemKind::DaughterProtrusion {
                        daughter_placement, ..
                    } => doc.g.entry_chain(prob.mother, daughter_placement).map(|c| {
                        let mut base = ep.clone();
                        base.extend_from_slice(&c);
                        base
                    }),
                };
                if let Some(pp) = partner_path
                    && let Some(pb) = crate::pick::instance_box(&doc.g, &pp)
                {
                    draw_box(pb, PARTNER_COLOUR, 1.8);
                }
            }
            let Some(b) = prob.world_bbox else {
                continue;
            };
            let colour = match prob.kind {
                LocalProblemKind::Overlap { .. } => OVERLAP_COLOUR,
                LocalProblemKind::Protrusion | LocalProblemKind::DaughterProtrusion { .. } => {
                    PROTRUSION_COLOUR
                }
            };
            draw_box(b, colour, 2.2);
        }
    }

    if !doc.problems_on_top {
        return;
    }

    if let Some(run) = &doc.check_run {
        for (i, p) in run.check.problems.iter().take(MAX_OVERLAY_BOXES).enumerate() {
            let Some(b) = run.world_boxes.get(i).copied().flatten() else {
                continue;
            };
            let colour = match p.kind {
                ProblemKind::Overlap { .. } => OVERLAP_COLOUR,
                ProblemKind::Protrusion { .. } => PROTRUSION_COLOUR,
            };
            draw_box(b, colour, 1.5);
        }
    }

    for (label, pt) in &doc.slice.seen {
        let Some(pos) = proj.to_screen(*pt) else {
            continue;
        };
        if !rect.contains(pos) {
            continue;
        }
        let colour = match label.status {
            Status::Overlap => OVERLAP_COLOUR,
            _ => PROTRUSION_COLOUR,
        };
        let r = 6.0;
        let line = egui::Stroke::new(1.8, colour);
        for stroke in [halo, line] {
            painter.circle_stroke(pos, r, stroke);
            painter.line_segment(
                [egui::pos2(pos.x - r - 2.0, pos.y), egui::pos2(pos.x + r + 2.0, pos.y)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(pos.x, pos.y - r - 2.0), egui::pos2(pos.x, pos.y + r + 2.0)],
                stroke,
            );
        }
    }
}

fn prefix_to_vol(g: &Geometry, path: &[u32], target_v: u32) -> Option<Vec<u32>> {
    if g.world == target_v {
        return Some(Vec::new());
    }
    for (k, &p) in path.iter().enumerate() {
        if g.placements[p as usize].volume == target_v {
            return Some(path[..=k].to_vec());
        }
    }
    None
}
