use std::sync::atomic::Ordering;
use std::thread;

use finn_core::{Move, MoveList, Position};
use finn_mcgs::{
    BoundKind, GraphArena, McgsConfig, McgsSearch, NodeId, PathStep, SelectOutcome, SelectScratch,
    UNPROBED_CP,
};

fn uniform_priors(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    vec![1.0 / n as f32; n]
}

fn expand_with_biased_move(
    search: &McgsSearch,
    node_id: NodeId,
    pos: &Position,
    favored_uci: Option<&str>,
    wdl: [f32; 3],
) {
    let mut list = MoveList::new();
    pos.generate_legal_moves(&mut list);
    let moves = list.as_slice();
    let mut priors = if let Some(uci) = favored_uci {
        let target = Move::from_uci(pos, uci).expect("favored move must be legal");
        moves
            .iter()
            .map(|&m| if m == target { 0.99 } else { 0.01 / moves.len().max(1) as f32 })
            .collect::<Vec<_>>()
    } else {
        uniform_priors(moves.len())
    };
    let sum: f32 = priors.iter().sum();
    if sum > 0.0 {
        for p in &mut priors {
            *p /= sum;
        }
    }
    search.apply_eval(node_id, wdl, 0.1, 1.0, 20.0, moves, &priors);
}

#[test]
fn transposition_dag_shares_node_and_visits() {
    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let start = Position::startpos();
    let root = search.get_or_create_root(&start).expect("root alloc");

    // Expand startpos with only the two move-order roots: e2e4 and g1f3.
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let nf3 = Move::from_uci(&start, "g1f3").unwrap();
    search.apply_eval(root, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[e4, nf3], &[0.8, 0.2]);

    // Path A: 1. e4 e5 2. Nf3 Nc6 3. Bc4
    let mut p_a1 = start;
    p_a1.make_move(e4);
    let e5_a = Move::from_uci(&p_a1, "e7e5").unwrap();
    let mut p_a2 = p_a1;
    p_a2.make_move(e5_a);
    let nf3_a = Move::from_uci(&p_a2, "g1f3").unwrap();
    let mut p_a3 = p_a2;
    p_a3.make_move(nf3_a);
    let nc6_a = Move::from_uci(&p_a3, "b8c6").unwrap();
    let mut p_a4 = p_a3;
    p_a4.make_move(nc6_a);

    // Path B: 1. Nf3 Nc6 2. e4 e5 (transposes to Path A on ply 4 via Polyglot EP hashing)
    let mut p_b1 = start;
    p_b1.make_move(nf3);
    let nc6_b = Move::from_uci(&p_b1, "b8c6").unwrap();
    let mut p_b2 = p_b1;
    p_b2.make_move(nc6_b);
    let e4_b = Move::from_uci(&p_b2, "e2e4").unwrap();
    let mut p_b3 = p_b2;
    p_b3.make_move(e4_b);
    let e5_b = Move::from_uci(&p_b3, "e7e5").unwrap();
    let mut p_b4 = p_b3;
    p_b4.make_move(e5_b);

    assert_eq!(p_a4.hash, p_b4.hash);
    assert_ne!(p_a3.hash, p_b3.hash);

    let mut seen_a = NodeId::NONE;
    for _ in 0..60 {
        match search.select(root, &start, &[]) {
            SelectOutcome::Leaf { node, path, pos, needs_expand, .. } => {
                if needs_expand {
                    if pos.hash == p_a1.hash {
                        search.apply_eval(node, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[e5_a], &[1.0]);
                    } else if pos.hash == p_a2.hash {
                        search.apply_eval(node, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[nf3_a], &[1.0]);
                    } else if pos.hash == p_a3.hash {
                        search.apply_eval(node, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[nc6_a], &[1.0]);
                    } else if pos.hash == p_b1.hash {
                        search.apply_eval(node, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[nc6_b], &[1.0]);
                    } else if pos.hash == p_b2.hash {
                        search.apply_eval(node, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[e4_b], &[1.0]);
                    } else if pos.hash == p_b3.hash {
                        search.apply_eval(node, [0.4, 0.4, 0.2], 0.1, 0.5, 30.0, &[e5_b], &[1.0]);
                    } else {
                        if pos.hash == p_a4.hash && seen_a.is_none() {
                            seen_a = node;
                        }
                        expand_with_biased_move(&search, node, &pos, None, [0.45, 0.35, 0.20]);
                    }
                }
                search.backup_path(&path, [0.45, 0.35, 0.20], None);
            }
            SelectOutcome::Terminal { path, outcome_q, bound_kind, bound_ply, .. } => {
                let wdl = [(1.0 + outcome_q) * 0.5, 0.0, (1.0 - outcome_q) * 0.5];
                search.backup_path(&path, wdl, Some((bound_kind, bound_ply)));
            }
        }
    }

    let id_a3 = search.arena().lookup_node(p_a3.hash).expect("a3 exists");
    let id_b3 = search.arena().lookup_node(p_b3.hash).expect("b3 exists");
    assert_ne!(id_a3, id_b3);
    let edge_a3 = &search.arena().edges(search.arena().node(id_a3))[0];
    let edge_b3 = &search.arena().edges(search.arena().node(id_b3))[0];

    let child_a = edge_a3.child_id();
    let child_b = edge_b3.child_id();
    assert!(!child_a.is_none());
    assert_eq!(child_a, child_b, "transposed paths must point to identical NodeId");
    if !seen_a.is_none() {
        assert_eq!(seen_a, child_a);
    }

    let edge_visits_a = edge_a3.visits.load(Ordering::Relaxed);
    let edge_visits_b = edge_b3.visits.load(Ordering::Relaxed);
    let shared_visits = search.arena().node(child_a).visits.load(Ordering::Relaxed);
    assert!(edge_visits_a > 0 && edge_visits_b > 0);
    assert_eq!(
        shared_visits,
        edge_visits_a + edge_visits_b,
        "transposed node must accumulate visits from both incoming edges"
    );
    assert!(search.arena().stats().tt_hits > 0);
}

#[test]
fn path_dependent_ghi_repetition_does_not_pollute_transposed_node() {
    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let start = Position::startpos();
    let root = search.get_or_create_root(&start).expect("root");

    // Force a 4-ply knight shuffle cycle back to startpos: 1. Nf3 Nf6 2. Ng1 Ng8.
    let nf3 = Move::from_uci(&start, "g1f3").unwrap();
    let mut p1 = start;
    p1.make_move(nf3);
    let nf6 = Move::from_uci(&p1, "g8f6").unwrap();
    let mut p2 = p1;
    p2.make_move(nf6);
    let ng1 = Move::from_uci(&p2, "f3g1").unwrap();
    let mut p3 = p2;
    p3.make_move(ng1);
    let ng8 = Move::from_uci(&p3, "f6g8").unwrap();
    let mut p4 = p3;
    p4.make_move(ng8);
    assert_eq!(p4.hash, start.hash);

    search.apply_eval(root, [0.7, 0.2, 0.1], 0.1, 0.2, 40.0, &[nf3], &[1.0]);

    let mut saw_rep_draw = false;
    for _ in 0..8 {
        match search.select(root, &start, &[]) {
            SelectOutcome::Leaf { node, path, pos, needs_expand, .. } => {
                if needs_expand {
                    if pos.hash == p1.hash {
                        search.apply_eval(node, [0.2, 0.2, 0.6], 0.1, 0.2, 40.0, &[nf6], &[1.0]);
                    } else if pos.hash == p2.hash {
                        search.apply_eval(node, [0.7, 0.2, 0.1], 0.1, 0.2, 40.0, &[ng1], &[1.0]);
                    } else if pos.hash == p3.hash {
                        search.apply_eval(node, [0.2, 0.2, 0.6], 0.1, 0.2, 40.0, &[ng8], &[1.0]);
                    } else {
                        panic!("unexpected leaf position");
                    }
                }
                search.backup_path(&path, [0.5, 0.3, 0.2], None);
            }
            SelectOutcome::Terminal {
                node,
                path,
                outcome_q,
                bound_kind,
                bound_ply,
            } => {
                assert_eq!(node, root);
                assert_eq!(bound_kind, BoundKind::ProvedDraw);
                assert_eq!(outcome_q, 0.0);
                saw_rep_draw = true;
                search.backup_path(&path, [0.0, 1.0, 0.0], Some((bound_kind, bound_ply)));
                break;
            }
        }
    }

    assert!(saw_rep_draw, "cycle back to root must trigger Terminal(ProvedDraw)");
    let root_node = search.arena().node(root);
    assert_eq!(
        root_node.bound_kind(),
        BoundKind::None,
        "shared transposed node must NOT be permanently marked ProvedDraw by a cyclic path"
    );
    assert!(!root_node.is_terminal());
    assert_eq!(root_node.in_flight.load(Ordering::Relaxed), 0);

    // Also verify 3-fold detection when game_history already contains the position twice.
    let mut single_step_pos = start;
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    single_step_pos.make_move(e4);
    let search2 = McgsSearch::with_mb(16, McgsConfig::default());
    let r2 = search2.get_or_create_root(&start).unwrap();
    search2.apply_eval(r2, [0.6, 0.3, 0.1], 0.1, 0.2, 40.0, &[e4], &[1.0]);
    let game_hist = [single_step_pos, single_step_pos];
    match search2.select(r2, &start, &game_hist) {
        SelectOutcome::Terminal {
            node,
            path,
            outcome_q,
            bound_kind,
            bound_ply,
        } => {
            assert_eq!(bound_kind, BoundKind::ProvedDraw);
            assert_eq!(outcome_q, 0.0);
            search2.backup_path(&path, [0.0, 1.0, 0.0], Some((bound_kind, bound_ply)));
            assert_eq!(search2.arena().node(node).bound_kind(), BoundKind::None);
            assert_eq!(search2.arena().node(node).in_flight.load(Ordering::Relaxed), 0);
        }
        other => panic!("expected Terminal(ProvedDraw) on 3-fold game history, got {other:?}"),
    }
}

#[test]
fn asymmetric_hard_clamp_overrides_high_visit_blunder() {
    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let start = Position::startpos();
    let root = search.get_or_create_root(&start).unwrap();

    let bad_mv = Move::from_uci(&start, "f2f3").unwrap();
    let safe_mv = Move::from_uci(&start, "e2e4").unwrap();
    search.apply_eval(root, [0.5, 0.4, 0.1], 0.1, 0.5, 30.0, &[bad_mv, safe_mv], &[0.9, 0.1]);

    let mut pos_bad = start;
    pos_bad.make_move(bad_mv);
    let mut pos_safe = start;
    pos_safe.make_move(safe_mv);

    let (bad_child, _) = search.arena().get_or_create_node(pos_bad.hash).unwrap();
    let (safe_child, _) = search.arena().get_or_create_node(pos_safe.hash).unwrap();
    let edges = search.arena().edges(search.arena().node(root));
    edges[0].child.store(bad_child.0, Ordering::Release);
    edges[1].child.store(safe_child.0, Ordering::Release);

    // Give bad_mv 10,000 visits with high averaged Q (+0.8 from root perspective => -0.8 at child).
    let step_bad = [PathStep {
        parent: root,
        edge_idx: 0,
        child: bad_child,
        pos_hash: pos_bad.hash,
    }];
    for _ in 0..10_000 {
        edges[0].in_flight.fetch_add(1, Ordering::Relaxed);
        search.arena().node(bad_child).in_flight.fetch_add(1, Ordering::Relaxed);
        search.backup_path(&step_bad, [0.10, 0.0, 0.90], None);
    }

    // Give safe_mv 500 visits with modest Q (+0.1 from root perspective => -0.1 at child).
    let step_safe = [PathStep {
        parent: root,
        edge_idx: 1,
        child: safe_child,
        pos_hash: pos_safe.hash,
    }];
    for _ in 0..500 {
        edges[1].in_flight.fetch_add(1, Ordering::Relaxed);
        search.arena().node(safe_child).in_flight.fetch_add(1, Ordering::Relaxed);
        search.backup_path(&step_safe, [0.45, 0.0, 0.55], None);
    }

    let before = search.select_best_move(root).expect("choice before clamp");
    assert_eq!(before.mv, bad_mv);

    // Apply HardClamp to bad_child: opponent is at least +0.70 (root <= -0.70).
    search.apply_hard_clamp(
        bad_child,
        BoundKind::HardClamp,
        0,
        7_000,
        10_000,
        700,
        6,
        None,
        0.0,
    );
    let after_clamp = search.select_best_move(root).expect("choice after hard clamp");
    assert_eq!(
        after_clamp.mv, safe_mv,
        "HardClamp must immediately override 10,000 high-Q visits"
    );

    // A shallower probe (depth 4 < 6) must NEVER overwrite or loosen a deeper HardClamp.
    search.apply_hard_clamp(
        bad_child,
        BoundKind::HardClamp,
        0,
        -10_000,
        -5_000,
        -600,
        4,
        None,
        0.0,
    );
    let after_shallow = search.select_best_move(root).expect("choice after shallow clamp");
    assert_eq!(
        after_shallow.mv, safe_mv,
        "Shallow depth-4 probe must not overwrite depth-6 HardClamp"
    );
    assert_eq!(search.arena().node(bad_child).ab_depth.load(Ordering::Acquire), 6);

    // Also test ProvedWin on bad_child (opponent forced mate) plus refutation prior boost.
    let mut bad_moves = MoveList::new();
    pos_bad.generate_legal_moves(&mut bad_moves);
    let refutation = Move::from_uci(&pos_bad, "e7e5").unwrap();
    let low_priors = uniform_priors(bad_moves.len());
    search.apply_eval(bad_child, [0.1, 0.0, 0.9], 0.1, 1.0, 20.0, bad_moves.as_slice(), &low_priors);
    search.apply_hard_clamp(
        bad_child,
        BoundKind::ProvedWin,
        3,
        10_000,
        10_000,
        30_000,
        u8::MAX,
        Some(refutation),
        0.95,
    );

    let after_proved = search.select_best_move(root).expect("choice after proved mate");
    assert_eq!(after_proved.mv, safe_mv);

    let ref_edge = search
        .arena()
        .edges(search.arena().node(bad_child))
        .iter()
        .find(|e| e.mv == refutation)
        .expect("refutation edge exists");
    assert!(ref_edge.prior() >= 0.94, "refutation prior must be boosted");
}

#[test]
fn exact_mate_propagation_and_ply_increment() {
    let search = McgsSearch::with_mb(16, McgsConfig::default());

    // Parent P has 2 moves: m1 -> C1, m2 -> C2.
    // 1) If C1 is ProvedLoss(ply = 0), P becomes ProvedWin(ply = 1).
    let start = Position::startpos();
    let p_win = search.get_or_create_root(&start).unwrap();
    let m1 = Move::from_uci(&start, "e2e4").unwrap();
    let m2 = Move::from_uci(&start, "d2d4").unwrap();
    search.apply_eval(p_win, [0.5, 0.4, 0.1], 0.1, 0.5, 20.0, &[m1, m2], &[0.5, 0.5]);

    let mut pos1 = start;
    pos1.make_move(m1);
    let (c1, _) = search.arena().get_or_create_node(pos1.hash).unwrap();
    let edges_win = search.arena().edges(search.arena().node(p_win));
    edges_win[0].child.store(c1.0, Ordering::Release);
    edges_win[0].in_flight.fetch_add(1, Ordering::Relaxed);
    search.arena().node(c1).in_flight.fetch_add(1, Ordering::Relaxed);

    search.backup_path(
        &[PathStep {
            parent: p_win,
            edge_idx: 0,
            child: c1,
            pos_hash: pos1.hash,
        }],
        [0.0, 0.0, 1.0],
        Some((BoundKind::ProvedLoss, 0)),
    );

    let p_win_node = search.arena().node(p_win);
    assert_eq!(p_win_node.bound_kind(), BoundKind::ProvedWin);
    assert_eq!(p_win_node.bound_ply.load(Ordering::Acquire), 1);

    // 2) Separate graph: Grandparent G -> only move -> Parent P -> two moves (C1, C2).
    // When BOTH C1 (ProvedWin ply 2) and C2 (ProvedWin ply 4) are proved opponent wins,
    // P becomes ProvedLoss(ply = 5) and G becomes ProvedWin(ply = 6).
    let search2 = McgsSearch::with_mb(16, McgsConfig::default());
    let g = search2.get_or_create_root(&start).unwrap();
    let gm = Move::from_uci(&start, "e2e4").unwrap();
    search2.apply_eval(g, [0.5, 0.4, 0.1], 0.1, 0.5, 20.0, &[gm], &[1.0]);

    let mut pos_p = start;
    pos_p.make_move(gm);
    let (p, _) = search2.arena().get_or_create_node(pos_p.hash).unwrap();
    search2.arena().edges(search2.arena().node(g))[0]
        .child
        .store(p.0, Ordering::Release);

    let pm1 = Move::from_uci(&pos_p, "e7e5").unwrap();
    let pm2 = Move::from_uci(&pos_p, "c7c5").unwrap();
    search2.apply_eval(p, [0.5, 0.4, 0.1], 0.1, 0.5, 20.0, &[pm1, pm2], &[0.5, 0.5]);

    let mut pos_c1 = pos_p;
    pos_c1.make_move(pm1);
    let mut pos_c2 = pos_p;
    pos_c2.make_move(pm2);
    let (gc1, _) = search2.arena().get_or_create_node(pos_c1.hash).unwrap();
    let (gc2, _) = search2.arena().get_or_create_node(pos_c2.hash).unwrap();
    let p_edges = search2.arena().edges(search2.arena().node(p));
    p_edges[0].child.store(gc1.0, Ordering::Release);
    p_edges[1].child.store(gc2.0, Ordering::Release);

    // Backup first losing child C1 (ProvedWin ply 2): P is NOT yet ProvedLoss.
    let g_edges = search2.arena().edges(search2.arena().node(g));
    g_edges[0].in_flight.fetch_add(1, Ordering::Relaxed);
    search2.arena().node(p).in_flight.fetch_add(1, Ordering::Relaxed);
    p_edges[0].in_flight.fetch_add(1, Ordering::Relaxed);
    search2.arena().node(gc1).in_flight.fetch_add(1, Ordering::Relaxed);
    search2.backup_path(
        &[
            PathStep {
                parent: g,
                edge_idx: 0,
                child: p,
                pos_hash: pos_p.hash,
            },
            PathStep {
                parent: p,
                edge_idx: 0,
                child: gc1,
                pos_hash: pos_c1.hash,
            },
        ],
        [1.0, 0.0, 0.0],
        Some((BoundKind::ProvedWin, 2)),
    );
    assert_eq!(search2.arena().node(p).bound_kind(), BoundKind::None);

    // Backup second losing child C2 (ProvedWin ply 4): P becomes ProvedLoss(5), G becomes ProvedWin(6).
    g_edges[0].in_flight.fetch_add(1, Ordering::Relaxed);
    search2.arena().node(p).in_flight.fetch_add(1, Ordering::Relaxed);
    p_edges[1].in_flight.fetch_add(1, Ordering::Relaxed);
    search2.arena().node(gc2).in_flight.fetch_add(1, Ordering::Relaxed);
    search2.backup_path(
        &[
            PathStep {
                parent: g,
                edge_idx: 0,
                child: p,
                pos_hash: pos_p.hash,
            },
            PathStep {
                parent: p,
                edge_idx: 1,
                child: gc2,
                pos_hash: pos_c2.hash,
            },
        ],
        [1.0, 0.0, 0.0],
        Some((BoundKind::ProvedWin, 4)),
    );

    assert_eq!(search2.arena().node(p).bound_kind(), BoundKind::ProvedLoss);
    assert_eq!(search2.arena().node(p).bound_ply.load(Ordering::Acquire), 5);
    assert_eq!(search2.arena().node(g).bound_kind(), BoundKind::ProvedWin);
    assert_eq!(search2.arena().node(g).bound_ply.load(Ordering::Acquire), 6);
}

#[test]
fn multithread_lock_free_stress_on_kiwipete() {
    const KIWIPETE: &str =
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    let kiwipete = Position::from_fen(KIWIPETE).expect("valid kiwipete FEN");
    let search = McgsSearch::with_mb(32, McgsConfig::default());
    let root = search.get_or_create_root(&kiwipete).expect("root");

    let threads = 8usize;
    let total_iters = 20_000usize;
    let per_thread = total_iters / threads;

    thread::scope(|scope| {
        for tid in 0..threads {
            let search_ref = &search;
            scope.spawn(move || {
                let mut list = MoveList::new();
                for iter in 0..per_thread {
                    match search_ref.select(root, &kiwipete, &[]) {
                        SelectOutcome::Leaf {
                            node,
                            path,
                            pos,
                            needs_expand,
                            ..
                        } => {
                            let eval_q = (((pos.hash >> 12) & 0xFF) as f32 / 255.0) * 0.6 - 0.3;
                            let wdl = [
                                ((1.0 + eval_q) * 0.45).clamp(0.0, 1.0),
                                0.10,
                                ((1.0 - eval_q) * 0.45).clamp(0.0, 1.0),
                            ];
                            if needs_expand {
                                list.clear();
                                pos.generate_legal_moves(&mut list);
                                let moves = list.as_slice();
                                let priors = uniform_priors(moves.len());
                                search_ref.apply_eval(
                                    node,
                                    wdl,
                                    0.15,
                                    1.2,
                                    24.0,
                                    moves,
                                    &priors,
                                );
                            }
                            if (iter + tid) % 25 == 0 && !path.is_empty() {
                                let lo = ((eval_q - 0.25).clamp(-1.0, 1.0) * 10_000.0) as i16;
                                let hi = ((eval_q + 0.25).clamp(-1.0, 1.0) * 10_000.0) as i16;
                                search_ref.apply_hard_clamp(
                                    node,
                                    BoundKind::HardClamp,
                                    0,
                                    lo,
                                    hi,
                                    UNPROBED_CP,
                                    6,
                                    None,
                                    0.0,
                                );
                            }
                            search_ref.backup_path(&path, wdl, None);
                        }
                        SelectOutcome::Terminal {
                            path,
                            outcome_q,
                            bound_kind,
                            bound_ply,
                            ..
                        } => {
                            let wdl = if bound_kind == BoundKind::ProvedDraw {
                                [0.0, 1.0, 0.0]
                            } else {
                                [
                                    ((1.0 + outcome_q) * 0.5).clamp(0.0, 1.0),
                                    0.0,
                                    ((1.0 - outcome_q) * 0.5).clamp(0.0, 1.0),
                                ]
                            };
                            search_ref.backup_path(&path, wdl, Some((bound_kind, bound_ply)));
                        }
                    }
                }
            });
        }
    });

    // At quiescence, zero nodes and zero edges may retain leaked in_flight counts.
    let arena = search.arena();
    let stats = arena.stats();
    assert!(stats.nodes_used > 10);
    for idx in 0..stats.nodes_used {
        let node = arena.node(NodeId(idx));
        assert_eq!(
            node.in_flight.load(Ordering::Relaxed),
            0,
            "node {idx} leaked in_flight"
        );
        for edge in arena.edges(node) {
            assert_eq!(
                edge.in_flight.load(Ordering::Relaxed),
                0,
                "edge under node {idx} leaked in_flight"
            );
        }
    }

    // Verify select_best_move and extract_pv produce a legal PV on Kiwipete.
    let best = search.select_best_move(root).expect("best move on kiwipete");
    assert!(best.visits > 0);
    let pv = search.extract_pv(root, 16);
    assert!(!pv.is_empty());
    assert_eq!(pv[0], best.mv);

    let mut replay = kiwipete;
    let mut legal = MoveList::new();
    for mv in pv {
        legal.clear();
        replay.generate_legal_moves(&mut legal);
        assert!(
            legal.as_slice().contains(&mv),
            "PV move {} must be legal",
            mv.to_uci()
        );
        replay.make_move(mv);
    }
}

#[test]
fn arena_exhaustion_and_reset_do_not_panic() {
    let mut arena = GraphArena::with_capacities(4, 16);
    let mut ids = Vec::new();
    for h in 1u64..=4 {
        let (id, is_new) = arena.get_or_create_node(h).expect("fits in capacity");
        assert!(is_new);
        ids.push(id);
    }
    // Existing hash still succeeds when arena is full.
    assert_eq!(arena.get_or_create_node(2), Some((ids[1], false)));
    // New hash cleanly returns None without panicking.
    assert_eq!(arena.get_or_create_node(999), None);

    // Reset restores full capacity.
    arena.reset();
    assert_eq!(arena.node_count(), 0);
    assert_eq!(arena.edge_count(), 0);
    let (reused, is_new) = arena.get_or_create_node(999).expect("available after reset");
    assert!(is_new);
    assert_eq!(reused, NodeId(0));
}

#[test]
fn mcgs_tree_reuse_preserves_subtree_across_moves() {
    let mut search = McgsSearch::with_mb(16, McgsConfig::default());
    let start = Position::startpos();
    let root = search.get_or_create_root(&start).expect("root alloc");

    // Bias 1. e4 strongly so its subtree is deeply expanded and visited.
    expand_with_biased_move(&search, root, &start, Some("e2e4"), [0.45, 0.35, 0.20]);

    for _ in 0..80 {
        match search.select(root, &start, &[]) {
            SelectOutcome::Leaf {
                node,
                path,
                pos,
                needs_expand,
                ..
            } => {
                if needs_expand {
                    expand_with_biased_move(&search, node, &pos, None, [0.40, 0.35, 0.25]);
                }
                search.backup_path(&path, [0.40, 0.35, 0.25], None);
            }
            SelectOutcome::Terminal {
                path,
                outcome_q,
                bound_kind,
                bound_ply,
                ..
            } => {
                let wdl = [(1.0 + outcome_q) * 0.5, 0.0, (1.0 - outcome_q) * 0.5];
                search.backup_path(&path, wdl, Some((bound_kind, bound_ply)));
            }
        }
    }

    let stability = search.root_stability(root);
    assert!(stability.total_visits >= 80);
    assert!(stability.best_visits > stability.second_visits);
    assert!(!stability.is_proved);
    assert!(search.arena_fill_ratio() < 0.75);

    let e4 = Move::from_uci(&start, "e2e4").expect("e2e4 legal");
    let mut after_e4 = start;
    after_e4.make_move(e4);

    let reused_id = search
        .get_or_create_root(&after_e4)
        .expect("reused e4 root");
    let reused_node = search.arena().node(reused_id);
    let visits_before = reused_node.visits.load(Ordering::Relaxed);
    let edges_before = search.arena().edges(reused_node).len();
    let linked_grandchildren_before = search
        .arena()
        .edges(reused_node)
        .iter()
        .filter(|e| !e.child_id().is_none())
        .count();

    assert!(visits_before > 0, "reused subtree must preserve visits");
    assert!(
        reused_node.is_expanded(),
        "reused subtree must remain expanded without re-expanding"
    );
    assert!(edges_before > 0, "reused subtree must retain edges");
    assert!(
        linked_grandchildren_before > 0,
        "reused subtree must retain linked child nodes"
    );

    // prepare_root below 75% occupancy must return the exact same NodeId without resetting.
    let prepared_id = search.prepare_root(&after_e4);
    assert_eq!(prepared_id, reused_id);
    assert_eq!(
        search.arena().node(prepared_id).visits.load(Ordering::Relaxed),
        visits_before
    );

    // Once occupancy crosses 75%, prepare_root resets the arena cleanly.
    let mut tight = McgsSearch::new(GraphArena::with_capacities(4, 32), McgsConfig::default());
    let _r0 = tight.arena().get_or_create_node(10).expect("slot 0");
    let _r1 = tight.arena().get_or_create_node(20).expect("slot 1");
    let _r2 = tight.arena().get_or_create_node(30).expect("slot 2");
    assert!(tight.arena_fill_ratio() >= 0.75);
    let fresh = tight.prepare_root(&after_e4);
    assert_eq!(fresh, NodeId(0));
    assert_eq!(tight.arena().node_count(), 1);
}

#[test]
fn mlh_utility_prefers_fast_wins_and_stubborn_losses() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();

    // Winning root (Q > 0): identical Q and priors, but e4 has shorter MLH (6 vs 40).
    let win_search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = win_search.get_or_create_root(&start).unwrap();
    win_search.apply_eval(root, [0.9, 0.05, 0.05], 0.0, 0.2, 25.0, &[e4, d4], &[0.5, 0.5]);
    for _ in 0..2 {
        if let SelectOutcome::Leaf { node, path, pos, .. } = win_search.select(root, &start, &[]) {
            let mut after_e4 = start;
            after_e4.make_move(e4);
            let mlh = if pos.hash == after_e4.hash { 6.0 } else { 40.0 };
            let mut replies = MoveList::new();
            pos.generate_legal_moves(&mut replies);
            let p = vec![1.0 / replies.len() as f32; replies.len()];
            win_search.apply_eval(node, [0.05, 0.05, 0.9], 0.0, 0.2, mlh, replies.as_slice(), &p);
            win_search.backup_path(&path, [0.05, 0.05, 0.9], None);
        }
    }
    match win_search.select(root, &start, &[]) {
        SelectOutcome::Leaf { path, .. } => {
            let chosen = win_search.arena().edges(win_search.arena().node(root))[path[0].edge_idx as usize].mv;
            assert_eq!(chosen, e4, "winning position should prefer shorter-MLH move");
        }
        other => panic!("expected Leaf, got {other:?}"),
    }

    // Losing root (Q < 0): identical Q and priors, d4 has longer MLH (45 vs 5) -> preferred.
    let lose_search = McgsSearch::with_mb(16, McgsConfig::default());
    let root2 = lose_search.get_or_create_root(&start).unwrap();
    lose_search.apply_eval(root2, [0.05, 0.05, 0.9], 0.0, 0.2, 25.0, &[e4, d4], &[0.5, 0.5]);
    for _ in 0..2 {
        if let SelectOutcome::Leaf { node, path, pos, .. } = lose_search.select(root2, &start, &[]) {
            let mut after_e4 = start;
            after_e4.make_move(e4);
            let mlh = if pos.hash == after_e4.hash { 5.0 } else { 45.0 };
            let mut replies = MoveList::new();
            pos.generate_legal_moves(&mut replies);
            let p = vec![1.0 / replies.len() as f32; replies.len()];
            lose_search.apply_eval(node, [0.9, 0.05, 0.05], 0.0, 0.2, mlh, replies.as_slice(), &p);
            lose_search.backup_path(&path, [0.9, 0.05, 0.05], None);
        }
    }
    match lose_search.select(root2, &start, &[]) {
        SelectOutcome::Leaf { path, .. } => {
            let chosen = lose_search.arena().edges(lose_search.arena().node(root2))[path[0].edge_idx as usize].mv;
            assert_eq!(chosen, d4, "losing position should prefer longer-MLH defense");
        }
        other => panic!("expected Leaf, got {other:?}"),
    }
}

#[test]
fn lcb_root_selection_and_calibrated_ab_rescue() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();
    let c4 = Move::from_uci(&start, "c2c4").unwrap();

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.5, 0.3, 0.2], 0.0, 0.5, 30.0, &[e4, d4, c4], &[0.5, 0.3, 0.2]);

    let edges = search.arena().edges(search.arena().node(root));
    // e4: 400 visits at Q = +0.200 (strong consensus)
    edges[0].visits.store(400, Ordering::Relaxed);
    edges[0].q_edge_sum.store((400.0 * 0.200 * 1_000_000.0) as i64, Ordering::Relaxed);
    // d4: 64 visits (16% of max, mature) at Q = +0.205 (noisy tiny edge -> LCB must still pick e4)
    edges[1].visits.store(64, Ordering::Relaxed);
    edges[1].q_edge_sum.store((64.0 * 0.205 * 1_000_000.0) as i64, Ordering::Relaxed);

    let choice = search.select_best_move(root).expect("best move");
    assert_eq!(choice.mv, e4, "LCB must protect 400-visit consensus against noisy 64-visit +0.005 Q");

    // c4: 0 visits, AB-clamped at Q = +0.38 (+0.18 above e4, NOT > +0.28 and e4 NOT clamped down)
    // must NOT override 400-visit un-clamped MCGS consensus due to small calibration drift.
    let mut after_c4 = start;
    after_c4.make_move(c4);
    let (cid, _) = search.arena().get_or_create_node(after_c4.hash).unwrap();
    edges[2].child.store(cid.0, Ordering::Release);
    search.apply_hard_clamp(cid, BoundKind::HardClamp, 0, -4_200, -3_400, -140, 8, None, 0.0);

    let choice2 = search.select_best_move(root).expect("best move");
    assert_eq!(choice2.mv, e4, "small calibration offset (+0.18 Q) must not override un-clamped GPU consensus");

    // If c4 shows a genuine tactical win (Q = +0.60, +0.40 above e4), rescue must trigger.
    search.apply_hard_clamp(cid, BoundKind::HardClamp, 0, -6_500, -5_500, -250, 9, None, 0.0);
    let choice3 = search.select_best_move(root).expect("best move");
    assert_eq!(choice3.mv, c4, "clear tactical advantage (+0.40 Q) must trigger AB rescue");
}

#[test]
fn select_with_scratch_matches_select_outcome() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();
    let mut after_e4 = start;
    after_e4.make_move(e4);

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.35, 0.40, 0.25], 0.15, 1.0, 30.0, &[e4, d4], &[0.90, 0.10]);
    search.arena().node(root).visits.store(100, Ordering::Relaxed);

    let hist = [start];
    let (encode_slice, game_hashes) = McgsSearch::prepare_select_history(&start, &hist);
    let mut scratch = SelectScratch::new();

    let (node1, path1, pos1, h1) = match search.select(root, &start, &hist) {
        SelectOutcome::Leaf { node, path, pos, history, .. } => (node, path, pos, history),
        other => panic!("expected first selection Leaf, got {other:?}"),
    };
    for step in &path1 {
        let parent = search.arena().node(step.parent);
        search.arena().edges(parent)[step.edge_idx as usize]
            .in_flight
            .fetch_sub(1, Ordering::Relaxed);
        search.arena().node(step.child).in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    let (node2, path2, pos2, h2) =
        match search.select_with_scratch(root, &start, encode_slice, &game_hashes, &mut scratch) {
            SelectOutcome::Leaf { node, path, pos, history, .. } => (node, path, pos, history),
            other => panic!("expected scratch selection Leaf, got {other:?}"),
        };
    for step in &path2 {
        let parent = search.arena().node(step.parent);
        search.arena().edges(parent)[step.edge_idx as usize]
            .in_flight
            .fetch_sub(1, Ordering::Relaxed);
        search.arena().node(step.child).in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    assert_eq!(node1, node2);
    assert_eq!(pos1.hash, pos2.hash);
    assert_eq!(pos1.hash, after_e4.hash);
    assert_eq!(path1.len(), path2.len());
    assert_eq!(h1.len(), h2.len());
    assert_eq!(search.arena().node(node2).in_flight.load(Ordering::Relaxed), 0);
}

#[test]
fn child_uncertainty_guides_exploration_and_ab_depth_damps_it() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();

    let search = McgsSearch::with_mb(
        16,
        McgsConfig {
            child_uncertainty_weight: 0.12,
            ..McgsConfig::default()
        },
    );
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.3, 0.4, 0.3], 0.25, 1.0, 30.0, &[e4, d4], &[0.5, 0.5]);
    let root_node = search.arena().node(root);
    root_node.visits.store(20, Ordering::Relaxed);

    let mut after_e4 = start;
    after_e4.make_move(e4);
    let mut e4_replies = MoveList::new();
    after_e4.generate_legal_moves(&mut e4_replies);
    let e4_p = vec![1.0 / e4_p_len(&e4_replies) as f32; e4_replies.len()];
    let (cid_e4, _) = search.arena().get_or_create_node(after_e4.hash).unwrap();
    search.apply_eval(cid_e4, [0.2, 0.6, 0.2], 0.40, 1.0, 30.0, e4_replies.as_slice(), &e4_p);
    search.arena().node(cid_e4).visits.store(10, Ordering::Relaxed);

    let mut after_d4 = start;
    after_d4.make_move(d4);
    let mut d4_replies = MoveList::new();
    after_d4.generate_legal_moves(&mut d4_replies);
    let d4_p = vec![1.0 / e4_p_len(&d4_replies) as f32; d4_replies.len()];
    let (cid_d4, _) = search.arena().get_or_create_node(after_d4.hash).unwrap();
    search.apply_eval(cid_d4, [0.2, 0.6, 0.2], 0.80, 1.0, 30.0, d4_replies.as_slice(), &d4_p);
    search.arena().node(cid_d4).visits.store(10, Ordering::Relaxed);

    let edges = search.arena().edges(root_node);
    edges[0].child.store(cid_e4.0, Ordering::Release);
    edges[1].child.store(cid_d4.0, Ordering::Release);
    edges[0].visits.store(10, Ordering::Relaxed);
    edges[1].visits.store(10, Ordering::Relaxed);

    let path1 = match search.select(root, &start, &[]) {
        SelectOutcome::Leaf { path, .. } => path,
        other => panic!("expected Leaf for high-sigma d4, got {other:?}"),
    };
    assert_eq!(path1[0].edge_idx, 1, "higher child uncertainty must guide exploration to d4");
    for step in &path1 {
        let parent = search.arena().node(step.parent);
        search.arena().edges(parent)[step.edge_idx as usize]
            .in_flight
            .fetch_sub(1, Ordering::Relaxed);
        search.arena().node(step.child).in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    // Damping d4 with a deep AB probe (depth 10) reduces its effective bonus below e4 (0.35 * 0.80 < 0.40).
    search.apply_hard_clamp(cid_d4, BoundKind::HardClamp, 0, -10_000, 10_000, 0, 10, None, 0.0);
    let path2 = match search.select(root, &start, &[]) {
        SelectOutcome::Leaf { path, .. } => path,
        other => panic!("expected Leaf after AB damping, got {other:?}"),
    };
    assert_eq!(path2[0].edge_idx, 0, "depth-10 AB probe must damp child uncertainty exploration on d4");
    for step in &path2 {
        let parent = search.arena().node(step.parent);
        search.arena().edges(parent)[step.edge_idx as usize]
            .in_flight
            .fetch_sub(1, Ordering::Relaxed);
        search.arena().node(step.child).in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

fn e4_p_len(list: &MoveList) -> usize {
    list.len().max(1)
}

#[test]
fn empirical_bayes_wdl_lcb_penalizes_high_variance_low_visit_move() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.4, 0.4, 0.2], 0.1, 1.0, 30.0, &[e4, d4], &[0.5, 0.5]);

    let mut after_e4 = start;
    after_e4.make_move(e4);
    let (cid_e4, _) = search.arena().get_or_create_node(after_e4.hash).unwrap();
    let c_e4 = search.arena().node(cid_e4);
    c_e4.visits.store(5000, Ordering::Relaxed);
    c_e4.w_sum.store((5000.0 * 0.15 * 1_000_000.0) as i64, Ordering::Relaxed);
    c_e4.d_sum.store((5000.0 * 0.60 * 1_000_000.0) as i64, Ordering::Relaxed);
    c_e4.l_sum.store((5000.0 * 0.25 * 1_000_000.0) as i64, Ordering::Relaxed);
    c_e4.uncertainty_bits.store(0.10f32.to_bits(), Ordering::Relaxed);

    let mut after_d4 = start;
    after_d4.make_move(d4);
    let (cid_d4, _) = search.arena().get_or_create_node(after_d4.hash).unwrap();
    let c_d4 = search.arena().node(cid_d4);
    c_d4.visits.store(2000, Ordering::Relaxed);
    c_d4.w_sum.store((2000.0 * 0.345 * 1_000_000.0) as i64, Ordering::Relaxed);
    c_d4.d_sum.store((2000.0 * 0.200 * 1_000_000.0) as i64, Ordering::Relaxed);
    c_d4.l_sum.store((2000.0 * 0.455 * 1_000_000.0) as i64, Ordering::Relaxed);
    c_d4.uncertainty_bits.store(0.50f32.to_bits(), Ordering::Relaxed);

    let edges = search.arena().edges(search.arena().node(root));
    edges[0].child.store(cid_e4.0, Ordering::Release);
    edges[1].child.store(cid_d4.0, Ordering::Release);
    edges[0].visits.store(5000, Ordering::Relaxed);
    edges[0].q_edge_sum.store((5000.0 * 0.100 * 1_000_000.0) as i64, Ordering::Relaxed);
    edges[1].visits.store(2000, Ordering::Relaxed);
    edges[1].q_edge_sum.store((2000.0 * 0.102 * 1_000_000.0) as i64, Ordering::Relaxed);

    let choice = search.select_best_move(root).expect("best move");
    assert_eq!(choice.mv, e4, "low-variance 5000-visit consensus must beat lower-visit +0.002 Q");

    edges[1].q_edge_sum.store((2000.0 * 0.180 * 1_000_000.0) as i64, Ordering::Relaxed);
    let choice2 = search.select_best_move(root).expect("best move");
    assert_eq!(choice2.mv, d4, "genuinely stronger mature 2000-visit move at Q=+0.18 must still win");
}

#[test]
fn immature_move_below_maturity_ratio_cannot_override_consensus() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.4, 0.4, 0.2], 0.1, 1.0, 30.0, &[e4, d4], &[0.5, 0.5]);

    let edges = search.arena().edges(search.arena().node(root));
    edges[0].visits.store(5000, Ordering::Relaxed);
    edges[0].q_edge_sum.store((5000.0 * 0.100 * 1_000_000.0) as i64, Ordering::Relaxed);
    // 1000 visits is 20% of 5000 (< 35% maturity threshold), so higher Q must not override consensus.
    edges[1].visits.store(1000, Ordering::Relaxed);
    edges[1].q_edge_sum.store((1000.0 * 0.220 * 1_000_000.0) as i64, Ordering::Relaxed);

    let choice = search.select_best_move(root).expect("best move");
    assert_eq!(
        choice.mv, e4,
        "immature 20%-visit move must not override 5000-visit consensus"
    );
}

#[test]
fn winning_root_avoids_twofold_repetition_when_clean_alternative_exists() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();
    let mut after_e4 = start;
    after_e4.make_move(e4);

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.5, 0.4, 0.1], 0.1, 1.0, 30.0, &[e4, d4], &[0.5, 0.5]);

    let edges = search.arena().edges(search.arena().node(root));
    edges[0].visits.store(5000, Ordering::Relaxed);
    edges[0].q_edge_sum.store((5000.0 * 0.42 * 1_000_000.0) as i64, Ordering::Relaxed);
    edges[1].visits.store(4500, Ordering::Relaxed);
    edges[1].q_edge_sum.store((4500.0 * 0.41 * 1_000_000.0) as i64, Ordering::Relaxed);

    let choice = search
        .select_best_move_with_history(root, &start, &[after_e4])
        .expect("choice");
    assert_eq!(
        choice.mv, d4,
        "winning root should prefer clean non-repeating d4 over 2-fold repeating e4"
    );
}

#[test]
fn losing_root_still_prefers_repetition_draw_over_worse_line() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();
    let mut after_e4 = start;
    after_e4.make_move(e4);

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.2, 0.3, 0.5], 0.1, 1.0, 30.0, &[e4, d4], &[0.5, 0.5]);

    let edges = search.arena().edges(search.arena().node(root));
    edges[0].visits.store(5000, Ordering::Relaxed);
    edges[0].q_edge_sum.store((5000.0 * (-0.15) * 1_000_000.0) as i64, Ordering::Relaxed);
    edges[1].visits.store(4500, Ordering::Relaxed);
    edges[1].q_edge_sum.store((4500.0 * (-0.17) * 1_000_000.0) as i64, Ordering::Relaxed);

    // First verify 2-fold repeat does not penalize a losing root into picking d4.
    let c2 = search
        .select_best_move_with_history(root, &start, &[after_e4])
        .expect("choice on 2-fold");
    assert_eq!(c2.mv, e4, "losing root must not penalize 2-fold repeat");

    // And an immediate 3-fold draw (q=0.0) is preferred over -0.17 Q.
    let c3 = search
        .select_best_move_with_history(root, &start, &[after_e4, after_e4])
        .expect("choice on 3-fold");
    assert_eq!(c3.mv, e4, "losing root must take immediate 3-fold draw");
}

#[test]
fn winning_root_does_not_blunder_into_losing_move_to_avoid_twofold() {
    let start = Position::startpos();
    let e4 = Move::from_uci(&start, "e2e4").unwrap();
    let d4 = Move::from_uci(&start, "d2d4").unwrap();
    let mut after_e4 = start;
    after_e4.make_move(e4);

    let search = McgsSearch::with_mb(16, McgsConfig::default());
    let root = search.get_or_create_root(&start).unwrap();
    search.apply_eval(root, [0.6, 0.3, 0.1], 0.1, 1.0, 30.0, &[e4, d4], &[0.5, 0.5]);

    let edges = search.arena().edges(search.arena().node(root));
    edges[0].visits.store(5000, Ordering::Relaxed);
    edges[0].q_edge_sum.store((5000.0 * 0.45 * 1_000_000.0) as i64, Ordering::Relaxed);
    edges[1].visits.store(4500, Ordering::Relaxed);
    edges[1].q_edge_sum.store((4500.0 * (-0.10) * 1_000_000.0) as i64, Ordering::Relaxed);

    let choice = search
        .select_best_move_with_history(root, &start, &[after_e4])
        .expect("choice");
    assert_eq!(
        choice.mv, e4,
        "winning root must keep e4 instead of blundering into negative-Q alternative"
    );
}

