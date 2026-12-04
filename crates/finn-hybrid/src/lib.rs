pub mod cache;
pub mod engine;
pub mod trigger;

pub use cache::{CACHE_TOP_K, CachedEval, NeuralCache};
pub use engine::{
    HybridEngine, RootTimeContext, SearchInfo, SearchLimits, SearchResult, SearchStats,
};
pub use trigger::{
    HybridConfig, SearchMode, TriggerDecision, clamp_bounds_from_probe,
    clamp_bounds_from_probe_with_phase, evaluate_triggers, fuse_gpu_ab_q, mate_plies_to_moves,
    piece_count, q_to_cp, should_promote_tier2_voi, voi_tier2_score, wdl_to_permille,
};
