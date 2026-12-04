pub mod cache;
pub mod engine;
pub mod trigger;

pub use cache::{CACHE_TOP_K, CachedEval, NeuralCache};
pub use engine::{HybridEngine, SearchInfo, SearchLimits, SearchResult, SearchStats};
pub use trigger::{
    HybridConfig, SearchMode, TriggerDecision, clamp_bounds_from_probe, evaluate_triggers,
    mate_plies_to_moves, q_to_cp, wdl_to_permille,
};
