pub fn rrf_score(rank: usize) -> f64 { 1.0 / (60.0 + rank as f64) }
#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert!(rrf_score(1) > rrf_score(2)); } }
