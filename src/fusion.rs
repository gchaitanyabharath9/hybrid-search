use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::Error;

/// Default RRF constant `k` (Cormack, Clarke and Buettcher, 2009).
pub const DEFAULT_RRF_K: f64 = 60.0;

/// Reciprocal Rank Fusion of best-first ranked lists.
///
/// Each list is ordered best first; the element at position `i` has rank
/// `i + 1`. The fused score of an id is `sum over lists of 1 / (k + rank)`.
/// If an id occurs more than once in the same list only its first (best)
/// position counts. Lists are summed in the order given, so results are
/// reproducible bit for bit.
///
/// The output contains every id that appears in any list exactly once,
/// sorted by fused score descending; equal scores are ordered by id
/// ascending (byte order), so ties are broken deterministically.
///
/// Returns [`Error::InvalidConfig`] if `k` is not finite or not positive.
///
/// ```
/// use ruftyi_hybrid_rag::rrf_fuse;
///
/// let keyword = ["a", "b", "c"];
/// let vector = ["c", "a"];
/// let fused = rrf_fuse(&[&keyword[..], &vector[..]], 60.0)?;
/// // "a": 1/61 + 1/62, "c": 1/63 + 1/61, "b": 1/62
/// let order: Vec<&str> = fused.iter().map(|(id, _)| id.as_str()).collect();
/// assert_eq!(order, ["a", "c", "b"]);
/// # Ok::<(), ruftyi_hybrid_rag::Error>(())
/// ```
pub fn rrf_fuse<S: AsRef<str>>(lists: &[&[S]], k: f64) -> Result<Vec<(String, f64)>, Error> {
    validate_rrf_k(k)?;
    let mut scores: HashMap<&str, f64> = HashMap::new();
    for list in lists {
        let mut seen: HashSet<&str> = HashSet::new();
        for (pos, id) in list.iter().enumerate() {
            let id = id.as_ref();
            if !seen.insert(id) {
                continue;
            }
            *scores.entry(id).or_insert(0.0) += 1.0 / (k + (pos + 1) as f64);
        }
    }
    let mut out: Vec<(String, f64)> = scores
        .into_iter()
        .map(|(id, s)| (id.to_owned(), s))
        .collect();
    out.sort_by(|a, b| by_score_then_id(a.1, &a.0, b.1, &b.0));
    Ok(out)
}

pub(crate) fn validate_rrf_k(k: f64) -> Result<(), Error> {
    if k.is_finite() && k > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidConfig("rrf_k must be finite and > 0"))
    }
}

/// Descending score, then ascending id.
pub(crate) fn by_score_then_id(sa: f64, ia: &str, sb: f64, ib: &str) -> Ordering {
    sb.total_cmp(&sa).then_with(|| ia.cmp(ib))
}
