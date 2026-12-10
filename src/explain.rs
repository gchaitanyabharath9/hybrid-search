use std::fmt;

/// A ranked list that can contribute to a fused score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    /// The BM25 (keyword) list.
    Bm25,
    /// The cosine-similarity (vector) list.
    Vector,
}

impl fmt::Display for Signal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Signal::Bm25 => "bm25",
            Signal::Vector => "vector",
        })
    }
}

/// One list's share of a fused score.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    /// Which list.
    pub signal: Signal,
    /// 1-based rank of the document in that list.
    pub rank: usize,
    /// The list's own score for the document (BM25 score or cosine), if the
    /// hit carried it.
    pub raw_score: Option<f64>,
    /// `1 / (rrf_k + rank)`.
    pub rrf_term: f64,
}

/// How a hit's fused RRF score was formed; see
/// [`HybridIndex::explain`](crate::HybridIndex::explain).
///
/// `Display` renders one line such as
/// `doc-1: 0.032522 = 1/(60 + 1) [bm25 1.5242] + 1/(60 + 2) [vector 0.9722]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Explanation {
    /// Document id.
    pub id: String,
    /// RRF constant used.
    pub rrf_k: f64,
    /// Contributions in summation order (BM25 first, then vector).
    pub contributions: Vec<Contribution>,
    /// Sum of the `rrf_term`s, in order.
    pub score: f64,
}

impl fmt::Display for Explanation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {:.6} =", self.id, self.score)?;
        if self.contributions.is_empty() {
            return write!(f, " 0 (in no ranked list)");
        }
        for (i, c) in self.contributions.iter().enumerate() {
            if i > 0 {
                write!(f, " +")?;
            }
            write!(f, " 1/({} + {}) [{}", self.rrf_k, c.rank, c.signal)?;
            if let Some(raw) = c.raw_score {
                write!(f, " {raw:.4}")?;
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}
