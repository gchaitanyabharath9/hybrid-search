use std::collections::{BTreeSet, HashMap};

use crate::fusion::{by_score_then_id, rrf_fuse, validate_rrf_k, DEFAULT_RRF_K};
use crate::tokenize::tokenize;
use crate::Error;

/// A document to index.
#[derive(Debug, Clone, PartialEq)]
pub struct Document {
    /// Identifier, unique within its tenant.
    pub id: String,
    /// Tenant the document belongs to.
    pub tenant_id: String,
    /// Text indexed for BM25.
    pub text: String,
    /// Optional embedding for vector search. Must be non-empty, finite and
    /// not all zeros, and must match the tenant's dimension (see
    /// [`HybridIndex::dimension`]).
    pub embedding: Option<Vec<f32>>,
}

/// Index parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// BM25 term-frequency saturation. Must be finite and `>= 0`. Default `1.2`.
    pub k1: f64,
    /// BM25 length normalisation. Must be in `[0, 1]`. Default `0.75`.
    pub b: f64,
    /// RRF constant. Must be finite and `> 0`. Default `60`.
    pub rrf_k: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            k1: 1.2,
            b: 0.75,
            rrf_k: DEFAULT_RRF_K,
        }
    }
}

impl Config {
    fn validate(&self) -> Result<(), Error> {
        if !(self.k1.is_finite() && self.k1 >= 0.0) {
            return Err(Error::InvalidConfig("k1 must be finite and >= 0"));
        }
        if !(self.b.is_finite() && (0.0..=1.0).contains(&self.b)) {
            return Err(Error::InvalidConfig("b must be in [0, 1]"));
        }
        validate_rrf_k(self.rrf_k)
    }
}

/// One fused search result.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// Document id.
    pub id: String,
    /// Fused RRF score.
    pub score: f64,
    /// 1-based rank in the BM25 list, if the document matched any query term.
    pub bm25_rank: Option<usize>,
    /// Raw BM25 score, if the document matched any query term.
    pub bm25_score: Option<f64>,
    /// 1-based rank in the vector list, if a query embedding was given and
    /// the document has an embedding.
    pub vector_rank: Option<usize>,
    /// Cosine similarity in `[-1, 1]`, when `vector_rank` is set.
    pub cosine: Option<f64>,
}

struct StoredDoc {
    doc: Document,
    term_freqs: HashMap<String, u32>,
    len: usize,
    /// Unit-length copy of the embedding, in f64.
    unit: Option<Vec<f64>>,
}

#[derive(Default)]
struct Tenant {
    docs: HashMap<String, StoredDoc>,
    doc_freq: HashMap<String, usize>,
    total_len: usize,
    dim: Option<usize>,
    embedded: usize,
}

impl Tenant {
    fn add(&mut self, stored: StoredDoc) {
        for term in stored.term_freqs.keys() {
            *self.doc_freq.entry(term.clone()).or_insert(0) += 1;
        }
        self.total_len += stored.len;
        if let Some(unit) = &stored.unit {
            self.dim = Some(unit.len());
            self.embedded += 1;
        }
        self.docs.insert(stored.doc.id.clone(), stored);
    }

    fn remove(&mut self, id: &str) -> Option<Document> {
        let stored = self.docs.remove(id)?;
        for term in stored.term_freqs.keys() {
            if let Some(n) = self.doc_freq.get_mut(term) {
                *n -= 1;
                if *n == 0 {
                    self.doc_freq.remove(term);
                }
            }
        }
        self.total_len -= stored.len;
        if stored.unit.is_some() {
            self.embedded -= 1;
            if self.embedded == 0 {
                self.dim = None;
            }
        }
        Some(stored.doc)
    }
}

/// In-memory hybrid index partitioned by tenant.
///
/// Every tenant has its own documents, document-frequency table, average
/// document length and embedding dimension. Searching one tenant never reads
/// another tenant's data, so other tenants can neither appear in results nor
/// change scores.
#[derive(Default)]
pub struct HybridIndex {
    config: Config,
    tenants: HashMap<String, Tenant>,
}

impl HybridIndex {
    /// Creates an empty index with [`Config::default`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty index with the given parameters.
    pub fn with_config(config: Config) -> Result<Self, Error> {
        config.validate()?;
        Ok(HybridIndex {
            config,
            tenants: HashMap::new(),
        })
    }

    /// The index parameters.
    pub fn config(&self) -> Config {
        self.config
    }

    /// Inserts a document. If the tenant already has a document with the same
    /// id it is **replaced** (all statistics of the old version are removed
    /// first) and the old document is returned.
    ///
    /// Validation happens before any change, so on error the index is
    /// untouched. Errors: empty id or tenant, empty embedding, NaN or
    /// infinite components, all-zero embedding, or a dimension that differs
    /// from the tenant's current dimension.
    pub fn insert(&mut self, doc: Document) -> Result<Option<Document>, Error> {
        if doc.tenant_id.is_empty() {
            return Err(Error::EmptyTenant);
        }
        if doc.id.is_empty() {
            return Err(Error::EmptyId);
        }
        let unit = match &doc.embedding {
            None => None,
            Some(e) => {
                let unit = unit_vector(e)?;
                if let Some(tenant) = self.tenants.get(&doc.tenant_id) {
                    // A replaced document that is the tenant's only embedded
                    // document still fixes the dimension: replacement is not
                    // a way to change it.
                    check_dim(tenant.dim, e.len())?;
                }
                Some(unit)
            }
        };

        let tokens = tokenize(&doc.text);
        let mut term_freqs: HashMap<String, u32> = HashMap::new();
        for t in &tokens {
            *term_freqs.entry(t.clone()).or_insert(0) += 1;
        }
        let stored = StoredDoc {
            len: tokens.len(),
            term_freqs,
            unit,
            doc,
        };
        let tenant = self
            .tenants
            .entry(stored.doc.tenant_id.clone())
            .or_default();
        let old = tenant.remove(&stored.doc.id);
        tenant.add(stored);
        Ok(old)
    }

    /// Removes a document and returns it, or `None` if it does not exist.
    pub fn remove(&mut self, tenant_id: &str, id: &str) -> Option<Document> {
        let tenant = self.tenants.get_mut(tenant_id)?;
        let doc = tenant.remove(id);
        if tenant.docs.is_empty() {
            self.tenants.remove(tenant_id);
        }
        doc
    }

    /// Returns a stored document.
    pub fn get(&self, tenant_id: &str, id: &str) -> Option<&Document> {
        self.tenants
            .get(tenant_id)
            .and_then(|t| t.docs.get(id))
            .map(|s| &s.doc)
    }

    /// Total number of documents across all tenants.
    pub fn len(&self) -> usize {
        self.tenants.values().map(|t| t.docs.len()).sum()
    }

    /// True if the index holds no documents.
    pub fn is_empty(&self) -> bool {
        self.tenants.is_empty()
    }

    /// Number of documents of one tenant.
    pub fn tenant_len(&self, tenant_id: &str) -> usize {
        self.tenants.get(tenant_id).map_or(0, |t| t.docs.len())
    }

    /// The tenant's embedding dimension. It is set by the first embedding
    /// stored for the tenant and stays fixed while at least one of the
    /// tenant's documents has an embedding; it resets to `None` once none do.
    pub fn dimension(&self, tenant_id: &str) -> Option<usize> {
        self.tenants.get(tenant_id).and_then(|t| t.dim)
    }

    /// Hybrid search within one tenant.
    ///
    /// Runs BM25 over `query_text` and, if `query_embedding` is given, cosine
    /// similarity against every document of the tenant that has an
    /// embedding. Both ranked lists are fused with RRF and the best `top_k`
    /// hits are returned, ordered by fused score descending, then id
    /// ascending.
    ///
    /// The query embedding is validated like a document embedding (non-empty,
    /// finite, non-zero, matching the tenant's dimension when one is set);
    /// validation happens before the `top_k == 0` and unknown-tenant
    /// shortcuts, both of which return an empty list.
    pub fn search(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
    ) -> Result<Vec<Hit>, Error> {
        let tenant = self.tenants.get(tenant_id);
        let query_unit = match query_embedding {
            None => None,
            Some(q) => {
                let unit = unit_vector(q)?;
                check_dim(tenant.and_then(|t| t.dim), q.len())?;
                Some(unit)
            }
        };
        let tenant = match tenant {
            Some(t) if top_k > 0 => t,
            _ => return Ok(Vec::new()),
        };

        let bm25 = self.bm25_ranking(tenant, query_text);
        let vector = match &query_unit {
            Some(q) => vector_ranking(tenant, q),
            None => Vec::new(),
        };

        let bm25_ids: Vec<&str> = bm25.iter().map(|(id, _)| *id).collect();
        let vector_ids: Vec<&str> = vector.iter().map(|(id, _)| *id).collect();
        let bm25_pos: HashMap<&str, (usize, f64)> = bm25
            .iter()
            .enumerate()
            .map(|(i, (id, s))| (*id, (i + 1, *s)))
            .collect();
        let vector_pos: HashMap<&str, (usize, f64)> = vector
            .iter()
            .enumerate()
            .map(|(i, (id, s))| (*id, (i + 1, *s)))
            .collect();

        let fused = rrf_fuse(&[&bm25_ids[..], &vector_ids[..]], self.config.rrf_k)?;
        Ok(fused
            .into_iter()
            .take(top_k)
            .map(|(id, score)| {
                let b = bm25_pos.get(id.as_str()).copied();
                let v = vector_pos.get(id.as_str()).copied();
                Hit {
                    bm25_rank: b.map(|x| x.0),
                    bm25_score: b.map(|x| x.1),
                    vector_rank: v.map(|x| x.0),
                    cosine: v.map(|x| x.1),
                    id,
                    score,
                }
            })
            .collect())
    }

    /// BM25 scores for every document of the tenant that contains at least
    /// one query term, best first. Query terms are de-duplicated.
    fn bm25_ranking<'a>(&self, tenant: &'a Tenant, query_text: &str) -> Vec<(&'a str, f64)> {
        let terms: BTreeSet<String> = tokenize(query_text).into_iter().collect();
        let n_docs = tenant.docs.len();
        if terms.is_empty() || n_docs == 0 || tenant.total_len == 0 {
            return Vec::new();
        }
        // (term, idf) pairs for terms that occur in this tenant, in sorted
        // order so the floating-point sum is reproducible.
        let weighted: Vec<(&str, f64)> = terms
            .iter()
            .filter_map(|t| {
                tenant
                    .doc_freq
                    .get(t)
                    .map(|&df| (t.as_str(), idf(n_docs, df)))
            })
            .collect();
        if weighted.is_empty() {
            return Vec::new();
        }
        let avgdl = tenant.total_len as f64 / n_docs as f64;
        let Config { k1, b, .. } = self.config;

        let mut out: Vec<(&'a str, f64)> = Vec::new();
        for stored in tenant.docs.values() {
            let norm = k1 * (1.0 - b + b * stored.len as f64 / avgdl);
            let mut score = 0.0;
            let mut matched = false;
            for (term, w) in &weighted {
                if let Some(&tf) = stored.term_freqs.get(*term) {
                    let tf = f64::from(tf);
                    score += w * tf * (k1 + 1.0) / (tf + norm);
                    matched = true;
                }
            }
            if matched {
                out.push((stored.doc.id.as_str(), score));
            }
        }
        out.sort_by(|a, c| by_score_then_id(a.1, a.0, c.1, c.0));
        out
    }
}

/// Okapi BM25 inverse document frequency in the non-negative form
/// `ln(1 + (N - n + 0.5) / (n + 0.5))` (as used by Lucene).
fn idf(n_docs: usize, df: usize) -> f64 {
    let n = n_docs as f64;
    let df = df as f64;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

fn vector_ranking<'a>(tenant: &'a Tenant, query: &[f64]) -> Vec<(&'a str, f64)> {
    let mut out: Vec<(&'a str, f64)> = tenant
        .docs
        .values()
        .filter_map(|s| {
            s.unit.as_ref().map(|u| {
                let dot: f64 = u.iter().zip(query).map(|(a, b)| a * b).sum();
                (s.doc.id.as_str(), dot.clamp(-1.0, 1.0))
            })
        })
        .collect();
    out.sort_by(|a, c| by_score_then_id(a.1, a.0, c.1, c.0));
    out
}

fn check_dim(expected: Option<usize>, found: usize) -> Result<(), Error> {
    match expected {
        Some(expected) if expected != found => Err(Error::DimensionMismatch { expected, found }),
        _ => Ok(()),
    }
}

/// Validates an embedding and returns it scaled to unit length in f64.
fn unit_vector(v: &[f32]) -> Result<Vec<f64>, Error> {
    if v.is_empty() {
        return Err(Error::EmptyEmbedding);
    }
    if let Some(index) = v.iter().position(|x| !x.is_finite()) {
        return Err(Error::NonFiniteEmbedding { index });
    }
    // f32 values squared fit comfortably in f64, so this cannot overflow.
    let norm = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return Err(Error::ZeroVector);
    }
    Ok(v.iter().map(|&x| f64::from(x) / norm).collect())
}
