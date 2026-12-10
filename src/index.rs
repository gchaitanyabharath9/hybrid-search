use std::collections::{BTreeSet, HashMap};

use crate::explain::{Contribution, Explanation, Signal};
use crate::fusion::{by_score_then_id, rrf_fuse, validate_rrf_k, DEFAULT_RRF_K};
use crate::tokenize::tokenize;
use crate::Error;

/// A document to index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Document {
    /// Identifier, unique within its tenant.
    pub id: String,
    /// Tenant the document belongs to.
    pub tenant_id: String,
    /// Optional title, indexed for BM25 as a separate field so it can be
    /// weighted with [`SearchOptions::title_boost`]. Use an empty string for
    /// no title.
    pub title: String,
    /// Body text, indexed for BM25 (weighted with
    /// [`SearchOptions::body_boost`]).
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

/// Which ranked lists a search builds and fuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchMode {
    /// BM25 and, when a query embedding is given, vector search, fused with
    /// RRF. This is what [`HybridIndex::search`] does.
    #[default]
    Hybrid,
    /// BM25 only. A query embedding, if given, is still validated but not
    /// used for ranking.
    Bm25Only,
    /// Vector search only. A query embedding is required; the query text is
    /// ignored.
    VectorOnly,
}

/// Per-query options for [`HybridIndex::search_with`].
///
/// The boosts weight the two text fields in the BM25 score: a field's term
/// frequency and length are multiplied by its boost before BM25 saturation
/// and length normalisation (the simplified BM25F scheme with one shared
/// `b`). With the default boosts of `1.0` and documents without titles the
/// score is exactly the plain BM25 score of the body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchOptions {
    /// Which lists to build. Default [`SearchMode::Hybrid`].
    pub mode: SearchMode,
    /// Weight of [`Document::title`]. Finite and `>= 0`. Default `1.0`.
    pub title_boost: f64,
    /// Weight of [`Document::text`]. Finite and `>= 0`. Default `1.0`.
    /// At least one of the two boosts must be greater than zero.
    pub body_boost: f64,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            mode: SearchMode::Hybrid,
            title_boost: 1.0,
            body_boost: 1.0,
        }
    }
}

impl SearchOptions {
    fn validate(&self) -> Result<(), Error> {
        let ok = |x: f64| x.is_finite() && x >= 0.0;
        if !ok(self.title_boost) || !ok(self.body_boost) {
            return Err(Error::InvalidConfig("field boosts must be finite and >= 0"));
        }
        if self.title_boost == 0.0 && self.body_boost == 0.0 {
            return Err(Error::InvalidConfig(
                "at least one field boost must be greater than zero",
            ));
        }
        Ok(())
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
    /// Term frequency per term as `(in title, in body)`.
    term_freqs: HashMap<String, (u32, u32)>,
    title_len: usize,
    body_len: usize,
    /// Unit-length copy of the embedding, in f64.
    unit: Option<Vec<f64>>,
}

#[derive(Default)]
struct Tenant {
    docs: HashMap<String, StoredDoc>,
    /// Number of documents containing the term in any field.
    df_any: HashMap<String, usize>,
    /// Number of documents containing the term in the title.
    df_title: HashMap<String, usize>,
    /// Number of documents containing the term in the body.
    df_body: HashMap<String, usize>,
    total_title_len: usize,
    total_body_len: usize,
    dim: Option<usize>,
    embedded: usize,
}

fn df_inc(map: &mut HashMap<String, usize>, term: &str) {
    *map.entry(term.to_owned()).or_insert(0) += 1;
}

fn df_dec(map: &mut HashMap<String, usize>, term: &str) {
    if let Some(n) = map.get_mut(term) {
        *n -= 1;
        if *n == 0 {
            map.remove(term);
        }
    }
}

impl Tenant {
    fn add(&mut self, stored: StoredDoc) {
        for (term, &(tt, bt)) in &stored.term_freqs {
            df_inc(&mut self.df_any, term);
            if tt > 0 {
                df_inc(&mut self.df_title, term);
            }
            if bt > 0 {
                df_inc(&mut self.df_body, term);
            }
        }
        self.total_title_len += stored.title_len;
        self.total_body_len += stored.body_len;
        if let Some(unit) = &stored.unit {
            self.dim = Some(unit.len());
            self.embedded += 1;
        }
        self.docs.insert(stored.doc.id.clone(), stored);
    }

    fn remove(&mut self, id: &str) -> Option<Document> {
        let stored = self.docs.remove(id)?;
        for (term, &(tt, bt)) in &stored.term_freqs {
            df_dec(&mut self.df_any, term);
            if tt > 0 {
                df_dec(&mut self.df_title, term);
            }
            if bt > 0 {
                df_dec(&mut self.df_body, term);
            }
        }
        self.total_title_len -= stored.title_len;
        self.total_body_len -= stored.body_len;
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
///
/// ```
/// use ruftyi_hybrid_rag::{Config, Document, HybridIndex};
///
/// let mut index = HybridIndex::with_config(Config { k1: 1.5, ..Config::default() })?;
/// let old = index.insert(Document {
///     id: "d".into(),
///     tenant_id: "t".into(),
///     text: "first version".into(),
///     ..Default::default()
/// })?;
/// assert!(old.is_none());
/// // Same id in the same tenant: replaced, old version returned.
/// let old = index.insert(Document {
///     id: "d".into(),
///     tenant_id: "t".into(),
///     text: "second version".into(),
///     ..Default::default()
/// })?;
/// assert_eq!(old.unwrap().text, "first version");
/// assert_eq!(index.len(), 1);
/// assert_eq!(index.remove("t", "d").unwrap().text, "second version");
/// assert!(index.is_empty());
/// # Ok::<(), ruftyi_hybrid_rag::Error>(())
/// ```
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

        let title_tokens = tokenize(&doc.title);
        let body_tokens = tokenize(&doc.text);
        let mut term_freqs: HashMap<String, (u32, u32)> = HashMap::new();
        for t in &title_tokens {
            term_freqs.entry(t.clone()).or_insert((0, 0)).0 += 1;
        }
        for t in &body_tokens {
            term_freqs.entry(t.clone()).or_insert((0, 0)).1 += 1;
        }
        let stored = StoredDoc {
            title_len: title_tokens.len(),
            body_len: body_tokens.len(),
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

    /// Every stored document, ordered by tenant id and then document id
    /// (byte order).
    pub fn documents(&self) -> Vec<&Document> {
        let mut docs: Vec<&Document> = self
            .tenants
            .values()
            .flat_map(|t| t.docs.values().map(|s| &s.doc))
            .collect();
        docs.sort_by(|a, b| (&a.tenant_id, &a.id).cmp(&(&b.tenant_id, &b.id)));
        docs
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
    ///
    /// Equivalent to [`HybridIndex::search_with`] with
    /// [`SearchOptions::default`].
    ///
    /// ```
    /// use ruftyi_hybrid_rag::{Document, HybridIndex};
    ///
    /// let mut index = HybridIndex::new();
    /// index.insert(Document {
    ///     id: "a".into(),
    ///     tenant_id: "acme".into(),
    ///     text: "rust borrow checker".into(),
    ///     embedding: Some(vec![1.0, 0.0]),
    ///     ..Default::default()
    /// })?;
    /// index.insert(Document {
    ///     id: "b".into(),
    ///     tenant_id: "acme".into(),
    ///     text: "garbage collection".into(),
    ///     embedding: Some(vec![0.0, 1.0]),
    ///     ..Default::default()
    /// })?;
    ///
    /// let hits = index.search("acme", "borrow", Some(&[0.9, 0.1]), 10)?;
    /// assert_eq!(hits[0].id, "a"); // first in both lists
    /// assert_eq!(hits[0].bm25_rank, Some(1));
    /// assert_eq!(hits[0].vector_rank, Some(1));
    /// assert_eq!(hits[1].id, "b"); // vector list only
    /// assert_eq!(hits[1].bm25_rank, None);
    /// # Ok::<(), ruftyi_hybrid_rag::Error>(())
    /// ```
    pub fn search(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
    ) -> Result<Vec<Hit>, Error> {
        self.search_with(
            tenant_id,
            query_text,
            query_embedding,
            top_k,
            &SearchOptions::default(),
        )
    }

    /// Search within one tenant with explicit [`SearchOptions`]: choose
    /// hybrid, BM25-only or vector-only ranking and weight the title and body
    /// fields.
    ///
    /// The returned score is always the RRF score of the lists that were
    /// used, so in a single-list mode a hit at rank `r` scores
    /// `1 / (rrf_k + r)`. Validation is the same as for
    /// [`HybridIndex::search`], plus: boosts must be finite, `>= 0` and not
    /// both zero, and [`SearchMode::VectorOnly`] requires a query embedding
    /// ([`Error::InvalidConfig`] otherwise).
    ///
    /// ```
    /// use ruftyi_hybrid_rag::{Document, HybridIndex, SearchMode, SearchOptions};
    ///
    /// let mut index = HybridIndex::new();
    /// for (id, title, text) in [
    ///     ("t", "rust", "a book about programming"),
    ///     ("b", "programming", "notes on rust and more rust"),
    /// ] {
    ///     index.insert(Document {
    ///         id: id.into(),
    ///         tenant_id: "acme".into(),
    ///         title: title.into(),
    ///         text: text.into(),
    ///         embedding: None,
    ///     })?;
    /// }
    /// // Plain BM25: the body with "rust" twice wins.
    /// let opts = SearchOptions { mode: SearchMode::Bm25Only, ..Default::default() };
    /// assert_eq!(index.search_with("acme", "rust", None, 10, &opts)?[0].id, "b");
    /// // Weight titles five times as much as bodies: the title match wins.
    /// let opts = SearchOptions { title_boost: 5.0, ..opts };
    /// assert_eq!(index.search_with("acme", "rust", None, 10, &opts)?[0].id, "t");
    /// # Ok::<(), ruftyi_hybrid_rag::Error>(())
    /// ```
    pub fn search_with(
        &self,
        tenant_id: &str,
        query_text: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
        options: &SearchOptions,
    ) -> Result<Vec<Hit>, Error> {
        options.validate()?;
        let tenant = self.tenants.get(tenant_id);
        let query_unit = match query_embedding {
            None => None,
            Some(q) => {
                let unit = unit_vector(q)?;
                check_dim(tenant.and_then(|t| t.dim), q.len())?;
                Some(unit)
            }
        };
        if options.mode == SearchMode::VectorOnly && query_unit.is_none() {
            return Err(Error::InvalidConfig(
                "vector-only search requires a query embedding",
            ));
        }
        let tenant = match tenant {
            Some(t) if top_k > 0 => t,
            _ => return Ok(Vec::new()),
        };

        let bm25 = match options.mode {
            SearchMode::VectorOnly => Vec::new(),
            _ => self.bm25_ranking(tenant, query_text, options),
        };
        let vector = match (&query_unit, options.mode) {
            (Some(q), SearchMode::Hybrid | SearchMode::VectorOnly) => vector_ranking(tenant, q),
            _ => Vec::new(),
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

    /// Explains how a hit's fused score was formed: one RRF term per ranked
    /// list the document appeared in, using this index's `rrf_k`.
    ///
    /// The explanation is computed from the hit's own `bm25_rank` and
    /// `vector_rank`, summed in the same order as the search does, so for a
    /// hit returned by this index `explain(hit).score == hit.score` exactly.
    ///
    /// ```
    /// use ruftyi_hybrid_rag::{Document, HybridIndex};
    ///
    /// let mut index = HybridIndex::new();
    /// index.insert(Document {
    ///     id: "a".into(),
    ///     tenant_id: "acme".into(),
    ///     text: "rust".into(),
    ///     embedding: Some(vec![1.0, 0.0]),
    ///     ..Default::default()
    /// })?;
    /// let hit = &index.search("acme", "rust", Some(&[1.0, 0.0]), 1)?[0];
    /// let why = index.explain(hit);
    /// assert_eq!(why.score, hit.score);
    /// assert_eq!(why.contributions.len(), 2);
    /// println!("{why}"); // a: 0.032787 = 1/(60 + 1) [bm25 ...] + 1/(60 + 1) [vector ...]
    /// # Ok::<(), ruftyi_hybrid_rag::Error>(())
    /// ```
    pub fn explain(&self, hit: &Hit) -> Explanation {
        let k = self.config.rrf_k;
        let mut contributions = Vec::new();
        if let Some(rank) = hit.bm25_rank {
            contributions.push(Contribution {
                signal: Signal::Bm25,
                rank,
                raw_score: hit.bm25_score,
                rrf_term: 1.0 / (k + rank as f64),
            });
        }
        if let Some(rank) = hit.vector_rank {
            contributions.push(Contribution {
                signal: Signal::Vector,
                rank,
                raw_score: hit.cosine,
                rrf_term: 1.0 / (k + rank as f64),
            });
        }
        let mut score = 0.0;
        for c in &contributions {
            score += c.rrf_term;
        }
        Explanation {
            id: hit.id.clone(),
            rrf_k: k,
            contributions,
            score,
        }
    }

    /// BM25 scores for every document of the tenant that contains at least
    /// one query term in a field with a non-zero boost, best first. Query
    /// terms are de-duplicated.
    fn bm25_ranking<'a>(
        &self,
        tenant: &'a Tenant,
        query_text: &str,
        options: &SearchOptions,
    ) -> Vec<(&'a str, f64)> {
        let (tb, bb) = (options.title_boost, options.body_boost);
        let terms: BTreeSet<String> = tokenize(query_text).into_iter().collect();
        let n_docs = tenant.docs.len();
        let total_len = tb * tenant.total_title_len as f64 + bb * tenant.total_body_len as f64;
        if terms.is_empty() || n_docs == 0 || total_len == 0.0 {
            return Vec::new();
        }
        // Document frequency over the fields that count for this query.
        let doc_freq = if tb == 0.0 {
            &tenant.df_body
        } else if bb == 0.0 {
            &tenant.df_title
        } else {
            &tenant.df_any
        };
        // (term, idf) pairs for terms that occur in this tenant, in sorted
        // order so the floating-point sum is reproducible.
        let weighted: Vec<(&str, f64)> = terms
            .iter()
            .filter_map(|t| doc_freq.get(t).map(|&df| (t.as_str(), idf(n_docs, df))))
            .collect();
        if weighted.is_empty() {
            return Vec::new();
        }
        let avgdl = total_len / n_docs as f64;
        let Config { k1, b, .. } = self.config;

        let mut out: Vec<(&'a str, f64)> = Vec::new();
        for stored in tenant.docs.values() {
            let dl = tb * stored.title_len as f64 + bb * stored.body_len as f64;
            let norm = k1 * (1.0 - b + b * dl / avgdl);
            let mut score = 0.0;
            let mut matched = false;
            for (term, w) in &weighted {
                if let Some(&(tt, bt)) = stored.term_freqs.get(*term) {
                    let tf = tb * f64::from(tt) + bb * f64::from(bt);
                    if tf > 0.0 {
                        score += w * tf * (k1 + 1.0) / (tf + norm);
                        matched = true;
                    }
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
