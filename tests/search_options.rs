use ruftyi_hybrid_rag::{Document, Error, Hit, HybridIndex, SearchMode, SearchOptions, Signal};

fn doc(tenant: &str, id: &str, title: &str, text: &str, emb: Option<Vec<f32>>) -> Document {
    Document {
        id: id.to_owned(),
        tenant_id: tenant.to_owned(),
        title: title.to_owned(),
        text: text.to_owned(),
        embedding: emb,
    }
}

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

fn ids(hits: &[Hit]) -> Vec<&str> {
    hits.iter().map(|h| h.id.as_str()).collect()
}

fn mode(mode: SearchMode) -> SearchOptions {
    SearchOptions {
        mode,
        ..SearchOptions::default()
    }
}

fn sample() -> HybridIndex {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "both", "", "rust retrieval", Some(vec![1.0, 0.0])))
        .unwrap();
    idx.insert(doc("t", "text", "", "rust rust rust", Some(vec![0.0, 1.0])))
        .unwrap();
    idx.insert(doc("t", "vec", "", "unrelated words", Some(vec![0.9, 0.1])))
        .unwrap();
    idx
}

#[test]
fn default_options_equal_plain_search() {
    let idx = sample();
    let q = [1.0f32, 0.0];
    assert_eq!(SearchOptions::default().mode, SearchMode::Hybrid);
    assert_eq!(
        idx.search_with("t", "rust", Some(&q), 10, &SearchOptions::default())
            .unwrap(),
        idx.search("t", "rust", Some(&q), 10).unwrap()
    );
}

#[test]
fn bm25_only_ignores_the_vector_list() {
    let idx = sample();
    let q = [1.0f32, 0.0];
    let hits = idx
        .search_with("t", "rust", Some(&q), 10, &mode(SearchMode::Bm25Only))
        .unwrap();
    assert_eq!(ids(&hits), vec!["text", "both"]);
    for (i, h) in hits.iter().enumerate() {
        assert_eq!(h.bm25_rank, Some(i + 1));
        assert_eq!(h.vector_rank, None);
        assert_eq!(h.cosine, None);
        assert!(approx(h.score, 1.0 / (60.0 + (i + 1) as f64)));
    }
    // Same BM25 scores as hybrid search.
    let hybrid = idx.search("t", "rust", Some(&q), 10).unwrap();
    let text = hybrid.iter().find(|h| h.id == "text").unwrap();
    assert_eq!(hits[0].bm25_score, text.bm25_score);
    // The embedding is still validated.
    assert_eq!(
        idx.search_with("t", "rust", Some(&[1.0]), 10, &mode(SearchMode::Bm25Only)),
        Err(Error::DimensionMismatch {
            expected: 2,
            found: 1
        })
    );
    // Without an embedding it works too.
    assert_eq!(
        idx.search_with("t", "rust", None, 10, &mode(SearchMode::Bm25Only))
            .unwrap(),
        hits
    );
}

#[test]
fn vector_only_ignores_text_and_requires_an_embedding() {
    let idx = sample();
    let q = [1.0f32, 0.0];
    let hits = idx
        .search_with("t", "rust", Some(&q), 10, &mode(SearchMode::VectorOnly))
        .unwrap();
    assert_eq!(ids(&hits), vec!["both", "vec", "text"]);
    for (i, h) in hits.iter().enumerate() {
        assert_eq!(h.vector_rank, Some(i + 1));
        assert_eq!(h.bm25_rank, None);
        assert!(approx(h.score, 1.0 / (60.0 + (i + 1) as f64)));
    }
    assert!(matches!(
        idx.search_with("t", "rust", None, 10, &mode(SearchMode::VectorOnly)),
        Err(Error::InvalidConfig(_))
    ));
    // Unknown tenant: still an empty list once the embedding is valid.
    assert!(idx
        .search_with("nobody", "", Some(&q), 10, &mode(SearchMode::VectorOnly))
        .unwrap()
        .is_empty());
}

#[test]
fn title_boost_known_answer() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "a", "rust", "", None)).unwrap();
    idx.insert(doc("t", "b", "", "rust guide", None)).unwrap();
    let opts = SearchOptions {
        title_boost: 2.0,
        ..SearchOptions::default()
    };
    // N = 2, df("rust") = 2 -> idf = ln(1 + 0.5 / 2.5) = ln(1.2).
    // Weighted lengths: a = 2 * 1 = 2, b = 1 * 2 = 2, avgdl = 2.
    // norm = 1.2 * (0.25 + 0.75 * 2 / 2) = 1.2.
    // a: tf = 2 * 1 = 2 -> ln(1.2) * 2 * 2.2 / (2 + 1.2)
    // b: tf = 1 -> ln(1.2) * 2.2 / (1 + 1.2) = ln(1.2)
    let idf = 1.2f64.ln();
    let hits = idx.search_with("t", "rust", None, 10, &opts).unwrap();
    assert_eq!(ids(&hits), vec!["a", "b"]);
    assert!(approx(hits[0].bm25_score.unwrap(), idf * 4.4 / 3.2));
    assert!(approx(hits[1].bm25_score.unwrap(), idf));
}

#[test]
fn zero_title_boost_drops_title_only_matches_and_their_statistics() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "a", "rust", "", None)).unwrap();
    idx.insert(doc("t", "b", "", "rust guide", None)).unwrap();
    let opts = SearchOptions {
        title_boost: 0.0,
        ..SearchOptions::default()
    };
    // Only the body counts: df = 1 -> idf = ln(1 + 1.5 / 1.5) = ln(2).
    // Body lengths 0 and 2, avgdl = 1; b: norm = 1.2 * (0.25 + 0.75 * 2) = 2.1.
    let hits = idx.search_with("t", "rust", None, 10, &opts).unwrap();
    assert_eq!(ids(&hits), vec!["b"]);
    assert!(approx(hits[0].bm25_score.unwrap(), 2f64.ln() * 2.2 / 3.1));

    // And the other way round.
    let opts = SearchOptions {
        body_boost: 0.0,
        ..SearchOptions::default()
    };
    let hits = idx.search_with("t", "rust guide", None, 10, &opts).unwrap();
    assert_eq!(ids(&hits), vec!["a"]);
}

#[test]
fn default_boosts_treat_title_like_extra_body_text() {
    let mut fielded = HybridIndex::new();
    let mut flat = HybridIndex::new();
    let rows = [
        ("d1", "rust book", "ownership and borrowing"),
        ("d2", "", "rust rust async"),
        ("d3", "cooking", "pasta with rust coloured sauce"),
    ];
    for (id, title, body) in rows {
        fielded.insert(doc("t", id, title, body, None)).unwrap();
        flat.insert(doc("t", id, "", &format!("{title} {body}"), None))
            .unwrap();
    }
    for q in ["rust", "rust borrowing", "cooking sauce", "book"] {
        assert_eq!(
            fielded.search("t", q, None, 10).unwrap(),
            flat.search("t", q, None, 10).unwrap(),
            "query {q:?}"
        );
    }
}

#[test]
fn invalid_boosts_are_rejected() {
    let idx = sample();
    for (title_boost, body_boost) in [
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (-1.0, 1.0),
        (1.0, -0.5),
        (0.0, 0.0),
    ] {
        let opts = SearchOptions {
            title_boost,
            body_boost,
            ..SearchOptions::default()
        };
        assert!(
            matches!(
                idx.search_with("t", "rust", None, 10, &opts),
                Err(Error::InvalidConfig(_))
            ),
            "{opts:?}"
        );
    }
}

#[test]
fn explain_reproduces_the_fused_score_exactly() {
    let idx = sample();
    let q = [1.0f32, 0.0];
    for opts in [
        SearchOptions::default(),
        mode(SearchMode::Bm25Only),
        mode(SearchMode::VectorOnly),
    ] {
        for h in idx.search_with("t", "rust", Some(&q), 10, &opts).unwrap() {
            let e = idx.explain(&h);
            assert_eq!(e.id, h.id);
            assert_eq!(e.score, h.score, "bit-exact for {}", h.id);
            assert_eq!(
                e.contributions.len(),
                usize::from(h.bm25_rank.is_some()) + usize::from(h.vector_rank.is_some())
            );
        }
    }

    let hits = idx.search("t", "rust", Some(&q), 10).unwrap();
    let both = idx.explain(&hits[0]);
    assert_eq!(both.id, "both");
    assert_eq!(both.contributions[0].signal, Signal::Bm25);
    assert_eq!(both.contributions[0].rank, 2);
    assert_eq!(both.contributions[1].signal, Signal::Vector);
    assert_eq!(both.contributions[1].rank, 1);
    assert_eq!(both.contributions[1].raw_score, Some(1.0));
    assert!(approx(both.contributions[0].rrf_term, 1.0 / 62.0));
    let line = both.to_string();
    assert!(
        line.starts_with("both: 0.032522 = 1/(60 + 2) [bm25 "),
        "{line}"
    );
    assert!(line.ends_with("+ 1/(60 + 1) [vector 1.0000]"), "{line}");
}

#[test]
fn explain_respects_configured_rrf_k_and_empty_hits() {
    let cfg = ruftyi_hybrid_rag::Config {
        rrf_k: 10.0,
        ..Default::default()
    };
    let mut idx = HybridIndex::with_config(cfg).unwrap();
    idx.insert(doc("t", "d", "", "word", None)).unwrap();
    let h = &idx.search("t", "word", None, 1).unwrap()[0];
    let e = idx.explain(h);
    assert_eq!(e.rrf_k, 10.0);
    assert_eq!(e.score, 1.0 / 11.0);
    assert_eq!(e.score, h.score);

    let orphan = Hit {
        id: "x".into(),
        score: 0.0,
        bm25_rank: None,
        bm25_score: None,
        vector_rank: None,
        cosine: None,
    };
    let e = idx.explain(&orphan);
    assert!(e.contributions.is_empty());
    assert_eq!(e.to_string(), "x: 0.000000 = 0 (in no ranked list)");
}

#[test]
fn title_terms_do_not_leak_across_tenants() {
    let mut alone = HybridIndex::new();
    alone
        .insert(doc("b", "b1", "rust", "ownership", None))
        .unwrap();
    alone.insert(doc("b", "b2", "", "rust rust", None)).unwrap();
    let mut shared = HybridIndex::new();
    for i in 0..50 {
        shared
            .insert(doc("a", &format!("a{i}"), "rust rust rust", "filler", None))
            .unwrap();
    }
    shared
        .insert(doc("b", "b1", "rust", "ownership", None))
        .unwrap();
    shared
        .insert(doc("b", "b2", "", "rust rust", None))
        .unwrap();
    let opts = SearchOptions {
        title_boost: 3.0,
        ..SearchOptions::default()
    };
    assert_eq!(
        shared.search_with("b", "rust", None, 10, &opts).unwrap(),
        alone.search_with("b", "rust", None, 10, &opts).unwrap()
    );
}
