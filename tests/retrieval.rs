use std::collections::{HashMap, HashSet};

use ruftyi_hybrid_rag::{rrf_fuse, tokenize, Config, Document, Error, Hit, HybridIndex};

fn doc(tenant: &str, id: &str, text: &str, emb: Option<Vec<f32>>) -> Document {
    Document {
        id: id.to_owned(),
        tenant_id: tenant.to_owned(),
        title: String::new(),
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

/// Small deterministic generator (xorshift64*), so the property tests need
/// no extra crates and are reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn tokenizer_lowercases_and_splits_on_non_alphanumerics() {
    assert_eq!(
        tokenize("Hello, WORLD! rust-2021 foo_bar  Ünïcode"),
        vec!["hello", "world", "rust", "2021", "foo", "bar", "ünïcode"]
    );
    assert!(tokenize("").is_empty());
    assert!(tokenize(" \t\n!?-- ").is_empty());
}

#[test]
fn bm25_known_answer_single_term() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "d1", "the cat sat", None)).unwrap();
    idx.insert(doc("t", "d2", "the dog sat on the mat", None))
        .unwrap();
    idx.insert(doc("t", "d3", "cats and dogs", None)).unwrap();

    // Hand computation: N = 3 docs, lengths 3, 6, 3 -> avgdl = 12 / 3 = 4.
    // "cat" occurs only in d1 ("cats" is a different token): df = 1, tf = 1.
    // idf = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(1 + 2.5 / 1.5) = ln(8/3)
    // norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 4) = 1.2 * 0.8125 = 0.975
    // score = idf * 1 * 2.2 / (1 + 0.975) = idf * 2.2 / 1.975
    let expected = (8.0f64 / 3.0).ln() * 2.2 / 1.975;

    let hits = idx.search("t", "CAT", None, 10).unwrap();
    assert_eq!(ids(&hits), vec!["d1"]);
    assert!(approx(hits[0].bm25_score.unwrap(), expected));
    assert_eq!(hits[0].bm25_rank, Some(1));
    assert_eq!(hits[0].vector_rank, None);
    assert!(approx(hits[0].score, 1.0 / 61.0));
}

#[test]
fn bm25_known_answer_multi_term_with_tf_and_length() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "d1", "the cat sat", None)).unwrap();
    idx.insert(doc("t", "d2", "the dog sat on the mat", None))
        .unwrap();
    idx.insert(doc("t", "d3", "cats and dogs", None)).unwrap();

    // Query "the mat" (repeated query terms are counted once).
    // "the": df = 2 -> idf_the = ln(1 + 1.5 / 2.5) = ln(1.6)
    // "mat": df = 1 -> idf_mat = ln(8/3)
    // d1: len 3, tf_the = 1, norm = 0.975
    //     score = ln(1.6) * 2.2 / 1.975
    // d2: len 6, tf_the = 2, tf_mat = 1,
    //     norm = 1.2 * (0.25 + 0.75 * 6 / 4) = 1.2 * 1.375 = 1.65
    //     score = ln(1.6) * 2 * 2.2 / (2 + 1.65) + ln(8/3) * 2.2 / (1 + 1.65)
    let idf_the = 1.6f64.ln();
    let idf_mat = (8.0f64 / 3.0).ln();
    let d1 = idf_the * 2.2 / 1.975;
    let d2 = idf_the * 4.4 / 3.65 + idf_mat * 2.2 / 2.65;

    let hits = idx.search("t", "the mat the", None, 10).unwrap();
    assert_eq!(ids(&hits), vec!["d2", "d1"]);
    assert!(approx(hits[0].bm25_score.unwrap(), d2));
    assert!(approx(hits[1].bm25_score.unwrap(), d1));
}

#[test]
fn bm25_respects_configured_k1_and_b() {
    let cfg = Config {
        k1: 2.0,
        b: 0.0,
        ..Config::default()
    };
    let mut idx = HybridIndex::with_config(cfg).unwrap();
    idx.insert(doc("t", "short", "rust", None)).unwrap();
    idx.insert(doc("t", "long", "rust and many other words here", None))
        .unwrap();
    // b = 0 disables length normalisation, so both documents (tf = 1) score
    // idf * 1 * 3 / (1 + 2) = idf, with idf = ln(1 + 0.5 / 2.5) = ln(1.2).
    let hits = idx.search("t", "rust", None, 10).unwrap();
    assert_eq!(hits.len(), 2);
    for h in &hits {
        assert!(approx(h.bm25_score.unwrap(), 1.2f64.ln()));
    }
    // Equal scores: id ascending.
    assert_eq!(ids(&hits), vec!["long", "short"]);
}

#[test]
fn invalid_config_is_rejected() {
    for cfg in [
        Config {
            k1: -0.1,
            ..Config::default()
        },
        Config {
            k1: f64::NAN,
            ..Config::default()
        },
        Config {
            b: 1.5,
            ..Config::default()
        },
        Config {
            rrf_k: 0.0,
            ..Config::default()
        },
        Config {
            rrf_k: f64::INFINITY,
            ..Config::default()
        },
    ] {
        assert!(matches!(
            HybridIndex::with_config(cfg),
            Err(Error::InvalidConfig(_))
        ));
    }
}

#[test]
fn cosine_ordering_and_scale_invariance() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "same", "", Some(vec![10.0, 0.0])))
        .unwrap();
    idx.insert(doc("t", "diag", "", Some(vec![1.0, 1.0])))
        .unwrap();
    idx.insert(doc("t", "orth", "", Some(vec![0.0, 3.0])))
        .unwrap();
    idx.insert(doc("t", "opp", "", Some(vec![-1.0, 0.0])))
        .unwrap();
    idx.insert(doc("t", "text-only", "hello", None)).unwrap();

    let hits = idx.search("t", "", Some(&[0.5, 0.0]), 10).unwrap();
    assert_eq!(ids(&hits), vec!["same", "diag", "orth", "opp"]);
    let cos: Vec<f64> = hits.iter().map(|h| h.cosine.unwrap()).collect();
    assert!(approx(cos[0], 1.0));
    assert!(approx(cos[1], std::f64::consts::FRAC_1_SQRT_2));
    assert!(approx(cos[2], 0.0));
    assert!(approx(cos[3], -1.0));
    for (i, h) in hits.iter().enumerate() {
        assert_eq!(h.vector_rank, Some(i + 1));
        assert_eq!(h.bm25_rank, None);
    }
}

#[test]
fn extreme_but_finite_embeddings_do_not_overflow() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "big", "", Some(vec![f32::MAX, f32::MAX])))
        .unwrap();
    idx.insert(doc(
        "t",
        "tiny",
        "",
        Some(vec![f32::MIN_POSITIVE / 1e3, 0.0]),
    ))
    .unwrap();
    let hits = idx.search("t", "", Some(&[1.0, 1.0]), 10).unwrap();
    assert_eq!(ids(&hits), vec!["big", "tiny"]);
    assert!(approx(hits[0].cosine.unwrap(), 1.0));
    assert!(approx(
        hits[1].cosine.unwrap(),
        std::f64::consts::FRAC_1_SQRT_2
    ));
}

#[test]
fn rrf_known_scores_and_tie_break() {
    let bm25 = ["a", "b", "c"];
    let dense = ["b", "a", "d"];
    let fused = rrf_fuse(&[&bm25[..], &dense[..]], 60.0).unwrap();
    // a and b both get 1/61 + 1/62: tie broken by id ascending.
    let ab = 1.0 / 61.0 + 1.0 / 62.0;
    assert_eq!(fused[0].0, "a");
    assert_eq!(fused[1].0, "b");
    assert_eq!(fused[0].1, fused[1].1);
    assert!(approx(fused[0].1, ab));
    // c and d both get 1/63: tie again, id ascending.
    assert_eq!(fused[2], ("c".to_owned(), 1.0 / 63.0));
    assert_eq!(fused[3], ("d".to_owned(), 1.0 / 63.0));

    // Duplicates within one list only count once (best position).
    let dup = ["x", "x", "y"];
    let fused = rrf_fuse(&[&dup[..]], 60.0).unwrap();
    assert_eq!(
        fused,
        vec![("x".into(), 1.0 / 61.0), ("y".into(), 1.0 / 63.0)]
    );

    assert!(matches!(
        rrf_fuse(&[&bm25[..]], f64::NAN),
        Err(Error::InvalidConfig(_))
    ));
    assert!(matches!(
        rrf_fuse(&[&bm25[..]], -1.0),
        Err(Error::InvalidConfig(_))
    ));
    assert!(rrf_fuse::<&str>(&[], 60.0).unwrap().is_empty());
}

#[test]
fn hybrid_fusion_reports_per_signal_ranks_and_is_order_independent() {
    let docs = [
        doc("t", "both", "rust retrieval", Some(vec![1.0, 0.0])),
        doc("t", "text", "rust rust rust", Some(vec![0.0, 1.0])),
        doc("t", "vec", "unrelated words", Some(vec![0.9, 0.1])),
        doc("t", "none", "nothing here", None),
    ];
    let mut forward = HybridIndex::new();
    for d in docs.iter().cloned() {
        forward.insert(d).unwrap();
    }
    let mut backward = HybridIndex::new();
    for d in docs.iter().rev().cloned() {
        backward.insert(d).unwrap();
    }
    let q = [1.0f32, 0.0];
    let a = forward.search("t", "rust", Some(&q), 10).unwrap();
    let b = backward.search("t", "rust", Some(&q), 10).unwrap();
    assert_eq!(a, b, "result must not depend on insertion order");

    let by_id: HashMap<&str, &Hit> = a.iter().map(|h| (h.id.as_str(), h)).collect();
    assert!(!by_id.contains_key("none"));
    // "text" has higher BM25 (tf 3) than "both" (tf 1, similar length).
    assert_eq!(by_id["text"].bm25_rank, Some(1));
    assert_eq!(by_id["both"].bm25_rank, Some(2));
    assert_eq!(by_id["vec"].bm25_rank, None);
    assert_eq!(by_id["both"].vector_rank, Some(1));
    assert_eq!(by_id["vec"].vector_rank, Some(2));
    assert_eq!(by_id["text"].vector_rank, Some(3));
    // both: 1/62 + 1/61; text: 1/61 + 1/63; vec: 1/62.
    assert_eq!(ids(&a), vec!["both", "text", "vec"]);
    assert!(approx(by_id["both"].score, 1.0 / 62.0 + 1.0 / 61.0));
    assert!(approx(by_id["vec"].score, 1.0 / 62.0));
}

#[test]
fn tenant_isolation_in_both_retrievers() {
    let mut idx = HybridIndex::new();
    idx.insert(doc(
        "a",
        "secret",
        "quarterly payroll report",
        Some(vec![1.0, 0.0]),
    ))
    .unwrap();
    idx.insert(doc("b", "public", "lunch menu", Some(vec![0.0, 1.0])))
        .unwrap();

    let hits = idx
        .search("b", "quarterly payroll report", Some(&[1.0, 0.0]), 10)
        .unwrap();
    assert_eq!(ids(&hits), vec!["public"], "only tenant b's doc may appear");
    assert_eq!(hits[0].bm25_rank, None);

    // Same document id in two tenants are independent documents.
    idx.insert(doc("b", "secret", "b's own secret", None))
        .unwrap();
    assert_eq!(
        idx.get("a", "secret").unwrap().text,
        "quarterly payroll report"
    );
    assert!(idx.remove("b", "secret").is_some());
    assert!(idx.get("a", "secret").is_some());

    assert!(idx.search("nobody", "lunch", None, 10).unwrap().is_empty());
}

#[test]
fn tenant_statistics_do_not_leak_into_other_tenants() {
    let tenant_b = [
        doc(
            "b",
            "b1",
            "rust ownership and borrowing",
            Some(vec![1.0, 2.0, 3.0]),
        ),
        doc(
            "b",
            "b2",
            "garbage collection in go",
            Some(vec![3.0, 2.0, 1.0]),
        ),
        doc(
            "b",
            "b3",
            "rust rust async runtime",
            Some(vec![0.0, 1.0, 0.0]),
        ),
    ];
    let mut alone = HybridIndex::new();
    for d in tenant_b.iter().cloned() {
        alone.insert(d).unwrap();
    }

    let mut shared = HybridIndex::new();
    // Tenant a floods the term "rust" (would lower its IDF if shared) and
    // adds very long documents (would change avgdl if shared). It also uses a
    // different embedding dimension, which must not constrain tenant b.
    for i in 0..200 {
        let text = format!("rust {}", "filler ".repeat(i % 50));
        shared
            .insert(doc("a", &format!("a{i}"), &text, Some(vec![1.0; 8])))
            .unwrap();
    }
    for d in tenant_b.iter().cloned() {
        shared.insert(d).unwrap();
    }
    assert_eq!(shared.dimension("a"), Some(8));
    assert_eq!(shared.dimension("b"), Some(3));

    let q = [1.0f32, 1.0, 1.0];
    let expected = alone.search("b", "rust go", Some(&q), 10).unwrap();
    let got = shared.search("b", "rust go", Some(&q), 10).unwrap();
    // Exact equality, including every floating-point score.
    assert_eq!(got, expected);
    assert!(got.iter().all(|h| h.id.starts_with('b')));
}

#[test]
fn empty_and_punctuation_only_queries() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "d", "some text", Some(vec![1.0, 0.0])))
        .unwrap();
    assert!(idx.search("t", "", None, 10).unwrap().is_empty());
    assert!(idx.search("t", "  ?!-- ", None, 10).unwrap().is_empty());
    assert!(idx.search("t", "absent", None, 10).unwrap().is_empty());
    // Text gives nothing, the vector still does.
    let hits = idx.search("t", "", Some(&[1.0, 0.0]), 10).unwrap();
    assert_eq!(ids(&hits), vec!["d"]);
    assert_eq!(hits[0].bm25_rank, None);
}

#[test]
fn documents_with_empty_text_count_but_never_match() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "empty", "", None)).unwrap();
    assert!(idx.search("t", "anything", None, 10).unwrap().is_empty());
    idx.insert(doc("t", "full", "anything", None)).unwrap();
    let hits = idx.search("t", "anything", None, 10).unwrap();
    assert_eq!(ids(&hits), vec!["full"]);
    // N = 2, df = 1, len 1, avgdl 0.5: norm = 1.2 * (0.25 + 0.75 * 2) = 2.1
    let expected = (1.0f64 + 1.5 / 1.5).ln() * 2.2 / (1.0 + 2.1);
    assert!(approx(hits[0].bm25_score.unwrap(), expected));
}

#[test]
fn top_k_zero_and_truncation() {
    let mut idx = HybridIndex::new();
    for i in 0..5 {
        idx.insert(doc("t", &format!("d{i}"), "word", None))
            .unwrap();
    }
    assert!(idx.search("t", "word", None, 0).unwrap().is_empty());
    assert_eq!(idx.search("t", "word", None, 3).unwrap().len(), 3);
    assert_eq!(idx.search("t", "word", None, usize::MAX).unwrap().len(), 5);
    // Invalid input is still reported when top_k is 0.
    assert_eq!(
        idx.search("t", "word", Some(&[f32::NAN]), 0),
        Err(Error::NonFiniteEmbedding { index: 0 })
    );
}

#[test]
fn dimension_mismatch_is_rejected_on_insert_and_query() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "a", "x", Some(vec![1.0, 2.0, 3.0])))
        .unwrap();
    assert_eq!(idx.dimension("t"), Some(3));
    assert_eq!(
        idx.insert(doc("t", "b", "x", Some(vec![1.0, 2.0]))),
        Err(Error::DimensionMismatch {
            expected: 3,
            found: 2
        })
    );
    // Replacing the only embedded doc cannot change the dimension either.
    assert_eq!(
        idx.insert(doc("t", "a", "x", Some(vec![1.0; 4]))),
        Err(Error::DimensionMismatch {
            expected: 3,
            found: 4
        })
    );
    assert_eq!(
        idx.get("t", "a").unwrap().embedding,
        Some(vec![1.0, 2.0, 3.0])
    );
    assert_eq!(
        idx.search("t", "x", Some(&[1.0, 0.0]), 10),
        Err(Error::DimensionMismatch {
            expected: 3,
            found: 2
        })
    );
    assert_eq!(
        idx.tenant_len("t"),
        1,
        "failed insert must not change the index"
    );

    // Once no embedded document is left, the dimension resets.
    idx.insert(doc("t", "text", "x", None)).unwrap();
    idx.remove("t", "a").unwrap();
    assert_eq!(idx.dimension("t"), None);
    idx.insert(doc("t", "c", "x", Some(vec![1.0, 2.0])))
        .unwrap();
    assert_eq!(idx.dimension("t"), Some(2));
}

#[test]
fn nan_inf_zero_and_empty_embeddings_are_rejected() {
    let mut idx = HybridIndex::new();
    let bad = [
        (vec![1.0, f32::NAN], Error::NonFiniteEmbedding { index: 1 }),
        (
            vec![f32::INFINITY, 0.0],
            Error::NonFiniteEmbedding { index: 0 },
        ),
        (
            vec![0.0, f32::NEG_INFINITY],
            Error::NonFiniteEmbedding { index: 1 },
        ),
        (vec![0.0, -0.0], Error::ZeroVector),
        (vec![], Error::EmptyEmbedding),
    ];
    for (emb, err) in bad.iter().cloned() {
        assert_eq!(idx.insert(doc("t", "d", "text", Some(emb))), Err(err));
    }
    assert!(idx.is_empty(), "rejected documents must not be stored");

    idx.insert(doc("t", "ok", "text", Some(vec![1.0, 1.0])))
        .unwrap();
    for (emb, err) in bad {
        assert_eq!(idx.search("t", "text", Some(&emb), 10), Err(err));
    }
    // Validation also applies to tenants that do not exist.
    assert_eq!(
        idx.search("ghost", "", Some(&[f32::NAN]), 10),
        Err(Error::NonFiniteEmbedding { index: 0 })
    );
}

#[test]
fn empty_ids_are_rejected() {
    let mut idx = HybridIndex::new();
    assert_eq!(idx.insert(doc("", "d", "x", None)), Err(Error::EmptyTenant));
    assert_eq!(idx.insert(doc("t", "", "x", None)), Err(Error::EmptyId));
    assert!(idx.is_empty());
}

#[test]
fn duplicate_id_replaces_and_updates_statistics() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "d1", "apple apple apple", Some(vec![1.0, 0.0])))
        .unwrap();
    idx.insert(doc("t", "d2", "banana split", None)).unwrap();
    let old = idx
        .insert(doc("t", "d1", "banana bread", Some(vec![0.0, 1.0])))
        .unwrap();
    assert_eq!(old.unwrap().text, "apple apple apple");
    assert_eq!(idx.len(), 2);

    assert!(idx.search("t", "apple", None, 10).unwrap().is_empty());

    let mut fresh = HybridIndex::new();
    fresh.insert(doc("t", "d2", "banana split", None)).unwrap();
    fresh
        .insert(doc("t", "d1", "banana bread", Some(vec![0.0, 1.0])))
        .unwrap();
    let q = [0.0f32, 1.0];
    assert_eq!(
        idx.search("t", "banana", Some(&q), 10).unwrap(),
        fresh.search("t", "banana", Some(&q), 10).unwrap()
    );
}

#[test]
fn remove_restores_statistics() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("t", "keep", "solar panel", None)).unwrap();
    idx.insert(doc("t", "other", "wind turbine", None)).unwrap();
    let before = idx.search("t", "solar", None, 10).unwrap();

    idx.insert(doc("t", "temp", "solar solar flare long long text", None))
        .unwrap();
    assert_eq!(idx.search("t", "solar", None, 10).unwrap().len(), 2);
    assert_eq!(idx.remove("t", "temp").unwrap().id, "temp");
    assert_eq!(idx.search("t", "solar", None, 10).unwrap(), before);

    assert_eq!(idx.remove("t", "temp"), None);
    assert_eq!(idx.remove("nobody", "keep"), None);
    idx.remove("t", "keep").unwrap();
    idx.remove("t", "other").unwrap();
    assert!(idx.is_empty());
    assert_eq!(idx.tenant_len("t"), 0);
}

#[test]
fn property_rrf_output_sorted_unique_and_complete() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..2_000 {
        let n_lists = rng.below(4) as usize;
        let lists: Vec<Vec<String>> = (0..n_lists)
            .map(|_| {
                let len = rng.below(12) as usize;
                // Small pool so ids repeat across and within lists.
                (0..len).map(|_| format!("id{}", rng.below(10))).collect()
            })
            .collect();
        let refs: Vec<&[String]> = lists.iter().map(|l| &l[..]).collect();
        let k = [1.0, 60.0, 0.5, 1000.0][rng.below(4) as usize];
        let fused = rrf_fuse(&refs, k).unwrap();

        let mut seen = HashSet::new();
        for (id, score) in &fused {
            assert!(seen.insert(id.clone()), "duplicate id {id}");
            assert!(score.is_finite() && *score > 0.0);
        }
        for w in fused.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            assert!(
                a.1 > b.1 || (a.1 == b.1 && a.0 < b.0),
                "not sorted: {a:?} {b:?}"
            );
        }
        let union: HashSet<String> = lists.iter().flatten().cloned().collect();
        assert_eq!(seen, union);
        // Each fused score is bounded by one best-rank contribution per list.
        for (_, score) in &fused {
            assert!(*score <= n_lists as f64 / (k + 1.0) + 1e-12);
        }
        // Same input, same output.
        assert_eq!(rrf_fuse(&refs, k).unwrap(), fused);
    }
}

#[test]
fn property_search_results_sorted_unique_and_bounded() {
    let words = ["alpha", "beta", "gamma", "delta", "eps"];
    let mut rng = Rng(42);
    for round in 0..200 {
        let mut idx = HybridIndex::new();
        let n_docs = rng.below(15) as usize;
        for i in 0..n_docs {
            let n_words = rng.below(6) as usize;
            let text: Vec<&str> = (0..n_words)
                .map(|_| words[rng.below(words.len() as u64) as usize])
                .collect();
            let emb = if rng.below(3) == 0 {
                None
            } else {
                let mut v: Vec<f32> = (0..4).map(|_| rng.below(7) as f32 - 3.0).collect();
                if v.iter().all(|x| *x == 0.0) {
                    v[0] = 1.0;
                }
                Some(v)
            };
            let tenant = if rng.below(4) == 0 { "other" } else { "t" };
            // Ids repeat sometimes, exercising replacement.
            let id = format!("d{}", i % 10);
            idx.insert(doc(tenant, &id, &text.join(" "), emb)).unwrap();
        }
        let query = words[rng.below(words.len() as u64) as usize];
        let top_k = rng.below(12) as usize;
        let q = [1.0f32, -1.0, 0.5, 2.0];
        let qe: Option<&[f32]> = if round % 2 == 0 { Some(&q) } else { None };
        let hits = idx.search("t", query, qe, top_k).unwrap();

        assert!(hits.len() <= top_k);
        assert!(hits.len() <= idx.tenant_len("t"));
        let mut seen = HashSet::new();
        for h in &hits {
            assert!(seen.insert(h.id.clone()));
            let stored = idx.get("t", &h.id).expect("hit must belong to tenant t");
            assert!(h.bm25_rank.is_some() || h.vector_rank.is_some());
            if h.bm25_rank.is_some() {
                assert!(tokenize(&stored.text).iter().any(|w| w == query));
            }
            let mut expected = 0.0;
            if let Some(r) = h.bm25_rank {
                expected += 1.0 / (60.0 + r as f64);
            }
            if let Some(r) = h.vector_rank {
                expected += 1.0 / (60.0 + r as f64);
            }
            assert!(approx(h.score, expected));
        }
        for w in hits.windows(2) {
            assert!(w[0].score > w[1].score || (w[0].score == w[1].score && w[0].id < w[1].id));
        }
    }
}
