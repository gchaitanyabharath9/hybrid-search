//! Deterministic pseudo-random hostile inputs for every parser and entry
//! point: 10,000 cases each, fixed seeds, no extra crates. Each case must
//! not panic and must keep the stated invariants.

use std::collections::HashSet;

use ruftyi_hybrid_rag::{rrf_fuse, tokenize, Document, HybridIndex, SearchMode, SearchOptions};

const CASES: usize = 10_000;

/// xorshift64* with a fixed seed.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

/// Characters chosen to hit tokenizer edge cases.
const POOL: &[char] = &[
    'a',
    'Z',
    '0',
    '9',
    ' ',
    '\t',
    '\n',
    '\r',
    '-',
    '_',
    '.',
    '\\',
    '"',
    'é',
    'Ü',
    'ß',
    'İ',
    '\u{301}',
    '\u{308}',
    '\u{200C}',
    '\u{200D}',
    '\u{FE0F}',
    '\u{94D}',
    'ह',
    'न',
    '北',
    '京',
    'へ',
    'カ',
    'ー',
    '한',
    'ก',
    '\u{E3A}',
    'Σ',
    'ς',
    '😀',
    '\u{0}',
    '\u{FFFD}',
    '\u{2028}',
    '\u{20000}',
    'Ⅻ',
    '²',
    '½',
];

fn random_text(rng: &mut Rng, max_len: usize) -> String {
    let len = rng.below(max_len + 1);
    (0..len)
        .map(|_| {
            if rng.below(8) == 0 {
                // Any Unicode scalar value.
                loop {
                    if let Some(c) = char::from_u32((rng.next() % 0x11_0000) as u32) {
                        break c;
                    }
                }
            } else {
                *rng.pick(POOL)
            }
        })
        .collect()
}

fn random_embedding(rng: &mut Rng) -> Option<Vec<f32>> {
    match rng.below(10) {
        0 => None,
        1 => Some(Vec::new()),
        2 => Some(vec![0.0; 1 + rng.below(3)]),
        _ => {
            let dim = 1 + rng.below(3);
            Some(
                (0..dim)
                    .map(|_| match rng.below(20) {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::MAX,
                        3 => f32::MIN_POSITIVE / 4.0,
                        4 => -0.0,
                        _ => {
                            f32::from_bits(rng.next() as u32 & 0x3FFF_FFFF)
                                * if rng.below(2) == 0 { 1.0 } else { -1.0 }
                        }
                    })
                    .collect(),
            )
        }
    }
}

fn is_joiner(c: char) -> bool {
    c == '\u{200C}' || c == '\u{200D}'
}

#[test]
fn hostile_tokenizer_inputs() {
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    for _ in 0..CASES {
        let text = random_text(&mut rng, 40);
        let tokens = tokenize(&text);
        assert_eq!(tokenize(&text), tokens, "deterministic");
        for t in &tokens {
            assert!(!t.is_empty(), "{text:?}");
            let first = t.chars().next().unwrap();
            assert!(first.is_alphanumeric(), "{text:?} -> {t:?}");
            assert!(!t.chars().any(char::is_whitespace), "{text:?} -> {t:?}");
            assert!(!t.ends_with(is_joiner), "{text:?} -> {t:?}");
        }
        // Tokens never contain more characters than the input has
        // alphanumerics plus marks (lowercasing can expand, e.g. 'İ').
        let total: usize = tokens.iter().map(|t| t.chars().count()).sum();
        assert!(total <= text.chars().count() * 3);
    }
}

#[test]
fn hostile_index_operations() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    let mut idx = HybridIndex::new();
    let tenants = ["t1", "t2", "", "t\u{0}3"];
    let ids = ["a", "b", "c", "", "ü", "北"];
    for _ in 0..CASES {
        if rng.below(3) != 0 {
            let before = idx.len();
            let doc = Document {
                id: rng.pick(&ids).to_string(),
                tenant_id: rng.pick(&tenants).to_string(),
                title: random_text(&mut rng, 6),
                text: random_text(&mut rng, 20),
                embedding: random_embedding(&mut rng),
            };
            let existed = idx.get(&doc.tenant_id, &doc.id).is_some();
            match idx.insert(doc) {
                Ok(old) => {
                    assert_eq!(old.is_some(), existed);
                    assert_eq!(idx.len(), before + usize::from(!existed));
                }
                Err(_) => assert_eq!(idx.len(), before, "failed insert changed the index"),
            }
        } else if rng.below(10) == 0 {
            let tenant = *rng.pick(&tenants);
            let id = *rng.pick(&ids);
            idx.remove(tenant, id);
        } else {
            let tenant = *rng.pick(&tenants);
            let query = random_text(&mut rng, 10);
            let emb = random_embedding(&mut rng);
            let top_k = rng.below(8);
            let boost = |rng: &mut Rng| match rng.below(12) {
                0 => f64::NAN,
                1 => -1.0,
                2 => 0.0,
                3 => f64::INFINITY,
                _ => (rng.below(40) as f64) / 10.0,
            };
            let opts = SearchOptions {
                mode: *rng.pick(&[
                    SearchMode::Hybrid,
                    SearchMode::Bm25Only,
                    SearchMode::VectorOnly,
                ]),
                title_boost: boost(&mut rng),
                body_boost: boost(&mut rng),
            };
            let Ok(hits) = idx.search_with(tenant, &query, emb.as_deref(), top_k, &opts) else {
                continue;
            };
            assert!(hits.len() <= top_k);
            let mut seen = HashSet::new();
            for h in &hits {
                assert!(seen.insert(h.id.clone()));
                assert!(idx.get(tenant, &h.id).is_some(), "hit outside tenant");
                assert!(h.score.is_finite() && h.score > 0.0);
                assert_eq!(idx.explain(h).score, h.score);
                if opts.mode == SearchMode::Bm25Only {
                    assert!(h.vector_rank.is_none());
                }
                if opts.mode == SearchMode::VectorOnly {
                    assert!(h.bm25_rank.is_none());
                }
                if let Some(c) = h.cosine {
                    assert!((-1.0..=1.0).contains(&c));
                }
                if let Some(s) = h.bm25_score {
                    assert!(s.is_finite() && s >= 0.0, "bm25 {s}");
                }
            }
            for w in hits.windows(2) {
                assert!(w[0].score > w[1].score || (w[0].score == w[1].score && w[0].id < w[1].id));
            }
        }
    }
    // Whatever state the index ended in, it survives a snapshot round trip.
    let snap = idx.to_snapshot();
    assert_eq!(
        HybridIndex::from_snapshot(&snap).unwrap().to_snapshot(),
        snap
    );
}

fn small_snapshot() -> String {
    let mut idx = HybridIndex::new();
    for (t, id, title, text, emb) in [
        ("a", "1", "Title", "rust\tand\\more", Some(vec![1.0, 2.0])),
        ("a", "2", "", "北京 hi\nthere", None),
        ("b", "1", "x", "y", Some(vec![0.5])),
    ] {
        idx.insert(Document {
            id: id.into(),
            tenant_id: t.into(),
            title: title.into(),
            text: text.into(),
            embedding: emb,
        })
        .unwrap();
    }
    idx.to_snapshot()
}

#[test]
fn hostile_snapshot_inputs() {
    let mut rng = Rng(0x5EED_0000_1234_5678);
    let valid = small_snapshot().into_bytes();
    let mut accepted = 0usize;
    for case in 0..CASES {
        let mut bytes = valid.clone();
        match case % 6 {
            0 => {
                // Overwrite random bytes.
                for _ in 0..1 + rng.below(3) {
                    let i = rng.below(bytes.len());
                    bytes[i] = rng.next() as u8;
                }
            }
            1 => {
                // Truncate.
                bytes.truncate(rng.below(bytes.len() + 1));
            }
            2 => {
                // Delete a range.
                let a = rng.below(bytes.len());
                let b = (a + rng.below(40)).min(bytes.len());
                bytes.drain(a..b);
            }
            3 => {
                // Insert random bytes.
                let at = rng.below(bytes.len() + 1);
                let junk: Vec<u8> = (0..1 + rng.below(8)).map(|_| rng.next() as u8).collect();
                bytes.splice(at..at, junk);
            }
            4 => {
                // Swap or duplicate whole lines (checksums stay valid).
                let text = String::from_utf8(bytes).unwrap();
                let mut lines: Vec<&str> = text.lines().collect();
                let i = rng.below(lines.len());
                let j = rng.below(lines.len());
                if rng.below(2) == 0 {
                    lines.swap(i, j);
                } else {
                    lines.insert(i, lines[j]);
                }
                bytes = (lines.join("\n") + "\n").into_bytes();
            }
            _ => {
                // Pure noise, sometimes from the snapshot alphabet.
                let alphabet = b"0123456789abcdef\t\n\\docnfigend-, ";
                bytes = (0..rng.below(120))
                    .map(|_| {
                        if rng.below(2) == 0 {
                            alphabet[rng.below(alphabet.len())]
                        } else {
                            rng.next() as u8
                        }
                    })
                    .collect();
            }
        }
        if let Ok(idx) = HybridIndex::read_snapshot(&bytes[..]) {
            accepted += 1;
            // Anything accepted is a consistent index that round-trips.
            let again = idx.to_snapshot();
            let reloaded = HybridIndex::from_snapshot(&again).unwrap();
            assert_eq!(reloaded.to_snapshot(), again);
            assert_eq!(reloaded.len(), idx.len());
        }
    }
    // Swapping two equal lines or a no-op edit can leave the file valid,
    // but nearly every mutation must be rejected.
    assert!(accepted < CASES / 10, "accepted {accepted} mutated inputs");
}

#[test]
fn hostile_rrf_inputs() {
    let mut rng = Rng(0xFEED_FACE_0BAD_C0DE);
    let ks = [60.0, 1.0, 1e-300, 1e300, 0.0, -1.0, f64::NAN, f64::INFINITY];
    for _ in 0..CASES {
        let lists: Vec<Vec<String>> = (0..rng.below(4))
            .map(|_| {
                (0..rng.below(10))
                    .map(|_| random_text(&mut rng, 3))
                    .collect()
            })
            .collect();
        let refs: Vec<&[String]> = lists.iter().map(|l| &l[..]).collect();
        let k = *rng.pick(&ks);
        match rrf_fuse(&refs, k) {
            Ok(fused) => {
                assert!(k.is_finite() && k > 0.0);
                let union: HashSet<&String> = lists.iter().flatten().collect();
                assert_eq!(fused.len(), union.len());
                for w in fused.windows(2) {
                    assert!(w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].0 < w[1].0));
                }
            }
            Err(_) => assert!(!(k.is_finite() && k > 0.0)),
        }
    }
}
