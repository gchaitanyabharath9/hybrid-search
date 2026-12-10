use ruftyi_hybrid_rag::{tokenize, Document, HybridIndex};

fn doc(id: &str, text: &str) -> Document {
    Document {
        id: id.to_owned(),
        tenant_id: "t".to_owned(),
        title: String::new(),
        text: text.to_owned(),
        embedding: None,
    }
}

fn hit_ids(idx: &HybridIndex, query: &str) -> Vec<String> {
    idx.search("t", query, None, 10)
        .unwrap()
        .into_iter()
        .map(|h| h.id)
        .collect()
}

#[test]
fn precomposed_accents_stay_in_one_lowercase_token() {
    assert_eq!(
        tokenize("Crème BRÛLÉE à São Paulo, naïve Ærø"),
        ["crème", "brûlée", "à", "são", "paulo", "naïve", "ærø"]
    );
}

#[test]
fn decomposed_accents_do_not_split_tokens() {
    // Before the fix, U+0301 (not alphanumeric) split "cafe\u{301}" into
    // "cafe" plus nothing, so "cafe" and "café" collided only by accident
    // and "re\u{301}sume\u{301}" became "re" and "sume".
    assert_eq!(tokenize("re\u{301}sume\u{301}"), ["re\u{301}sume\u{301}"]);
    assert_eq!(tokenize("CAFE\u{301}!"), ["cafe\u{301}"]);
    // A mark with no token before it is a separator.
    assert_eq!(tokenize("\u{301}abc"), ["abc"]);
    assert_eq!(tokenize("a \u{301} b"), ["a", "b"]);
}

#[test]
fn no_unicode_normalisation_is_applied() {
    // Documented behaviour: precomposed and decomposed forms differ.
    assert_ne!(tokenize("café"), tokenize("cafe\u{301}"));
    // And no accent folding.
    assert_ne!(tokenize("café"), tokenize("cafe"));
}

#[test]
fn indic_virama_keeps_words_whole() {
    // "हिन्दी" contains U+094D (virama), which is not alphanumeric.
    assert_eq!(tokenize("हिन्दी भाषा।"), ["हिन्दी", "भाषा"]);
    // Tamil and Bengali viramas.
    assert_eq!(tokenize("தமிழ்"), ["தமிழ்"]);
    assert_eq!(tokenize("বাংলা ভাষ্য"), ["বাংলা", "ভাষ্য"]);
}

#[test]
fn zero_width_joiners_inside_words_are_kept_and_trailing_ones_dropped() {
    assert_eq!(tokenize("a\u{200C}b"), ["a\u{200C}b"]);
    assert_eq!(tokenize("ab\u{200D} c"), ["ab", "c"]);
    assert_eq!(tokenize("\u{200D}"), Vec::<String>::new());
}

#[test]
fn han_and_hiragana_are_unigrams() {
    assert_eq!(
        tokenize("我爱北京天安门"),
        ["我", "爱", "北", "京", "天", "安", "门"]
    );
    assert_eq!(tokenize("東京へ行く"), ["東", "京", "へ", "行", "く"]);
    // Mixed with Latin: the Latin run stays one token.
    assert_eq!(tokenize("Rust语言"), ["rust", "语", "言"]);
    // Katakana and Hangul runs are words.
    assert_eq!(
        tokenize("コンピュータ 한국어 사전"),
        ["コンピュータ", "한국어", "사전"]
    );
}

#[test]
fn cjk_queries_match_inside_unspaced_text() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("zh", "我爱北京天安门")).unwrap();
    idx.insert(doc("ja", "東京タワーへ行く")).unwrap();
    idx.insert(doc("en", "beijing travel guide")).unwrap();
    // Before the fix the whole sentence was one token and "北京" matched
    // nothing. With unigrams the query is "北" OR "京": the Chinese document
    // has both and ranks first; the Japanese one shares only "京".
    assert_eq!(hit_ids(&idx, "北京"), ["zh", "ja"]);
    assert_eq!(hit_ids(&idx, "北"), ["zh"]);
    // "京" occurs in both the Chinese and the Japanese document.
    let mut both = hit_ids(&idx, "京");
    both.sort();
    assert_eq!(both, ["ja", "zh"]);
}

#[test]
fn accented_and_indic_queries_match() {
    let mut idx = HybridIndex::new();
    idx.insert(doc("fr", "Crème brûlée recipe")).unwrap();
    idx.insert(doc("hi", "हिन्दी समाचार")).unwrap();
    idx.insert(doc("decomposed", "re\u{301}sume\u{301} tips"))
        .unwrap();
    assert_eq!(hit_ids(&idx, "CRÈME"), ["fr"]);
    assert_eq!(hit_ids(&idx, "हिन्दी"), ["hi"]);
    assert_eq!(hit_ids(&idx, "re\u{301}sume\u{301}"), ["decomposed"]);
    // No folding: the plain ASCII spelling does not match.
    assert!(hit_ids(&idx, "creme").is_empty());
}

#[test]
fn unassigned_code_points_in_cjk_ranges_are_separators() {
    // Found by tests/hostile_inputs.rs: U+2F3A9 lies inside the range
    // scanned for Han unigrams but is unassigned (not alphanumeric).
    assert!(tokenize("\u{2F3A9}").is_empty());
    assert_eq!(tokenize("a\u{2F3A9}b"), ["a", "b"]);
    // Assigned ideographs from the supplementary planes still work.
    assert_eq!(tokenize("\u{20000}"), ["\u{20000}"]);
}
