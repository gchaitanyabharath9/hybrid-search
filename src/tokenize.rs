/// Splits `text` into lowercase tokens.
///
/// Rules, applied character by character:
///
/// * A token is a maximal run of characters for which
///   [`char::is_alphanumeric`] is true. Everything else (whitespace,
///   punctuation, symbols) separates tokens.
/// * Combining marks and in-word joiners stay inside the token they follow
///   instead of splitting it. This covers decomposed accents such as
///   `"e\u{301}"` (combining acute accent), the virama and nukta signs of the
///   Indic scripts (so `"हिन्दी"` is one token), variation selectors and the
///   zero-width joiner / non-joiner. A mark that does not follow a token
///   character is a separator. The set of such marks is a fixed list (see the
///   crate README), not the full Unicode `Mark` category.
/// * Han ideographs and Hiragana are emitted one character per token
///   (unigrams), because Chinese and Japanese text has no spaces between
///   words. Katakana and Hangul are treated like other letters.
/// * Each token is lowercased with [`str::to_lowercase`]. There is no Unicode
///   normalisation (precomposed `"é"` and decomposed `"e\u{301}"` are
///   different tokens), no accent folding, no stemming and no stop-word list.
///
/// ```
/// use ruftyi_hybrid_rag::tokenize;
///
/// assert_eq!(tokenize("Hello, Wörld!"), ["hello", "wörld"]);
/// assert_eq!(tokenize("我爱北京"), ["我", "爱", "北", "京"]);
/// assert_eq!(tokenize("cafe\u{301} au lait"), ["cafe\u{301}", "au", "lait"]);
/// ```
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if is_unigram(c) {
            flush(&mut current, &mut out);
            out.push(c.to_lowercase().collect());
        } else if c.is_alphanumeric() || (is_in_word_mark(c) && !current.is_empty()) {
            current.push(c);
        } else {
            flush(&mut current, &mut out);
        }
    }
    flush(&mut current, &mut out);
    out
}

fn flush(current: &mut String, out: &mut Vec<String>) {
    // A trailing zero-width (non-)joiner carries no meaning on its own.
    while current.ends_with(['\u{200C}', '\u{200D}']) {
        current.pop();
    }
    if !current.is_empty() {
        out.push(current.to_lowercase());
        current.clear();
    }
}

/// Han ideographs and Hiragana: one token per character. Unassigned code
/// points inside these ranges are not alphanumeric and stay separators.
fn is_unigram(c: char) -> bool {
    c.is_alphanumeric()
        && matches!(c as u32,
            0x3005 | 0x3007            // ideographic iteration mark, number zero
            | 0x3040..=0x309F          // Hiragana
            | 0x3400..=0x4DBF          // CJK Unified Ideographs Extension A
            | 0x4E00..=0x9FFF          // CJK Unified Ideographs
            | 0xF900..=0xFAFF          // CJK Compatibility Ideographs
            | 0x20000..=0x3134F        // Extensions B to G, compatibility supplement
        )
}

/// Marks that continue a token instead of separating tokens. Only characters
/// that [`char::is_alphanumeric`] rejects matter here.
fn is_in_word_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F            // Combining Diacritical Marks
        | 0x0483..=0x0489          // Cyrillic combining marks
        | 0x1AB0..=0x1AFF          // Combining Diacritical Marks Extended
        | 0x1DC0..=0x1DFF          // Combining Diacritical Marks Supplement
        | 0x20D0..=0x20FF          // Combining Diacritical Marks for Symbols
        | 0xFE00..=0xFE0F          // Variation Selectors
        | 0xFE20..=0xFE2F          // Combining Half Marks
        | 0x200C | 0x200D          // zero-width non-joiner, joiner
        // Indic nukta and virama signs
        | 0x093C | 0x094D          // Devanagari
        | 0x09BC | 0x09CD          // Bengali
        | 0x0A3C | 0x0A4D          // Gurmukhi
        | 0x0ABC | 0x0ACD          // Gujarati
        | 0x0B3C | 0x0B4D          // Oriya
        | 0x0BCD                   // Tamil
        | 0x0C3C | 0x0C4D          // Telugu
        | 0x0CBC | 0x0CCD          // Kannada
        | 0x0D3B | 0x0D3C | 0x0D4D // Malayalam
        | 0x0DCA                   // Sinhala
        | 0x1039 | 0x103A          // Myanmar
        | 0x17D2                   // Khmer
    )
}
