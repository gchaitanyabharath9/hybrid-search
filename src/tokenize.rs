/// Splits `text` into lowercase tokens.
///
/// A token is a maximal run of characters for which [`char::is_alphanumeric`]
/// is true; everything else (whitespace, punctuation, symbols) separates
/// tokens. Each token is lowercased with [`str::to_lowercase`]. There is no
/// stemming and no stop-word list.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}
