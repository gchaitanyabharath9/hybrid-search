use std::fmt;

/// Errors returned by index construction, insertion, search and fusion.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A document id was empty.
    EmptyId,
    /// A tenant id was empty.
    EmptyTenant,
    /// An embedding (document or query) had zero components.
    EmptyEmbedding,
    /// An embedding's length differs from the tenant's fixed dimension.
    DimensionMismatch {
        /// Dimension fixed for the tenant.
        expected: usize,
        /// Dimension that was supplied.
        found: usize,
    },
    /// An embedding contained NaN or an infinity at the given position.
    NonFiniteEmbedding {
        /// Zero-based index of the first non-finite component.
        index: usize,
    },
    /// An embedding had all components equal to zero, so cosine similarity
    /// is undefined.
    ZeroVector,
    /// A configuration value was out of range.
    InvalidConfig(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyId => write!(f, "document id must not be empty"),
            Error::EmptyTenant => write!(f, "tenant id must not be empty"),
            Error::EmptyEmbedding => write!(f, "embedding must have at least one component"),
            Error::DimensionMismatch { expected, found } => write!(
                f,
                "embedding dimension mismatch: expected {expected}, found {found}"
            ),
            Error::NonFiniteEmbedding { index } => {
                write!(f, "embedding component {index} is NaN or infinite")
            }
            Error::ZeroVector => write!(f, "embedding is the zero vector"),
            Error::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
        }
    }
}

impl std::error::Error for Error {}
