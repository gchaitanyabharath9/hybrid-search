//! Versioned, line-based snapshot format for [`HybridIndex`].
//!
//! Every line is `<checksum>\t<record>` where `<checksum>` is the 64-bit
//! FNV-1a hash of the record's UTF-8 bytes in 16 lowercase hex digits. The
//! records are, in order:
//!
//! ```text
//! ruftyi-hybrid-rag snapshot\t1
//! config\t<k1>\t<b>\t<rrf_k>              (f64 bit patterns, 16 hex digits)
//! doc\t<tenant>\t<id>\t<title>\t<text>\t<embedding>   (zero or more)
//! end\t<number of doc records>
//! ```
//!
//! Text fields escape `\` as `\\`, tab as `\t`, newline as `\n` and carriage
//! return as `\r`. An embedding is `-` (none) or comma-separated f32 bit
//! patterns, 8 hex digits each, so values round-trip exactly. Documents are
//! written in tenant-id, then id order, so equal indexes give equal bytes.
//! Only documents and configuration are stored; statistics are rebuilt on
//! load by inserting the documents again.

use std::fmt;
use std::io::{self, Read, Write};

use crate::{Config, Document, Error, HybridIndex};

/// The snapshot format version written by this crate and the only one it
/// reads.
pub const SNAPSHOT_VERSION: u32 = 1;

const MAGIC: &str = "ruftyi-hybrid-rag snapshot";

/// Errors from reading a snapshot.
#[derive(Debug)]
#[non_exhaustive]
pub enum SnapshotError {
    /// The reader failed.
    Io(io::Error),
    /// The input is not a well-formed snapshot: bad checksum, malformed or
    /// missing record, invalid UTF-8, duplicate document, truncation or
    /// trailing data. `line` is 1-based (0 when no line applies).
    Corrupt {
        /// 1-based line number.
        line: usize,
        /// What was wrong.
        reason: String,
    },
    /// The header names a format version this crate does not read.
    UnsupportedVersion {
        /// The version string found in the header.
        found: String,
    },
    /// A well-formed record holds a value the index rejects (for example an
    /// out-of-range configuration or a NaN embedding component).
    Invalid {
        /// 1-based line number.
        line: usize,
        /// The validation error.
        error: Error,
    },
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SnapshotError::Io(e) => write!(f, "snapshot read failed: {e}"),
            SnapshotError::Corrupt { line, reason } => {
                write!(f, "corrupt snapshot at line {line}: {reason}")
            }
            SnapshotError::UnsupportedVersion { found } => write!(
                f,
                "unsupported snapshot version {found:?} (this build reads version {SNAPSHOT_VERSION})"
            ),
            SnapshotError::Invalid { line, error } => {
                write!(f, "invalid value in snapshot at line {line}: {error}")
            }
        }
    }
}

impl std::error::Error for SnapshotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SnapshotError::Io(e) => Some(e),
            SnapshotError::Invalid { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for SnapshotError {
    fn from(e: io::Error) -> Self {
        SnapshotError::Io(e)
    }
}

impl HybridIndex {
    /// Serialises the configuration and every document to the snapshot
    /// format described in the crate README.
    ///
    /// ```
    /// use ruftyi_hybrid_rag::{Document, HybridIndex};
    ///
    /// let mut index = HybridIndex::new();
    /// index.insert(Document {
    ///     id: "a".into(),
    ///     tenant_id: "acme".into(),
    ///     title: "Notes".into(),
    ///     text: "tab\there".into(),
    ///     embedding: Some(vec![0.5, -1.0]),
    /// })?;
    /// let snapshot = index.to_snapshot();
    /// let loaded = HybridIndex::from_snapshot(&snapshot)?;
    /// assert_eq!(loaded.get("acme", "a"), index.get("acme", "a"));
    /// assert_eq!(loaded.to_snapshot(), snapshot);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_snapshot(&self) -> String {
        let mut out = String::new();
        push_line(&mut out, &format!("{MAGIC}\t{SNAPSHOT_VERSION}"));
        let Config { k1, b, rrf_k } = self.config();
        push_line(
            &mut out,
            &format!(
                "config\t{:016x}\t{:016x}\t{:016x}",
                k1.to_bits(),
                b.to_bits(),
                rrf_k.to_bits()
            ),
        );
        let docs = self.documents();
        for d in &docs {
            let emb = match &d.embedding {
                None => "-".to_owned(),
                Some(v) => v
                    .iter()
                    .map(|x| format!("{:08x}", x.to_bits()))
                    .collect::<Vec<_>>()
                    .join(","),
            };
            push_line(
                &mut out,
                &format!(
                    "doc\t{}\t{}\t{}\t{}\t{}",
                    escape(&d.tenant_id),
                    escape(&d.id),
                    escape(&d.title),
                    escape(&d.text),
                    emb
                ),
            );
        }
        push_line(&mut out, &format!("end\t{}", docs.len()));
        out
    }

    /// Writes [`HybridIndex::to_snapshot`] to `w`.
    pub fn write_snapshot<W: Write>(&self, mut w: W) -> io::Result<()> {
        w.write_all(self.to_snapshot().as_bytes())?;
        w.flush()
    }

    /// Reads a snapshot from `r` (the whole input is read into memory) and
    /// rebuilds the index. See [`HybridIndex::from_snapshot`].
    pub fn read_snapshot<R: Read>(mut r: R) -> Result<HybridIndex, SnapshotError> {
        let mut bytes = Vec::new();
        r.read_to_end(&mut bytes)?;
        match std::str::from_utf8(&bytes) {
            Ok(s) => HybridIndex::from_snapshot(s),
            Err(e) => {
                let line = 1 + bytes[..e.valid_up_to()]
                    .iter()
                    .filter(|&&c| c == b'\n')
                    .count();
                Err(corrupt(line, "invalid UTF-8"))
            }
        }
    }

    /// Parses a snapshot and rebuilds the index.
    ///
    /// Every line's checksum is verified, the `end` record's document count
    /// must match, and nothing may follow it, so truncated, edited or
    /// concatenated files are rejected with [`SnapshotError::Corrupt`].
    /// `\r\n` line endings are accepted. Tenants stay isolated: documents
    /// are inserted into the tenant named in their record, and per-tenant
    /// statistics are rebuilt from scratch.
    pub fn from_snapshot(s: &str) -> Result<HybridIndex, SnapshotError> {
        let mut lines: Vec<&str> = s.split('\n').collect();
        if lines.last() == Some(&"") {
            lines.pop();
        }
        let mut records = lines.iter().enumerate().map(|(i, raw)| {
            let n = i + 1;
            let line = raw.strip_suffix('\r').unwrap_or(raw);
            verify(n, line).map(|rec| (n, rec))
        });

        // Header.
        let (n, header) = records.next().ok_or_else(|| corrupt(0, "empty input"))??;
        let mut f = header.split('\t');
        if f.next() != Some(MAGIC) {
            return Err(corrupt(n, "not a ruftyi-hybrid-rag snapshot"));
        }
        let version = f.next().unwrap_or("");
        if f.next().is_some() {
            return Err(corrupt(n, "header has extra fields"));
        }
        if version != SNAPSHOT_VERSION.to_string() {
            return Err(SnapshotError::UnsupportedVersion {
                found: version.to_owned(),
            });
        }

        // Config.
        let (n, cfg) = records
            .next()
            .ok_or_else(|| corrupt(n + 1, "truncated: missing config record"))??;
        let fields = split_exact(n, cfg, "config", 3)?;
        let config = Config {
            k1: parse_f64(n, fields[0])?,
            b: parse_f64(n, fields[1])?,
            rrf_k: parse_f64(n, fields[2])?,
        };
        let mut index = HybridIndex::with_config(config)
            .map_err(|error| SnapshotError::Invalid { line: n, error })?;

        // Documents, then the end record.
        let mut count = 0usize;
        let mut last = n;
        loop {
            let (n, rec) = records
                .next()
                .ok_or_else(|| corrupt(last + 1, "truncated: missing end record"))??;
            last = n;
            if rec.starts_with("end\t") {
                let fields = split_exact(n, rec, "end", 1)?;
                let expected: usize = parse_decimal(n, fields[0])?;
                if expected != count {
                    return Err(corrupt(
                        n,
                        &format!("end record says {expected} documents, found {count}"),
                    ));
                }
                break;
            }
            let fields = split_exact(n, rec, "doc", 5)?;
            let embedding = if fields[4] == "-" {
                None
            } else {
                Some(
                    fields[4]
                        .split(',')
                        .map(|h| parse_f32(n, h))
                        .collect::<Result<Vec<f32>, _>>()?,
                )
            };
            let doc = Document {
                tenant_id: unescape(n, fields[0])?,
                id: unescape(n, fields[1])?,
                title: unescape(n, fields[2])?,
                text: unescape(n, fields[3])?,
                embedding,
            };
            if index.get(&doc.tenant_id, &doc.id).is_some() {
                return Err(corrupt(n, "duplicate document"));
            }
            index
                .insert(doc)
                .map_err(|error| SnapshotError::Invalid { line: n, error })?;
            count += 1;
        }
        if let Some(next) = records.next() {
            let n = next.map(|(n, _)| n).unwrap_or(last + 1);
            return Err(corrupt(n, "data after end record"));
        }
        Ok(index)
    }
}

fn corrupt(line: usize, reason: &str) -> SnapshotError {
    SnapshotError::Corrupt {
        line,
        reason: reason.to_owned(),
    }
}

/// 64-bit FNV-1a.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn push_line(out: &mut String, record: &str) {
    out.push_str(&format!("{:016x}\t{record}\n", fnv1a(record.as_bytes())));
}

fn verify(n: usize, line: &str) -> Result<&str, SnapshotError> {
    let (sum, rec) = line
        .split_once('\t')
        .ok_or_else(|| corrupt(n, "missing checksum"))?;
    if sum.len() != 16 || !sum.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(corrupt(n, "malformed checksum"));
    }
    let sum = u64::from_str_radix(sum, 16).map_err(|_| corrupt(n, "malformed checksum"))?;
    if sum != fnv1a(rec.as_bytes()) {
        return Err(corrupt(n, "checksum mismatch"));
    }
    Ok(rec)
}

fn split_exact<'a>(
    n: usize,
    rec: &'a str,
    kind: &str,
    count: usize,
) -> Result<Vec<&'a str>, SnapshotError> {
    let mut fields = rec.split('\t');
    if fields.next() != Some(kind) {
        return Err(corrupt(n, &format!("expected a {kind} record")));
    }
    let fields: Vec<&str> = fields.collect();
    if fields.len() != count {
        return Err(corrupt(
            n,
            &format!("{kind} record needs {count} fields, found {}", fields.len()),
        ));
    }
    Ok(fields)
}

fn parse_hex(n: usize, s: &str, digits: usize) -> Result<u64, SnapshotError> {
    if s.len() != digits || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(corrupt(n, &format!("expected {digits} hex digits")));
    }
    u64::from_str_radix(s, 16).map_err(|_| corrupt(n, "bad hex number"))
}

fn parse_f64(n: usize, s: &str) -> Result<f64, SnapshotError> {
    parse_hex(n, s, 16).map(f64::from_bits)
}

fn parse_f32(n: usize, s: &str) -> Result<f32, SnapshotError> {
    // Eight hex digits always fit in u32.
    parse_hex(n, s, 8).map(|bits| f32::from_bits(bits as u32))
}

fn parse_decimal(n: usize, s: &str) -> Result<usize, SnapshotError> {
    if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
        return Err(corrupt(n, "expected a decimal count"));
    }
    s.parse().map_err(|_| corrupt(n, "count out of range"))
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn unescape(n: usize, s: &str) -> Result<String, SnapshotError> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('\\') => out.push('\\'),
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            _ => return Err(corrupt(n, "bad escape sequence")),
        }
    }
    Ok(out)
}
