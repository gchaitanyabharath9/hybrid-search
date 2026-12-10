use std::io::{self, Read};

use ruftyi_hybrid_rag::{
    Config, Document, Error, HybridIndex, SearchMode, SearchOptions, SnapshotError,
};

fn doc(tenant: &str, id: &str, title: &str, text: &str, emb: Option<Vec<f32>>) -> Document {
    Document {
        id: id.to_owned(),
        tenant_id: tenant.to_owned(),
        title: title.to_owned(),
        text: text.to_owned(),
        embedding: emb,
    }
}

/// Same FNV-1a as the format, so tests can build well-checksummed lines.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn line(record: &str) -> String {
    format!("{:016x}\t{record}\n", fnv1a(record.as_bytes()))
}

fn config_record(k1: f64, b: f64, rrf_k: f64) -> String {
    format!(
        "config\t{:016x}\t{:016x}\t{:016x}",
        k1.to_bits(),
        b.to_bits(),
        rrf_k.to_bits()
    )
}

fn sample() -> HybridIndex {
    let cfg = Config {
        k1: 1.5,
        b: 0.6,
        rrf_k: 20.0,
    };
    let mut idx = HybridIndex::with_config(cfg).unwrap();
    let docs = [
        doc(
            "a",
            "secret",
            "Payroll",
            "quarterly payroll report",
            Some(vec![1.0, 0.0]),
        ),
        doc("a", "x", "", "rust rust rust", Some(vec![-0.0, 3.5])),
        doc(
            "a",
            "tricky\tid",
            "line\nbreak",
            "back\\slash and tab\t and CR\r end",
            Some(vec![f32::MIN_POSITIVE / 8.0, -1e30]),
        ),
        doc(
            "b",
            "public",
            "Menu",
            "lunch menu with rust-coloured soup",
            Some(vec![0.0, 1.0, 2.0]),
        ),
        doc("b", "plain", "", "no embedding here", None),
        doc(
            "b",
            "unicode",
            "Crème",
            "我爱北京 हिन्दी résumé",
            Some(vec![0.25, 0.5, 0.75]),
        ),
        doc("c", "only-text", "", "", None),
    ];
    for d in docs {
        idx.insert(d).unwrap();
    }
    idx
}

fn queries() -> Vec<(&'static str, &'static str, Option<Vec<f32>>, SearchOptions)> {
    let title = SearchOptions {
        title_boost: 3.0,
        ..SearchOptions::default()
    };
    let vec_only = SearchOptions {
        mode: SearchMode::VectorOnly,
        ..SearchOptions::default()
    };
    vec![
        (
            "a",
            "payroll rust",
            Some(vec![1.0, 1.0]),
            SearchOptions::default(),
        ),
        ("a", "payroll", None, title),
        ("a", "tab", None, SearchOptions::default()),
        (
            "b",
            "rust menu",
            Some(vec![1.0, 0.0, 1.0]),
            SearchOptions::default(),
        ),
        ("b", "北京 résumé crème", None, title),
        ("b", "", Some(vec![0.0, 0.0, 1.0]), vec_only),
        ("c", "anything", None, SearchOptions::default()),
    ]
}

#[test]
fn round_trip_preserves_documents_config_bytes_and_scores() {
    let idx = sample();
    let snap = idx.to_snapshot();
    let loaded = HybridIndex::from_snapshot(&snap).unwrap();

    assert_eq!(loaded.config(), idx.config());
    assert_eq!(loaded.len(), idx.len());
    assert_eq!(loaded.documents(), idx.documents());
    // Embedding bits survive exactly, including -0.0 and subnormals.
    let x = loaded.get("a", "x").unwrap().embedding.clone().unwrap();
    assert_eq!(x[0].to_bits(), (-0.0f32).to_bits());
    let t = loaded.get("a", "tricky\tid").unwrap();
    assert_eq!(t.text, "back\\slash and tab\t and CR\r end");
    assert_eq!(t.embedding.as_ref().unwrap()[0], f32::MIN_POSITIVE / 8.0);
    // Canonical: saving the loaded index gives the same bytes.
    assert_eq!(loaded.to_snapshot(), snap);
    for tenant in ["a", "b", "c"] {
        assert_eq!(loaded.dimension(tenant), idx.dimension(tenant));
        assert_eq!(loaded.tenant_len(tenant), idx.tenant_len(tenant));
    }

    for (tenant, q, emb, opts) in queries() {
        assert_eq!(
            loaded
                .search_with(tenant, q, emb.as_deref(), 10, &opts)
                .unwrap(),
            idx.search_with(tenant, q, emb.as_deref(), 10, &opts)
                .unwrap(),
            "{tenant} {q:?}"
        );
    }
}

#[test]
fn tenant_isolation_holds_after_load() {
    let loaded = HybridIndex::from_snapshot(&sample().to_snapshot()).unwrap();

    // Only tenant b's documents, nothing else.
    let mut only_b = HybridIndex::with_config(loaded.config()).unwrap();
    for d in loaded.documents() {
        if d.tenant_id == "b" {
            only_b.insert(d.clone()).unwrap();
        }
    }
    let q = [1.0f32, 0.0, 1.0];
    for text in ["quarterly payroll report", "rust", "menu payroll"] {
        let got = loaded.search("b", text, Some(&q), 10).unwrap();
        assert_eq!(got, only_b.search("b", text, Some(&q), 10).unwrap());
        assert!(got.iter().all(|h| loaded.get("b", &h.id).is_some()));
        assert!(got.iter().all(|h| h.id != "secret"));
    }
    // Tenant a's dimension (2) did not leak into tenant b (3).
    assert_eq!(loaded.dimension("a"), Some(2));
    assert_eq!(loaded.dimension("b"), Some(3));
    assert_eq!(loaded.dimension("c"), None);
    assert!(loaded.search("b", "payroll", None, 10).unwrap().is_empty());
}

#[test]
fn empty_index_round_trips() {
    let idx = HybridIndex::new();
    let snap = idx.to_snapshot();
    assert_eq!(snap.lines().count(), 3);
    let loaded = HybridIndex::from_snapshot(&snap).unwrap();
    assert!(loaded.is_empty());
    assert_eq!(loaded.config(), Config::default());
}

#[test]
fn write_and_read_through_io_including_a_file() {
    let idx = sample();
    let mut buf = Vec::new();
    idx.write_snapshot(&mut buf).unwrap();
    assert_eq!(buf, idx.to_snapshot().as_bytes());
    let loaded = HybridIndex::read_snapshot(&buf[..]).unwrap();
    assert_eq!(loaded.documents(), idx.documents());

    let path = std::env::temp_dir().join(format!(
        "ruftyi-hybrid-rag-snapshot-test-{}.snap",
        std::process::id()
    ));
    idx.write_snapshot(std::fs::File::create(&path).unwrap())
        .unwrap();
    let loaded = HybridIndex::read_snapshot(std::fs::File::open(&path).unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.to_snapshot(), idx.to_snapshot());
}

#[test]
fn crlf_line_endings_are_accepted() {
    let idx = sample();
    let crlf = idx.to_snapshot().replace('\n', "\r\n");
    let loaded = HybridIndex::from_snapshot(&crlf).unwrap();
    assert_eq!(loaded.to_snapshot(), idx.to_snapshot());
}

fn corrupt_line(r: Result<HybridIndex, SnapshotError>) -> (usize, String) {
    match r {
        Err(SnapshotError::Corrupt { line, reason }) => (line, reason),
        Err(e) => panic!("expected Corrupt, got {e:?}"),
        Ok(_) => panic!("expected Corrupt, got Ok"),
    }
}

#[test]
fn flipped_byte_is_a_checksum_mismatch_on_that_line() {
    let snap = sample().to_snapshot();
    let lines: Vec<&str> = snap.lines().collect();
    // Line 5 is tenant a's document "x"; change one character of its text.
    assert!(lines[4].contains("\tx\t"));
    let edited = lines[4].replacen("rust", "rusT", 1);
    assert_ne!(edited, lines[4]);
    let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    bad[4] = edited;
    let (line, reason) = corrupt_line(HybridIndex::from_snapshot(&(bad.join("\n") + "\n")));
    assert_eq!(line, 5);
    assert!(reason.contains("checksum"), "{reason}");
}

#[test]
fn truncation_dropped_lines_and_trailing_data_are_detected() {
    let snap = sample().to_snapshot();
    let lines: Vec<&str> = snap.lines().collect();
    let n = lines.len();

    // Cut off the end record.
    let truncated = lines[..n - 1].join("\n") + "\n";
    let (line, reason) = corrupt_line(HybridIndex::from_snapshot(&truncated));
    assert_eq!(line, n);
    assert!(reason.contains("missing end"), "{reason}");

    // Cut in the middle of a line.
    let half = &snap[..snap.len() / 2];
    assert!(matches!(
        HybridIndex::from_snapshot(half),
        Err(SnapshotError::Corrupt { .. })
    ));

    // A document line removed: every remaining checksum is fine, the count
    // is not.
    let mut dropped: Vec<&str> = lines.clone();
    dropped.remove(3);
    let (line, reason) = corrupt_line(HybridIndex::from_snapshot(&(dropped.join("\n") + "\n")));
    assert_eq!(line, n - 1);
    assert!(reason.contains("found"), "{reason}");

    // Two snapshots concatenated.
    let twice = format!("{snap}{snap}");
    let (line, reason) = corrupt_line(HybridIndex::from_snapshot(&twice));
    assert_eq!(line, n + 1);
    assert!(reason.contains("after end"), "{reason}");

    // A duplicated document line.
    let mut dup: Vec<&str> = lines.clone();
    dup.insert(3, lines[3]);
    let (line, reason) = corrupt_line(HybridIndex::from_snapshot(&(dup.join("\n") + "\n")));
    assert_eq!(line, 5);
    assert!(reason.contains("duplicate"), "{reason}");
}

#[test]
fn header_and_record_errors() {
    let cfg = config_record(1.2, 0.75, 60.0);
    let end = line("end\t0");

    let (line_no, _) = corrupt_line(HybridIndex::from_snapshot(""));
    assert_eq!(line_no, 0);
    let (_, reason) = corrupt_line(HybridIndex::from_snapshot("hello\n"));
    assert!(reason.contains("checksum"), "{reason}");
    let (_, reason) = corrupt_line(HybridIndex::from_snapshot(&line("something else\t1")));
    assert!(reason.contains("not a ruftyi"), "{reason}");

    let v2 = line("ruftyi-hybrid-rag snapshot\t2") + &line(&cfg) + &end;
    match HybridIndex::from_snapshot(&v2) {
        Err(SnapshotError::UnsupportedVersion { found }) => assert_eq!(found, "2"),
        other => panic!("{:?}", other.err()),
    }

    let header = line("ruftyi-hybrid-rag snapshot\t1");
    let ok = header.clone() + &line(&cfg) + &end;
    assert!(HybridIndex::from_snapshot(&ok).unwrap().is_empty());

    // Out-of-range configuration: well-formed, but invalid.
    let bad_cfg = header.clone() + &line(&config_record(1.2, 0.75, 0.0)) + &end;
    assert!(matches!(
        HybridIndex::from_snapshot(&bad_cfg),
        Err(SnapshotError::Invalid {
            line: 2,
            error: Error::InvalidConfig(_)
        })
    ));

    // A NaN embedding component is rejected by insert.
    let nan = header.clone()
        + &line(&cfg)
        + &line(&format!("doc\tt\td\t\ttext\t{:08x}", f32::NAN.to_bits()))
        + &line("end\t1");
    assert!(matches!(
        HybridIndex::from_snapshot(&nan),
        Err(SnapshotError::Invalid {
            line: 3,
            error: Error::NonFiniteEmbedding { index: 0 }
        })
    ));

    // Malformed fields, each with a valid checksum.
    for (rec, want) in [
        ("doc\tt\td\t\ttext", "fields"),
        ("doc\tt\td\t\ttext\t3f80000", "hex digits"),
        ("doc\tt\td\t\ttext\t+3f80000", "hex digits"),
        ("doc\tt\td\t\tbad \\x escape\t-", "escape"),
        ("doc\tt\td\t\ttrailing \\\t-", "escape"),
        ("end\t-1", "decimal"),
        ("end\t99999999999999999999999999", "range"),
        ("tail\t0", "expected a doc record"),
    ] {
        let input = header.clone() + &line(&cfg) + &line(rec) + &end;
        let (line_no, reason) = corrupt_line(HybridIndex::from_snapshot(&input));
        assert_eq!(line_no, 3, "{rec:?}");
        assert!(reason.contains(want), "{rec:?}: {reason}");
    }
}

#[test]
fn invalid_utf8_and_reader_errors() {
    let mut bytes = sample().to_snapshot().into_bytes();
    let pos = bytes.iter().position(|&b| b == b'\n').unwrap() + 1 + 20;
    bytes[pos] = 0xFF;
    match HybridIndex::read_snapshot(&bytes[..]) {
        Err(SnapshotError::Corrupt { line, reason }) => {
            assert_eq!(line, 2);
            assert!(reason.contains("UTF-8"));
        }
        other => panic!("{:?}", other.err()),
    }

    struct Failing;
    impl Read for Failing {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("disk on fire"))
        }
    }
    let err = HybridIndex::read_snapshot(Failing).err().unwrap();
    assert!(matches!(err, SnapshotError::Io(_)));
    assert!(err.to_string().contains("disk on fire"));
    assert!(std::error::Error::source(&err).is_some());
}
