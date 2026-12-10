//! Run with: cargo run --example basic
use ruftyi_hybrid_rag::{Document, HybridIndex};

fn main() -> Result<(), ruftyi_hybrid_rag::Error> {
    let mut index = HybridIndex::new();
    let docs = [
        (
            "acme",
            "doc-1",
            "Rust ownership and borrowing explained",
            [0.9, 0.1, 0.0],
        ),
        (
            "acme",
            "doc-2",
            "Borrowing books from the city library",
            [0.1, 0.9, 0.2],
        ),
        (
            "acme",
            "doc-3",
            "Memory safety without a garbage collector",
            [0.8, 0.0, 0.3],
        ),
        (
            "globex",
            "doc-9",
            "Rust borrowing rules for beginners",
            [0.9, 0.1, 0.0],
        ),
    ];
    for (tenant, id, text, emb) in docs {
        index.insert(Document {
            id: id.into(),
            tenant_id: tenant.into(),
            title: String::new(),
            text: text.into(),
            embedding: Some(emb.to_vec()),
        })?;
    }

    // Embeddings come from the caller; this vector stands in for a real model.
    let query_embedding = [0.85f32, 0.05, 0.2];
    let hits = index.search("acme", "rust borrowing", Some(&query_embedding), 3)?;
    for h in &hits {
        println!(
            "{:<6} rrf={:.6} bm25_rank={:?} bm25={:?} vector_rank={:?} cosine={:?}",
            h.id,
            h.score,
            h.bm25_rank,
            h.bm25_score.map(|s| (s * 1e4).round() / 1e4),
            h.vector_rank,
            h.cosine.map(|c| (c * 1e4).round() / 1e4),
        );
    }
    // How the top hit's fused score was formed.
    println!("{}", index.explain(&hits[0]));
    Ok(())
}
