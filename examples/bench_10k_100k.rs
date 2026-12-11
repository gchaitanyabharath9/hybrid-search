use hybrid_search::{Document, HybridIndex};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    for n in [10_000usize, 100_000usize] {
        let mut idx = HybridIndex::new();
        let t0 = Instant::now();
        for i in 0..n {
            let id = format!("doc_{i}");
            let text = format!("hybrid search document number {i} with rust bm25");
            let emb = vec![((i % 7) as f32) + 1.0, 1.0, 0.5, 0.25];
            idx.insert(Document {
                tenant_id: "t1".into(),
                id,
                title: String::new(),
                text,
                embedding: Some(emb),
            })
            .unwrap();
        }
        let insert_dt = t0.elapsed();

        let q_emb = [1.0f32, 1.0, 0.5, 0.25];
        let t1 = Instant::now();
        let hits = black_box(idx.search("t1", "rust bm25", Some(&q_emb), 10).unwrap());
        let search_dt = t1.elapsed();
        println!(
            "n={n}: insert={:.2?} search={:.2?} hits={}",
            insert_dt,
            search_dt,
            hits.len()
        );
    }
}
