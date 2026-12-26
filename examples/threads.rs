//! Shares one index across threads with `Arc<RwLock<HybridIndex>>`: several
//! threads search while one thread adds documents.
//!
//! Run with: cargo run --example threads
use std::sync::{Arc, RwLock};
use std::thread;

use hybrid_search::{Document, Error, HybridIndex};

const READERS: usize = 4;
const SEARCHES_PER_READER: usize = 50;
const ADDED: usize = 20;

fn doc(id: String, text: &str) -> Document {
    Document {
        id,
        tenant_id: "acme".into(),
        text: text.into(),
        ..Default::default()
    }
}

fn main() -> Result<(), Error> {
    // The index has no locking of its own: `insert` needs `&mut self`, and
    // searches only need `&self`, so a read-write lock lets searches overlap.
    let index = Arc::new(RwLock::new(HybridIndex::new()));
    index
        .write()
        .expect("lock poisoned")
        .insert(doc("seed".into(), "shared index notes"))?;

    let writer = {
        let index = Arc::clone(&index);
        thread::spawn(move || -> Result<(), Error> {
            for i in 0..ADDED {
                // Hold the write lock for one insert only.
                index
                    .write()
                    .expect("lock poisoned")
                    .insert(doc(format!("doc-{i}"), "more notes about the index"))?;
            }
            Ok(())
        })
    };

    let readers: Vec<_> = (0..READERS)
        .map(|_| {
            let index = Arc::clone(&index);
            thread::spawn(move || -> Result<usize, Error> {
                let mut most = 0;
                for _ in 0..SEARCHES_PER_READER {
                    // The read lock is released at the end of each iteration,
                    // so the writer can get in between searches.
                    let guard = index.read().expect("lock poisoned");
                    let hits = guard.search("acme", "index notes", None, ADDED + 1)?;
                    most = most.max(hits.len());
                }
                Ok(most)
            })
        })
        .collect();

    writer.join().expect("writer panicked")?;
    for (n, reader) in readers.into_iter().enumerate() {
        // How many documents a reader saw depends on thread scheduling.
        let most = reader.join().expect("reader panicked")?;
        println!("reader {n}: up to {most} hits");
    }

    let total = index.read().expect("lock poisoned").len();
    println!("documents after writing: {total}");
    Ok(())
}
