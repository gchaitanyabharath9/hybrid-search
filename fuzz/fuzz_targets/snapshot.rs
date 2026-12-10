#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = hybrid_search::tokenize(s);
        if let Ok(index) = hybrid_search::HybridIndex::from_snapshot(s) {
            // A snapshot this crate wrote must load again.
            let again = index.to_snapshot();
            hybrid_search::HybridIndex::from_snapshot(&again)
                .expect("re-loading our own snapshot failed");
        }
    }
});
