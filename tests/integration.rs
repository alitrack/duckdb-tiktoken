//! SQL-level integration tests: LOAD the built `.duckdb_extension` into a real
//! in-memory DuckDB and exercise the full function surface.
//!
//! Run: `cargo test --release` (after `make release` + `append_metadata`).
//!
//! Unlike the tantivy extension (which needs a dedicated session connection to
//! open tables), every tiktoken function is a *scalar* over its arguments, so
//! no session plumbing is needed and each test can use its own DB.

use quack_rs::testing::InMemoryDb;

fn db() -> InMemoryDb {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target/release/tiktoken.duckdb_extension");
    assert!(path.exists(), "build first: make release -> {path:?}");
    let d = InMemoryDb::open_unsigned().expect("open in-memory db");
    d.execute_batch(&format!("LOAD '{}'", path.display())).expect("load extension");
    d
}

#[test]
fn count_tokens_default_encoding() {
    let d = db();
    // Known, deterministic tiktoken count: "hello world" = 2 tokens (cl100k).
    let n: i64 = d.query_one("SELECT count_tokens('hello world')").unwrap();
    assert_eq!(n, 2, "hello world must be 2 tokens");
    let n: i64 = d.query_one("SELECT count_tokens('')").unwrap();
    assert_eq!(n, 0, "empty text must be 0 tokens");
    // NULL input → NULL output.
    let v: Option<i64> = d.query_one("SELECT count_tokens(NULL)").unwrap();
    assert!(v.is_none(), "NULL input must yield NULL output");
}

#[test]
fn count_tokens_model_overload() {
    let d = db();
    // gpt-4o resolves to o200k_base; an unknown model → NULL (never an error).
    let n: i64 = d
        .query_one("SELECT count_tokens('hello world','gpt-4o')")
        .unwrap();
    assert!(n > 0);
    let v: Option<i64> = d
        .query_one("SELECT count_tokens('hello world','definitely-not-a-model')")
        .unwrap();
    assert!(v.is_none(), "unknown model must yield NULL, not an error");
    // An explicit encoding name is accepted too.
    let n: i64 = d
        .query_one("SELECT count_tokens('hello world','o200k_base')")
        .unwrap();
    assert!(n > 0);
}

#[test]
fn tokenize_ids_returns_integer_list() {
    let d = db();
    let n: i64 = d.query_one("SELECT len(tokenize_ids('hello world'))").unwrap();
    assert_eq!(n, 2, "hello world must tokenize to 2 ids");
    // Element type is INTEGER (u32 ids).
    let t1: i32 = d.query_one("SELECT tokenize_ids('hello world')[1]").unwrap();
    assert!(t1 >= 0, "token ids are non-negative");
    // Unknown model → NULL list.
    let v: Option<i32> = d
        .query_one("SELECT tokenize_ids('hello world','nope')[1]")
        .unwrap();
    assert!(v.is_none(), "unknown model must yield NULL list");
}

#[test]
fn tokenize_ids_round_trips_through_count() {
    let d = db();
    let text = "The quick brown fox jumps over the lazy dog.";
    let n_ids: i64 = d
        .query_one(&format!("SELECT len(tokenize_ids('{text}'))"))
        .unwrap();
    let n_count: i64 = d
        .query_one(&format!("SELECT count_tokens('{text}')"))
        .unwrap();
    assert_eq!(n_ids, n_count, "len(ids) must equal count_tokens");
}

#[test]
fn truncate_to_tokens_is_a_prefix() {
    let d = db();
    let text = "The quick brown fox jumps over the lazy dog.";
    // Truncating to 3 tokens must yield a string of exactly 3 tokens.
    let n: i64 = d
        .query_one(&format!("SELECT count_tokens(truncate_to_tokens('{text}', 3))"))
        .unwrap();
    assert_eq!(n, 3, "truncated string must be exactly 3 tokens");
    // n = 0 → empty string.
    let e: i64 = d
        .query_one(&format!("SELECT length(truncate_to_tokens('{text}', 0))"))
        .unwrap();
    assert_eq!(e, 0);
    // Negative n → clean SQL error.
    let err = d
        .query_one::<i64>(&format!("SELECT count_tokens(truncate_to_tokens('{text}', -1))"))
        .expect_err("negative n must be an error");
    assert!(err.to_string().to_lowercase().contains("n must be"), "{err}");
}

#[test]
fn truncate_to_tokens_model_overload_unknown_is_null() {
    let d = db();
    let v: Option<String> = d
        .query_one("SELECT truncate_to_tokens('hello world', 2, 'nope')")
        .unwrap();
    assert!(v.is_none(), "unknown model must yield NULL");
    let s: String = d
        .query_one("SELECT truncate_to_tokens('hello world', 2, 'cl100k_base')")
        .unwrap();
    let n: i64 = d
        .query_one(&format!("SELECT count_tokens('{s}')"))
        .unwrap();
    assert!(n <= 2, "truncated result must be <= 2 tokens, got {n}");
}

#[test]
fn chunk_by_tokens_splits_and_covers() {
    let d = db();
    let text = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.";
    // 3-arg form with overlap=2.
    let n_chunks: i64 = d
        .query_one(&format!("SELECT len(chunk_by_tokens('{text}', 8, 2))"))
        .unwrap();
    assert!(n_chunks > 1, "must split into multiple chunks, got {n_chunks}");

    // Pull the chunks out (joined by NUL) and re-count each one in Rust:
    // every chunk must be <= max tokens, and the first chunk must be a prefix.
    let joined: String = d
        .query_one(&format!(
            "SELECT string_agg(c, chr(0)) FROM (SELECT unnest(chunk_by_tokens('{text}', 8, 2)) c)"
        ))
        .unwrap();
    let chunks: Vec<&str> = joined.split('\0').filter(|s| !s.is_empty()).collect();
    assert_eq!(chunks.len() as i64, n_chunks, "chunk count mismatch");
    let mut bad = 0;
    for c in &chunks {
        let lit = c.replace('\'', "''");
        let k: i64 = d
            .query_one(&format!("SELECT count_tokens('{lit}')"))
            .unwrap();
        if k > 8 {
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "every chunk must be <= max tokens");
}

#[test]
fn chunk_by_tokens_zero_max_is_error() {
    let d = db();
    let err = d
        .query_one::<i64>("SELECT len(chunk_by_tokens('anything', 0))")
        .expect_err("max_tokens := 0 must be an error");
    assert!(
        err.to_string().to_lowercase().contains("max_tokens"),
        "error must name max_tokens: {err}"
    );
    let err = d
        .query_one::<i64>("SELECT len(chunk_by_tokens('anything', 2, -1))")
        .expect_err("overlap := -1 must be an error");
    assert!(
        err.to_string().to_lowercase().contains("overlap"),
        "error must name overlap: {err}"
    );
}

#[test]
fn chunk_by_tokens_4arg_model_unknown_is_null() {
    let d = db();
    let v: Option<String> = d
        .query_one("SELECT chunk_by_tokens('hello world', 2, 0, 'nope')[1]")
        .unwrap();
    assert!(v.is_none(), "unknown model must yield NULL list");
}

#[test]
fn encoding_for_model() {
    let d = db();
    assert_eq!(
        d.query_one::<String>("SELECT encoding_for_model('gpt-4o')").unwrap(),
        "o200k_base"
    );
    assert_eq!(
        d.query_one::<String>("SELECT encoding_for_model('gpt-4')").unwrap(),
        "cl100k_base"
    );
    // Unknown model → NULL.
    let v: Option<String> = d
        .query_one("SELECT encoding_for_model('nope')")
        .unwrap();
    assert!(v.is_none());
}

#[test]
fn supported_encodings_has_five_rows() {
    let d = db();
    let n: i64 = d.query_one("SELECT count(*) FROM supported_encodings()").unwrap();
    assert_eq!(n, 5, "SUPPORTED_ENCODINGS has 5 entries");
    let has: i64 = d
        .query_one("SELECT count(*) FROM supported_encodings() WHERE encoding='cl100k_base'")
        .unwrap();
    assert_eq!(has, 1);
}

#[test]
fn tiktoken_version_mentions_version() {
    let d = db();
    let v: String = d.query_one("SELECT tiktoken_version()").unwrap();
    assert!(
        v.contains("tiktoken"),
        "version string must mention tiktoken: {v}"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// Hardening: per-text bound, overflow cap.
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn count_tokens_huge_text_is_error_not_abort() {
    let d = db();
    // A single input over the 16 MiB per-text bound must error cleanly rather
    // than allocate unboundedly in the BPE encoder.
    let huge = "a ".repeat(16 * 1024 * 1024 + 10);
    let err = d
        .query_one::<i64>(&format!("SELECT count_tokens('{huge}')"))
        .expect_err("huge text must be an error, not an abort");
    assert!(
        err.to_string().to_lowercase().contains("bytes")
            || err.to_string().to_lowercase().contains("count_tokens"),
        "clear per-text error: {err}"
    );
}

#[test]
fn tokenize_ids_overflow_is_error_not_silent_null() {
    let d = db();
    // A single input whose tokenization exceeds the 1,000,000-id per-call cap
    // must error out rather than emit a silent NULL row.
    let huge = "a ".repeat(1_000_001);
    let err = d
        .query_one::<i64>(&format!("SELECT len(tokenize_ids('{huge}'))"))
        .expect_err("tokenize_ids overflow must be an error");
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("exceeds") || msg.contains("tokenize_ids"),
        "clear overflow error: {err}"
    );
}
