// DuckDB loadable extension: exact LLM token counting, tokenization, and
// token-aware text chunking, powered by tiktoken-rs.
//
// This file is a thin quack-rs binding layer over `tiktoken.rs` (a pure Rust
// tokenization engine with no DuckDB dependency). The engine was ported from
// Query-farm's `vgi-tiktoken` VGI worker (MIT); only the Arrow IPC transport
// layer was removed and replaced with direct C-API vector I/O — no VGI, no
// Arrow IPC, no JSON shims.
//
// Function surface:
//
//   count_tokens(text[, model])            → BIGINT        (NULL if model unknown)
//   tokenize_ids(text[, model])            → INTEGER[]     (NULL if model unknown)
//   truncate_to_tokens(text, n[, model])   → VARCHAR       (NULL if model unknown)
//   chunk_by_tokens(text, max_tokens[, overlap[, model]]) → VARCHAR[]
//   encoding_for_model(model)              → VARCHAR       (NULL if unknown)
//   supported_encodings()                  → table: encoding VARCHAR
//   tiktoken_version()                     → VARCHAR
//
// Semantics (inherited from vgi-tiktoken):
//   * `model` NULL or empty string → default encoding cl100k_base (GPT-4 /
//     GPT-3.5 family). An *unknown* model is a documented, recoverable
//     condition → the row's result is SQL NULL, never an error, so dirty data
//     does not abort a query.
//   * A `model` that is actually an encoding name ("o200k_base") is accepted.
//   * `max_tokens <= 0` in chunk_by_tokens and `n < 0` in truncate_to_tokens
//     are semantic errors (clean SQL errors, never silent misbehavior).

use libduckdb_sys::duckdb_data_chunk_get_size;
use quack_rs::connection::{Connection, Registrar};
use quack_rs::error::ExtensionError;
use quack_rs::scalar::{
    ScalarFunctionBuilder, ScalarFunctionInfo, ScalarFunctionSetBuilder, ScalarOverloadBuilder,
};
use quack_rs::table::{BindInfo, FfiInitData, InitInfo, TableFunctionBuilder};
use quack_rs::types::{LogicalType, TypeId};
use quack_rs::vector::{ListBuilder, VectorReader, VectorWriter};

mod tiktoken;

use tiktoken::{
    chunk, count, encoding_name_for_model, resolve, truncate, tokenize, Encoding,
    SUPPORTED_ENCODINGS,
};

// Per-call output caps. ListBuilder's child element limit: a row that would
// exceed it is written as NULL, and the callback turns that into a clear SQL
// error (never a silent NULL row).
const MAX_TOKEN_IDS_PER_CALL: usize = 1_000_000; // token ids across all rows in one batch
const MAX_CHUNKS_PER_CALL: usize = 100_000; // chunk count across all rows in one batch

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Resolve a per-row model/encoding argument to an [`Option<Encoding>`]:
/// `None` means "use the default" (NULL or empty input), while `Some(Ok(e))`
/// is a usable encoding and `Some(Err(msg))` is an unknown model that the
/// caller turns into a NULL result.
enum ModelArg {
    /// NULL / empty → default encoding.
    Default,
    /// A known encoding or model name.
    Known(Encoding),
    /// Unknown model → NULL output for this row.
    Unknown(String),
}

fn model_arg(raw: Option<&str>) -> ModelArg {
    match raw {
        None => ModelArg::Default,
        Some(s) if s.trim().is_empty() => ModelArg::Default,
        Some(s) => match resolve(s) {
            Some(e) => ModelArg::Known(e),
            None => ModelArg::Unknown(s.trim().to_string()),
        },
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Scalar: count_tokens(VARCHAR) / count_tokens(VARCHAR, VARCHAR) → BIGINT
// ─────────────────────────────────────────────────────────────────────────────

quack_rs::scalar_callback!(count_tokens_1_fn, |info, input, output| {
    unsafe {
        let text_reader = VectorReader::new(input, 0);
        let row_count = text_reader.row_count();
        let mut writer = VectorWriter::new(output);
        for row in 0..row_count {
            if !text_reader.is_valid(row) {
                writer.set_null(row);
                continue;
            }
            let text = text_reader.read_str(row);
            match count(text, Encoding::default_encoding()) {
                Ok(n) => writer.write_i64(row, n as i64),
                Err(e) => {
                    ScalarFunctionInfo::new(info).set_error(&format!("count_tokens: {e}"));
                    return;
                }
            }
        }
    }
});

quack_rs::scalar_callback!(count_tokens_2_fn, |info, input, output| {
    unsafe {
        let text_reader = VectorReader::new(input, 0);
        let model_reader = VectorReader::new(input, 1);
        let row_count = text_reader.row_count();
        let mut writer = VectorWriter::new(output);
        for row in 0..row_count {
            if !text_reader.is_valid(row) {
                writer.set_null(row);
                continue;
            }
            let m = model_arg(model_reader.is_valid(row).then(|| model_reader.read_str(row)));
            let ModelArg::Unknown(_) = m else {
                let enc = match m {
                    ModelArg::Default => Encoding::default_encoding(),
                    ModelArg::Known(e) => e,
                    ModelArg::Unknown(_) => unreachable!(),
                };
                let text = text_reader.read_str(row);
                match count(text, enc) {
                    Ok(n) => writer.write_i64(row, n as i64),
                    Err(e) => {
                        ScalarFunctionInfo::new(info)
                            .set_error(&format!("count_tokens: {e}"));
                        return;
                    }
                }
                continue;
            };
            // Unknown model → NULL (documented behavior, never an error).
            writer.set_null(row);
        }
    }
});

// ─────────────────────────────────────────────────────────────────────────────
// Scalar: tokenize_ids(VARCHAR) / tokenize_ids(VARCHAR, VARCHAR) → INTEGER[]
// ─────────────────────────────────────────────────────────────────────────────

quack_rs::scalar_callback!(tokenize_ids_1_fn, |info, input, output| {
    unsafe {
        let reader = VectorReader::new(input, 0);
        let row_count = reader.row_count();
        let fn_info = ScalarFunctionInfo::new(info);
        let mut builder = ListBuilder::new(output).with_element_limit(MAX_TOKEN_IDS_PER_CALL);
        for row in 0..row_count {
            if !reader.is_valid(row) {
                builder.push_row(row, 0, |_, _| {});
                VectorWriter::from_vector(output).set_null(row);
                continue;
            }
            let text = reader.read_str(row);
            match tokenize(text, Encoding::default_encoding()) {
                Ok(toks) => {
                    let n = toks.len();
                    builder.push_row(row, n, |w, base| {
                        for (i, t) in toks.iter().enumerate() {
                            w.write_u32(base + i, *t);
                        }
                    });
                }
                Err(e) => {
                    fn_info.set_error(&format!("tokenize_ids: {e}"));
                    return;
                }
            }
        }
        if builder.overflowed() {
            fn_info.set_error(&format!(
                "tokenize_ids: total output exceeds {n} token ids per call — process smaller batches",
                n = MAX_TOKEN_IDS_PER_CALL
            ));
        }
        builder.finish();
    }
});

quack_rs::scalar_callback!(tokenize_ids_2_fn, |info, input, output| {
    unsafe {
        let text_reader = VectorReader::new(input, 0);
        let model_reader = VectorReader::new(input, 1);
        let row_count = text_reader.row_count();
        let fn_info = ScalarFunctionInfo::new(info);
        let mut builder = ListBuilder::new(output).with_element_limit(MAX_TOKEN_IDS_PER_CALL);
        for row in 0..row_count {
            if !text_reader.is_valid(row) {
                builder.push_row(row, 0, |_, _| {});
                VectorWriter::from_vector(output).set_null(row);
                continue;
            }
            let raw_model = model_reader.is_valid(row).then(|| model_reader.read_str(row));
            let m = model_arg(raw_model);
            // Unknown model → NULL list for this row.
            if let ModelArg::Unknown(_) = m {
                builder.push_row(row, 0, |_, _| {});
                VectorWriter::from_vector(output).set_null(row);
                continue;
            }
            let text = text_reader.read_str(row);
            let enc = match m {
                ModelArg::Default => Encoding::default_encoding(),
                ModelArg::Known(e) => e,
                ModelArg::Unknown(_) => unreachable!(),
            };
            match tokenize(text, enc) {
                Ok(toks) => {
                    let n = toks.len();
                    builder.push_row(row, n, |w, base| {
                        for (i, t) in toks.iter().enumerate() {
                            w.write_u32(base + i, *t);
                        }
                    });
                }
                Err(e) => {
                    fn_info.set_error(&format!("tokenize_ids: {e}"));
                    return;
                }
            }
        }
        if builder.overflowed() {
            fn_info.set_error(&format!(
                "tokenize_ids: total output exceeds {n} token ids per call — process smaller batches",
                n = MAX_TOKEN_IDS_PER_CALL
            ));
        }
        builder.finish();
    }
});

// ─────────────────────────────────────────────────────────────────────────────
// Scalar: truncate_to_tokens(VARCHAR, BIGINT[, VARCHAR]) → VARCHAR
// ─────────────────────────────────────────────────────────────────────────────

quack_rs::scalar_callback!(truncate_2_fn, |info, input, output| {
    unsafe {
        let text_reader = VectorReader::new(input, 0);
        let n_reader = VectorReader::new(input, 1);
        let row_count = text_reader.row_count();
        let mut writer = VectorWriter::new(output);
        let fn_info = ScalarFunctionInfo::new(info);
        for row in 0..row_count {
            if !text_reader.is_valid(row) || !n_reader.is_valid(row) {
                writer.set_null(row);
                continue;
            }
            let n = n_reader.read_i64(row);
            if n < 0 {
                fn_info.set_error(&format!(
                    "truncate_to_tokens: n must be >= 0 (got {n})"
                ));
                return;
            }
            let text = text_reader.read_str(row);
            match truncate(text, n as usize, Encoding::default_encoding()) {
                Ok(s) => writer.write_varchar(row, &s),
                Err(e) => {
                    fn_info.set_error(&format!("truncate_to_tokens: {e}"));
                    return;
                }
            }
        }
    }
});

quack_rs::scalar_callback!(truncate_3_fn, |info, input, output| {
    unsafe {
        let text_reader = VectorReader::new(input, 0);
        let n_reader = VectorReader::new(input, 1);
        let model_reader = VectorReader::new(input, 2);
        let row_count = text_reader.row_count();
        let mut writer = VectorWriter::new(output);
        let fn_info = ScalarFunctionInfo::new(info);
        for row in 0..row_count {
            if !text_reader.is_valid(row) || !n_reader.is_valid(row) {
                writer.set_null(row);
                continue;
            }
            let n = n_reader.read_i64(row);
            if n < 0 {
                fn_info.set_error(&format!(
                    "truncate_to_tokens: n must be >= 0 (got {n})"
                ));
                return;
            }
            let raw_model = model_reader.is_valid(row).then(|| model_reader.read_str(row));
            let m = model_arg(raw_model);
            let ModelArg::Unknown(_) = m else {
                let text = text_reader.read_str(row);
                let enc = match m {
                    ModelArg::Default => Encoding::default_encoding(),
                    ModelArg::Known(e) => e,
                    ModelArg::Unknown(_) => unreachable!(),
                };
                match truncate(text, n as usize, enc) {
                    Ok(s) => writer.write_varchar(row, &s),
                    Err(e) => {
                        fn_info.set_error(&format!("truncate_to_tokens: {e}"));
                        return;
                    }
                }
                continue;
            };
            writer.set_null(row);
        }
    }
});

// ─────────────────────────────────────────────────────────────────────────────
// Scalar: chunk_by_tokens(VARCHAR, BIGINT[, BIGINT[, VARCHAR]]) → VARCHAR[]
// ─────────────────────────────────────────────────────────────────────────────

quack_rs::scalar_callback!(chunk_2_fn, |info, input, output| {
    unsafe { chunk_inner(info, input, output, false, None) }
});

quack_rs::scalar_callback!(chunk_3_fn, |info, input, output| {
    unsafe { chunk_inner(info, input, output, true, None) }
});

quack_rs::scalar_callback!(chunk_4_fn, |info, input, output| {
    unsafe {
        let model = VectorReader::new(input, 3);
        chunk_inner(info, input, output, true, Some(model))
    }
});

/// Shared implementation for the chunk_by_tokens overloads. `has_overlap` says
/// whether column 2 is the overlap argument; `model` is the optional fourth
/// column reader.
fn chunk_inner(
    info: libduckdb_sys::duckdb_function_info,
    input: libduckdb_sys::duckdb_data_chunk,
    output: libduckdb_sys::duckdb_vector,
    has_overlap: bool,
    model: Option<VectorReader>,
) {
    unsafe {
        let text_reader = VectorReader::new(input, 0);
        let max_reader = VectorReader::new(input, 1);
        let overlap_reader = has_overlap.then(|| VectorReader::new(input, 2));
        let row_count = text_reader.row_count();
        let fn_info = ScalarFunctionInfo::new(info);
        let mut builder = ListBuilder::new(output).with_element_limit(MAX_CHUNKS_PER_CALL);
        for row in 0..row_count {
            if !text_reader.is_valid(row) || !max_reader.is_valid(row) {
                builder.push_row(row, 0, |_, _| {});
                VectorWriter::from_vector(output).set_null(row);
                continue;
            }
            let max_tokens = max_reader.read_i64(row);
            if max_tokens <= 0 {
                fn_info.set_error(&format!(
                    "chunk_by_tokens: max_tokens must be >= 1 (got {max_tokens})"
                ));
                return;
            }
            let overlap = match &overlap_reader {
                Some(r) if r.is_valid(row) => {
                    let o = r.read_i64(row);
                    if o < 0 {
                        fn_info.set_error(&format!(
                            "chunk_by_tokens: overlap must be >= 0 (got {o})"
                        ));
                        return;
                    }
                    o as usize
                }
                _ => 0,
            };
            let enc = match &model {
                Some(mr) if mr.is_valid(row) => match model_arg(Some(mr.read_str(row))) {
                    ModelArg::Default => Encoding::default_encoding(),
                    ModelArg::Known(e) => e,
                    // Unknown model → NULL list for this row.
                    ModelArg::Unknown(_) => {
                        builder.push_row(row, 0, |_, _| {});
                        VectorWriter::from_vector(output).set_null(row);
                        continue;
                    }
                },
                _ => Encoding::default_encoding(),
            };
            let text = text_reader.read_str(row);
            match chunk(text, max_tokens as usize, overlap, enc) {
                Ok(chunks) => {
                    let n = chunks.len();
                    builder.push_row(row, n, |w, base| {
                        for (i, c) in chunks.iter().enumerate() {
                            w.write_varchar(base + i, c);
                        }
                    });
                }
                Err(e) => {
                    fn_info.set_error(&format!("chunk_by_tokens: {e}"));
                    return;
                }
            }
        }
        if builder.overflowed() {
            fn_info.set_error(&format!(
                "chunk_by_tokens: total output exceeds {n} chunks per call — use a larger max_tokens",
                n = MAX_CHUNKS_PER_CALL
            ));
        }
        builder.finish();
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Scalar: encoding_for_model(VARCHAR) → VARCHAR (NULL if unknown)
// ─────────────────────────────────────────────────────────────────────────────

quack_rs::scalar_callback!(encoding_for_model_fn, |_info, input, output| {
    unsafe {
        let reader = VectorReader::new(input, 0);
        let row_count = reader.row_count();
        let mut writer = VectorWriter::new(output);
        for row in 0..row_count {
            if !reader.is_valid(row) {
                writer.set_null(row);
                continue;
            }
            let model = reader.read_str(row);
            match encoding_name_for_model(model) {
                Some(name) => writer.write_varchar(row, name),
                None => writer.set_null(row), // unknown model → NULL
            }
        }
    }
});

// ─────────────────────────────────────────────────────────────────────────────
// Scalar: tiktoken_version() → VARCHAR (zero-arg)
// ─────────────────────────────────────────────────────────────────────────────

quack_rs::scalar_callback!(tiktoken_version_fn, |_info, input, output| {
    unsafe {
        let row_count = duckdb_data_chunk_get_size(input) as usize;
        let mut writer = VectorWriter::new(output);
        let version = format!(
            "duckdb-tiktoken v{} (tiktoken-rs 0.12.1, encodings bundled)",
            env!("CARGO_PKG_VERSION")
        );
        for row in 0..row_count {
            writer.write_varchar(row, &version);
        }
    }
});

// ─────────────────────────────────────────────────────────────────────────────
// Table function: supported_encodings() → encoding VARCHAR
// ─────────────────────────────────────────────────────────────────────────────

struct EncState {
    next: usize,
}

quack_rs::table_bind_callback!(encs_bind, |info| {
    unsafe {
        let bind_info = BindInfo::new(info);
        bind_info
            .add_result_column("encoding", TypeId::Varchar)
            .set_cardinality(SUPPORTED_ENCODINGS.len() as u64, true);
    }
});

quack_rs::table_init_callback!(encs_init, |info| {
    unsafe {
        InitInfo::new(info).set_max_threads(1);
        FfiInitData::<EncState>::set(info, EncState { next: 0 });
    }
});

quack_rs::table_scan_callback!(encs_scan, |info, output| {
    unsafe {
        let chunk = quack_rs::data_chunk::DataChunk::from_raw(output);
        let Some(state) = FfiInitData::<EncState>::get_mut(info) else {
            chunk.set_size(0);
            return;
        };
        let encs = SUPPORTED_ENCODINGS;
        if state.next >= encs.len() {
            chunk.set_size(0);
            return;
        }
        let batch = (encs.len() - state.next).min(libduckdb_sys::duckdb_vector_size() as usize);
        let mut writer = chunk.writer(0);
        for i in 0..batch {
            writer.write_varchar(i, encs[state.next + i]);
        }
        state.next += batch;
        chunk.set_size(batch)
    }
});

// ─────────────────────────────────────────────────────────────────────────────
// Registration + entry point
// ─────────────────────────────────────────────────────────────────────────────

unsafe fn register_all(con: &Connection) -> Result<(), ExtensionError> {
    // count_tokens(text) / count_tokens(text, model)
    con.register_scalar_set(
        ScalarFunctionSetBuilder::new("count_tokens")
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .returns(TypeId::BigInt)
                    .function(count_tokens_1_fn),
            )
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::Varchar)
                    .returns(TypeId::BigInt)
                    .function(count_tokens_2_fn),
            ),
    )?;

    // tokenize_ids(text) / tokenize_ids(text, model)
    con.register_scalar_set(
        ScalarFunctionSetBuilder::new("tokenize_ids")
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .returns_logical(LogicalType::list(TypeId::Integer))
                    .function(tokenize_ids_1_fn),
            )
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::Varchar)
                    .returns_logical(LogicalType::list(TypeId::Integer))
                    .function(tokenize_ids_2_fn),
            ),
    )?;

    // truncate_to_tokens(text, n) / (text, n, model)
    con.register_scalar_set(
        ScalarFunctionSetBuilder::new("truncate_to_tokens")
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::BigInt)
                    .returns(TypeId::Varchar)
                    .function(truncate_2_fn),
            )
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::BigInt)
                    .param(TypeId::Varchar)
                    .returns(TypeId::Varchar)
                    .function(truncate_3_fn),
            ),
    )?;

    // chunk_by_tokens(text, max_tokens) / (text, max_tokens, overlap) /
    // (text, max_tokens, overlap, model)
    con.register_scalar_set(
        ScalarFunctionSetBuilder::new("chunk_by_tokens")
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::BigInt)
                    .returns_logical(LogicalType::list(TypeId::Varchar))
                    .function(chunk_2_fn),
            )
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::BigInt)
                    .param(TypeId::BigInt)
                    .returns_logical(LogicalType::list(TypeId::Varchar))
                    .function(chunk_3_fn),
            )
            .overload(
                ScalarOverloadBuilder::new()
                    .param(TypeId::Varchar)
                    .param(TypeId::BigInt)
                    .param(TypeId::BigInt)
                    .param(TypeId::Varchar)
                    .returns_logical(LogicalType::list(TypeId::Varchar))
                    .function(chunk_4_fn),
            ),
    )?;

    // encoding_for_model(model)
    con.register_scalar(
        ScalarFunctionBuilder::new("encoding_for_model")
            .param(TypeId::Varchar)
            .returns(TypeId::Varchar)
            .function(encoding_for_model_fn),
    )?;

    // tiktoken_version()
    con.register_scalar(
        ScalarFunctionBuilder::new("tiktoken_version")
            .returns(TypeId::Varchar)
            .function(tiktoken_version_fn),
    )?;

    // supported_encodings()
    con.register_table(
        TableFunctionBuilder::new("supported_encodings")
            .bind(encs_bind)
            .init(encs_init)
            .scan(encs_scan),
    )?;

    Ok(())
}

quack_rs::entry_point_v2!(tiktoken_init_c_api, |con| register_all(con));
