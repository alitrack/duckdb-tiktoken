# duckdb-tiktoken

A native Rust [DuckDB](https://duckdb.org) loadable extension that adds **exact
LLM token counting**, **tokenization**, and **token-aware RAG chunking** —
powered by [tiktoken-rs](https://crates.io/crates/tiktoken-rs), which bundles
the OpenAI BPE encodings in the binary (no network download at runtime).
Written against the C Extension API (ABI v1.2.0) through
[quack-rs](https://github.com/tomtom215/quack-rs). No VGI, no Arrow IPC, no
JSON shims: scalar functions read real input vectors and return real columns.

The tokenization core is ported from Query-farm's
[`vgi-tiktoken`](https://github.com/Query-farm/vgi-tiktoken) VGI worker
(MIT, © Query Farm LLC); only the Arrow IPC transport layer was removed and
replaced with direct C-API vector I/O.

## Function surface

| Function | Description |
|---|---|
| `count_tokens(text)` | Count BPE tokens (default encoding `cl100k_base`) → `BIGINT` |
| `count_tokens(text, model)` | Count tokens under `model`'s encoding → `BIGINT` (NULL if model unknown) |
| `tokenize_ids(text)` / `(text, model)` | Tokenize to BPE token ids → `INTEGER[]` (NULL if model unknown) |
| `truncate_to_tokens(text, n)` / `(text, n, model)` | Keep the first `n` tokens, decoded → `VARCHAR` |
| `chunk_by_tokens(text, max_tokens)` / `(..., overlap)` / `(..., overlap, model)` | Split into RAG chunks of ≤ `max_tokens` tokens with `overlap` shared → `VARCHAR[]` |
| `encoding_for_model(model)` | Map a model name to its encoding name → `VARCHAR` (NULL if unknown) |
| `supported_encodings()` | The 5 bundled BPE encodings → table `encoding VARCHAR` |
| `tiktoken_version()` | Version string |

## Model / encoding resolution

- A `model` argument that is **NULL or empty** → default encoding
  `cl100k_base` (GPT-4 / GPT-3.5 family).
- A `model` that is a **known model name** (`gpt-4o`, `gpt-4`, `gpt-3.5-turbo`,
  `text-davinci-003`, …) → its encoding.
- A `model` that is a **canonical encoding name** (`o200k_base`, …) → that
  encoding directly.
- An **unknown model** is a documented, recoverable condition → the row's
  result is SQL **NULL**, never an error, so dirty data does not abort a query.
- `truncate_to_tokens` with `n < 0` and `chunk_by_tokens` with
  `max_tokens <= 0` / `overlap < 0` are **semantic errors** (clean SQL errors,
  never silent misbehavior).

### Accuracy

Counts are **exact** for the OpenAI BPE families (GPT-4/4o/4.1, o-series,
GPT-3.5, legacy davinci/codex). For other model families (Anthropic Claude,
Meta Llama, Mistral, Google Gemini, …) tiktoken is a *close proxy* but not
exact — those vendors use different tokenizers, so treat the result as an
estimate.

## Example

```sql
LOAD 'tiktoken.duckdb_extension';        -- add -unsigned to the duckdb CLI

SELECT count_tokens('hello world');                    -- 2  (cl100k_base)
SELECT count_tokens('hello world', 'gpt-4o');          -- o200k_base count
SELECT count_tokens('hello world', 'not-a-model');     -- NULL (never an error)

SELECT len(tokenize_ids('hello world'));               -- 2
SELECT tokenize_ids('hello world')[1];                 -- first token id

SELECT truncate_to_tokens('The quick brown fox jumps over the lazy dog.', 3);
SELECT len(chunk_by_tokens('The quick brown fox jumps over the lazy dog. Pack my box.', 8, 2));
SELECT * FROM supported_encodings();
SELECT tiktoken_version();
```

## Hard limits (by design — they become clean SQL errors, never crashes or silent data loss)

| Limit | Value | Rationale |
|---|---|---|
| Per-text length | 16 MiB | one row cannot blow up the BPE encoder; rejected at the binding with a clear error |
| `tokenize_ids` output per call | 1,000,000 token ids | above the cap the `ListBuilder` would over-reserve; overflow is reported as an error, never a silent NULL row |
| `chunk_by_tokens` output per call | 100,000 chunks | same overflow policy |
| `truncate_to_tokens` `n` | `>= 0` | negative is a semantic error |
| `chunk_by_tokens` `max_tokens` | `>= 1` | zero-size windows are meaningless |
| `chunk_by_tokens` `overlap` | `>= 0`, clamped to `max_tokens - 1` | the window always advances, so the function terminates |

## Known limitations

- This is a **pure-scalar** extension: every function operates on its
  arguments, so it needs no session connection and has none of the
  temporary-table / uncommitted-transaction visibility caveats that affect
  table-scanning extensions.
- Token counts are exact only for the OpenAI BPE families (see Accuracy).
- The in-repo CI/release workflows build for `linux_amd64`, `osx_arm64`,
  `osx_amd64`, and `windows_amd64` (one native build per platform runner).
  Artifacts are **unsigned** (load with `duckdb -unsigned`); code-signing and
  community-registry publication are not set up yet.

## Building

The build delegates to [extension-ci-tools](https://github.com/duckdb/extension-ci-tools)
(vendored as the `extension-ci-tools` submodule), the same pipeline the other
DuckDB extensions use:

```sh
git submodule update --init --recursive   # first time only
make                # == make configure && make release
make test           # cargo unit tests + SQL-level e2e (LOADs the stamped extension)
```

The e2e suite (`tests/integration.rs`) compiles a bundled in-memory DuckDB and
`LOAD`s the stamped `target/release/tiktoken.duckdb_extension`, exercising the
full function surface.
