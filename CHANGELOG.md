# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-26

First release whose catalogue claims match what the pinned tree ships.

Everything in this release was already on `main` but had never been published
as a version: the six opt-in hardening knobs, metadata filter operators, hybrid
dense+sparse RRF search, display levels, the `decay_scan`/`semantic_dedup`
scripts, the compression-checkpoint hook, and the dependency-declaration fix
that stopped ~15,300 spurious "Python dependencies that are not installed"
warnings in ten days. `0.2.0` was the last tagged version; the catalogue entry
has been pinned to a later commit since, so this release makes the declared
version, the tag and the pin one fact instead of three.

`1.0.0` rather than `0.3.0` because the provider surface is now stable: the
MemoryProvider contract, the seven tool names and the `qdrant.json` config keys
are what a user integrates against, and none of them change here.

### Fixed

- **An existing collection never gained a payload index added by a later
  release.** The indexes (`session_id`, `source`, `archived`) were created
  inside `initialize()`'s "collection does not exist" branch, so a store built
  by an earlier version kept the index set it was born with. Measured on the
  live 495k-point `hermes_memories`: only `source` and `session_id` were
  indexed, while every recall also filters on `archived` and — since the
  compression checkpoint landed — on `kind`. An unindexed clause is a full
  payload scan per recall and **nothing errors**, which is why it went
  unnoticed. `_ensure_payload_indexes()` now sweeps the full list on every
  `initialize()` (Qdrant's `create_payload_index` is a no-op for an existing
  index, so re-running is free), the list is one module-level tuple so a new
  filter clause cannot be added without its index, and two tests pin it — one
  driving `initialize()` against a pre-existing collection, one asserting the
  index list covers every field `_recall_filter()` emits. Both mutations
  verified to fail the suite (drop `kind` from the list; move the sweep back
  inside the create-only branch).
- **Docs pointed readers at a superseded hybrid figure.** README's "Measured
  gain" link went to `docs/HYBRID.md`, whose older n=1,000 harness publishes
  +0.022–0.026 recall@10; `docs/ABLATION.md` measures +8.2 (0.686 -> 0.768,
  n=500) and calls it the number to publish. README now points to ABLATION as
  canonical, and HYBRID keeps the older table as labelled provenance.
- **`sync_turn` stored an ISO-8601 `timestamp` while the historical backfill
  stored epoch floats.** Measured over 300 live points: 268 float, 28 missing,
  4 ISO — and the 4 were exactly this path's writes. Qdrant range filters
  accept numbers only, so every time-based query (temporal windows, decay
  scoring) silently excluded them. `sync_turn` now writes a numeric epoch under
  `timestamp`, keeps the readable form under `timestamp_iso`, and also writes
  the `kind` field it previously omitted. Points written before this change are
  read correctly (both formats are parsed) but are not rewritten.

### Added

- **Six opt-in hardening knobs, all default `off`** so a default install
  behaves exactly as before. Each is one key in `qdrant.json`; `hermes memory
  status` reports each as `on`/`off` under `hardening`.
  - **`gate`** — skip recall and storage for trivial messages (acknowledgements,
    greetings, emoji-only). Saves an embedding and keeps the recall prompt free
    of noise. Never skips a question, and word-boundary matched so `ok` cannot
    fire inside `token`.
  - **`temporal`** — parse a time expression out of the query ("last week",
    "in 2023") and restrict recall to that window, spreading results across it
    so a yearly question does not return six memories from one week. Points
    with no timestamp are kept, and a window that matches nothing falls back to
    the unfiltered order.
  - **`rerank`** / **`rerank_model`** — rerank fused candidates with a small
    ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2` by default). Downloads
    its model on first use; every failure path degrades to the fused order.
  - **`entities`** — heuristic, no-LLM re-rank by shared capitalised names and
    code identifiers. A re-rank only: it never filters a candidate out.
  - **`cascade`** — run recall through an ordered degradation (hybrid/dense ->
    lexical) so a degraded recall is reported with its level and reason instead
    of silently returning fewer results.
  - **`ledger`** — a local SQLite ledger of per-point history and usage
    (retrieval counts, Laplace-smoothed trust score) under the profile state
    dir, never inside the plugin member dir.
- **Metadata filter operators on `qdrant_search`** — a `filters` argument
  supporting exact match, `eq/ne/in/nin/gt/gte/lt/lte/contains/icontains`,
  `"*"` (key exists) and the logical `AND`/`OR`/`NOT`. The session scope is
  always ANDed on top, so a filter can narrow a search but never widen it.
  `contains`/`icontains` are Qdrant's tokenised full-text match, not substring
  matching — the docstring says so plainly.
- **`scripts/decay_scan.py`** — dry-run-first decay scanner
  (`exp(-ln2 * age / half_life)`), exempting human-authored, pinned and
  important points. `--apply` sets an `archived` payload flag and `--unarchive`
  reverses it; nothing is ever deleted. Recall excludes archived points.
- **`scripts/semantic_dedup.py`** — dry-run-first near-duplicate merge (cosine
  >= 0.92). Refuses an unbounded scan: the clustering is O(n^2) in pure Python.
- **`scripts/longmemeval_eval.py` — opt-in `--answer-accuracy` arm** that,
  alongside recall@k, generates an answer from the retrieved context and judges
  it YES/NO against the gold via an LLM judge, so comparisons with peers who
  publish answer-accuracy (not only recall) are like-for-like. Off by default;
  recall metrics and their numbers are unchanged when not requested. Lives in
  `scripts/` (out of the no-LLM boundary); the judge is an injected `chat_fn`
  and the deterministic core is unit-tested in `tests/test_answer_accuracy.py`
  with stubs (no Qdrant/network). The live judge transport targets the local
  lightproxy (`http://172.17.0.1:8088/v1`); that service is inactive on this
  host, so a full measurement is a VPS run via `default`. No quotable number
  is added here — a pilot (>=40 examples) is required before stating one.

- **`hybrid` — opt-in dense + BM25 sparse retrieval** (default `off`).
  `"hybrid": "on"` in `qdrant.json` declares a `bm25` sparse vector (IDF
  modifier), embeds every new memory both ways, and fuses the two rankings
  with RRF at recall. A fresh collection declares the sparse vector at
  creation; an **existing dense-only collection is migrated in place** —
  the plugin adds the sparse vector itself (Qdrant >= 1.18
  `create_vector_name`) and `scripts/migrate_hybrid.py` backfills the
  existing points (resumable, dense vectors untouched). On a server older
  than 1.18 it stays dense-only with one warning. Any sparse-arm failure
  (embedder missing, model undownloadable) degrades to dense-only with a
  warning — an optional arm can cost the improvement, never the memory and
  never the recall. `hermes memory status` reports `on` / `off` /
  `inactive`. Measured numbers, the collection rule, and a re-runnable
  harness (`scripts/hybrid_eval.py`): `docs/HYBRID.md`.
- **`on_pre_compress` lifecycle hook — snapshots the pre-compression session** as an
  idempotent `ckpt::<session_id>` point stamped `kind: checkpoint` (zero vector, no recalled
  text), so compression no longer silently loses the session tail. It is excluded from
  recall by a `must_not` clause in `_recall_filter` (alongside the existing archived
  exclusion) and is fail-closed: a store failure drops the checkpoint, never the compression.
  Covered by `tests/test_on_pre_compress.py` (8 tests); the existing provider suite still
  passes unchanged (`tests/test_qdrant_provider.py`, 117 passed / 8 skipped, 1 warning).

- **`display.level` — three display levels for the recall indicator**
  (`off` | `summary` | `verbose`, default `off`). Core renders the indicator
  as `{glyph} {provider_label} — recalled N memories`; at `summary` the
  `provider_label` carries three facts — latency, collection, and (from the
  first recall attempt on) the session hit-rate:
  `📖 qdrant · 41ms · hermes_memories · hits 3/5 — recalled 10 memories`.
  They live in
  `provider_label` because core documents it as free text and interpolates it
  verbatim, while `glyph` is a symbol field no peer overrides — the metrics
  must not go there. `verbose` keeps that same label and adds one numeric
  line per operation to `agent.log`: recall (points, ms, score range,
  p50/p95 over the rolling window once two recalls completed, session,
  collection), store (points, ms, payload bytes, collection) and
  md_search (tier, ms, hit count, top file label, and the query you
  searched, echoed back — the only text any verbose line carries).
  Numbers and identifiers otherwise; no recalled message text, no snippets
  (rule c2). The count itself
  stays core's; it is never repeated in the label.
- **Session metrics** — the summary label additionally carries a hit-rate
  `hits N/M` once any recall has been attempted in the process (N results,
  M attempts; a failed attempt counts, a breaker-skipped turn does not;
  omitted until M > 0, never shown at `off`). `hermes memory status` reports
  `recall_attempts`, `recall_hits`, `breaker_failures` and `breaker_open`
  unconditionally, plus `recall_ms_p50`/`recall_ms_p95` over a rolling window
  of completed recalls — percentiles are omitted while the window is empty
  instead of printing a fake zero. All of it is process-lifetime state: a
  fresh process reports honest zeros, not stale numbers.
- The `md_search` tier decision and recall latency are no longer computed and
  discarded: the tier is recorded where it is decided, and the prefetch block
  is timed with `time.monotonic()`. Both surface only at `verbose`, so the
  default stays byte-identical to `0.1.7` for every existing user, catalog
  installs included. Where timing does not exist — first turn, or a failed
  recall — the `· …ms` segment is omitted, never printed as `0`.
- Config is `<HERMES_HOME>/qdrant.json`, same file as `md_docs_roots`, read
  with the same defensive posture: an absent file is the documented default
  and stays silent, while a malformed file, a wrong-typed `display` block or
  a value outside `off|summary|verbose` degrades to `off` with one warning
  line per defect rather than an error per recall. `hermes memory status`
  reports the effective level under `display`.
- `tests/test_display_levels.py` pins the four claims the spec set: the
  default-off indicator byte for byte, the summary label format, config parse
  failure → `off` + one warning, and caplog assertions that the verbose lines
  carry numbers only.

### Fixed

- **The LongMemEval harness parsed search output by line, not by result —
  fixed (v2.0.0-result-boundary).** `_tool_search` returns one header per
  hit (`[0.85] (point_id) text`) but the stored text spans dozens of lines,
  so `recall@5`/`recall@10` were measuring line numbers and the miss
  definition (`> 5`) inherited the defect. The harness now splits on result
  boundaries (the two-decimal score requirement keeps continuation lines
  from false-matching), adds `--collection` / `--hybrid` / `--misses-out`,
  and dumps every miss as JSONL. Correctly parsed: recall@1 0.340,
  recall@5 0.600, recall@10 0.686 — not 0.340/0.340/0.344 as published. The
  published "330 misses" were a parser artefact; the true miss set is 200.
- **The published before/after (dense 24.2% → hybrid 34.0%) was a
  collection-pollution artefact — measured, not asserted.** The dense arm
  ran on a collection still holding ~1,900 stale points from an earlier
  corpus; the hybrid arm ran on a clean one — and the "after" collection
  holds **no sparse vectors at all** (dense-only search reproduces 0.340).
  Adding 1,923 distractors to a clean 948-point collection reproduces the
  published baseline (0.238/381 vs 0.242/379). The true hybrid effect on a
  clean collection is **+8.6 pts recall@1 (0.340 → 0.426)**, re-baselined
  at +9.4 pts (0.340 → 0.434) — not the published +40%.
- **CI lint gate is green again.** `scripts/landscape_eval.py` and
  `scripts/longmemeval_eval.py` failed `ruff check .` with 20 errors
  (18× E501, W292, F841) since 2026-10-05 — all lines wrapped to the
  88-char limit, the trailing newline restored, and the unused `report`
  assignment in the LongMemEval harness dropped. Plugin code untouched.

- **CI caught a bug in the fix below, on its first run — twice.** The new
  peer-table re-measurement walked the tree with `rglob`, so it counted
  everything that happens to sit inside the checkout as plugin source: first
  `.venv/` (~3.5M lines of site-packages, created by `uv sync`), then — after
  dotted directories were skipped — the `hermes-core/` sparse checkout the
  workflow places in the same workspace (`measured 263,421`). Both failures were
  invisible locally, because a developer tree has neither artifact. Plugin
  source is now *defined* as the git-tracked file set (`git ls-files`, with a
  printed-scan fallback where there is no `.git`), so the gate no longer needs
  to know the names of build artifacts or nested clones, and keeps working if
  CI renames a path. The full CI workspace shape is a standing case in the
  mutation check. The lesson is the familiar one — a check exercised only in
  one environment has not been exercised, and a gate written to block-list
  artifacts is one rename away from being wrong again.
- **README contradicted its own tool count, and the docs-honesty gate could
  not see it.** The comparison section claimed a stale count of 6 while the
  tool list near the top of the same file correctly said 7 — the phrasing that
  had drifted had no word "agent" in it, and
  `scripts/check_docs_honesty.py`'s count pattern required that word, so the
  gate stayed green on a self-inconsistent README. The count claim is fixed to
  7 and the pattern now matches a bare `<quantity> [qualifier] tools`, so the
  phrasing can no longer hide.
- **The peer-analysis scale table's "Ours" column was stale in six of eight
  rows** and nothing measured it: Tools said 5 (really 7), `__init__.py` 1,449
  (1,740), Python lines 3,064 (3,763), tests 134 (209 functions / 218
  collected), and it still claimed "three no-op stubs" for hooks that were
  deleted in cc5ee7d. All rows re-measured from the tree, and a new gate
  section (§1b) re-measures every one of them on each run, so the table cannot
  drift again silently. It also flags a hook **implemented in code but absent
  from `provides_hooks`** — the rule-6 mismatch in the direction the validator
  cannot see.

Both changes are mutation-checked by
`scripts/mutation_check_docs_gate_toolcount.sh` (6 plants plus the CI shape,
each required to fail — or, for the .venv case, to stay clean — with its own
symptom; the first version of that script proved two of its own restorations
were no-ops, which is why it now re-extracts a pristine tree per mutant instead
of undoing in place). The widened count pattern is also the second
false-positive source this gate has had: an early version ended its alternation
with `\w+`, matched the word "the" in "through the seven agent tools", and
reported a correct README as unparseable. Numbers are computed, never frozen —
a frozen figure is a figure that rots.

## [0.1.7] — 2026-10-03

KNOWLEDGE INDEX release. This is the catalog pin target: the entry's tool count,
its dependency claims and its rule-13 disclosures all change here, so it ships
as one reviewed PR rather than a version bump followed by a feature PR.

`0.1.6` was never published — the bump existed only on a throwaway prep clone
and was superseded before any release cut from it, so the version numbers skip
it deliberately rather than accidentally.

### Added

- **Rule-13 disclosure: one model copy per process, and no MCP server of its
  own** — the README now states plainly that the embedding model is loaded
  **in-process, once per Hermes process** (the plugin registers native tools;
  it is not a server), with the measured cost: 5 concurrent processes →
  **1,071 MB resident total, ≈194–197 MB marginal per extra process**
  (`fastembed`/MiniLM-L6-v2, 384 dims, load + 20 embeds each; 0.9 s for one,
  2.9 s for five). This is the same shape as an MCP server configured over
  **stdio**, where the protocol yields one server process per client, and the
  README says so explicitly. It also states the other half: the plugin starts
  **no MCP server, no sidecar and no background process**, and anyone wrapping
  it as an MCP server should use one shared HTTP endpoint rather than a
  per-client stdio `command:`/`args:` entry.

- **KNOWLEDGE INDEX — `md_search`** — search your local markdown (skills, vault,
  docs) from any session. Lexical **first**: a SQLite FTS5 index (bm25,
  `unicode61 remove_diacritics 2`) answers with no model loaded and no Qdrant
  round-trip — **24–152 ms warm on this host over 57,158 chunks**, scaling with
  how common the query terms are (bm25 ranks every matched row); only when
  lexical matches are thin does a multilingual embedding fallback run against a
  **separate `hermes_md_docs` collection**. Ingest is `scripts/md_ingest.py`, a
  standalone transient script (never on the gateway's hot path), SHA-incremental,
  with index state under `<hermes home>/state/md-search/` — not in the plugin
  member dir, which would re-sync dependencies on every launch.
  The docs corpus deliberately uses its **own** model
  (`paraphrase-multilingual-MiniLM-L12-v2`) and carries **no session scope**:
  vectors are only comparable within one model, and docs are shared while
  memories are per-session. The memory provider's `DEFAULT_MODEL` is untouched
  and `hermes_memories` is not re-embedded.
  `md_search` is registered both as a provider tool and via
  `ctx.register_tool`, so it survives a `memory.provider` switch — verified, not
  assumed: under `kind: exclusive` the general plugin discovery *skips* this
  plugin entirely, so the provider path alone would have taken the tool with it.
  Gates: `tests/test_mdsearch.py` (28) plus a 14-mutation check
  (`scripts/mutation_check_mdsearch.py`) that reverts each fix and requires its
  gate to fail — it caught 5 gates that passed against deliberately broken source
  on its first run.

- **Retrieval eval harness** — `scripts/retrieval_eval.py` closes the
  "biggest evidence gap" the competitor analysis identified: retrieval
  quality is now *measured*, not asserted. 36 target memories with one
  paraphrased recall query each, plus 36 same-topic near-miss distractors
  (index-paired, so a target losing to its own neighbour is reported
  separately from losing to unrelated text), driven through the real tool
  path (`handle_tool_call` for both seed and search — same embedding, same
  formatting the model sees). Reported as recall@1/5/10, MRR, nDCG@5, a
  pairwise beats-its-distractor rate, and latency. Measured on the default
  fastembed model: recall@1 0.861, recall@5 0.972, MRR 0.921, nDCG@5 0.931,
  beats-distractor 0.917, mean latency 7.4 ms. The undistracted first
  version scored recall@1 0.944 — the drop is the point: the harder number
  is the one to quote. Writes only to a scratch `hermes_memories_eval`
  collection (production schema, dropped in `finally`, refuses to start if
  the name equals the configured collection); `--min-recall5` turns it
  into a regression gate (exit 1). Metrics and dataset soundness are
  offline-unit-tested (`tests/test_retrieval_eval.py`, 10 tests) and the
  module body imports stdlib-only, keeping the ML stack out of the fast
  suite.
- **`qdrant_forget` — point-targeted memory deletion.** The lifecycle gap: the
  provider could store and recall but never remove, and `qdrant_collect`
  deliberately has no destructive action. Takes exact point IDs, validates
  them (Qdrant accepts an unsigned integer or a UUID and nothing else),
  retrieves what exists, and reports the memory *text* alongside each ID.
  **Dry run by default** — without `confirm: true` nothing is deleted and the
  response says what would go. Capped at `MAX_FORGET_BATCH` (100) per call so
  it cannot become a bulk delete wearing a point-ID hat. No delete-all, no
  delete-by-filter, no delete-by-query: wiping a memory store stays a human
  decision.
- `qdrant_search` and `qdrant_recall` now print the point ID with each hit.
  Without this the agent has no way to name a memory it wants to forget, and
  "delete the whole collection" is not an acceptable substitute. Output
  format changes from `[0.72] text` to `[0.72] (id) text`.

### Changed

- **`sentence-transformers` is now an optional extra (`gpu`), not a hard
  dependency.** It was in `dependencies`, so every install pulled `torch`
  transitively — 711 MB of torch in our own dev venv, ~1.2 GB of
  site-packages — while the default `fastembed` backend never imports it. The
  "sleek, no-torch default" claim was therefore true of peak RSS (287 MB) and
  false of disk. Measured on a clean runtime-only resolve after the split:
  **206 MB**, zero `torch` / `nvidia-*` / `triton`. Selecting the absent
  backend raises an error naming the extra and how to install it — verified
  end-to-end in a torch-free venv, where the default path embeds and searches
  normally. `hermes plugins install` has no `--extra` flag, so the install
  path is approving the dependency or `pip install
  'hermes-plugin-qdrant[gpu]'`.
- Tool count 5 → 6, propagated to `plugin.yaml` `provides_tools`, README and
  CONTRIBUTING. The docs-honesty gate caught all four stale claims itself.

### Fixed

- **Legacy in-dir state is now swept, so an upgrade cannot leave it churning
  the venv stamp.** 0.1.5 moved `status.json` and `config.json` out of the
  plugin directory, but an *upgraded* install kept the copies the old version
  had written beside the module. `pm.workspace.members_stamp()` hashes every
  file in a member dir regardless of `.gitignore`, so that inert residue still
  changed the venv dependency stamp and re-synced dependencies on every launch
  — and a process still running the pre-0.1.5 code could recreate the file
  after a manual cleanup, which is exactly what happened on this box (removed
  2026-10-01 20:34, recreated 22:33). `sweep_legacy_in_dir_state()` now unlinks
  those two literal filenames from `Path(__file__).parent` on every
  `initialize()` — which every store and recall passes through — making the
  cleanup self-healing instead of a one-off. Literal names only, never globs, so
  a real plugin input can never be matched; never raises (a read-only pip
  install degrades to debug logging), and reports what it removed.
- The eval harness now reports a **95% Wilson interval** on recall@1 and the
  **per-case decision margin** (target score minus its paired distractor's).
  A point estimate on 36 cases reads as far more precise than it is:
  recall@1 0.861 is 31/36, with a 95% CI of 0.71-0.94, and 10 of 36 cases
  decided by a margin under 0.10 (minimum 0.010). The margin is the number
  that predicts real-world reliability; quoting three decimals without it
  was false confidence.
- One eval query was repaired. The query "What is the user's workflow
  preference for writing code?' shared no vocabulary with its target ("writes
  tests before implementation"), while its distractor ("prefers pair
  programming") echoed the query's own word and outranked the target at a
  stable rank 6. That was a corpus defect, not a model failure: recall@1
  0.861 -> 0.889.
- The eval harness parser now strips the point ID from `[0.72] (id) text` and
  accepts signed scores (`[-0.02]`). Both were introduced by output changes the
  harness predated: without them every case compared as a miss (recall would
  have silently scored 0) and negative-score lines were dropped uncounted.
- The docs-honesty gate no longer flags a tool-count claim inside a *released*
  CHANGELOG section. Those entries are a historical record and were true when
  written; the check is now scoped to the open section above the first
  released heading, so a future release cannot be pushed into rewriting its own
  history.

## [0.1.5] — 2026-10-01

### Security

- **`api_key` is never written to disk by the plugin.** `save_config()` drops it
  from `values` before writing, and scrubs a key an older version already put
  in the file; the standalone `_setup.py` no longer passes it either, and prints
  the `.env` line to add instead. The key reaches the provider only through
  `QDRANT_API_KEY` via `get_secret()`. Previously it landed in
  `<HERMES_HOME>/qdrant.json` in plaintext — a file the dashboard reads and
  `hermes backup` copies. Found by teknium1 in the catalog review.
- `qdrant.json` is now created with mode `0600` at `os.open` time rather than
  chmod-ed afterwards, so the file is never briefly world-readable between
  creation and chmod (and the mode holds on platforms without POSIX modes,
  where the old `except OSError: pass` left it at the umask default).
- `system_prompt_block()` no longer puts URL credentials in front of the model:
  `https://user:pass@host` is rendered as `https://host`. The system prompt is
  model-visible and gets echoed into transcripts, logs and bug reports. The
  connection itself is unchanged — this only shapes the printed string.

### Fixed

- The model-supplied `limit` on `qdrant_search` and `qdrant_recall` is now
  clamped into `1..100` / `1..1000`. An uncapped `limit=100000` scrolled a whole
  collection into memory and returned one enormous payload. A non-integer
  argument now falls back to the default instead of raising a traceback at the
  model, and `limit=0` returns one result rather than a silent empty set that
  reads as "nothing was remembered".
- `_setup.py`'s install hint quoted `qdrant-client>=1.14.0` and
  `sentence-transformers`, contradicting the actual pyproject floors and the
  fastembed default. It now quotes the real bounds and the real default backend.
- `_setup.py` told the user to run `hermes memory provider qdrant`, which is
  not a subcommand (`memory_sub` has exactly `setup`/`status`/`off`/`reset`).
  Now `hermes memory setup qdrant`.

### Changed

- The docs-honesty gate now also scans **source** for user-facing claims, not
  only prose files: a `hermes memory …` subcommand that does not exist, and a
  dependency floor quoted in code or README that contradicts `pyproject.toml`.
  Both new checks are mutation-verified — planting the exact defects makes the
  gate exit 1. The old gate passed `_setup.py` because it only read `.md` files,
  which is why both of the above survived until review.

## [0.1.4] — 2026-10-01

### Fixed

- **The `api_key` config field is now actually masked.** It declared
  `type: "secret"` but not `secret: True`, and Hermes keys on the `secret`
  flag alone (`hermes_cli/memory_setup.py` `_prompt_schema_fields`,
  `hermes_cli/web_server_memory.py` `_schema_field_kind`). Without it
  `hermes memory setup` prompted in plain text and handed the key to
  `save_config()`, so it landed in `qdrant.json` — or into config.yaml when a
  `memory.qdrant:` block already existed — and the dashboard's config GET
  returned it in plaintext. The wizard now masks the field and the key is
  written only to `QDRANT_API_KEY` in `.env`, which `_load_plugin_config()`
  already read via `get_secret`, so runtime behaviour is unchanged. Found by
  teknium1 in the catalog review of NousResearch/hermes-agent#127847; fixed in
  PR #1 of this repo. `test_api_key_is_flagged_secret` is the regression guard
  (it fails if the flag is dropped or the dashboard stops classifying the field
  as `secret`).
- Not in this release: `_setup.py` (the standalone script) still writes
  `api_key` into `qdrant.json`. That file is now `0600`, but the script should
  tell users to export `QDRANT_API_KEY` instead.

## [0.1.3] — 2026-10-01

### Changed

- **Runtime state moved out of the plugin directory** — `<HERMES_HOME>/qdrant.json`
  (was `config.json`, now written `0600` atomically) and
  `<HERMES_HOME>/qdrant-status.json` (was `status.json`). `pm.workspace.
  members_stamp()` hashes every file in a member dir — `_MEMBER_EXCLUDE` covers
  `.git`/`.venv`/`venv`/`node_modules`/`__pycache__` only — and folds that hash
  into the venv dependency stamp, so a `status.json` write on every
  store/recall changed the stamp continuously and the environment re-synced on
  nearly every launch (48 sync receipts on this box, 3 of them "already in
  sync"). The core-side stamp logic is the root cause: a gitignored file is not
  a build input. The plugin no longer gives it anything to hash, and lands
  where sibling providers keep theirs (`mem0.json`, `honcho.json`,
  `supermemory.json`). Side benefit: a read-only pip/system install no longer
  fails on the first `save_config()`. `save_config()` honours the
  `hermes_home` it is handed; `_state_home()` falls back to the context-local
  override, then `HERMES_HOME`. Existing installs migrate by moving the two
  files once; `TestStateStaysOutOfTheMemberDir` guards it (5 tests, red against
  the pre-move code).
- Residual, upstream: `.pytest_cache/` inside an installed copy is still
  hashed by `members_stamp()` — running the suite in the install dir moves the
  stamp. Only a core fix (exclude gitignored state) closes that; this plugin
  cannot.
- **`fastembed` is now bounded on both ends** (`>=0.4.0,<1`), closing the last
  bare dependency floor. The lower bound is measured, not assumed: the plugin
  touches only `TextEmbedding(model_name=…, cache_dir=…)` and `.embed()`, both
  of which work on 0.4.0 — installed and executed at that exact version, not
  read off a changelog. The upper bound is the next major. Under PM's unified
  resolve, an unbounded floor lets a future release refuse the whole install
  rather than fail one plugin.

### Fixed

- The `api_key` config field now sets `secret: True`, which Hermes checks to
  treat a field as a secret (`type: "secret"` alone is ignored). Without it,
  `hermes memory setup` prompted for the key in plain text and saved it to
  `qdrant.json` (or into config.yaml when a `memory.qdrant:` block existed),
  and the dashboard's config GET returned it. The key now goes only to
  `QDRANT_API_KEY` in `.env`.
- `Embedder.dimension()` measured nothing: it read `fastembed`'s `.dim`, which
  **has never existed** — verified by installing 0.4.0, 0.5.0, 0.6.0, 0.7.0,
  0.8.0 and 0.8.1 and inspecting a live `TextEmbedding`. Every call raised
  `AttributeError` into a bare `except`, so the method returned the static
  table while its docstring claimed a measurement. Consequence: a model
  outside `KNOWN_MODEL_DIMS` reported 0 dims, and `validate_vector_spec()`
  skipped the vector-size cross-check without saying so. It now reads
  `embedding_size` (an int on 0.8.x) and only falls back to the table when the
  attribute is missing or non-positive. `TestMeasuredDimension` (5 tests) pins
  the measured-wins, table-fallback, zero-is-honest and bogus-value paths.
- The test suite can no longer write to the production store: live tests need
  an explicit `QDRANT_URL` on a non-default port (6333 REST **and** 6334 gRPC
  are refused — the production process owns both), and every collection a test
  creates is dropped in teardown. This is the leak that had left 4 stray
  collections next to the 128k-point store.
- Version drift: `pyproject.toml` / `PLUGIN_VERSION` said `0.1.0` while
  `plugin.yaml` said `0.1.2` — aligned to `0.1.2`.
- Two config tests ignored the documented env-beats-file precedence and only
  passed while `QDRANT_URL` happened to be unset.


## [0.1.2] — 2026-09-30

### Fixed

- **Model cache is pinned to one durable directory.** The ~90 MB fastembed
  weights defaulted to `$TMPDIR/fastembed_cache`. Hermes points `TMPDIR` at its
  scratch tree and reaps scratch entries idle for 24 h, so the model was
  re-downloaded on every prune — once per distinct `TMPDIR`, leaving three
  simultaneous copies (base scratch, a profile scratch, `~/.hermes/tmp`) on
  2026-09-29. `Embedder._build()` now passes `cache_dir` explicitly and
  `pinned_cache_dir()` resolves the same path (profile home and base home agree),
  defaulting to `<hermes home>/state/qdrant/model_cache`, which is not pruned.
  `FASTEMBED_CACHE_PATH` still overrides it.
- `model_is_present()` now answers "will this embed without a download" — it
  checks the directory the backend actually loads from instead of any cache on
  disk, so a copy stranded in scratch can no longer be reported as present
  while the load path is empty. Stale copies stay visible through
  `model_cache_locations()`, and `qdrant_prepare` names them instead of
  silently downloading a second copy beside them.
- The test session pins `FASTEMBED_CACHE_PATH` for the whole run. The
  per-test `HERMES_HOME` isolation was giving each embedding test an empty
  pin, so every test downloaded its own copy: four suite runs left 54 copies
  / 1.8 GB under `$TMPDIR/pytest-of-gk`. The suite now runs in 54 s instead
  of 167 s and writes no model weights of its own.
- The default-progress test no longer reads the install's own `config.json`.
  `QdrantMemoryProvider.__init__` falls through `config or _load_plugin_config()`,
  so the previously suggested `config={}` opt-out still loaded the live file: on
  a configured install (`{"progress": "verbose"}`, written by
  `hermes memory setup`) `test_progress_mode_defaults_to_minimal` failed while
  the same suite passed in a fresh checkout — a red suite that had nothing to
  do with the code under test. The shared provider fixture now stubs
  `_load_plugin_config()`, and `TestQdrantConfigLoading` covers the inverse
  contract: a `progress` mode written to `config.json` must reach the provider.
- `qdrant_recall` no longer prints a fabricated `[0.00]` score for every row:
  a scroll has no query, so a score bracket is shown only when the payload
  actually carries one.
- README said `~230 MB RSS` while `plugin.yaml` says `~287 MB peak RSS` for
  the same measurement — unified to `~287 MB peak RSS`.

### Added

- **`get_status_config()`** — `hermes memory status` now prints our config
  block (url, collection, embedder, model, vector_size, distance, progress,
  api_key set/unset) plus **last store/recall timestamps and counts** read
  from a new `status.json`, so a fresh process can answer "is this working,
  and when did it last store/recall?" without a live connection. This is the
  answer to the silent-failure class a peer project's issue history shows
  (weeks of no writes while every health surface said healthy).
- **Prefetch dedup** — near-duplicate hits are dropped before injection using
  word-level Jaccard (>=0.72) / containment (>=0.86) thresholds, adopted from
  Mnemosyne's `_semantic_dedup_prefetch` after comparing implementations.
  A prefetch no longer injects three near-copies of one turn.
- **Unknown config keys warn instead of being silently ignored** (mnemosyne
  issue #482 class): a typo'd `memory.qdrant` key now logs a warning naming
  the unknown key and the known set, then is dropped.
- **Declaration-parity tests** — manifest `provides_tools` <-> `tool_schemas`
  <-> `handle_tool_call` dispatch branches are asserted mechanically in both
  directions (catalog rule 6; the peer project's own parity test documents
  six drifted tool counts as the failure this prevents).
- Tester-report issue template now also captures the Hermes version, a
  recall round-trip (store→recall paste; an empty result is the most
  valuable report), and the redacted `memory.qdrant` config block.

### Documentation

- New "Back up, restore, move" README section: snapshots (vectors included),
  the docker volume, and the honest note that `hermes backup` carries config
  only for this provider.

## [0.1.1] — 2026-09-29

### Added

- **Progress display** — optional status events during memory operations.
  `sync_turn` and `prefetch` now emit `status_callback` events that the
  CLI/TUI renders as `💾 qdrant — stored (127,778 points)` and
  `💾 qdrant — recalled 3 memories`. Controlled by the `progress` config key:
  `off`, `minimal` (default, completion events only), `verbose` (start +
  completion events). The callback is stored from `initialize()` kwargs and
  never blocks memory operations.
- `recall_status()` now returns the actual recall count from the last
  `prefetch` call, so the recall indicator shows a real number.

## [0.1.0] — 2026-09-26

Initial standalone release of the Qdrant memory provider for Hermes Agent.

### Added

- `QdrantMemoryProvider`, a `kind: exclusive` memory provider registered through
  the Hermes memory-provider loader.
- Dense semantic search over a single named `dense` vector, with session-scoped
  recall through a `session_id` payload filter.
- Verbatim turn storage via `sync_turn` with payload metadata.
- A circuit breaker (5 failures → 120 s cooldown) around the I/O paths.
- Honest availability reporting: `is_available()` (config-only, no network),
  `check_backend()` (real probe) and `unavailable_reason()` (user-facing
  diagnosis) distinguish a misconfiguration from a dead server.
- Five agent tools: `qdrant_search`, `qdrant_upsert`, `qdrant_recall`,
  `qdrant_collect`, `qdrant_prepare`.
- `hermes memory setup` schema via `get_config_schema()` / `save_config()`.
  There is no `hermes qdrant` CLI subcommand; the provider registers no CLI.
- Configuration precedence: `QDRANT_URL` / `QDRANT_API_KEY` env (secrets) →
  `memory.qdrant:` in `config.yaml` → `config.json` next to the module.

### Known limitations

- Hybrid dense+sparse RRF search and INT8 scalar quantization exist in
  `_backend.py` but are **not** on the live path; they are not advertised.
- `sentence-transformers` pulls `torch` (~600 MB RSS). Weights download from
  Hugging Face on first use; embedding happens on-device.
- Local embedded Qdrant mode is not supported — point the provider at a running
  Qdrant server (REST).
- `grpcio` has no `win_arm64` wheel, so Windows on ARM is unsupported.
