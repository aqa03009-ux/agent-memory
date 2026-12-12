# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.3] - 2026-12-12

### Added

- `--version` on the CLI, reporting the engine version.
- PEP 621 packaging in `pyproject.toml`: an `agent-memory` package, the
  `agent-memory` console script, and optional `semantic` and `media` extras.
  This enables `pipx install "git+https://github.com/aqa03009-ux/agent-memory.git"`.
- `bench.py`, a reproducible wall-clock benchmark for fresh `memory.py search`
  subprocesses. It supports `--mode fts|semantic|both`, `--runs N`, `--json`,
  and repeated `--query` arguments.
- `docs/media.md`, covering multimodal setup, the optional dependencies,
  ffmpeg, VRAM expectations, and the shared text/media vector space.
- `docs/demo.svg`, a terminal demo captured from the example vault, and
  `docs/social-preview.svg` / `docs/social-preview.png`.
- CI now tests Python 3.10 through 3.14, and includes a semantic smoke job on
  3.12 with a small embedding model.

### Changed

- Improved subcommand help text and argument descriptions across the CLI.
- README clarifications: the FTS index covers the full note while only the
  embedding is truncated; media status and requirements; benchmark expectations;
  and the supported Python versions.
- Documented the keyword-only path: without `sentence-transformers`, reindex
  still builds the FTS5 index and `search --fts` never opens a model.

## [2.2] - 2026-10-31

### Fixed

- Contained vault paths. `show`, `add --to`, `claim`, and the MCP tools now
  reject absolute paths, `..` traversal, and symlinks that escape the vault.
- Kept media rows across a plain reindex. Asset records are deleted only when
  the source file is gone, and media indexing is incremental.
- Unloaded the model after each MCP tool call. Set
  `AGENT_MEMORY_MCP_KEEP_WARM=1` to opt out.
- Read the query dimension from index metadata instead of the environment
  default, and skip vectors stored at a different dimension.
- Returned full text for `show` and `search --full`, and stored the untruncated
  note in the index.
- Wrote the claim marker near the top of handoff notes so long notes can close.
- Made `add` title-based, collision-safe, and tag-normalizing.
- Validated MCP JSON-RPC input and supported protocol versions from 2024-11-05
  through 2026-07-28.
- Skipped unreadable notes instead of aborting the whole reindex.
- Documented the virtualenv interpreter in MCP snippets, real example paths, and
  device semantics.

## [2.1] - 2026-10-31

### Added

- Initial public release: a local-first Markdown vault engine for AI agents.
  The MCP server advertised version 2.1.
- Hybrid retrieval with SQLite FTS5 BM25, optional sentence-transformers
  vectors, and Reciprocal Rank Fusion.
- Lazy model lifecycle: the embedding model loads per command and is released
  when the process exits; an incremental SQLite index caches the vectors.
- MCP stdio server with search, show, list, add, last, open, claim, and status
  tools.
- Session handoff queue, wikilink/tag graph generation, and optional media
  indexing for images, audio, and video.
- Example vault, CI smoke tests, and MIT license.
