# Contributing

Thanks for taking a look. `agent-memory` is a small, single-file engine with a
deliberate bias toward the standard library, local execution, and predictable
CLI behavior. Small, focused changes are easiest to review.

## Development setup

```bash
git clone https://github.com/aqa03009-ux/agent-memory.git
cd agent-memory

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The semantic stack is optional for most work. If you do not install
`requirements.txt`, the engine still runs in keyword mode: reindex builds the
FTS5 index and `search --fts` never opens a model. This is the fastest way to
iterate on the CLI, indexing, and handoff queue.

For GPU or ROCm work, install the matching torch build **before**
`requirements.txt`; see the README.

## Test against the example vault

Use a temporary copy so the working tree stays clean:

```bash
demo="$(mktemp -d)"
cp -r examples/vault "$demo/vault"
export AGENT_MEMORY_VAULT="$demo/vault"
export AGENT_MEMORY_DB="$demo/vault/.vectors/memory.db"

./memory.py reindex
./memory.py search "lazy model" --fts
./memory.py status
./memory.py open
./memory.py claim sessions/2026-01-01-example-handoff.md
./memory.py open
```

The keyword run must work with no model installed. The expected top hit for
`"lazy model"` is `decisions/example-decision.md`.

CI runs this keyword smoke test on Python 3.10, 3.11, 3.12, 3.13, and 3.14,
plus a semantic smoke test on 3.12 with a small model. Reproduce that path
locally when a change touches retrieval.

With the semantic stack installed, exercise the model path as well:

```bash
./memory.py reindex --force
./memory.py search "lazy model" --semantic
./memory.py status
```

The first semantic run downloads the default model (~1.2 GB). For day-to-day
development, a tiny model keeps this fast:

```bash
AGENT_MEMORY_MODEL=sentence-transformers/paraphrase-MiniLM-L3-v2 \
AGENT_MEMORY_DIM=384 \
AGENT_MEMORY_QUERY_INSTRUCT="" \
./memory.py reindex --force
```

The query instruction is applied only when the model id contains `qwen`; clear
it for other models. Changing the model or dimension forces a full reindex.

### Path containment check

Vault targets (`show`, `add --to`, and `claim`) must reject paths outside the
vault:

```bash
./memory.py show ../outside.md      # rejected
./memory.py show /etc/hostname      # rejected
```

Keep this behavior when touching path handling or MCP tools.

### Benchmark

`bench.py` measures whole CLI invocations, not in-process microbenchmarks:

```bash
./bench.py --mode fts --runs 20
./bench.py --mode semantic --runs 3
./bench.py --mode both --runs 10 --json
```

Use a temporary vault for numbers you intend to compare. Note the machine,
Python version, model, and device when reporting results.

## Style

- **Single file by default.** The engine lives in `memory.py`. Do not split it
  into a package unless there is a strong reason and the packaging change is
  part of the proposal.
- **Standard library first.** New default dependencies are a hard sell. Heavy
  imports (`torch`, `numpy`, `PIL`, `soundfile`, `librosa`) stay inside the
  functions that need them so keyword-only installs stay small and fast.
- **Optional features go behind extras.** Put new optional dependencies in the
  `semantic` or `media` extra in `pyproject.toml`, not in the base install.
- **Lazy lifecycle is a feature.** Do not keep the model resident across CLI
  commands. The MCP server unloads after each tool call unless explicitly asked
  to keep warm.
- **The Markdown is the source of truth.** Derived index changes must be safe
  to discard: deleting `.vectors/` and reindexing should always recover.
- **Keep the CLI predictable.** Preserve existing flags and env vars, document
  new ones, and update `--help` text with the behavior.
- **English docs, no personal data.** Do not commit vault contents, absolute
  home paths, credentials, or machine-specific secrets.
- **Small diffs.** Avoid drive-by refactors in a bug-fix PR.

## Pull requests

1. Make one logical change and explain the problem it solves.
2. Add or update the manual checks above when the change touches indexing,
   search, MCP, media, or path handling.
3. Update `README.md` for user-visible behavior and `CHANGELOG.md` under an
   `Unreleased` or current version heading.
4. Run the syntax and keyword smoke checks at minimum:

   ```bash
   python -m py_compile memory.py
   ./memory.py --version
   ./memory.py --help
   ```

5. Confirm that no `.vectors/`, model cache, media sample, or secret is staged.

The pull request template repeats the short checklist. If your change affects
latency, include a `bench.py` before/after run with the machine and Python
version.

## Reporting bugs and security issues

Use the issue templates for reproducible bugs and feature proposals. Report
security problems privately through GitHub Security Advisories, not in a public
issue; see [SECURITY.md](SECURITY.md).
