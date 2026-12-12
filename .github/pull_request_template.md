## Summary

<!-- What changes, and why? Link the issue if one exists. -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Documentation or packaging
- [ ] Refactor or performance

## Checklist

- [ ] `python -m py_compile memory.py` passes.
- [ ] Keyword smoke test passes against a copy of `examples/vault` (`reindex`, `search "lazy model" --fts`).
- [ ] Semantic path tested if the change touches embeddings, dimensions, or retrieval.
- [ ] `./bench.py` run attached if the change affects latency.
- [ ] User-visible changes are reflected in `README.md` and `CHANGELOG.md`.
- [ ] No secrets, personal paths, `.vectors/`, model caches, or media samples are included.

## Notes for reviewers

<!-- Optional: trade-offs, follow-up work, or a suggested review order. -->
