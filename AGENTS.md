# Nakshatra - Agent Guide

Nakshatra is a Petals-derived distributed-inference engine. It serves an
OpenAI-compatible `/v1/chat/completions` and `/v1/models` API used by external
agent harnesses. Keep those request and response contracts stable.

## Layout

- `src/` - engine
- `proto/` - wire protocol
- `tests/` - pytest suite
- `docs/` - public design documentation
- `benchmarks/`, `experiments/`, `spike/` - research and validation
- `README_PETALS.md` - upstream lineage

## Run and test

```bash
pip install -e .
pytest tests/ -q
```

## Coordination

This repository is worked by multiple sessions. Read `BRANCHES.md` and
`INBOX.md` before starting. Use `sector/short-task` branch names and do not
overwrite another owner active work.

## Conventions

- Match surrounding code and keep commits focused.
- Preserve the repository configured legacy author identity.
- A repository synchronizer handles remotes; do not pull or push manually.
- Keep coordination notes public-safe: no private infrastructure, personal
  details, secret values, or internal paths from adjacent projects.
