# Integration boundaries

Nakshatra is a distributed-inference engine. It exposes documented model,
worker, and OpenAI-compatible interfaces.

the agent harness is an external API consumer. the inference runtime
is an optional source of registry and placement data. Their internal architecture,
state, paths, and deployment topology are intentionally outside this repository.

For Nakshatra internals, see `docs/petals-architecture.md`, the protocol under
`proto/`, and the public examples under `scripts/`.
