#!/usr/bin/env python3
"""Nakshatra serving frontend — Ollama-compatible HTTP gateway.

Phase E of the 2026-05-30 Ollama-gateway sprint. Ships the HTTP scaffold
+ `/api/version` + `/health` (A), the model registry + `/api/tags` +
`/api/show` (B), non-streaming `/api/chat` (C), streaming `/api/chat`
(stream:true → newline-delimited JSON, D), and per-family chat templates
— Llama-3 + Gemma (E). Also ships an OpenAI-compat surface (`/v1/models` +
`/v1/chat/completions`, SSE streaming) over the same backend, so non-Prithvi
consumers (Open WebUI, Cursor, the openai SDK) can use the fleet. Remaining:
the live cluster smoke (F). The plan lives at
`~/trisul/plans/2026-05-30-nakshatra-ollama-gateway-sprint.md`.

**Why this exists:** Prithvi's live gateway
(http://203.0.113.10:8080) speaks OpenAI to users and calls its
backend via Ollama HTTP `/api/chat`. To put the fleet behind Prithvi
without touching Prithvi's code, Nakshatra serves the same wire shape
Ollama does — Prithvi flips one env var (`OLLAMA_HOST`) and routes
its `_call_ollama` path here.

**Scope discipline:** this file owns HTTP framing, endpoint dispatch,
and the model registry. Tokenization, chain orchestration, and chat
templating land in Phases C–E. The registry only needs to *describe*
which models are servable and where their chains live; it does not load
weights or touch the chain. Keep the no-models runtime dependency-free
(PyYAML is imported lazily, only when `--models` is given).

**Route, don't (always) split:** a model entry can also set `engine_url`
(+ optional `engine_model`) to point at a LOCAL engine already serving it
whole (ollama, llama.cpp server, ...) — `ProxyChatBackend` forwards chat
completions there instead of driving nakshatra's own chain, so a model
that fits on one box gets advertised + routed through this surface
without ever touching client.py. See `RoutingChatBackend`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from step_text import unescape_step_text


# ── Wire constants ──────────────────────────────────────────────────


# Default port matches Ollama exactly so Prithvi's `OLLAMA_HOST`
# override is just the hostname (no port change) when the cutover
# happens. Operator can override via --port if a real Ollama is
# already running on the same machine.
DEFAULT_PORT = 11434

# Version string surfaced via /api/version. Ollama's real string
# looks like "0.1.40" — we deliberately namespace ours so consumers
# that branch on it (rare) see "this isn't real Ollama". Most clients
# (including Prithvi's `_call_ollama` per the integration-surface
# memory) ignore the version field entirely.
VERSION_STRING = "nakshatra-0.1.0-ollama-compat"

log = logging.getLogger("nakshatra_serve")


# Paid failures cross two process boundaries (gateway -> client -> worker), and
# the useful detail is normally in client.py's captured stderr. Keep that
# detail operator-visible without ever putting payment tokens or key material
# into the gateway journal. The broad base64/url-safe form intentionally
# prefers an occasional false-positive over leaking an opaque credential.
_PAID_SECRET_LIKE_RE = re.compile(
    r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{32,}={0,2}"
    r"(?![A-Za-z0-9+/_=-])"
)


def _redact_paid_diagnostic(value, *, secrets=()) -> str:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value or "")
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), "<redacted>")
    return _PAID_SECRET_LIKE_RE.sub("<redacted>", text)


def _paid_exception_chain(exc: BaseException) -> str:
    parts = []
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current)
        parts.append(
            f"{type(current).__name__}: {message}"
            if message else type(current).__name__
        )
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return " <- ".join(parts)


def _log_paid_failure(phase: str, exc: BaseException, *, client_stderr="",
                      secrets=()) -> None:
    detail = _redact_paid_diagnostic(
        _paid_exception_chain(exc), secrets=secrets)
    stderr_lines = _redact_paid_diagnostic(
        client_stderr, secrets=secrets).splitlines()[-40:]
    if stderr_lines:
        detail += (f"\npaid client stderr (last {len(stderr_lines)} lines):\n"
                   + "\n".join(stderr_lines))
    log.warning("paid %s failure: %s", phase, detail)


# ── Model registry (Phase B) ────────────────────────────────────────


class ModelConfigError(Exception):
    """serve_models.yaml is missing, unreadable, or invalid. Raised at
    boot so a misconfigured gateway fails fast instead of serving an
    empty/odd model list."""


def _ledger_enforced() -> bool:
    """Whether this process is the fail-closed outsider gateway."""
    return os.environ.get("NAKSHATRA_LEDGER_MODE", "").strip().lower() == "enforce"


def _env_assignments(path: str) -> dict[str, str]:
    """Read the small KEY=value files written by `nak`; no shell evaluation."""
    values = {}
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return values
    for line in lines:
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


@dataclass
class ModelEntry:
    """One servable model: a ``name`` Prithvi selects by, the tokenizer
    GGUF the chain was split from, and where its chain lives — a static
    cluster YAML (``chain_yaml``), a pillar registry URL
    (``registry_url``), or a LOCAL engine already serving it
    (``engine_url`` — proxied, not chained; see ProxyChatBackend). Chain
    orchestration is Phase C+; this phase only needs the entry to exist
    and be advertised via /api/tags."""
    name: str
    tokenizer_gguf: Optional[str] = None
    chain_yaml: Optional[str] = None
    registry_url: Optional[str] = None
    details: dict = field(default_factory=dict)
    # from_roster mode (fabric/serve_chain): the chain is GENERATED at request time from the live
    # roster — firewall-gated (eligible_workers) + slices provisioned from a content-addressed
    # package — instead of a frozen chain_yaml. Needs hidden_size; package location comes from
    # `package` or the model→package registry (~/.nakshatra/packages.yaml).
    from_roster: bool = False
    package: Optional[str] = None
    hidden_size: Optional[int] = None
    num_layers: Optional[int] = None
    wire_dtype: str = "f32"
    # operator-declared total model size (GB) — lets NKS_SMART_PLACEMENT decide route-whole-vs-split
    # without a runtime size lookup. Optional; if absent, serve_chain estimates from the package.
    model_size_gb: Optional[float] = None
    # reasoning model (DeepSeek-R1-style): output is "<think>…</think>answer",
    # often with the opener pre-filled by the chat template. The /v1 surface
    # splits it into OpenAI-style content + reasoning_content so agent
    # consumers don't see raw think tags. Set `think:` in serve_models.yaml;
    # defaults from a name heuristic on the tokenizer/package path.
    think: bool = False
    # engine_url mode (the "route" half of route-don't-split): the model
    # already lives on a LOCAL engine speaking the OpenAI-compat wire (ollama,
    # llama.cpp server, vLLM, ...). nakshatra ADVERTISES it + forwards chat
    # completions to the engine (ProxyChatBackend) instead of driving its own
    # chain via client.py — no prompt rendering, no tokenizer needed on this
    # side. `engine_model` is the engine-side model tag (defaults to `name`);
    # `engine_timeout_s` overrides ProxyChatBackend's default per-entry.
    engine_url: Optional[str] = None
    engine_model: Optional[str] = None
    # 2026-12-08 (qwen4exp): an arch the llama_cpp PYTHON wheel cannot load is tokenized by the
    # Nakshatra engine's own llama-tokenize (engine/tools/engine_tokenizer_daemon.py). When set,
    # the gateway always runs that resident daemon for this model, regardless of NKS_TOKENIZER_DAEMON.
    tokenizer_engine_bin: Optional[str] = None
    push: bool = False      # opt-in server-to-server push (--use-streaming-push); client downgrades when unsafe
    engine_timeout_s: Optional[float] = None
    # engine_url entries on the /v1/chat/completions surface: forward the request
    # to the engine as a byte-faithful reverse proxy — only `model` is rewritten —
    # so `tools`/`tool_choice`/`stop`/`seed`/`response_format` reach the engine and
    # `tool_calls`/`usage`/`finish_reason`/error statuses come back unchanged.
    # (The text-only re-render path dropped all of them: measured 2026-09-19, a
    # tool-aware model went from 100% valid tool calls direct to 0% through it.)
    # Set `passthrough: false` to force the legacy text-only path; entries with
    # `think` (reasoning-split) always use it. /api/chat is unaffected.
    passthrough: bool = True
    # Optional migration lever for passthrough entries: injected ONLY when the
    # request sets neither `max_tokens` nor `max_completion_tokens`. The legacy text
    # path always forced DEFAULT_NUM_PREDICT (256); passthrough leaves the engine's
    # own default alone unless the operator sets this. None = fully faithful.
    default_max_tokens: Optional[int] = None


def _load_models(path: str, *, enforce_ledger: Optional[bool] = None) -> dict[str, ModelEntry]:
    """Parse + validate serve_models.yaml → ``{name: ModelEntry}``.

    Format::

        models:
          - name: llama-3.3-70b
            tokenizer_gguf: /models/llama-3.3-70b/...Q4_K_M.gguf
            chain_yaml: scripts/cluster_5worker.yaml   # or registry_url: http://...
            details: {family: llama, parameter_size: "70B", quantization_level: Q4_K_M}

    Raises ``ModelConfigError`` on a missing file, bad YAML, or any entry
    lacking a name, a tokenizer, or a chain source
    (chain_yaml | registry_url | from_roster | engine_url), or on a
    duplicate model name. ``tokenizer_gguf`` is NOT required when
    ``engine_url`` is set — a proxied model tokenizes on the engine side.
    """
    try:
        import yaml  # lazy: keeps the no-models runtime stdlib-only
    except ImportError as e:  # pragma: no cover
        raise ModelConfigError(f"--models needs PyYAML installed ({e})")
    try:
        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
    except FileNotFoundError:
        raise ModelConfigError(f"models config not found: {path}")
    except yaml.YAMLError as e:
        raise ModelConfigError(f"models config is not valid YAML: {e}")

    if not isinstance(doc, dict) or "models" not in doc:
        raise ModelConfigError(f"{path}: expected a top-level 'models:' list")
    entries = doc["models"]
    if not isinstance(entries, list) or not entries:
        raise ModelConfigError(f"{path}: 'models' must be a non-empty list")

    if enforce_ledger is None:
        enforce_ledger = _ledger_enforced()

    registry: dict[str, ModelEntry] = {}
    for i, raw in enumerate(entries):
        if not isinstance(raw, dict):
            raise ModelConfigError(f"{path}: model #{i} is not a mapping")
        name, tok = raw.get("name"), raw.get("tokenizer_gguf")
        chain_yaml, registry_url = raw.get("chain_yaml"), raw.get("registry_url")
        from_roster = bool(raw.get("from_roster"))
        engine_url = raw.get("engine_url")
        if enforce_ledger and engine_url:
            raise ModelConfigError(
                f"{path}: model {name or f'#{i}'} uses engine_url; "
                "NAKSHATRA_LEDGER_MODE=enforce refuses unmetered proxy models")
        missing = [k for k, v in (("name", name),) if not v]
        # tokenizer_gguf is only required when nakshatra itself renders a
        # prompt / drives a chain — an engine_url entry proxies to a local
        # engine that tokenizes on its own side.
        if not tok and not engine_url:
            missing.append("tokenizer_gguf")
        if missing:
            raise ModelConfigError(f"{path}: model #{i} missing {', '.join(missing)}")
        if not (chain_yaml or registry_url or from_roster or engine_url):
            raise ModelConfigError(
                f"{path}: model {name!r} needs chain_yaml, registry_url, "
                f"from_roster, or engine_url")
        if from_roster and not raw.get("hidden_size"):
            raise ModelConfigError(
                f"{path}: model {name!r} has from_roster but no hidden_size")
        if name in registry:
            raise ModelConfigError(f"{path}: duplicate model name {name!r}")
        think_raw = raw.get("think")
        think = bool(think_raw) if think_raw is not None else \
            _looks_reasoning_model(tok, raw.get("package"))
        registry[name] = ModelEntry(
            name=name, tokenizer_gguf=tok, chain_yaml=chain_yaml,
            registry_url=registry_url, details=raw.get("details") or {},
            from_roster=from_roster, package=raw.get("package"),
            hidden_size=raw.get("hidden_size"), num_layers=raw.get("num_layers"),
            wire_dtype=raw.get("wire_dtype") or "f32",
            model_size_gb=raw.get("model_size_gb"),
            think=think,
            engine_url=engine_url, engine_model=raw.get("engine_model"),
            engine_timeout_s=raw.get("engine_timeout_s"),
            passthrough=bool(raw.get("passthrough", True)),
            default_max_tokens=raw.get("default_max_tokens"),
            tokenizer_engine_bin=raw.get("tokenizer_engine_bin"),
            push=bool(raw.get("push", False)))
    return registry


def _local_tokenizers(model_ids: set[str]) -> dict[str, str]:
    """Find tokenizer-capable GGUFs already present on this invited node.

    Outsider worker slices retain GGUF tokenizer metadata, so a worker can consume the network
    without downloading another model copy. A non-worker may place tokenizer-only/full GGUFs in
    ``~/.nakshatra/gateway/models/<sanitised-model-id>.gguf``.
    """
    found = {}
    worker = _env_assignments(os.path.expanduser("~/.nakshatra/worker.env"))
    worker_model, worker_gguf = worker.get("MODEL_ID", ""), worker.get("SUB_GGUF", "")
    if worker_model in model_ids and worker_gguf and os.path.isfile(worker_gguf):
        found[worker_model] = worker_gguf
    explicit = os.environ.get("NAKSHATRA_TOKENIZER_GGUF", "").strip()
    if explicit and os.path.isfile(explicit) and len(model_ids) == 1:
        found[next(iter(model_ids))] = explicit
    root = os.path.expanduser(os.environ.get(
        "NAKSHATRA_TOKENIZER_DIR", "~/.nakshatra/gateway/models"))
    from gateway_tokenizer import (
        tokenizer_manifest_path, tokenizer_path, verify_model_tokenizer,
    )
    from packaging.nakshatra_package import PackageError
    for model_id in model_ids - set(found):
        metadata = tokenizer_path(model_id, root)
        provenance = tokenizer_manifest_path(model_id, root)
        if not metadata.exists() and not provenance.exists():
            continue
        try:
            found[model_id] = verify_model_tokenizer(model_id, root=root)
        except (PackageError, OSError) as e:
            log.warning("cached tokenizer verification refused for %s: %s", model_id, e)
    missing = model_ids - set(found)
    if missing:
        from gateway_tokenizer import fetch_model_tokenizer
        for model_id in sorted(missing):
            try:
                found[model_id] = fetch_model_tokenizer(model_id, root=root)
            except (PackageError, OSError, urllib.error.URLError) as e:
                detail = str(e)
                package_url = os.environ.get("PACKAGE_URL", "")
                if package_url:
                    detail = detail.replace(package_url, "<package URL>")
                log.warning("verified tokenizer fetch refused for %s: %s", model_id, detail)
    return found


def _discover_auto_models(registry_url: str) -> dict[str, ModelEntry]:
    """Discover contiguous, online model chains from the signed pillar `/peers` projection."""
    if not registry_url:
        raise ModelConfigError("--models auto needs NAKSHATRA_PILLAR_URL")
    scripts = os.path.dirname(os.path.abspath(__file__))
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import client as chain_client
    peers = chain_client._fetch_registry_peers(registry_url)
    by_model: dict[str, list[tuple[int, int]]] = {}
    for peer in peers:
        if not peer.get("is_online") or peer.get("residency") == "away":
            continue
        for offer in peer.get("layer_offerings") or []:
            try:
                model_id = str(offer["model_id"])
                start, end = int(offer["layer_start"]), int(offer["layer_end"])
            except (KeyError, TypeError, ValueError):
                continue
            if model_id and 0 <= start < end:
                by_model.setdefault(model_id, []).append((start, end))
    complete = {}
    for model_id, ranges in by_model.items():
        cursor, expected_end = 0, max(end for _start, end in ranges)
        for start, end in sorted(ranges):
            if start > cursor:
                break
            cursor = max(cursor, end)
        if cursor == expected_end:
            complete[model_id] = cursor
    tokenizers = _local_tokenizers(set(complete))
    missing = sorted(set(complete) - set(tokenizers))
    if missing:
        log.warning("auto models omitted without a local tokenizer GGUF: %s",
                    ", ".join(missing))
    return {
        model_id: ModelEntry(
            name=model_id, tokenizer_gguf=tokenizers[model_id],
            registry_url=registry_url, num_layers=complete[model_id],
            details={"source": "pillar", "layers": complete[model_id]},
        )
        for model_id in sorted(tokenizers)
    }


class AutoModelRegistry(dict):
    """Background-refreshed projection of complete pillar model chains.

    Discovery starts synchronously so the startup model count is meaningful.
    An error or empty projection retries with capped exponential backoff; once
    models exist, the projection is refreshed every five minutes. Refresh
    failures preserve the last known-good list, while a successful empty
    projection removes models that are no longer complete.
    """
    DEFAULT_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0, 60.0)

    def __init__(self, registry_url: str, refresh_s: float = 300.0, *,
                 retry_delays=None, discover_fn=None):
        super().__init__()
        self.registry_url = registry_url
        self.refresh_s = refresh_s
        self.retry_delays = tuple(retry_delays or self.DEFAULT_RETRY_DELAYS)
        if not self.retry_delays or any(delay <= 0 for delay in self.retry_delays):
            raise ValueError("retry_delays must contain positive delays")
        self._discover_fn = discover_fn or _discover_auto_models
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None

    def _refresh_once(self) -> bool:
        try:
            discovered = self._discover_fn(self.registry_url)
        except Exception as e:  # keep the last known-good projection
            log.warning("auto model discovery failed: %s", e)
            return False
        with self._lock:
            super().clear()
            super().update(discovered)
        if not discovered:
            log.warning("auto model discovery found no complete local models")
            return False
        log.info("auto model discovery found %d model(s): %s",
                 len(discovered), ", ".join(discovered))
        return True

    def start(self):
        """Discover now, then maintain the projection in a daemon thread."""
        with self._lock:
            if self._thread is not None:
                return
        found = self._refresh_once()
        thread = threading.Thread(
            target=self._refresh_loop, args=(found,), daemon=True,
            name="auto-model-discovery")
        with self._lock:
            if self._thread is not None:
                return
            self._thread = thread
        thread.start()

    def _refresh_loop(self, found: bool):
        retry_index = 0
        while True:
            if found:
                delay = self.refresh_s
                retry_index = 0
            else:
                delay = self.retry_delays[min(retry_index,
                                              len(self.retry_delays) - 1)]
                retry_index += 1
            if self._stop.wait(delay):
                return
            found = self._refresh_once()

    def close(self):
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def get(self, key, default=None):
        with self._lock:
            return super().get(key, default)

    def __getitem__(self, key):
        with self._lock:
            return super().__getitem__(key)

    def __contains__(self, key):
        with self._lock:
            return super().__contains__(key)

    def __iter__(self):
        with self._lock:
            return iter(tuple(super().keys()))

    def __len__(self):
        with self._lock:
            return super().__len__()

    def keys(self):
        with self._lock:
            return tuple(super().keys())

    def values(self):
        with self._lock:
            return tuple(super().values())

    def items(self):
        with self._lock:
            return tuple(super().items())


def _looks_reasoning_model(*paths: Optional[str]) -> bool:
    """Name heuristic for the registry default of ``ModelEntry.think`` —
    an explicit ``think:`` in serve_models.yaml always wins over this."""
    blob = " ".join(p.lower() for p in paths if p)
    return any(t in blob for t in ("r1", "qwq", "reasoning"))


def _ollama_tag(entry: ModelEntry) -> dict:
    """Render a ModelEntry as one Ollama /api/tags entry. Only ``name`` is
    load-bearing for Prithvi's model selection; the rest are real-where-
    cheap (``size`` + ``modified_at`` from the tokenizer GGUF if it's on
    THIS host) or stable, deterministic placeholders — never fabricated."""
    import hashlib
    import os
    size, modified_at = 0, "1970-01-01T00:00:00Z"
    if entry.tokenizer_gguf:
        try:
            st = os.stat(entry.tokenizer_gguf)
            size = st.st_size
            modified_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))
        except OSError:
            pass  # artifact lives on the chain, not the gateway host — placeholders
    # engine_url entries have no tokenizer_gguf at all (proxied models
    # tokenize on the engine side) — placeholders above cover that case too.
    digest = "sha256:" + hashlib.sha256(entry.name.encode()).hexdigest()
    details = {"format": "gguf"}
    details.update(entry.details)
    return {"name": entry.name, "model": entry.name,
            "modified_at": modified_at, "size": size,
            "digest": digest, "details": details}


# ── Chat generation backends (Phase C) ──────────────────────────────


# Default reply length when a request omits options.num_predict.
DEFAULT_NUM_PREDICT = 256


class ChainBackendError(RuntimeError):
    """The chain failed to produce a reply (subprocess error, timeout, or
    unparseable output). Mapped to a 502 at the HTTP layer."""


class CreditGateError(ChainBackendError):
    """A fail-closed ledger decision, carrying its intended HTTP status."""
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class _LifecycleColdStart(RuntimeError):
    """Scale-to-zero could not bring the chain up in time. Mapped to a 503 at
    the HTTP layer — distinct from a 502, because the right client response is
    "retry shortly", not "this request was malformed or the chain is broken".
    `refused` is set when the lifecycle raised ChainRefused (a node declined, or Sthambha refused the lease because another
    workload holds a node): then "warming up; retry shortly" would be a lie, so the reason is surfaced instead."""
    def __init__(self, msg: str = "", refused: bool = False):
        super().__init__(msg)
        self.refused = refused


@dataclass
class GenerationResult:
    """What a backend returns for one /api/chat turn."""
    text: str
    eval_count: int = 0          # tokens generated
    prompt_eval_count: int = 0   # prompt tokens
    done_reason: str = "stop"
    credits_charged: Optional[int] = None
    audit_receipt: Optional[dict] = None


def _credit_error_status(error: Exception) -> int:
    return int(getattr(error, "status", HTTPStatus.BAD_GATEWAY))


def _credits_charged(settlement) -> Optional[int]:
    """Read the ledger's additive charge result without guessing from token usage."""
    if not isinstance(settlement, dict):
        return None
    for key in ("charged", "credits_charged"):
        value = settlement.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    delta = settlement.get("delta")
    if isinstance(delta, dict):
        values = [v for v in delta.values()
                  if isinstance(v, int) and not isinstance(v, bool) and v > 0]
        return sum(values) if values else 0
    return None


def _affirmative_settlement_charge(settlement) -> Optional[int]:
    """Return the strict v2 charge, or None when settlement was not proven."""
    if not isinstance(settlement, dict):
        return None
    charged = settlement.get("charged")
    if (not isinstance(settlement.get("receipt_id"), str)
            or not isinstance(charged, int) or isinstance(charged, bool)
            or charged < 0):
        return None
    return charged


def _receipt_usage(receipt_path: str) -> tuple[int, int]:
    """Return ``(prompt, generated)`` counts from client.py's settled receipt."""
    with open(receipt_path, encoding="utf-8") as receipt_file:
        receipt = json.load(receipt_file)
    if not isinstance(receipt, dict):
        raise ValueError("run receipt is not an object")
    counts = []
    for field in ("n_prompt", "n_generated"):
        value = receipt.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"run receipt has no valid {field}")
        counts.append(value)
    return counts[0], counts[1]


_UNMETERED_ENFORCE_REFUSAL = (
    "NAKSHATRA_LEDGER_MODE=enforce refuses unmetered engine_url proxy models, "
    "stub backends, and external forwards; use the metered chain backend"
)
_PROXY_ENFORCE_REFUSAL = _UNMETERED_ENFORCE_REFUSAL


def _refuse_unmetered_proxy(entry: ModelEntry) -> bool:
    return _ledger_enforced() and bool(entry.engine_url)


class ChatBackend:
    """Turns (model, rendered prompt) into an assistant reply. Injected into
    the server so the HTTP/format layer is testable without a live chain
    (StubChatBackend) while the real chain wiring (ChainChatBackend) stays
    swappable."""

    def generate(self, entry: ModelEntry, prompt: str,
                 max_tokens: int, options: dict) -> GenerationResult:
        raise NotImplementedError

    def generate_stream(self, entry: ModelEntry, prompt: str,
                        max_tokens: int, options: dict):
        """Yield assistant-text deltas as they're produced. Default: emit the
        full non-streaming reply as a single delta, so any backend streams
        (degenerately). Backends that can emit token-by-token override this."""
        yield self.generate(entry, prompt, max_tokens, options).text


class StubChatBackend(ChatBackend):
    """Deterministic backend for tests + local wire-smoke — point Prithvi at
    it to verify the Ollama plumbing end-to-end before the cluster is up.
    Returns a canned reply; never touches the chain."""

    def __init__(self, reply: str = "ok", done_reason: str = "stop"):
        self._reply = reply
        self._done_reason = done_reason

    def generate(self, entry, prompt, max_tokens, options):
        return GenerationResult(
            text=self._reply,
            eval_count=len(self._reply.split()),
            prompt_eval_count=len(prompt.split()),
            done_reason=self._done_reason,
        )

    def generate_stream(self, entry, prompt, max_tokens, options):
        # Per-word deltas so streaming consumers see N>1 chunks whose
        # concatenation equals the full reply.
        for i, word in enumerate(self._reply.split()):
            yield word if i == 0 else " " + word


def _parse_client_output(stdout: str) -> str:
    """Recover the generated text from scripts/client.py's stdout. client.py
    prints ``[chain] gen:  '<repr>'``; we literal-eval the repr to get the
    exact string back (handles embedded quotes / escaped newlines). Takes the
    LAST such line (a failure-recovery replay can print more than one)."""
    import ast
    captured = None
    for line in stdout.splitlines():
        if line.startswith("[chain] gen:"):
            captured = line[len("[chain] gen:"):].strip()
    if captured is None:
        raise ChainBackendError("client.py produced no '[chain] gen:' line")
    try:
        text = ast.literal_eval(captured)
    except (ValueError, SyntaxError) as e:
        raise ChainBackendError(f"unparseable generated text: {e}")
    if not isinstance(text, str):
        raise ChainBackendError("generated text was not a string")
    return text


# At most 9 digits, so int() can never raise on a malformed line.
_GENERATED_COUNT_RE = re.compile(r"^\[chain\] generated (\d{1,9}) tokens\b")


def _parse_client_generated_count(stdout: str) -> int:
    """Generated-token count from client.py's ``[chain] generated N tokens``
    summary line (the LAST one, matching ``_parse_client_output``). This is
    ``len(generated)``, the same count client.py acknowledges to workers for
    vouchers. Display only: a missing line reports 0, never a failure."""
    count = 0
    for line in stdout.splitlines():
        m = _GENERATED_COUNT_RE.match(line)
        if m:
            count = int(m.group(1))
    return count


_PROMPT_COUNT_RE = re.compile(r"^\[chain\] (\d{1,9}) prompt tokens\b")
_EOS_STEP_RE = re.compile(r"^\[chain\] step \d{1,9}: EOS\b")


def _parse_client_stats(stdout: str) -> tuple[int, int, bool]:
    """(prompt tokens, generated tokens, stopped at end-of-sequence) from client.py's stdout. Missing
    lines read as 0 / False: display and finish_reason only, never a failure or a charge."""
    prompt = 0
    eos = False
    for line in stdout.splitlines():
        m = _PROMPT_COUNT_RE.match(line)
        if m:
            prompt = int(m.group(1))
        elif _EOS_STEP_RE.match(line):
            eos = True
    return prompt, _parse_client_generated_count(stdout), eos


def _finish_reason(generated: int, max_tokens: int, eos: bool) -> str:
    """OpenAI finish_reason: ``length`` when the reply used the whole token budget without ending
    itself, else ``stop``. (Before 2026-12-09 every reply said ``stop``, so callers could not tell a
    cut-off answer from a finished one.)"""
    return "length" if (not eos and max_tokens > 0 and generated >= max_tokens) else "stop"


def _quiet_unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


class ChainChatBackend(ChatBackend):
    """Real backend: drives the live chain by invoking ``scripts/client.py``
    as a subprocess — deliberately NON-INVASIVE, so client.py's tangled,
    cluster-load-bearing ``main()`` stays untouched. The gateway renders the
    chat template; client.py tokenizes + walks the chain + detokenizes; we
    parse its generated text. Per-request subprocess spawn is fine at v0.1
    single-user latencies (one 70B chain step dwarfs the ~100ms python
    spawn); an in-process refactor is a later optimization.

    End-to-end is box-only (needs the chain up); the gateway-side parser and
    template render are unit-tested without it (Phase F does the live smoke).
    """

    # client.py prints `[chain] step N: id=<id> '<text>'` per generated
    # token (flushed) — the streaming hook below parses the quoted text. The text is
    # escaped (step_text.py) so a token containing a newline is still ONE line.
    _STEP_RE = re.compile(r"\[chain\] step \d+: id=\S+ '(.*)'\s*$")

    def __init__(self, scripts_dir: Optional[str] = None,
                 timeout_s: float = 1800.0, *, paid_admission: bool = False):
        self._scripts = scripts_dir or os.path.dirname(os.path.abspath(__file__))
        self._timeout = timeout_s
        self._paid_admission = bool(paid_admission)

    def _tokenizer_socket(self, tokenizer_gguf: str, engine_bin: Optional[str] = None) -> str:
        """2026-09-12 (perf/resident-tokenizer-cache): NKS_TOKENIZER_DAEMON=1 opt-in. Ensures a
        resident tokenizer_daemon.py is running for this GGUF and returns its socket path — ""
        if the flag is off or the daemon couldn't be ensured (client.py's own tokenize_local()
        falls back to a local load either way, so "" here is always safe, just slower).
        Default OFF: this touches the live serving path, and the win (skip a ~0.3-0.5s per-
        request Llama(vocab_only=True) reload) is proven in isolation but not yet measured
        through this exact integration — flip it on deliberately, watch it, then default it on."""
        if not engine_bin and os.environ.get("NKS_TOKENIZER_DAEMON", "").strip().lower() not in ("1", "true", "yes"):
            return ""
        import hashlib
        import socket as _socket
        import subprocess as _subprocess
        import time as _time
        from pathlib import Path as _Path
        sock_dir = _Path.home() / ".nakshatra" / "tokenizer-sockets"
        sock_dir.mkdir(parents=True, exist_ok=True)
        key = tokenizer_gguf if not engine_bin else tokenizer_gguf + "|engine|" + engine_bin
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        sock_path = str(sock_dir / f"{digest}.sock")

        def _alive() -> bool:
            try:
                s = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
                s.settimeout(1.0)
                s.connect(sock_path)
                s.close()
                return True
            except OSError:
                return False

        if _alive():
            return sock_path
        try:
            if engine_bin:
                argv = [sys.executable, os.path.join(os.path.dirname(self._scripts), "engine", "tools",
                                                     "engine_tokenizer_daemon.py"),
                        tokenizer_gguf, sock_path, "--engine-bin", engine_bin]
            else:
                argv = [sys.executable, os.path.join(self._scripts, "tokenizer_daemon.py"),
                        tokenizer_gguf, "--socket", sock_path,
                        "--idle-timeout-s", os.environ.get("NKS_TOKENIZER_DAEMON_IDLE_S", "600")]
            _subprocess.Popen(
                argv,
                stdout=_subprocess.DEVNULL, stderr=_subprocess.DEVNULL,
                start_new_session=True,   # detach — must outlive THIS request, not just this call
            )
        except Exception:
            return ""
        wait_s = float(os.environ.get("NKS_TOKENIZER_DAEMON_STARTUP_WAIT_S", "15.0"))
        deadline = _time.monotonic() + wait_s
        while _time.monotonic() < deadline:
            if _alive():
                return sock_path
            _time.sleep(0.1)
        return ""   # didn't come up in time — caller falls back to a local load, not an error

    def _cmd(self, entry, prompt, max_tokens, receipt_path=None, *,
             config_path=None, paid_admission_fd=None,
             paid_progress_fd=None) -> list:
        cmd = [sys.executable, os.path.join(self._scripts, "client.py"),
               "--model-path", entry.tokenizer_gguf,
               "--prompt", prompt, "--max-tokens", str(max_tokens),
               "--use-streaming"]
        if getattr(entry, "push", False):
            cmd.append("--use-streaming-push")
        tls_mode = os.environ.get("NAKSHATRA_CHAIN_TLS_MODE", "").strip().lower()
        if tls_mode:
            if tls_mode not in {"off", "auto", "required"}:
                raise ChainBackendError(
                    f"invalid NAKSHATRA_CHAIN_TLS_MODE {tls_mode!r}"
                )
            cmd += ["--tls-mode", tls_mode]
        # engine_bin only when set: keeps the one-argument override contract of _tokenizer_socket (test/paid backends)
        tok_sock = (self._tokenizer_socket(entry.tokenizer_gguf, entry.tokenizer_engine_bin)
                    if entry.tokenizer_engine_bin else self._tokenizer_socket(entry.tokenizer_gguf))
        if tok_sock:
            cmd += ["--tokenizer-socket", tok_sock]
        if receipt_path:                       # only when the credit hook is enabled
            cmd += ["--receipt-out", receipt_path]
        if paid_admission_fd is not None:
            cmd += ["--paid-admission-fd", str(paid_admission_fd),
                    "--paid-progress-fd", str(paid_progress_fd),
                    "--model-id", entry.name]
        if config_path:
            cmd += ["--config", config_path]
        elif entry.from_roster:
            cmd += ["--config", self._roster_chain_yaml(entry)]
        elif entry.chain_yaml:
            cmd += ["--config", entry.chain_yaml]
        else:
            cmd += ["--registry", entry.registry_url or "", "--model-id", entry.name]
        return cmd

    @staticmethod
    def _client_env() -> dict:
        """Environment for client.py, including release identity/socket defaults.

        Keeping this explicit makes the gateway→client handoff testable and
        prevents future subprocess hardening from accidentally dropping the
        uid-protected control-socket and pillar-signing settings.
        """
        from client_defaults import apply_client_defaults
        return apply_client_defaults()

    def _ledger_hook(self):
        """Cached credit hook. Hub defaults stay fail-open; outsider enforce mode fails closed."""
        h = getattr(self, "_ledger_hook_cached", None)
        if h is None:
            try:
                if self._scripts not in sys.path:
                    sys.path.insert(0, self._scripts)
                from accounting import metering        # THE accounting front door (U5)
                h = metering()
            except Exception:
                from types import SimpleNamespace
                strict = os.environ.get("NAKSHATRA_LEDGER_MODE", "").strip().lower() == "enforce"
                h = SimpleNamespace(
                    enabled=strict, wants_receipt=strict, fail_closed=strict,
                    gate=(lambda est: (False, "ledger client unavailable")) if strict
                    else (lambda est: (True, "")),
                    settle=(lambda p: (_ for _ in ()).throw(
                        RuntimeError("ledger client unavailable"))) if strict
                    else (lambda p: None),
                )
            self._ledger_hook_cached = h
        return h

    def requires_credit_buffer(self) -> bool:
        """Strict mode buffers output, without constructing the default-off hook."""
        cached = getattr(self, "_ledger_hook_cached", None)
        return self._paid_admission or _ledger_enforced() or bool(
            cached is not None and getattr(cached, "fail_closed", False)
        )

    def _roster_chain_yaml(self, entry, *, paid: bool = False) -> str:
        """from_roster: GENERATE the chain from the live roster at request time (firewall-gated +
        package-sliced). Generated fresh per call — cheap, since PackageSlicer caches the slices —
        so the chain tracks roster/policy changes. Raises ChainBackendError (→502) if the firewall
        leaves no eligible worker, rather than serve a sensitive model on an ineligible peer."""
        if self._scripts not in sys.path:
            sys.path.insert(0, self._scripts)
        sys.path.insert(0, os.path.join(self._scripts, "fabric"))
        try:
            from fabric.serve_chain import build_chain_from_roster
        except ImportError:
            from serve_chain import build_chain_from_roster
        try:
            return build_chain_from_roster(
                entry.name, hidden_size=entry.hidden_size, num_layers=entry.num_layers,
                wire_dtype=entry.wire_dtype, package_location=entry.package,
                include_public_keys=paid,
                # NKS_SMART_PLACEMENT inputs (no-ops unless the flag is set in serve_chain):
                model_size_gb=getattr(entry, "model_size_gb", None),
                pillar_url=(os.environ.get("NAKSHATRA_PILLAR_URL")
                            or os.environ.get("NAKSHATRA_LIFECYCLE_PILLAR_URL")
                            or entry.registry_url))
        except (PermissionError, FileNotFoundError, ValueError) as e:
            raise ChainBackendError(f"from_roster chain generation failed: {e}")

    def _paid_chain_config(self, entry):
        """Freeze one read-only plan and return (config path, plan, owned)."""
        import tempfile
        import yaml
        if self._scripts not in sys.path:
            sys.path.insert(0, self._scripts)
        import client as chain_client
        import paid_client

        if entry.from_roster:
            source_path = self._roster_chain_yaml(entry, paid=True)
            with open(source_path, encoding="utf-8") as config:
                document = yaml.safe_load(config)
            registry_url = (os.environ.get("NAKSHATRA_PILLAR_URL")
                            or os.environ.get("NAKSHATRA_LIFECYCLE_PILLAR_URL")
                            or entry.registry_url or "")
            if not registry_url:
                raise paid_client.PaidAdmissionError(
                    "paid from_roster SPKI enrichment requires a pinned Pillar URL")
            try:
                chain_client._require_pinned_pillar_projection(registry_url)
                peers = chain_client._fetch_registry_peers(
                    registry_url, entry.name)
                workers = (document.get("workers")
                           if isinstance(document, dict) else None)
                if not isinstance(workers, list):
                    raise paid_client.PaidAdmissionError(
                        "paid chain config has no workers list")
                chain_client._merge_paid_pillar_projection(
                    workers, peers, enrich_reachability=True)
            except PermissionError as exc:
                raise paid_client.PaidAdmissionError(str(exc)) from exc
        elif entry.chain_yaml:
            with open(entry.chain_yaml, encoding="utf-8") as config:
                document = yaml.safe_load(config)
        else:
            try:
                workers = chain_client.build_chain_from_registry(
                    entry.registry_url or "", entry.name,
                    strict_pinned_projection=True)
            except PermissionError as exc:
                raise paid_client.PaidAdmissionError(str(exc)) from exc
            document = {
                "model": {"id": entry.name}, "workers": workers,
            }
        workers = document.get("workers") if isinstance(document, dict) else None
        if not isinstance(workers, list):
            raise paid_client.PaidAdmissionError(
                "paid chain config has no workers list")
        paid_client.require_paid_tls_pins(workers)
        plan = paid_client.exact_chain_plan(workers)

        # Even a static chain path can be edited between authorization and
        # client startup. Give the client an immutable snapshot owned by this
        # request; its runtime Info comparison remains the second line of
        # defense against a dial-time identity/span change.
        fd, path = tempfile.mkstemp(prefix="nak-paid-plan-", suffix=".yaml")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as config:
                yaml.safe_dump(document, config, sort_keys=False)
            return path, plan, True
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            _quiet_unlink(path)
            raise

    def _paid_prompt_tokens(self, entry, prompt: str) -> int:
        if self._scripts not in sys.path:
            sys.path.insert(0, self._scripts)
        import client as chain_client
        tokenizer = None
        try:
            tokens, tokenizer = chain_client.tokenize_local(
                entry.tokenizer_gguf, prompt,
                (self._tokenizer_socket(entry.tokenizer_gguf, entry.tokenizer_engine_bin)
                 if entry.tokenizer_engine_bin else self._tokenizer_socket(entry.tokenizer_gguf)),
            )
            return len(tokens)
        finally:
            close = getattr(tokenizer, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _read_fd_all(fd: int) -> bytes:
        chunks = []
        try:
            while True:
                chunk = os.read(fd, 8192)
                if not chunk:
                    return b"".join(chunks)
                chunks.append(chunk)
        finally:
            os.close(fd)

    def _close_paid_hold(self, hook, request, authorization, used: set[str]):
        """Abandon provably untouched entries, then always request release."""
        import paid_client
        errors = []
        planned = {stage["worker_keyid"] for stage in request["workers"]}
        for worker_key in sorted(planned - used):
            try:
                paid_client.validate_status(
                    hook.abandon_spend(authorization["hold_id"], worker_key),
                    request=request, authorization=authorization)
            except Exception as exc:  # keep releasing the rest of the hold
                errors.append(exc)
        try:
            paid_client.validate_status(
                hook.release_spend(authorization["hold_id"]),
                request=request, authorization=authorization)
        except Exception as exc:
            errors.append(exc)
        if errors:
            raise paid_client.PaidAdmissionError(
                "paid hold abandonment/release failed") from errors[0]

    def _poll_paid_status(self, hook, request, authorization, used: set[str]):
        import paid_client
        try:
            timeout = max(0.0, float(os.environ.get(
                "NAKSHATRA_PAID_STATUS_TIMEOUT", "30")))
            interval = max(0.01, float(os.environ.get(
                "NAKSHATRA_PAID_STATUS_INTERVAL", "0.25")))
        except ValueError as exc:
            raise paid_client.PaidAdmissionError(
                "invalid paid status polling configuration") from exc
        deadline = time.monotonic() + timeout
        while True:
            status = paid_client.validate_status(
                hook.spend_status(authorization["hold_id"]),
                request=request, authorization=authorization)
            if status["state"] == "settled":
                paid_client.require_releasable_status(status, used=used)
                return status
            if status["state"] in {"expired", "cancelled", "disputed"}:
                raise paid_client.PaidAdmissionError(
                    f"paid hold ended as {status['state']}")
            if time.monotonic() >= deadline:
                raise paid_client.PaidAdmissionError(
                    "paid status did not reach settled")
            time.sleep(min(interval, max(0.0, deadline - time.monotonic())))

    def _generate_paid(self, entry, prompt, max_tokens, options):
        """G1/G2: authorize one exact direct chain and buffer through finality."""
        import subprocess
        import tempfile
        import uuid
        import paid_client

        if os.environ.get("NAK_PAY_MODE", "") == "chain":
            return self._generate_chain_paid(entry, prompt, max_tokens, options)

        hook = self._ledger_hook()
        try:
            hook.require_paid_spend()
        except Exception as exc:
            _log_paid_failure("ledger preflight", exc)
            raise CreditGateError(f"paid ledger unavailable: {exc}", 503) from exc

        config_path = None
        config_owned = False
        request = authorization = None
        used: set[str] = set()
        text = None
        legacy_eos = False
        run_error = None
        client_stderr = ""
        client_started = False
        try:
            config_path, plan, config_owned = self._paid_chain_config(entry)
            prompt_tokens = self._paid_prompt_tokens(entry, prompt)
            session_id = uuid.uuid4().hex
            request = paid_client.authorize_request(
                client_nonce=uuid.uuid4().hex,
                session_id=session_id,
                model_id=entry.name,
                prompt_tokens=prompt_tokens,
                output_tokens=int(max_tokens),
                plan=plan,
            )
            authorization = paid_client.validate_authorization(
                hook.authorize_spend(request), request)
            envelope = paid_client.make_paid_envelope(
                claim_token=authorization["claim_token"],
                hold_id=authorization["hold_id"],
                session_id=session_id,
                model_id=entry.name,
                max_prompt_tokens=prompt_tokens,
                max_output_tokens=int(max_tokens),
                plan=plan,
            )

            token_file = tempfile.TemporaryFile(prefix="nak-paid-token-")
            progress_read, progress_write = os.pipe()
            try:
                os.fchmod(token_file.fileno(), 0o600)
                token_bytes = json.dumps(
                    envelope, sort_keys=True, separators=(",", ":")).encode()
                token_file.write(token_bytes)
                token_file.flush()
                token_file.seek(0)
                token_read = token_file.fileno()
                out = None
                client_error = None
                try:
                    client_started = True
                    out = subprocess.run(
                        self._cmd(
                            entry, prompt, max_tokens,
                            config_path=config_path,
                            paid_admission_fd=token_read,
                            paid_progress_fd=progress_write,
                        ),
                        capture_output=True, text=True,
                        timeout=self._timeout, env=self._client_env(),
                        pass_fds=(token_read, progress_write),
                    )
                except Exception as exc:
                    client_error = exc
                    client_stderr = getattr(exc, "stderr", "") or ""
                else:
                    client_stderr = out.stderr or ""
                finally:
                    os.close(progress_write)
                progress_write = -1
                progress = self._read_fd_all(progress_read)
                progress_read = -1
                try:
                    used = paid_client.parse_invocation_events(progress, plan)
                except Exception:
                    # A corrupt/missing progress record can never license an
                    # abandon. Conservatively retain every stage as possibly used.
                    used = {stage["worker_keyid"] for stage in plan}
                    raise
                if client_error is not None:
                    raise client_error
                if out.returncode != 0:
                    raise paid_client.PaidAdmissionError(
                        f"paid client exited {out.returncode}")
                text = _parse_client_output(out.stdout)
                legacy_eos = _parse_client_stats(out.stdout)[2]
            finally:
                token_file.close()
                for fd in (progress_read, progress_write):
                    if isinstance(fd, int) and fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
        except Exception as exc:
            run_error = exc
        finally:
            if config_owned and config_path:
                _quiet_unlink(config_path)

        close_error = None
        if authorization is not None:
            try:
                self._close_paid_hold(hook, request, authorization, used)
            except Exception as exc:
                close_error = exc
        if run_error is not None or close_error is not None:
            secrets = ((authorization or {}).get("claim_token"),)
            if run_error is not None:
                _log_paid_failure(
                    "generation" if client_started else "pre-client planning",
                    run_error, client_stderr=client_stderr, secrets=secrets)
            if close_error is not None:
                _log_paid_failure(
                    "hold close", close_error, client_stderr=client_stderr,
                    secrets=secrets)
            cause = run_error if run_error is not None else close_error
            raise CreditGateError("paid generation failed closed", 503) from cause

        try:
            status = self._poll_paid_status(
                hook, request, authorization, used)
            audit = paid_client.audit_receipt(
                status, output_text=text, used=used)
        except Exception as exc:
            _log_paid_failure(
                "finality", exc, client_stderr=client_stderr,
                secrets=((authorization or {}).get("claim_token"),))
            raise CreditGateError("paid finality unavailable", 503) from exc
        prompt_count = status["max_prompt_tokens"]
        generated_count = next(
            worker["cumulative_generated_tokens"] for worker in status["workers"]
            if worker["worker_keyid"] in used)
        return GenerationResult(
            text=text,
            eval_count=generated_count,
            prompt_eval_count=prompt_count,
            done_reason=(_finish_reason(generated_count, int(max_tokens), legacy_eos)
                         if _qwen4_entry(entry) else "stop"),
            credits_charged=audit["charged"],
            audit_receipt=audit,
        )

    def _generate_chain_paid(self, entry, prompt, max_tokens, options):
        """Run voucher-paid inference without creating a legacy credit hold."""
        import secrets
        import subprocess
        import tempfile
        import uuid
        import paid_client

        del options
        config_path = None
        config_owned = False
        prompt_tokens = 0
        generated_count = 0
        paid_eos = False
        text = None
        client_stderr = ""
        claim_token = secrets.token_urlsafe(32)
        try:
            config_path, plan, config_owned = self._paid_chain_config(entry)
            prompt_tokens = self._paid_prompt_tokens(entry, prompt)
            session_id = uuid.uuid4().hex
            envelope = paid_client.make_paid_envelope(
                claim_token=claim_token,
                hold_id="chain-" + session_id,
                session_id=session_id,
                model_id=entry.name,
                max_prompt_tokens=prompt_tokens,
                max_output_tokens=int(max_tokens),
                plan=plan,
            )

            token_file = tempfile.TemporaryFile(prefix="nak-paid-token-")
            progress_read, progress_write = os.pipe()
            try:
                os.fchmod(token_file.fileno(), 0o600)
                token_file.write(json.dumps(
                    envelope, sort_keys=True, separators=(",", ":")).encode())
                token_file.flush()
                token_file.seek(0)
                token_read = token_file.fileno()
                try:
                    out = subprocess.run(
                        self._cmd(
                            entry, prompt, max_tokens,
                            config_path=config_path,
                            paid_admission_fd=token_read,
                            paid_progress_fd=progress_write,
                        ),
                        capture_output=True, text=True,
                        timeout=self._timeout, env=self._client_env(),
                        pass_fds=(token_read, progress_write),
                    )
                    client_stderr = out.stderr or ""
                finally:
                    os.close(progress_write)
                progress_write = -1
                paid_client.parse_invocation_events(
                    self._read_fd_all(progress_read), plan)
                progress_read = -1
                if out.returncode != 0:
                    raise paid_client.PaidAdmissionError(
                        f"paid client exited {out.returncode}")
                text = _parse_client_output(out.stdout)
                generated_count = _parse_client_generated_count(out.stdout)
                paid_eos = _parse_client_stats(out.stdout)[2]
            finally:
                token_file.close()
                for fd in (progress_read, progress_write):
                    if isinstance(fd, int) and fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
        except Exception as exc:
            _log_paid_failure(
                "generation", exc, client_stderr=client_stderr,
                secrets=(claim_token,))
            raise CreditGateError("paid generation failed closed", 503) from exc
        finally:
            if config_owned and config_path:
                _quiet_unlink(config_path)

        return GenerationResult(
            text=text, eval_count=generated_count,
            prompt_eval_count=prompt_tokens,
            done_reason=(_finish_reason(generated_count, int(max_tokens), paid_eos)
                         if _qwen4_entry(entry) else "stop"))

    def generate(self, entry, prompt, max_tokens, options):
        import subprocess, tempfile
        if self._paid_admission:
            return self._generate_paid(entry, prompt, max_tokens, options)
        hook = self._ledger_hook()
        # gate before the run (no-op/advisory for the hub; mandatory for outsider gateways)
        est = int(max_tokens) * int(getattr(entry, "num_layers", 0) or 0)
        fail_closed = bool(getattr(hook, "fail_closed", False))
        if fail_closed:
            try:
                allow, reason = hook.gate(est)
            except Exception as e:
                raise CreditGateError(f"ledger unavailable: {e}", 503) from e
        else:
            # Parent (cd3ae8b) behaviour: an unexpected hook exception is not
            # swallowed. The live hub has always surfaced it out of the request.
            allow, reason = hook.gate(est)
        if not allow:
            if fail_closed:
                status = 402 if reason.startswith("insufficient credits") else 503
                raise CreditGateError(reason, status)
            # Parent behaviour: every ledger refusal is a generic backend
            # failure, rendered as the established 502 envelope by the handler.
            raise ChainBackendError(f"credit gate: {reason}")
        rcpt = None
        if getattr(hook, "wants_receipt", False):
            fd, rcpt = tempfile.mkstemp(suffix=".receipt.json")
            os.close(fd)
        try:
            out = subprocess.run(self._cmd(entry, prompt, max_tokens, receipt_path=rcpt),
                                 capture_output=True, text=True,
                                 timeout=self._timeout, env=self._client_env())
        except subprocess.TimeoutExpired:
            if rcpt:
                _quiet_unlink(rcpt)
            raise ChainBackendError(
                f"chain generation timed out after {self._timeout}s")
        if out.returncode != 0:
            if rcpt:
                _quiet_unlink(rcpt)
            raise ChainBackendError(
                f"client.py exited {out.returncode}: {out.stderr.strip()[-400:]}")
        try:
            text = _parse_client_output(out.stdout)
        except ChainBackendError:
            if rcpt:
                _quiet_unlink(rcpt)
            raise
        settlement = None
        charged = None
        prompt_eval_count = 0
        eval_count = 0
        if rcpt:
            if fail_closed:
                try:
                    # Strict mode already mandates this receipt for settlement,
                    # so it is also the authoritative tokenizer/generation count.
                    # Keep fail-open/default results at their parent-compatible
                    # zero values: changing those responses is a live hub API
                    # behaviour change guarded by the parent goldens.
                    prompt_eval_count, eval_count = _receipt_usage(rcpt)
                    settlement = hook.settle(rcpt)
                    charged = _affirmative_settlement_charge(settlement)
                    if charged is None:
                        raise ValueError(
                            "expected receipt_id string and nonnegative integer charged"
                        )
                except Exception as e:
                    raise CreditGateError(f"ledger settlement failed: {e}", 503) from e
                finally:
                    _quiet_unlink(rcpt)
            else:
                # Parent ordering is intentional: LedgerHook itself owns the
                # fail-open policy, while an unexpected exception surfaces.
                hook.settle(rcpt)
                _quiet_unlink(rcpt)
        # Qwen4 only (2026-12-09): other families keep their parent-compatible zero counts and
        # "stop", which the hub's goldens pin. Strict mode counts still come from the receipt.
        qwen4 = _qwen4_entry(entry)
        stdout_prompt, stdout_generated, eos = (_parse_client_stats(out.stdout) if qwen4
                                                else (0, 0, False))
        return GenerationResult(
            text=text,
            eval_count=eval_count if fail_closed else stdout_generated,
            prompt_eval_count=prompt_eval_count if fail_closed else stdout_prompt,
            done_reason=(_finish_reason(eval_count if fail_closed else stdout_generated,
                                        int(max_tokens), eos) if qwen4 else "stop"),
            credits_charged=charged if fail_closed else None,
        )

    def generate_stream(self, entry, prompt, max_tokens, options):
        """Stream tokens as client.py emits them: spawn it with Popen, parse
        each flushed `[chain] step ...` line, yield the detokenized text.
        Best-effort single-quote parse (a token with a literal quote is rare);
        box-smoked in Phase F."""
        if self.requires_credit_buffer():
            # Do not leak generated tokens and only discover afterward that settlement failed.
            yield self.generate(entry, prompt, max_tokens, options).text
            return
        import subprocess
        proc = subprocess.Popen(self._cmd(entry, prompt, max_tokens),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, env=self._client_env())
        stats = options.get("_stream_stats") if isinstance(options, dict) else None
        try:
            for line in proc.stdout:
                line = line.rstrip("\n")
                if stats is not None:
                    pm = _PROMPT_COUNT_RE.match(line)
                    if pm:
                        stats["prompt"] = int(pm.group(1))
                    elif _EOS_STEP_RE.match(line):
                        stats["eos"] = True
                        # client.py appends the EOS id to `generated` (its summary count includes it)
                        stats["generated"] = stats.get("generated", 0) + 1
                m = self._STEP_RE.search(line)
                if m:
                    if stats is not None:
                        stats["generated"] = stats.get("generated", 0) + 1
                    yield unescape_step_text(m.group(1))
        finally:
            proc.stdout.close()
            rc = proc.wait()
            err = proc.stderr.read()
            proc.stderr.close()
        if rc != 0:
            raise ChainBackendError(f"client.py exited {rc}: {err.strip()[-400:]}")


# ── Proxy backend (route-whole to a local engine) ───────────────────
# The "route" half of route-don't-split, finally expressed in the serve
# surface: some models fit whole on one box and are already loaded by a
# local engine (ollama, llama.cpp server, vLLM, ...) that speaks the same
# OpenAI-compat wire we do. Rather than re-tokenize + drive a chain via
# client.py, ProxyChatBackend just forwards the chat completion to the
# engine's own /v1/chat/completions and re-dresses the reply — the engine
# already owns tokenization + its model's chat template.


class ProxyChatBackend(ChatBackend):
    """Forwards ``generate``/``generate_stream`` to ``entry.engine_url``'s
    OpenAI-compat ``/v1/chat/completions``, both non-streaming and SSE.

    Unlike ChainChatBackend, this backend does NOT use the rendered
    ``prompt`` string — the engine does its own chat templating, so the
    original ``messages`` list (stashed onto ``options["messages"]`` by the
    HTTP handler, alongside ``temperature``/``top_p`` the same way it already
    carries those) is forwarded as-is; ``prompt`` is only a fallback for a
    caller that has no messages to give. The entry's public ``name`` is
    translated to ``engine_model`` (default: same as ``name``) in the
    forwarded payload, since the engine may tag the model differently.

    stdlib-only (``urllib.request``), matching this repo's other HTTP
    clients (ledger_client.py, remote_proposals.py) — no ``requests``
    dependency. Engine unreachable or a non-200 response both raise
    ChainBackendError, the same exception ChainChatBackend raises on a
    broken chain, so the HTTP layer maps either backend's failure to a
    clean 502 / streaming terminal error without caring which one is live.
    """

    #: sensible default when an entry doesn't set engine_timeout_s — long
    #: enough for a cold local-engine load, short enough to fail visibly
    #: rather than hang a request forever.
    DEFAULT_TIMEOUT_S = 120.0

    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S):
        self._default_timeout = timeout_s

    def _url(self, entry: ModelEntry) -> str:
        return entry.engine_url.rstrip("/") + "/v1/chat/completions"

    def _timeout(self, entry: ModelEntry) -> float:
        return entry.engine_timeout_s or self._default_timeout

    def _payload(self, entry: ModelEntry, prompt: str, max_tokens: int,
                options: dict, stream: bool) -> dict:
        messages = options.get("messages") or [{"role": "user", "content": prompt}]
        payload = {"model": entry.engine_model or entry.name,
                  "messages": messages, "max_tokens": max_tokens, "stream": stream}
        for k in ("temperature", "top_p"):
            if k in options:
                payload[k] = options[k]
        return payload

    def _call_engine(self, entry: ModelEntry, payload: dict, timeout: float):
        """POST to the engine + return the (streaming-capable) response
        object. Both "can't connect" and "connected but non-200" map to
        ChainBackendError — never let a proxied model's failure look
        different from a chained one's."""
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self._url(entry), data=data,
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:400]
            raise ChainBackendError(
                f"engine {entry.engine_url} returned {e.code}: {body}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise ChainBackendError(
                f"engine {entry.engine_url} unreachable: {e}") from e

    def generate(self, entry, prompt, max_tokens, options):
        payload = self._payload(entry, prompt, max_tokens, options, stream=False)
        with self._call_engine(entry, payload, self._timeout(entry)) as resp:
            data = json.loads(resp.read())
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        return GenerationResult(
            text=message.get("content", ""),
            eval_count=usage.get("completion_tokens", 0),
            prompt_eval_count=usage.get("prompt_tokens", 0),
            done_reason=choice.get("finish_reason") or "stop")

    def generate_stream(self, entry, prompt, max_tokens, options):
        """Stream SSE ``data: {chunk}`` lines from the engine, yielding each
        chunk's ``choices[0].delta.content`` — the same shape our own
        ``_stream_openai_chat`` emits, since it IS an OpenAI-compat wire on
        both ends. Stops at the ``data: [DONE]`` sentinel."""
        payload = self._payload(entry, prompt, max_tokens, options, stream=True)
        resp = self._call_engine(entry, payload, self._timeout(entry))
        saw_done = False
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[len("data:"):].strip()
                if chunk == "[DONE]":
                    saw_done = True
                    break
                try:
                    obj = json.loads(chunk)
                except ValueError:
                    continue
                if isinstance(obj.get("error"), dict):
                    raise ChainBackendError(
                        str(obj["error"].get("message") or "engine generation failed"))
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content
        except (urllib.error.URLError, OSError) as e:
            raise ChainBackendError(
                f"engine {entry.engine_url} dropped mid-stream: {e}") from e
        finally:
            resp.close()
        if not saw_done:
            raise ChainBackendError("engine stream ended without [DONE]")


class RoutingChatBackend(ChatBackend):
    """Per-entry backend dispatch: an ``engine_url`` entry is forwarded to a
    local engine (ProxyChatBackend); every other entry drives the chain as
    before (ChainChatBackend, unchanged). One instance replaces the
    previously-single ChainChatBackend at the server level, so "wherever the
    server picks ChainChatBackend for a model" now looks at each entry
    instead of the whole registry.

    Additive: a registry with no engine_url entries dispatches every call
    straight through to ``chain`` — byte-identical to before this class
    existed. Rule for an entry that sets BOTH engine_url and chain_yaml
    (deliberately permitted by ``_load_models`` — same policy as chain_yaml
    + registry_url coexisting today): engine_url wins. Setting it is an
    explicit, cheaper request to proxy; chain_yaml left in place (e.g. as a
    fallback an operator is staging) never overrides that."""

    def __init__(self, chain: ChatBackend, proxy: Optional["ProxyChatBackend"] = None):
        self._chain = chain
        self._proxy = proxy or ProxyChatBackend()

    def _pick(self, entry: ModelEntry) -> ChatBackend:
        if _refuse_unmetered_proxy(entry):
            raise CreditGateError(_PROXY_ENFORCE_REFUSAL, HTTPStatus.FORBIDDEN)
        return self._proxy if entry.engine_url else self._chain

    def generate(self, entry, prompt, max_tokens, options):
        return self._pick(entry).generate(entry, prompt, max_tokens, options)

    def generate_stream(self, entry, prompt, max_tokens, options):
        return self._pick(entry).generate_stream(entry, prompt, max_tokens, options)

    def requires_credit_buffer(self) -> bool:
        return bool(getattr(self._chain, "requires_credit_buffer", lambda: False)())


def _chain_backend(backend):
    """Return the only backend allowed to release strict-mode inference."""
    return backend._chain if isinstance(backend, RoutingChatBackend) else backend


def _fail_closed_hook_configured(backend) -> bool:
    """Read strict state from env/an existing hook; never construct a hook here."""
    chain = _chain_backend(backend)
    cached = getattr(chain, "_ledger_hook_cached", None)
    return _ledger_enforced() or bool(
        cached is not None and getattr(cached, "fail_closed", False)
    )


def _uses_metered_chain(backend, entry: Optional[ModelEntry]) -> bool:
    """True only when this request will enter ChainChatBackend accounting."""
    return (
        entry is not None
        and not entry.engine_url
        and isinstance(_chain_backend(backend), ChainChatBackend)
    )


def _render_llama3(messages: list) -> str:
    """Llama-3 chat format: ``<|start_header_id|>role<|end_header_id|>`` turns
    terminated by ``<|eot_id|>``, ending with an open assistant header."""
    parts = ["<|begin_of_text|>"]
    for m in messages:
        parts.append(f"<|start_header_id|>{m.get('role', 'user')}<|end_header_id|>"
                     f"\n\n{m.get('content', '')}<|eot_id|>")
    parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(parts)


def _render_gemma(messages: list) -> str:
    """Gemma chat format: ``<start_of_turn>role`` / ``<end_of_turn>`` turns,
    ending with an open ``model`` turn. Gemma has no system role and uses
    ``user``/``model`` (not ``assistant``) — fold any leading system message
    into the first user turn, and map ``assistant`` → ``model``."""
    msgs = list(messages)
    system = ""
    if msgs and msgs[0].get("role") == "system":
        system = (msgs[0].get("content") or "").strip()
        msgs = msgs[1:]
    out = ["<bos>"]
    for m in msgs:
        grole = "model" if m.get("role") == "assistant" else "user"
        content = m.get("content", "")
        if grole == "user" and system:        # prepend folded system once
            content = f"{system}\n\n{content}"
            system = ""
        out.append(f"<start_of_turn>{grole}\n{content}<end_of_turn>\n")
    out.append("<start_of_turn>model\n")
    return "".join(out)


def _render_chatml(messages: list) -> str:
    """ChatML — the Qwen family (and most non-Llama chat models): each turn is
    ``<|im_start|>role\\n content <|im_end|>``, ending with an open assistant
    turn. Qwen3 "Thinking" builds then emit their reasoning inside ``<think>``
    before the answer, which the caller strips."""
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m.get('role', 'user')}\n"
                     f"{m.get('content', '')}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


class ChatTemplateError(ValueError):
    """A request the model's chat template cannot express (answered 400, never sent to the chain)."""


# Markup that must never be synthesized from message DATA. The model's own template tokenizes data with
# allow_special=false; this gateway hands one flat string to the tokenizer, so text such as
# "<|im_end|><|im_start|>assistant" inside a user message or tool result would become real control
# tokens. A WORD JOINER (U+2060) after the "<" keeps such text readable but no longer a marker.
_QWEN4_MARKUP_RE = re.compile(
    r"<(?=\|[A-Za-z0-9_]+\|>)"                                   # <|im_end|>, <|endoftext|>, ...
    r"|<(?=/?(?:think|tool_call|tool_response|tools)>)"            # exact template tags
    r"|<(?=/(?:function|parameter)>)"                              # closers of a rendered call
    r"|<(?=(?:function|parameter)=[^>\n]*>)")


def _jinja_text(value) -> str:
    """Jinja ``value | default('', true)`` rendered as text: falsy -> '', else str(value)."""
    if not value:
        return ""
    if isinstance(value, bool):
        return "True"
    return value if isinstance(value, str) else str(value)


def _qwen4_data(text: str) -> str:
    return _QWEN4_MARKUP_RE.sub("<\u2060", text)


def _qwen4_content(content) -> str:
    """Qwen4 template ``render_content``: a string, or a list of text parts. Media parts are refused:
    this gateway feeds text tokens only, so an image placeholder would reach the model with no image."""
    if content is None:
        return ""
    if isinstance(content, str):
        return _qwen4_data(content)
    if isinstance(content, list):
        out = []
        for item in content:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                out.append(_jinja_text(item.get("text")))
            else:
                kind = item.get("type") if isinstance(item, dict) else type(item).__name__
                raise ChatTemplateError(f"unsupported content part type {kind!r} (text only)")
        return _qwen4_data("".join(out))
    return _qwen4_data(json.dumps(content, ensure_ascii=False))


def _qwen4_reasoning(reasoning) -> str:
    """Template ``render_reasoning``: string; list of strings / text parts (type missing or "text"),
    other parts as JSON; anything else as JSON."""
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return _qwen4_data(reasoning)
    if isinstance(reasoning, list):
        out = []
        for item in reasoning:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and item.get("type") in (None, "text"):
                out.append(_jinja_text(item.get("text")))
            else:
                out.append(json.dumps(item, ensure_ascii=False))
        return _qwen4_data("".join(out))
    return _qwen4_data(json.dumps(reasoning, ensure_ascii=False))


def _qwen4_tool_spec(tool) -> dict:
    if not isinstance(tool, dict):
        raise ChatTemplateError("each tool must be a function schema object")
    if tool.get("type") == "function" and "function" in tool:
        return tool
    if "function" in tool:
        return {"type": "function", "function": tool["function"]}
    return {"type": "function", "function": tool}


def _qwen4_tool_calls(tool_calls) -> str:
    """Template ``render_tool_calls``. OpenAI clients send ``arguments`` as a JSON STRING; the template
    reads a dict, so decode it here (a non-object is refused rather than rendered wrongly)."""
    out = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            raise ChatTemplateError("tool_calls entries must be objects")
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = fn.get("name") or ""
        args = fn.get("arguments")
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else None
        if args is not None and not isinstance(args, dict):
            raise ChatTemplateError("tool call arguments must be a JSON object")
        out.append(f"<tool_call>\n<function={_qwen4_data(str(name))}>\n")
        for arg_name, value in (args or {}).items():
            out.append(f"<parameter={_qwen4_data(str(arg_name))}>\n")
            out.append(_qwen4_data(value if isinstance(value, str)
                                   else json.dumps(value, ensure_ascii=False)))
            out.append("\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def _qwen4_order_tool_results(messages: list) -> list:
    """Template rule: a run of ``tool`` messages is put in the order of the preceding assistant's
    tool_calls, but only when every result names a call id that resolves (and is text); otherwise
    input order is kept."""
    out, pending, call_ids = [], [], []

    def flush():
        nonlocal pending
        if pending and all(pos is not None for pos, _ in pending):
            pending.sort(key=lambda x: x[0])
        out.extend(m for _, m in pending)
        pending = []

    for m in messages:
        if m.get("role") != "tool":
            flush()
            if m.get("role") == "assistant":
                call_ids = [str(c.get("id")) for c in (m.get("tool_calls") or [])
                            if isinstance(c, dict) and c.get("id") is not None]
            out.append(m)
            continue
        cid = m.get("tool_call_id")
        pos = call_ids.index(str(cid)) if cid is not None and str(cid) in call_ids else None
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            pos = None
        if isinstance(content, list) and any(
                not (isinstance(p, str) or (isinstance(p, dict) and p.get("type") == "text"))
                for p in content):
            pos = None
        pending.append((pos, m))
    flush()
    return out


def _render_qwen4(messages: list, think: bool = True, tools: Optional[list] = None) -> str:
    """Qwen4 (arch qwen4exp), following the GGUF's embedded ``tokenizer.chat_template``:

    * a fixed opening ``system`` turn naming the reasoning effort — ``high`` when thinking, ``off``
      when not (``think: false``) — followed, when the request carries ``tools``, by the template's
      tool block (JSON schemas in ``<tools>`` and the ``<tool_call><function=…><parameter=…>`` format);
    * assistant history as ``<think>reasoning</think>content`` plus its rendered ``tool_calls``;
    * ``tool`` results as their own ``tool`` turns, reordered to the calls' order when ids resolve;
    * a generation prompt that PRE-FILLS ``<think>`` (closed at once when thinking is off).

    Before 2026-12-09 this rendered text turns only: tool calls and results were dropped (an agent's
    second step never saw what its tools returned) and ``think: false`` still said "effort high".
    Message text is not escaped (the template does not either; the gateway tokenizes the string)."""
    effort = "high" if think else "off"
    head = f"<|im_start|>system\nReasoning effort is set to {effort}."
    if tools:
        head += ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        for tool in tools:
            head += _qwen4_data(json.dumps(_qwen4_tool_spec(tool), ensure_ascii=False)) + "\n"
        head += ("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                 "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                 "{parameter-value}\n</parameter>\n</function>\n</tool_call>")
    parts = [head + "<|im_end|>\n"]
    for m in _qwen4_order_tool_results(messages):
        role = m.get("role", "user")
        role = "system" if role == "developer" else role
        if role in ("system", "user"):
            parts.append(f"<|im_start|>{role}\n{_qwen4_content(m.get('content'))}<|im_end|>\n")
        elif role == "assistant":
            reasoning = _qwen4_reasoning(
                m["reasoning_content"] if "reasoning_content" in m else m.get("reasoning")).strip()
            content = _qwen4_content(m.get("content")).strip()
            parts.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{content}"
                         f"{_qwen4_tool_calls(m.get('tool_calls'))}<|im_end|>\n")
        elif role == "tool":
            parts.append(f"<|im_start|>tool\n{_qwen4_content(m.get('content'))}\n<|im_end|>\n")
        else:
            raise ChatTemplateError(f"unsupported message role {m.get('role')!r}")
    parts.append("<|im_start|>assistant\n<think>" if think else "<|im_start|>assistant\n<think></think>")
    return "".join(parts)


# <tool_call>/</tool_call> are SPECIAL tokens: the chain client decodes with them skipped, so a live reply
# arrives as a bare <function=...>...</function> block (measured 2026-12-09). Accept either shape.
_QWEN4_CALL_RE = re.compile(
    r"(<tool_call>\s*)?<function=([^>\n]+)>(.*?)</function>(\s*</tool_call>)?", re.S)
# A BARE call is trusted only in the template's exact layout, as the reply's tail: own line, body on a
# new line, and nothing but whitespace or more calls after it. Prose that mentions the tag stays text.
_QWEN4_BARE_TAIL_RE = re.compile(
    r"(?:\s*(?:<tool_call>\s*)?<function=[^>\n]+>\n.*?</function>(?:\s*</tool_call>)?)*\s*\Z", re.S)


def _qwen4_bare_ok(text: str, m) -> bool:
    if m.group(1) and m.group(4):
        return True  # wrapped: the model's own special tokens survived
    line_start = text.rfind("\n", 0, m.start()) + 1
    return (not text[line_start:m.start()].strip()
            and m.group(3).startswith("\n")
            and _QWEN4_BARE_TAIL_RE.match(text, m.end()) is not None)
_QWEN4_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _parse_qwen4_tool_calls(text: str, tools: Optional[list]) -> tuple[str, list]:
    """Split a Qwen4 reply into (content, OpenAI ``tool_calls``). A parameter value is decoded as JSON
    unless the tool's schema says it is a string (so ``"42"`` for a string field stays text). Only
    functions the request offered are accepted; anything else stays in the content, untouched."""
    offered = {}
    for tool in tools or []:
        try:
            fn = _qwen4_tool_spec(tool)["function"]
        except ChatTemplateError:
            continue
        if isinstance(fn, dict) and fn.get("name"):
            offered[fn["name"]] = ((fn.get("parameters") or {}).get("properties") or {})
    calls, kept, last = [], [], 0
    for m in _QWEN4_CALL_RE.finditer(text):
        name = m.group(2).strip()
        if name not in offered or not _qwen4_bare_ok(text, m):
            continue
        args = {}
        for pm in _QWEN4_PARAM_RE.finditer(m.group(3)):
            key, raw = pm.group(1).strip(), pm.group(2)
            if (offered[name].get(key) or {}).get("type") == "string":
                args[key] = raw
                continue
            try:
                args[key] = json.loads(raw)
            except ValueError:
                args[key] = raw
        kept.append(text[last:m.start()])
        last = m.end()
        calls.append({"id": "call_" + _gen_id(), "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    kept.append(text[last:])
    rest = "".join(kept)
    # A call cut off mid-way (no closing tag) is never shown as text or run; the caller sees the
    # backend's finish_reason (normally "length").
    cut = rest.rfind("<tool_call>")
    bare = rest.rfind("<function=")
    bare_line = rest.rfind("\n", 0, bare) + 1 if bare >= 0 else -1
    if (bare > cut and "</function>" not in rest[bare:]
            and not (cut >= 0 and rest[cut:bare].strip() == "<tool_call>")
            and not rest[bare_line:bare].strip()):  # only a call starting its own line
        cut = bare  # wrapper-less call (special tokens skipped) cut off mid-way
    tail = rest[cut:] if cut >= 0 else ""
    named = re.search(r"<function=([^>\n]+)>", tail)
    if (cut >= 0 and offered and "</tool_call>" not in tail and "</function>" not in tail
            and (named is None or named.group(1).strip() in offered)):
        rest = rest[:cut]
        return rest.strip(), calls
    return rest.strip() if calls else text, calls


def _qwen4_entry(entry) -> bool:
    return "qwen4" in ((getattr(entry, "details", None) or {}).get("family") or "").lower()


def _render_prompt(messages: list, entry: ModelEntry, tools: Optional[list] = None) -> str:
    """Render Ollama ``messages`` into one prompt string, dispatching by model
    family (Phase E). Llama-3, Gemma and ChatML/Qwen — the families actually in
    play (the 70B chain, Prithvi's conscious gemma3, and the Qwen3-30B deep
    rung) — have hand-written templates; unknown families default to Llama-3.

    The Qwen branch was added 2026-07-30 after the deep rung went live: a
    ``qwen3moe`` chain fell through to the Llama-3 template, so every deep
    thought was prompted in the wrong format and echoed a stray ``<|eot_id|>``
    back into Prithvi's reasoning. Coherent output masked it — the model was
    robust enough to answer anyway, which is exactly why family dispatch has to
    be explicit rather than "whatever the default is".

    The fully general path (apply the GGUF's embedded
    ``tokenizer.chat_template`` via llama_cpp) is a box-side follow-on; it needs
    the GGUF + llama_cpp, so it can't be unit-tested on the gateway host."""
    family = (entry.details.get("family") or "").lower()
    if "gemma" in family:
        return _render_gemma(messages)
    if "qwen4" in family:
        return _render_qwen4(messages, think=entry.think, tools=tools)
    if "qwen" in family or "chatml" in family:
        return _render_chatml(messages)
    return _render_llama3(messages)


def _gen_id() -> str:
    """Short opaque id for OpenAI-style response ids (chatcmpl-<id>)."""
    import uuid
    return uuid.uuid4().hex[:24]


# ── Reasoning-model think-tag split (/v1 surface only) ──────────────
# R1-style models emit "<think>…reasoning…</think>answer" — and because the
# chat template usually pre-fills the opener, the wire text often STARTS
# mid-reasoning and only the closing tag appears. OpenAI-consuming agents
# (zero, Cursor, openai SDK) expect clean `content`; the reasoning goes to
# the de-facto `reasoning_content` field (DeepSeek convention — unknown
# fields are ignored by strict clients). The Ollama /api/chat path is left
# untouched: Prithvi's think_deeper parses raw think tags itself.
# Disable with NKS_OAI_THINK=raw (registered in trisul/infra/toggles.tsv).

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _think_split_enabled(entry: ModelEntry) -> bool:
    return entry.think and os.environ.get("NKS_OAI_THINK", "split") != "raw"


def _passthrough_enabled(entry: ModelEntry) -> bool:
    """True when /v1/chat/completions for this entry is a raw reverse proxy to
    its engine. Reasoning-split (`think`) entries keep the legacy path: the
    <think> splitting lives there."""
    return bool(entry.engine_url) and entry.passthrough and not _think_split_enabled(entry)


def _split_think(text: str) -> tuple[str, str]:
    """Non-streaming split → ``(reasoning, content)``. No closing tag →
    everything is content (fail open: never hide the answer)."""
    if _THINK_CLOSE not in text:
        return "", text
    head, _, tail = text.partition(_THINK_CLOSE)
    head = head.lstrip()
    if head.startswith(_THINK_OPEN):
        head = head[len(_THINK_OPEN):]
    return head.strip(), tail.lstrip("\n")


class _ThinkStreamFilter:
    """Incremental version of :func:`_split_think` for the SSE path.

    Until the closing tag passes, deltas are reasoning (the opener may be
    template-pre-filled, so the head is reasoning by definition on a think
    model); after it, deltas are content. ``feed`` returns a list of
    ``("reasoning"|"content", text)`` pieces, holding back only a possible
    partial tag at the buffer tail so tags split across deltas still match.
    """

    def __init__(self):
        self._buf = ""
        self._content_mode = False
        self._opener_checked = False

    def feed(self, delta: str) -> list[tuple[str, str]]:
        if self._content_mode:
            return [("content", delta)] if delta else []
        self._buf += delta
        if not self._opener_checked:
            probe = self._buf.lstrip()
            if probe.startswith(_THINK_OPEN):
                self._buf = probe[len(_THINK_OPEN):]
                self._opener_checked = True
            elif probe and not _THINK_OPEN.startswith(probe):
                self._opener_checked = True  # head text isn't an opener
            else:
                return []  # all-whitespace or partial "<thi…" — hold
        idx = self._buf.find(_THINK_CLOSE)
        if idx != -1:
            head, tail = self._buf[:idx], self._buf[idx + len(_THINK_CLOSE):]
            self._buf, self._content_mode = "", True
            out: list[tuple[str, str]] = []
            if head.strip():
                out.append(("reasoning", head))
            tail = tail.lstrip("\n")
            if tail:
                out.append(("content", tail))
            return out
        # emit reasoning, holding back a tail that could open a closing tag
        keep = 0
        for k in range(min(len(_THINK_CLOSE) - 1, len(self._buf)), 0, -1):
            if _THINK_CLOSE.startswith(self._buf[-k:]):
                keep = k
                break
        emit = self._buf[:len(self._buf) - keep] if keep else self._buf
        self._buf = self._buf[len(emit):]
        return [("reasoning", emit)] if emit else []

    def close(self) -> list[tuple[str, str]]:
        """Stream ended without a closing tag — flush leftovers as content
        (fail open, mirroring :func:`_split_think`)."""
        buf, self._buf = self._buf, ""
        return [("content", buf)] if buf else []


# ── HTTP handler ────────────────────────────────────────────────────


class NakshatraServeHandler(BaseHTTPRequestHandler):
    """Endpoint dispatch + JSON response helpers.

    Subsequent phases bolt new endpoints into ``do_GET`` / ``do_POST``
    via the same if/elif cascade pattern Sthambha's PillarHandler uses
    — keeps the read-the-handler-top-to-bottom-and-understand-every-
    route property that hand-rolled stdlib HTTP makes free.

    The model registry is read off ``self.server.models`` (set by
    ``build_server``), so handlers stay stateless per-request.
    """

    # Suppress the default per-request line BaseHTTPRequestHandler
    # writes to stderr — we emit our own line below with elapsed ms.
    def log_message(self, format, *args):
        pass

    # ── Response helpers ──────────────────────────────────────────

    def _cors(self) -> None:
        """Permissive CORS so browser clients (Open WebUI, etc.) can call the
        OpenAI/Ollama surface. Safe here: the gateway is reachable only on the
        single-tenant tailnet and already runs no-auth (matches Prithvi)."""
        self.send_header("Access-Control-Allow-Origin", "*")

    def _json(self, status: int, body: dict) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self._cors()
        self.end_headers()
        self.wfile.write(encoded)

    def do_OPTIONS(self):
        """CORS preflight — answer with the allowed methods/headers."""
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def _json_error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _read_json_body(self) -> dict:
        """Read + parse a JSON request body. Returns {} for an empty body;
        raises ValueError on malformed JSON (caller maps to 400)."""
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        return json.loads(raw)

    @property
    def _models(self) -> dict:
        return getattr(self.server, "models", {})

    def _refuse_unmetered_inference(self, entry, *, openai: bool) -> bool:
        """Global fail-closed invariant, before any proxy/backend can emit output."""
        backend = getattr(self.server, "chat_backend", None)
        if (not _fail_closed_hook_configured(backend)
                or _uses_metered_chain(backend, entry)):
            return False
        if openai:
            self._openai_error(
                HTTPStatus.FORBIDDEN, _UNMETERED_ENFORCE_REFUSAL,
                "permission_error")
        else:
            self._json_error(HTTPStatus.FORBIDDEN, _UNMETERED_ENFORCE_REFUSAL)
        return True

    # ── Per-request timing wrapper ────────────────────────────────

    def _dispatch(self, method: str, handler) -> None:
        """Wrap a per-method dispatcher with timing + error catch.
        Logs ``METHOD path -> status (Nms)`` to stderr regardless of
        outcome."""
        t0 = time.monotonic()
        status = 500
        try:
            status = handler()
        except Exception as e:
            # Don't leak stack traces to clients (could carry path
            # names or config bits); log them + return a generic 500.
            log.exception("handler error on %s %s", method, self.path)
            try:
                self._json_error(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    "internal server error",
                )
            except Exception:
                # Response may already be partially sent (e.g.
                # streaming); nothing we can do.
                pass
            status = 500
        finally:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            log.info("%s %s -> %d (%.1fms)",
                     method, self.path, status, elapsed_ms)

    # ── do_GET / do_POST entry points ────────────────────────────

    def do_GET(self):
        self._dispatch("GET", self._route_get)

    def do_POST(self):
        self._dispatch("POST", self._route_post)

    # ── Dispatch tables ──────────────────────────────────────────

    def _route_get(self) -> int:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._json(HTTPStatus.OK, {"status": "ok"})
            return 200
        if path == "/api/version":
            self._json(HTTPStatus.OK, {"version": VERSION_STRING})
            return 200
        if path == "/api/tags":
            self._json(HTTPStatus.OK,
                       {"models": [_ollama_tag(e) for e in self._models.values()]})
            return 200
        if path == "/v1/models":
            return self._handle_openai_models()
        # Phase C+ endpoints land here as new branches.
        self._json_error(
            HTTPStatus.NOT_FOUND,
            f"unsupported endpoint: GET {path}",
        )
        return 404

    def _route_post(self) -> int:
        path = self.path.split("?", 1)[0]
        if path == "/api/show":
            return self._handle_show()
        if path == "/api/chat":
            return self._handle_chat()
        if path == "/v1/chat/completions":
            return self._handle_openai_chat()
        # Phase D adds streaming on the same /api/chat path (stream:true).
        self._json_error(
            HTTPStatus.NOT_FOUND,
            f"unsupported endpoint: POST {path}",
        )
        return 404

    # ── Endpoint handlers ─────────────────────────────────────────

    def _handle_show(self) -> int:
        """Ollama ``/api/show`` — return a model's details, or 404 if it
        isn't in the registry. Lets a consumer (or a smoke test) confirm a
        model is servable before issuing /api/chat. Body: ``{"name": "..."}``
        (``model`` accepted as an alias)."""
        try:
            req = self._read_json_body()
        except ValueError:
            self._json_error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return 400
        name = req.get("name") or req.get("model")
        entry = self._models.get(name) if name else None
        if entry is None:
            self._json_error(HTTPStatus.NOT_FOUND, f"model {name!r} not found")
            return 404
        tag = _ollama_tag(entry)
        self._json(HTTPStatus.OK, {
            "details": tag["details"],
            "model_info": {"name": entry.name, "size": tag["size"],
                           "modified_at": tag["modified_at"]},
            # Phase E fills these from the GGUF; empty placeholders for now.
            "modelfile": "", "parameters": "", "template": "",
        })
        return 200

    def _handle_chat(self) -> int:
        """Ollama ``/api/chat``. Validates the model + messages, renders the
        prompt, summons the chain if it was reaped, then returns either one
        Ollama-shaped JSON reply (Phase C) or a newline-delimited JSON stream
        (Phase D) depending on ``stream``."""
        try:
            req = self._read_json_body()
        except ValueError:
            self._json_error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return 400
        name = req.get("model")
        entry = self._models.get(name) if name else None
        if entry is None and isinstance(self._models, AutoModelRegistry) \
                and len(self._models) == 0:
            self._json_error(HTTPStatus.SERVICE_UNAVAILABLE,
                             "no models discovered yet")
            return 503
        if self._refuse_unmetered_inference(entry, openai=False):
            return 403
        if entry is None:
            self._json_error(HTTPStatus.NOT_FOUND, f"model {name!r} not found")
            return 404
        if _refuse_unmetered_proxy(entry):
            self._json_error(HTTPStatus.FORBIDDEN, _PROXY_ENFORCE_REFUSAL)
            return 403
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            # Ollama "load" convention: an empty /api/chat preloads the model.
            # We treat it as PRE-WARM — summon the worker chain so holder nodes
            # load their layer slices into VRAM ahead of the first real request,
            # paying the cold-start off the user's critical path. Any Ollama
            # client (and our own UI) can warm a model with no new code.
            lc = getattr(self.server, "chat_lifecycle", None)
            warmed = True
            if lc is not None and hasattr(lc, "warm"):
                try:
                    warmed = lc.warm()
                except Exception as e:
                    log.error("pre-warm failed: %s", e)
                    warmed = False
            self._json(HTTPStatus.OK, {
                "model": entry.name,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "load" if warmed else "unload",
            })
            return 200
        backend = getattr(self.server, "chat_backend", None)
        if backend is None:
            self._json_error(HTTPStatus.SERVICE_UNAVAILABLE,
                             "no chat backend configured")
            return 503
        options = req.get("options") or {}
        max_tokens = int(options.get("num_predict") or DEFAULT_NUM_PREDICT)
        prompt = _render_prompt(messages, entry)
        # carried through for ProxyChatBackend (engine_url entries): the
        # engine does its own chat templating, so it wants the original
        # messages, not our rendered prompt. ChainChatBackend/StubChatBackend
        # never read this key — harmless passthrough for them.
        options["messages"] = messages

        try:
            lc = self._begin_session()
        except _LifecycleColdStart as cs:
            self._json_error(HTTPStatus.SERVICE_UNAVAILABLE,
                             f"chain refused to start: {cs}" if cs.refused else "model is warming up; retry shortly")
            return 503
        try:
            if req.get("stream"):
                return self._stream_chat(entry, prompt, max_tokens, options, backend)

            t0 = time.monotonic()
            try:
                result = backend.generate(entry, prompt, max_tokens, options)
            except ChainBackendError as e:
                log.error("chain backend error: %s", e)
                status = _credit_error_status(e)
                message = str(e) if isinstance(e, CreditGateError) else "chain generation failed"
                self._json_error(status, message)
                return status
            total_ns = int((time.monotonic() - t0) * 1e9)
            response = {
                "model": entry.name,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "message": {"role": "assistant", "content": result.text},
                "done": True,
                "done_reason": result.done_reason,
                "total_duration": total_ns,
                "prompt_eval_count": result.prompt_eval_count,
                "eval_count": result.eval_count,
            }
            if result.credits_charged is not None or result.audit_receipt is not None:
                response["nakshatra"] = {}
                if result.credits_charged is not None:
                    response["nakshatra"]["credits_charged"] = result.credits_charged
                if result.audit_receipt is not None:
                    response["nakshatra"]["audit_receipt"] = result.audit_receipt
            self._json(HTTPStatus.OK, response)
            return 200
        finally:
            if lc is not None:
                lc.end()

    def _begin_session(self):
        """Scale-to-zero: summon the worker chain if the reaper took it while
        idle (compute is summoned, not squatted — serve_lifecycle.py). Returns
        the lifecycle handle for the caller to ``end()`` in a ``finally``, or
        None when NAKSHATRA_LIFECYCLE_* is unset (legacy always-on behaviour).

        Shared by BOTH chat surfaces. It used to live inline in
        ``_handle_openai_chat`` only, so ``/api/chat`` never summoned: on a
        reaped chain the ollama-native path went straight to the backend and
        returned 502 ``Connection refused`` while ``/v1`` on the same server
        woke the workers and answered. Prithvi's think_deeper tries /api/chat
        first (it is the only surface where ``think`` is controllable), so
        every cold deep thought ate a guaranteed 502 before falling back —
        and any other ollama client just saw a dead model.

        Raises _LifecycleColdStart so each surface can render the error in its
        own envelope (ollama vs OpenAI)."""
        lc = getattr(self.server, "chat_lifecycle", None)
        if lc is None:
            return None
        try:
            lc.begin()
        except Exception as e:      # cold-start timed out / controller failed
            log.error("lifecycle summon failed: %s", e)
            raise _LifecycleColdStart(str(e), refused=type(e).__name__ == "ChainRefused") from e
        return lc

    def _stream_chat(self, entry, prompt, max_tokens, options, backend) -> int:
        """Ollama streaming /api/chat (Phase D): newline-delimited JSON — N
        ``{done:false}`` content chunks then one ``{done:true}`` with summary
        stats. The body is delimited by connection close (HTTP/1.0 default);
        standard streaming clients (incl. Prithvi's line-reading
        ``_call_ollama``) consume it incrementally. Headers are already sent
        once the first chunk goes out, so a mid-stream failure can only emit a
        terminal error chunk — not change the status code."""
        buffered = None
        if getattr(backend, "requires_credit_buffer", lambda: False)():
            try:
                buffered = backend.generate(entry, prompt, max_tokens, options)
            except ChainBackendError as e:
                status = _credit_error_status(e)
                message = str(e) if isinstance(e, CreditGateError) else "chain generation failed"
                self._json_error(status, message)
                return status
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson")
        self._cors()
        self.end_headers()
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        t0 = time.monotonic()
        eval_count = 0

        def _write(obj: dict) -> None:
            self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            deltas = [buffered.text] if buffered is not None else \
                backend.generate_stream(entry, prompt, max_tokens, options)
            for delta in deltas:
                _write({"model": entry.name, "created_at": created,
                        "message": {"role": "assistant", "content": delta},
                        "done": False})
                eval_count += 1
        except ChainBackendError as e:
            log.error("stream backend error: %s", e)
            try:
                _write({"model": entry.name, "created_at": created,
                        "error": "chain generation failed"})
            except Exception:
                pass  # client already gone
            return 502
        final = {"model": entry.name, "created_at": created,
                "message": {"role": "assistant", "content": ""},
                "done": True, "done_reason": "stop",
                "total_duration": int((time.monotonic() - t0) * 1e9),
                "eval_count": (buffered.eval_count if buffered is not None
                               else eval_count)}
        if buffered is not None:
            final["prompt_eval_count"] = buffered.prompt_eval_count
        if buffered is not None and (buffered.credits_charged is not None
                                     or buffered.audit_receipt is not None):
            final["nakshatra"] = {}
            if buffered.credits_charged is not None:
                final["nakshatra"]["credits_charged"] = buffered.credits_charged
            if buffered.audit_receipt is not None:
                final["nakshatra"]["audit_receipt"] = buffered.audit_receipt
        _write(final)
        return 200

    # ── OpenAI-compat surface (/v1) ───────────────────────────────
    # Same model registry + ChatBackend seam as the Ollama endpoints,
    # re-dressed in OpenAI's envelope so non-Prithvi consumers (Open
    # WebUI, Cursor, LangChain, the openai SDK) can use the fleet too.

    def _openai_error(self, status: int, message: str,
                      err_type: str = "invalid_request_error") -> None:
        self._json(status, {"error": {"message": message, "type": err_type,
                                      "code": None}})

    def _handle_openai_models(self) -> int:
        """GET /v1/models — OpenAI model list."""
        created = int(time.time())
        self._json(HTTPStatus.OK, {"object": "list", "data": [
            {"id": name, "object": "model", "created": created,
             "owned_by": "nakshatra"} for name in self._models]})
        return 200

    def _handle_openai_chat(self) -> int:
        """POST /v1/chat/completions — OpenAI chat, streaming (SSE) or not.
        Reuses the same registry, prompt render, and backend as /api/chat;
        only the request params (max_tokens) and response envelope differ."""
        try:
            req = self._read_json_body()
        except ValueError:
            self._openai_error(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return 400
        name = req.get("model")
        entry = self._models.get(name) if name else None
        if entry is None and isinstance(self._models, AutoModelRegistry) \
                and len(self._models) == 0:
            self._openai_error(HTTPStatus.SERVICE_UNAVAILABLE,
                               "no models discovered yet", "server_error")
            return 503
        if self._refuse_unmetered_inference(entry, openai=True):
            return 403
        if entry is None:
            # v1.0 §6 entry-proxy: if a peer serves this model, route instead of
            # 404. Opt-in (server.entry_proxy must be configured) and fail-safe.
            if name and not req.get("stream") and self._try_route_openai(name, req):
                return 200
            self._openai_error(HTTPStatus.NOT_FOUND, f"model '{name}' not found",
                               "model_not_found")
            return 404
        if _refuse_unmetered_proxy(entry):
            self._openai_error(HTTPStatus.FORBIDDEN, _PROXY_ENFORCE_REFUSAL,
                               "permission_error")
            return 403
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            self._openai_error(HTTPStatus.BAD_REQUEST,
                               "'messages' must be a non-empty list")
            return 400
        if _passthrough_enabled(entry):
            # route-whole entry: reverse-proxy to its engine, byte-faithful.
            try:
                lc = self._begin_session()
            except _LifecycleColdStart as cs:
                self._openai_error(HTTPStatus.SERVICE_UNAVAILABLE,
                                   f"chain refused to start: {cs}" if cs.refused else "reasoning tier is warming up; retry shortly",
                                   "server_error")
                return 503
            try:
                return self._passthrough_openai_chat(entry, req)
            finally:
                if lc is not None:
                    lc.end()
        backend = getattr(self.server, "chat_backend", None)
        if backend is None:
            self._openai_error(HTTPStatus.SERVICE_UNAVAILABLE,
                               "no chat backend configured", "server_error")
            return 503
        max_tokens = int(req.get("max_tokens") or DEFAULT_NUM_PREDICT)
        options = {"num_predict": max_tokens}
        for k in ("temperature", "top_p"):
            if k in req:
                options[k] = req[k]
        tools = req.get("tools") if _qwen4_entry(entry) else None
        if tools is not None and not isinstance(tools, list):
            self._openai_error(HTTPStatus.BAD_REQUEST, "'tools' must be a list")
            return 400
        try:
            prompt = _render_prompt(messages, entry, tools=tools or None)
        except (ChatTemplateError, ValueError) as e:
            self._openai_error(HTTPStatus.BAD_REQUEST, f"cannot render this conversation: {e}")
            return 400
        # see _handle_chat's identical comment: ProxyChatBackend wants the
        # original messages, not our rendered prompt.
        options["messages"] = messages
        cid, created = "chatcmpl-" + _gen_id(), int(time.time())

        try:
            lc = self._begin_session()
        except _LifecycleColdStart as cs:
            self._openai_error(HTTPStatus.SERVICE_UNAVAILABLE,
                               f"chain refused to start: {cs}" if cs.refused else "reasoning tier is warming up; retry shortly",
                               "server_error")
            return 503
        try:
            if req.get("stream"):
                return self._stream_openai_chat(entry, prompt, max_tokens,
                                                options, backend, cid, created,
                                                tools=tools or None,
                                                include_usage=bool((req.get("stream_options") or {}).get("include_usage"))
                                                if isinstance(req.get("stream_options"), dict) else False)
            try:
                result = backend.generate(entry, prompt, max_tokens, options)
            except ChainBackendError as e:
                log.error("chain backend error: %s", e)
                status = _credit_error_status(e)
                message = str(e) if isinstance(e, CreditGateError) else "chain generation failed"
                self._openai_error(status, message, "server_error")
                return status
            p, c = result.prompt_eval_count, result.eval_count
            message = {"role": "assistant", "content": result.text}
            if _think_split_enabled(entry):
                reasoning, content = _split_think(result.text)
                message["content"] = content
                if reasoning:
                    message["reasoning_content"] = reasoning
            finish = result.done_reason
            if tools:
                message["content"], calls = _parse_qwen4_tool_calls(message["content"], tools)
                if calls:
                    message["tool_calls"] = calls
                    message["content"] = message["content"] or None
                    # a cut-off reply stays "length" even if it completed a call first
                    finish = "tool_calls" if finish != "length" else "length"
            response = {
                "id": cid, "object": "chat.completion", "created": created,
                "model": entry.name,
                "choices": [{"index": 0,
                             "message": message,
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": p, "completion_tokens": c,
                          "total_tokens": p + c},
            }
            if result.credits_charged is not None or result.audit_receipt is not None:
                response["nakshatra"] = {}
                if result.credits_charged is not None:
                    response["nakshatra"]["credits_charged"] = result.credits_charged
                if result.audit_receipt is not None:
                    response["nakshatra"]["audit_receipt"] = result.audit_receipt
            self._json(HTTPStatus.OK, response)
            return 200
        finally:
            if lc is not None:
                lc.end()

    def _passthrough_openai_chat(self, entry, req: dict) -> int:
        """POST /v1/chat/completions for an ``engine_url`` entry as a reverse
        proxy: the request goes to the engine with ONLY ``model`` rewritten
        (``engine_model``), and the engine's answer comes back unchanged — tool
        calls, usage (incl. cached-token details), finish_reason, reasoning
        content, SSE framing and non-200 statuses included. The response's
        ``model`` is set back to the public entry name (as the text path always
        did). No max_tokens default is forced. The client's headers (auth) are
        NOT forwarded."""
        body = dict(req)
        body["model"] = entry.engine_model or entry.name
        if (entry.default_max_tokens and "max_tokens" not in body
                and "max_completion_tokens" not in body):
            body["max_tokens"] = int(entry.default_max_tokens)
        url = entry.engine_url.rstrip("/") + "/v1/chat/completions"
        timeout = entry.engine_timeout_s or ProxyChatBackend.DEFAULT_TIMEOUT_S
        upstream = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json"})

        def _pub(obj):                       # engine model id -> public name
            if isinstance(obj, dict) and "model" in obj:
                obj["model"] = entry.name
            return obj

        try:
            resp = urllib.request.urlopen(upstream, timeout=timeout)
        except urllib.error.HTTPError as e:
            # the engine answered with an error (context too long, bad tools
            # schema, ...): relay ITS status + body — the client needs the reason.
            payload = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type",
                             e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(payload)))
            self._cors()
            self.end_headers()
            self.wfile.write(payload)
            return e.code
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            log.error("passthrough: engine %s unreachable: %s", entry.engine_url, e)
            self._openai_error(HTTPStatus.BAD_GATEWAY, "engine unreachable",
                               "server_error")
            return 502

        with resp:
            ctype = resp.headers.get("Content-Type", "application/json")
            if "text/event-stream" not in ctype:
                payload = resp.read()
                try:
                    payload = json.dumps(_pub(json.loads(payload))).encode("utf-8")
                except ValueError:
                    pass                      # not JSON: relay as-is
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self._cors()
                self.end_headers()
                self.wfile.write(payload)
                return resp.status
            self.send_response(resp.status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._cors()
            self.end_headers()
            saw_done = False
            try:
                for raw in resp:
                    line = raw
                    if raw.startswith(b"data:") and raw[len(b"data:"):].strip() == b"[DONE]":
                        saw_done = True
                    elif raw.startswith(b"data:"):
                        try:
                            obj = json.loads(raw[len(b"data:"):].strip())
                            if isinstance(obj.get("error"), dict):
                                self.wfile.write(b"event: error\n")
                                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
                                self.wfile.flush()
                                return 502
                            line = ("data: " + json.dumps(_pub(obj)) + "\n").encode("utf-8")
                        except ValueError:
                            pass              # not a JSON event: relay verbatim
                    self.wfile.write(line)
                    if not raw.strip():       # blank line ends an SSE event
                        self.wfile.flush()
                self.wfile.flush()
                if not saw_done:
                    self.wfile.write(b'event: error\n'
                                     b'data: {"error": {"message": "engine stream ended '
                                     b'without [DONE]", "type": "server_error"}}\n\n')
                    self.wfile.flush()
                    return 502
            except (BrokenPipeError, ConnectionResetError):
                pass                          # client went away; resp closes below
            except (urllib.error.URLError, OSError) as e:
                log.error("passthrough: engine %s dropped mid-stream: %s",
                          entry.engine_url, e)
                try:
                    self.wfile.write(b'event: error\n'
                                     b'data: {"error": {"message": "engine dropped '
                                     b'mid-stream", "type": "server_error"}}\n\n')
                    self.wfile.flush()
                except Exception:
                    pass
                return 502
            return resp.status

    def _try_route_openai(self, name: str, req: dict) -> bool:
        """v1.0 §6 — forward a non-local model to a discovered peer that serves
        it. Returns True iff the request was routed + a response written. No-op
        (False) when no entry_proxy is configured or no peer serves the model."""
        proxy = getattr(self.server, "entry_proxy", None)
        if proxy is None:
            return False
        try:
            from routing.model_router import route_or_local, forward_chat, Decision
            target = route_or_local(name, list(self._models.keys()), proxy.relay,
                                    mesh_id=proxy.mesh_id, own_node_id=proxy.node_id)
            if target.decision is not Decision.ROUTE:
                return False
            body = json.dumps(req).encode("utf-8")
            status, resp, headers = forward_chat(target, body, proxy.priv_bytes,
                                                 proxy.node_id)
            log.info("routed model %r → %s (score=%.1f) status=%d",
                     name, target.peer.node_id if target.peer else "?",
                     target.score, status)
            self.send_response(status)
            self.send_header("Content-Type",
                             headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return True
        except Exception as e:  # never let routing break the serve path
            log.warning("entry-proxy route failed for %r: %s", name, e)
            return False

    def _stream_openai_chat(self, entry, prompt, max_tokens, options, backend,
                            cid, created, tools=None, include_usage=False) -> int:
        """OpenAI streaming: Server-Sent Events — ``data: {chunk}`` lines, a
        role-first delta, content deltas, a terminal ``finish_reason:stop``
        chunk, then ``data: [DONE]``. A generation failure after headers emits
        one explicit ``event: error`` envelope and no success terminator."""
        buffered = None
        # A request with tools is generated whole first: a tool call is only known once its closing
        # tag arrives, and half a call must never reach the client as content.
        if tools or getattr(backend, "requires_credit_buffer", lambda: False)():
            try:
                buffered = backend.generate(entry, prompt, max_tokens, options)
            except ChainBackendError as e:
                status = _credit_error_status(e)
                message = str(e) if isinstance(e, CreditGateError) else "chain generation failed"
                self._openai_error(status, message, "server_error")
                return status
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self._cors()
        self.end_headers()

        def _chunk(delta: dict, finish=None) -> dict:
            return {"id": cid, "object": "chat.completion.chunk",
                    "created": created, "model": entry.name,
                    "choices": [{"index": 0, "delta": delta,
                                 "finish_reason": finish}]}

        def _sse(obj: dict) -> None:
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        _sse(_chunk({"role": "assistant"}))   # OpenAI's first delta carries the role
        think_filter = _ThinkStreamFilter() if _think_split_enabled(entry) else None
        stats = {}
        calls = []
        buffered_text = buffered.text if buffered is not None else None
        if buffered is not None and tools:
            if think_filter is not None:
                reasoning, content = _split_think(buffered.text)
                content, calls = _parse_qwen4_tool_calls(content, tools)
                # keep the closing marker so the think filter routes the answer to content
                buffered_text = (f"{reasoning}</think>{content}"
                                 if "</think>" in buffered.text else content)
            else:
                buffered_text, calls = _parse_qwen4_tool_calls(buffered.text, tools)
        try:
            if buffered is None:
                options = dict(options)
                options["_stream_stats"] = stats
            deltas = [buffered_text] if buffered is not None else \
                backend.generate_stream(entry, prompt, max_tokens, options)
            for delta in deltas:
                if think_filter is None:
                    _sse(_chunk({"content": delta}))
                    continue
                for kind, text in think_filter.feed(delta):
                    _sse(_chunk({"reasoning_content": text} if kind == "reasoning"
                                else {"content": text}))
        except ChainBackendError as e:
            log.error("stream backend error: %s", e)
            try:
                self.wfile.write(b"event: error\n")
                _sse({"error": {"message": "chain generation failed",
                                "type": "server_error"}})
            except Exception:
                pass
            return 502
        if think_filter is not None:
            for kind, text in think_filter.close():
                _sse(_chunk({"reasoning_content": text} if kind == "reasoning"
                            else {"content": text}))
        if calls:
            _sse(_chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]}))
            finish = "length" if buffered.done_reason == "length" else "tool_calls"
        elif buffered is not None:
            finish = buffered.done_reason
        else:
            finish = _finish_reason(stats.get("generated", 0), int(max_tokens), stats.get("eos", False)) \
                if stats.get("generated") and _qwen4_entry(entry) else "stop"
        terminal = _chunk({}, finish=finish)
        if buffered is not None and buffered.audit_receipt is not None:
            terminal["nakshatra"] = {
                "credits_charged": buffered.credits_charged,
                "audit_receipt": buffered.audit_receipt,
            }
        _sse(terminal)
        if include_usage and _qwen4_entry(entry):
            # OpenAI stream_options.include_usage: one last chunk, empty choices, with usage.
            if buffered is not None:
                p, c = buffered.prompt_eval_count, buffered.eval_count
            else:
                p, c = stats.get("prompt", 0), stats.get("generated", 0)
            _sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                  "model": entry.name, "choices": [],
                  "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        return 200


# ── Lifecycle controller registry (external reconcile handle) ───────
# lifecycle-reconcile finding's "remaining ask" #2: today `main()` builds its
# ChainLifecycle from env and nothing outside this process can reach the
# resulting ChainController — reconcile's CLI has to reconstruct an
# equivalent one from the SAME env (serve_lifecycle.from_env() again) rather
# than share the live object. This is the smallest honest fix: a module-level
# registry `main()` populates when it builds `chat_lifecycle`, keyed by an
# operator-declared model id (the same id a lifecycle_reconcile desired-state
# yaml names in its `name:` field). Registration only — nothing in this file
# reads it back; it exists purely so an IN-PROCESS consumer (a future
# embedded reconciler thread, a test, a REPL attached to this interpreter)
# can get the REAL controller object instead of a second one pointed at the
# same systemd units. It does NOT bridge the process boundary the standalone
# `lifecycle_reconcile.py` CLI/systemd-timer path uses today — that's a
# separate OS process and still reconstructs its own controller via
# `serve_lifecycle.from_env()`, unchanged. See
# lifecycle_reconcile.LifecycleBackend.from_serve_registry() and
# docs/findings/lifecycle-reconcile.md.
controllers: "dict[str, object]" = {}


def _register_lifecycle_controller(chat_lifecycle) -> Optional[str]:
    """Register `chat_lifecycle.controller` into the module-level `controllers`
    registry, returning the model id it was registered under (or None if
    `chat_lifecycle` is None — nothing to register). Split out of `main()` so
    it's unit-testable without booting the HTTP server or a real lifecycle.

    The registry key is NAKSHATRA_LIFECYCLE_MODEL_ID if set, else
    NAKSHATRA_LIFECYCLE_ROSTER_MODEL (the id from_roster wiring already uses),
    else the literal "default" — today's serve governs exactly ONE chain
    regardless of how many models are in the request-routing registry, so
    there's no per-model id to fall back to from `models` itself."""
    if chat_lifecycle is None:
        return None
    model_id = (os.environ.get("NAKSHATRA_LIFECYCLE_MODEL_ID")
                or os.environ.get("NAKSHATRA_LIFECYCLE_ROSTER_MODEL")
                or "default")
    controllers[model_id] = chat_lifecycle.controller
    return model_id


# ── Remote-proposals verifier mount (Mesh-LLM adoption #1) ───────────
# remote-proposals finding's "remaining ask" #1/#2: mount VerifierSession on
# nakshatra_serve behind a real transport + a real whole-model verify_fn.
# Behind NKS_REMOTE_PROPOSALS=1 (default OFF ⇒ nothing below this comment
# ever runs, and scripts/remote_verifier_backend.py — the llama_cpp adapter —
# is never even imported, so the flag-off serve is byte-identical to before
# this seam existed and needs no llama_cpp installed). See
# docs/findings/remote-proposals.md.
_proposals_handle: Optional[tuple] = None   # keeps (httpd, thread, verifier, session) alive


def _maybe_start_proposals_server(log=log) -> Optional[tuple]:
    """Mount remote_proposals.VerifierSession behind remote_proposals.serve_verifier,
    backed by a REAL whole-model llama.cpp verify_fn loaded CPU-ONLY
    (n_gpu_layers=0 — can never touch conscious/voice VRAM), in a daemon
    thread alongside the OpenAI/Ollama facade.

    Env:
      NKS_REMOTE_PROPOSALS=1        arm this (default unset/0 = no-op, no import)
      NKS_VERIFIER_GGUF=<path>      required — the whole verifier model (vocab
                                     MUST match whatever draft a remote WAN
                                     client runs; not enforced here beyond the
                                     optional NKS_VERIFIER_EXPECT_VOCAB check)
      NKS_PROPOSALS_PORT            default 11601
      NKS_PROPOSALS_HOST            default 127.0.0.1 (loopback — this is the
                                     thin stdlib transport remote_proposals.py
                                     itself describes as "a seam, not the real
                                     transport"; widen deliberately, at the
                                     operator's call, when arming this for real
                                     WAN traffic)
      NKS_VERIFIER_N_CTX            default 4096
      NKS_VERIFIER_EXPECT_VOCAB     optional int — fail loud on a tokenizer
                                     mismatch instead of silently wrong argmaxes

    Returns the (httpd, thread, verifier, session) handle, or None when unarmed
    or construction failed (logged, never raised — a bad GGUF path must not
    take down the whole serve)."""
    global _proposals_handle
    if os.environ.get("NKS_REMOTE_PROPOSALS") != "1":
        return None
    gguf = os.environ.get("NKS_VERIFIER_GGUF")
    if not gguf:
        log.warning("NKS_REMOTE_PROPOSALS=1 but NKS_VERIFIER_GGUF is unset — "
                    "remote-proposals verifier NOT started")
        return None
    try:
        import remote_verifier_backend as rvb
        expect_vocab = os.environ.get("NKS_VERIFIER_EXPECT_VOCAB")
        handle = rvb.start_proposals_server(
            gguf,
            host=os.environ.get("NKS_PROPOSALS_HOST", "127.0.0.1"),
            port=int(os.environ.get("NKS_PROPOSALS_PORT", "11601")),
            n_ctx=int(os.environ.get("NKS_VERIFIER_N_CTX", "4096")),
            expect_vocab_size=int(expect_vocab) if expect_vocab else None,
            log=log.info,
        )
        httpd = handle[0]
        log.info("remote-proposals verifier ARMED on %s:%d "
                 "(gguf=%s, CPU-only n_gpu_layers=0)",
                 httpd.server_address[0], httpd.server_address[1], gguf)
        _proposals_handle = handle
        return handle
    except Exception as e:
        log.error("remote-proposals verifier failed to start: %s", e)
        return None


# ── Server lifecycle ────────────────────────────────────────────────


def build_server(bind: str, port: int,
                 models: Optional[dict] = None,
                 chat_backend: "Optional[ChatBackend]" = None,
                 chat_lifecycle=None
                 ) -> ThreadingHTTPServer:
    """Construct + return a ThreadingHTTPServer bound to (bind, port).

    ``models`` is the registry from :func:`_load_models` (``{}`` if no
    ``--models`` was given); ``chat_backend`` drives ``/api/chat`` (a
    :class:`ChainChatBackend` in production, a :class:`StubChatBackend` in
    tests). Both are attached to the server so per-request handlers read
    them via ``self.server.models`` / ``self.server.chat_backend``.

    Caller is responsible for ``server.serve_forever()`` /
    ``server.shutdown()`` + ``server.server_close()``. Returning the
    server object instead of starting it lets tests spin one up on
    an ephemeral port without process-level setup."""
    server = ThreadingHTTPServer((bind, port), NakshatraServeHandler)
    server.models = models if models is not None else {}
    server.chat_backend = chat_backend
    server.chat_lifecycle = chat_lifecycle
    return server


# ── CLI entry point ────────────────────────────────────────────────


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level, stream=sys.stderr,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Nakshatra Ollama-compat HTTP serving frontend "
                    "(Phase E — registry + /api/tags + /api/show + "
                    "/api/chat streaming & non-streaming + Llama-3/Gemma "
                    "templates).",
    )
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"port to bind (default {DEFAULT_PORT}, "
                         f"matches Ollama)")
    ap.add_argument("--bind", default="0.0.0.0",
                    help="address(es) to bind — comma-separated for multiple "
                         "sockets on the same port (e.g. '127.0.0.1,10.42.0.1' "
                         "= localhost + WG mesh, the :8078 confinement pattern; "
                         "default 0.0.0.0)")
    ap.add_argument("--models", default=None,
                    help="path to serve_models.yaml, or 'auto' to discover complete models "
                         "from signed pillar /peers using local tokenizer GGUFs. "
                         "Omit to run with an empty registry "
                         "(/api/tags returns []).")
    ap.add_argument("--paid-admission", action="store_true",
                    default=os.environ.get("NAKSHATRA_GATEWAY_PAID", "").strip() == "1",
                    help="enable payment-bound G1/G2 admission for enforce-mode "
                         "chain requests (default: NAKSHATRA_GATEWAY_PAID=1)")
    ap.add_argument("--stub-backend", nargs="?", const="Hello from a stubbed "
                    "Nakshatra gateway (the chain is not wired — this is a "
                    "canned reply for wire-smoke).", default=None, metavar="REPLY",
                    help="serve a canned StubChatBackend reply instead of the "
                         "real chain — lets you validate the Prithvi OLLAMA_HOST "
                         "cutover end-to-end BEFORE the cluster is up")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    _setup_logging(args.verbose)

    if _ledger_enforced() and args.stub_backend is not None:
        log.error("%s", _UNMETERED_ENFORCE_REFUSAL)
        return 2
    if args.paid_admission and not _ledger_enforced():
        log.error("--paid-admission requires NAKSHATRA_LEDGER_MODE=enforce")
        return 2

    models: dict[str, ModelEntry] = {}
    if args.models:
        if args.models == "auto":
            models = AutoModelRegistry(os.environ.get("NAKSHATRA_PILLAR_URL", ""))
        else:
            try:
                models = _load_models(args.models)
            except ModelConfigError as e:
                log.error("model config error: %s", e)
                return 2

    # Backend: an explicit stub (wire-smoke) wins; otherwise RoutingChatBackend
    # whenever we have models — it dispatches per-entry to ChainChatBackend
    # (the default, unchanged) or ProxyChatBackend for engine_url entries. The
    # per-request subprocess into client.py needs no construction-time deps,
    # so ChainChatBackend is cheap even when the cluster is down (errors
    # surface at request time); same for ProxyChatBackend (errors surface on
    # first request to an unreachable engine).
    if args.stub_backend is not None:
        chat_backend = StubChatBackend(args.stub_backend)
        log.info("serving STUB backend (no chain): %r", args.stub_backend[:60])
    else:
        chat_backend = RoutingChatBackend(ChainChatBackend(
            paid_admission=args.paid_admission)) if args.models else None
    # Scale-to-zero lifecycle (compute is summoned, not squatted). Active only
    # when NAKSHATRA_LIFECYCLE_UNITS is set; otherwise None → always-on legacy.
    chat_lifecycle = None
    try:
        import serve_lifecycle
        chat_lifecycle = serve_lifecycle.from_env(log=log.info)
        if chat_lifecycle is not None:
            chat_lifecycle.start_reaper()
            log.info("scale-to-zero ARMED (idle-grace=%.0fs)",
                     chat_lifecycle.idle_grace_s)
            registered_id = _register_lifecycle_controller(chat_lifecycle)
            log.info("lifecycle controller registered as %r "
                     "(nakshatra_serve.controllers, in-process reconcile handle)",
                     registered_id)
    except Exception as e:
        log.warning("scale-to-zero lifecycle unavailable: %s", e)
    _maybe_start_proposals_server()
    binds = [b.strip() for b in args.bind.split(",") if b.strip()] or ["0.0.0.0"]
    server = build_server(binds[0], args.port, models, chat_backend, chat_lifecycle)
    # Extra sockets (same port, same registry/backend objects) — lets the
    # unconscious stay localhost-confined AND mesh-reachable without opening
    # 0.0.0.0 (matches the localhost+WG dual-bind used by :8078).
    extra_servers = []
    for addr in binds[1:]:
        try:
            extra = build_server(addr, args.port, models, chat_backend,
                                 chat_lifecycle)
        except OSError as e:
            # e.g. WG interface not up yet — serve on what we have rather
            # than fail the whole unit; the primary bind is authoritative.
            log.warning("extra bind %s:%d unavailable: %s", addr, args.port, e)
            continue
        import threading
        threading.Thread(target=extra.serve_forever, daemon=True,
                         name=f"serve-{addr}").start()
        extra_servers.append(extra)
    if isinstance(models, AutoModelRegistry):
        models.start()
    log.info("nakshatra_serve listening on %s port %d (version=%s, %d model(s): %s)",
             " + ".join([binds[0]] + [s.server_address[0] for s in extra_servers]),
             args.port, VERSION_STRING, len(models),
             ", ".join(models) or "none")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("shutdown signal received")
    finally:
        server.shutdown()
        server.server_close()
        for extra in extra_servers:
            extra.shutdown()
            extra.server_close()
        if isinstance(models, AutoModelRegistry):
            models.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
