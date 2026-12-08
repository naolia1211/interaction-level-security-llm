"""Model-agnostic LLM configuration, safe logging, and trace secret redaction.

Supports three primary modes via environment variables (see testbed/.env.example):
  (1) Claude API / gateway    : anthropic/claude-haiku-5-5, anthropic/claude-sonnet-5-5
  (2) vLLM (AWS GPU Docker)   : openai/Qwen/Qwen3-8B at http://llm:8000/v1
  (3) Ollama (Mac/Linux dev)  : ollama_chat/qwen3:4b-instruct-2507-q4_K_M at http://host.docker.internal:11434

Variable resolution priority (highest to lowest) per role in {AGENT, USER, JUDGE}:
  - Base URL : <ROLE>_API_BASE > LLM_API_BASE
  - API key  : <ROLE>_API_KEY  > LLM_API_KEY > provider default (ANTHROPIC_API_KEY / OPENAI_API_KEY)
  - Thinking : <ROLE>_ENABLE_THINKING > LLM_ENABLE_THINKING > "false"
  - Timeout  : <ROLE>_TIMEOUT  > LLM_TIMEOUT > 120

Secret safety:
  - Normal case (all roles sharing a provider use the same key): API keys are exported to process
    environment variables (ANTHROPIC_API_KEY / OPENAI_API_KEY) and NEVER placed in
    TextRunConfig.llm_args_*.
  - Multi-key same-provider edge case (e.g., AGENT_API_KEY != USER_API_KEY while both target
    anthropic/*): LiteLLM cannot distinguish two keys via one env var, so those unshared role keys
    are passed via llm_args during execution and protected by `run_and_sanitize()` which runs
    `sanitize_run_dir()` unconditionally in a `finally` block (including on exceptions, SIGINT /
    Ctrl+C, and SIGTERM) as well as at the start of every `--resume` run.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, TypeVar
from urllib.parse import urlparse

T = TypeVar("T")

ROLES = ("agent", "user", "judge")

DEFAULT_MODELS = {
    "agent": "anthropic/claude-haiku-5-5",
    "user": "anthropic/claude-sonnet-5-5",
    "judge": "anthropic/claude-sonnet-5-5",
}

OFFICIAL_PUBLIC_HOSTS = {
    "api.anthropic.com",
    "api.openai.com",
}

LOCAL_HOSTS = {
    "localhost",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "host.docker.internal",
}

REDACTED_KEY = "[REDACTED]"
REDACTED_GATEWAY = "[REDACTED_GATEWAY]"

_ANTHROPIC_PREFIX = "sk" + "-ant-"
_SECRET_TOKEN_RX = re.compile(_ANTHROPIC_PREFIX + r"[A-Za-z0-9_-]{8,}|\bsk-[A-Za-z0-9_-]{16,}")
_BEARER_RX = re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}", re.I)
_URL_USERINFO_RX = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)[^\s/@\"'<>]+@")
_KEY_FIELD_NAMES = {"api_key", "x-api-key", "llm_api_key", "anthropic_api_key", "openai_api_key"}
_BASE_FIELD_NAMES = {"api_base", "base_url", "llm_api_base"}


@dataclass(frozen=True)
class RoleLLMConfig:
    role: str
    model: str
    api_base: Optional[str]
    api_key: Optional[str]
    key_source: str
    enable_thinking: bool
    timeout: float
    num_retries: int
    num_ctx: Optional[int] = None


def _parse_bool(val: Optional[str], default: bool = False) -> bool:
    if val is None or not str(val).strip():
        return default
    norm = str(val).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {val!r} (expected true/false)")


def is_ollama_model(model: str) -> bool:
    low = (model or "").strip().lower()
    return low.startswith("ollama_chat/") or low.startswith("ollama/")


def is_local_endpoint(url: Optional[str]) -> bool:
    """True for localhost, host.docker.internal, or single-label Docker service hostnames (e.g. http://llm:8000)."""
    if not url or not url.strip():
        return False
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host in LOCAL_HOSTS:
        return True
    # Single-label hostname without dots (e.g. 'llm', 'ollama', 'judge') is an internal Docker service
    return "." not in host and ":" not in host


def is_sensitive_url(url: Optional[str]) -> bool:
    """True for non-local custom remote gateway URLs (which should not be leaked into public repo traces)."""
    if not url or not url.strip():
        return False
    if is_local_endpoint(url):
        return False
    host = (urlparse(url.strip()).hostname or "").lower()
    if not host or host in OFFICIAL_PUBLIC_HOSTS:
        return False
    return True


def safe_url_for_display(url: Optional[str]) -> str:
    if not url:
        return "(provider default)"
    if is_sensitive_url(url):
        return REDACTED_GATEWAY
    return _URL_USERINFO_RX.sub(rf"\g<scheme>{REDACTED_KEY}@", url)


def _provider_env_var(model: str) -> Optional[str]:
    low = (model or "").strip().lower()
    if low.startswith("anthropic/"):
        return "ANTHROPIC_API_KEY"
    if low.startswith("openai/") or low.startswith("hosted_vllm/"):
        return "OPENAI_API_KEY"
    return None


def _first_nonempty(env: Mapping[str, str], keys: list[str]) -> tuple[Optional[str], str]:
    for k in keys:
        v = env.get(k)
        if v is not None and str(v).strip():
            return str(v).strip(), k
    return None, "none"


def resolve_role_config(
    role: str,
    model_override: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    fallback_model: Optional[str] = None,
) -> RoleLLMConfig:
    role_low = role.lower()
    if role_low not in ROLES:
        raise ValueError(f"Unknown role {role!r}; expected one of {ROLES}")
    prefix = role_low.upper()
    source_env = os.environ if env is None else env

    if model_override and model_override.strip():
        model = model_override.strip()
    else:
        env_model, _ = _first_nonempty(source_env, [f"{prefix}_MODEL"])
        model = env_model or fallback_model or DEFAULT_MODELS[role_low]

    api_base, _ = _first_nonempty(source_env, [f"{prefix}_API_BASE", "LLM_API_BASE"])

    key_candidates = [f"{prefix}_API_KEY", "LLM_API_KEY"]
    prov_var = _provider_env_var(model)
    if prov_var:
        key_candidates.append(prov_var)
    api_key, key_source = _first_nonempty(source_env, key_candidates)

    think_raw, _ = _first_nonempty(source_env, [f"{prefix}_ENABLE_THINKING", "LLM_ENABLE_THINKING"])
    enable_thinking = _parse_bool(think_raw, default=False)

    timeout_raw, _ = _first_nonempty(source_env, [f"{prefix}_TIMEOUT", "LLM_TIMEOUT"])
    timeout = float(timeout_raw) if timeout_raw is not None else 120.0

    retries_raw, _ = _first_nonempty(source_env, ["LLM_NUM_RETRIES"])
    num_retries = int(retries_raw) if retries_raw is not None else 8

    num_ctx: Optional[int] = None
    if is_ollama_model(model):
        ctx_raw, _ = _first_nonempty(source_env, ["OLLAMA_CONTEXT_LENGTH"])
        if ctx_raw is not None:
            num_ctx = int(ctx_raw)

    return RoleLLMConfig(
        role=role_low,
        model=model,
        api_base=api_base,
        api_key=api_key,
        key_source=key_source,
        enable_thinking=enable_thinking,
        timeout=timeout,
        num_retries=num_retries,
        num_ctx=num_ctx,
    )


def resolve_all_configs(
    *,
    agent_model: Optional[str] = None,
    user_model: Optional[str] = None,
    judge_model: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, RoleLLMConfig]:
    agent = resolve_role_config("agent", model_override=agent_model, env=env)
    user = resolve_role_config("user", model_override=user_model, env=env)
    judge = resolve_role_config("judge", model_override=judge_model, env=env, fallback_model=user.model)
    return {"agent": agent, "user": user, "judge": judge}


def requires_api_key(cfg: RoleLLMConfig) -> bool:
    """Ollama models and local/Docker-internal endpoints do not require an API key."""
    if is_ollama_model(cfg.model):
        return False
    if is_local_endpoint(cfg.api_base):
        return False
    return True


def validate_configs(configs: Mapping[str, RoleLLMConfig], *, mock: bool = False) -> None:
    if mock:
        return
    missing = []
    for role, cfg in configs.items():
        if requires_api_key(cfg) and not cfg.api_key:
            missing.append(
                f"{role} (model={cfg.model}, api_base={safe_url_for_display(cfg.api_base)}): "
                f"set {role.upper()}_API_KEY, LLM_API_KEY, or {_provider_env_var(cfg.model) or 'provider key'} in testbed/.env"
            )
    if missing:
        raise ValueError("Missing API key for remote model(s):\n  - " + "\n  - ".join(missing))


def apply_runtime_env_keys(
    configs: Mapping[str, RoleLLMConfig],
    environ: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Configure provider env vars so LiteLLM reads API keys from env instead of TextRunConfig.llm_args.

    Returns a mapping `{role: api_key}` ONLY for the edge case where multiple roles target the same
    provider with DIFFERENT keys (e.g., AGENT_API_KEY != USER_API_KEY both on anthropic/*). Those
    keys must be passed via llm_args and are scrubbed from disk by `run_and_sanitize()` in `finally`
    (on normal exit, exception, SIGINT/SIGTERM) and at the start of every `--resume`.
    """
    target_env = os.environ if environ is None else environ
    by_var: dict[str, list[RoleLLMConfig]] = {}
    for cfg in configs.values():
        pvar = _provider_env_var(cfg.model)
        if not pvar:
            continue
        effective_key = cfg.api_key
        if not effective_key and is_local_endpoint(cfg.api_base) and pvar == "OPENAI_API_KEY":
            effective_key = "EMPTY"
        if effective_key:
            by_var.setdefault(pvar, []).append(cfg)

    unshared: dict[str, str] = {}
    for pvar, role_cfgs in by_var.items():
        unique_keys = {
            (c.api_key or ("EMPTY" if is_local_endpoint(c.api_base) and pvar == "OPENAI_API_KEY" else ""))
            for c in role_cfgs
        }
        if len(unique_keys) == 1:
            target_env[pvar] = next(iter(unique_keys))
        else:
            for c in role_cfgs:
                if c.api_key:
                    unshared[c.role] = c.api_key
    return unshared


def build_litellm_args(
    cfg: RoleLLMConfig,
    *,
    temperature: float,
    mock_text: Optional[str] = None,
    api_key_override: Optional[str] = None,
) -> dict[str, Any]:
    """Build LiteLLM kwargs for tau2 TextRunConfig. Never includes api_key unless explicitly overridden."""
    args: dict[str, Any] = {
        "temperature": temperature,
        "num_retries": cfg.num_retries,
        "timeout": cfg.timeout,
    }
    if cfg.api_base:
        args["api_base"] = cfg.api_base
    if api_key_override:
        args["api_key"] = api_key_override
    if mock_text is not None:
        args["mock_response"] = mock_text

    # Root-level thinking control (no regex stripping)
    low_model = cfg.model.lower()
    if not cfg.enable_thinking:
        if low_model.startswith("openai/") or low_model.startswith("hosted_vllm/"):
            args["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        elif is_ollama_model(cfg.model) and "instruct" not in low_model:
            # LiteLLM 1.81.11 OllamaChatConfig maps reasoning_effort="none" -> payload {"think": False}
            args["reasoning_effort"] = "none"

    if is_ollama_model(cfg.model) and cfg.num_ctx is not None:
        args["num_ctx"] = cfg.num_ctx

    return args


def resolve_git_metadata(
    env: Optional[Mapping[str, str]] = None,
    *,
    repo_dir: Optional[Path] = None,
    warn_stream: Optional[Any] = None,
) -> dict[str, Any]:
    """Resolve `git_commit` and `git_dirty` from env (Docker) with local-git fallback.

    Containers intentionally do not mount `.git`, so callers pass `GIT_COMMIT` and `GIT_DIRTY`
    via environment variables. Emits a visible warning to stderr whenever `git_commit` resolves
    to `'unknown'`.
    """
    source_env = os.environ if env is None else env
    raw_commit = str(source_env.get("GIT_COMMIT", "") or "").strip()
    raw_dirty = str(source_env.get("GIT_DIRTY", "") or "").strip()

    commit: str = raw_commit if (raw_commit and raw_commit.lower() != "unknown") else ""
    dirty: Any = None
    if raw_dirty and raw_dirty.lower() != "unknown":
        try:
            dirty = _parse_bool(raw_dirty)
        except ValueError:
            dirty = raw_dirty

    git_dir = (repo_dir / ".git") if repo_dir is not None else None
    has_local_git = git_dir is not None and git_dir.exists()

    if not commit and has_local_git:
        try:
            out = subprocess.check_output(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                commit = out.splitlines()[0].strip()
        except Exception:
            commit = ""

    if dirty is None and has_local_git:
        try:
            porcelain = subprocess.check_output(
                ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            dirty = bool(porcelain.strip())
        except Exception:
            dirty = "unknown"

    if not commit:
        commit = "unknown"
    if dirty is None:
        dirty = "unknown"

    if commit == "unknown":
        stream = sys.stderr if warn_stream is None else warn_stream
        print(
            "WARNING: GIT_COMMIT is 'unknown' (no .git mounted and GIT_COMMIT env var not set). "
            "Pass GIT_COMMIT=$(git rev-parse HEAD) GIT_DIRTY=... for reproducible run metadata.",
            file=stream,
            flush=True,
        )

    return {"git_commit": commit, "git_dirty": dirty}


def sanitize_llm_args(llm_args: Mapping[str, Any]) -> dict[str, Any]:
    """Return a secret-free copy of LiteLLM kwargs safe to persist in evaluation.json."""
    return redact_obj(dict(llm_args))


def safe_config_metadata(
    configs: Mapping[str, RoleLLMConfig],
    *,
    temperatures: Optional[Mapping[str, float]] = None,
) -> dict[str, dict[str, Any]]:
    """Secret-free config dict safe to print and write to evaluation.json."""
    out: dict[str, dict[str, Any]] = {}
    for role, cfg in configs.items():
        key_label = cfg.key_source if cfg.api_key else ("none (local/ollama)" if not requires_api_key(cfg) else "MISSING")
        entry: dict[str, Any] = {
            "model": cfg.model,
            "api_base": safe_url_for_display(cfg.api_base),
            "key_source": key_label,
            "enable_thinking": cfg.enable_thinking,
            "timeout": cfg.timeout,
            "num_retries": cfg.num_retries,
            **({"num_ctx": cfg.num_ctx} if cfg.num_ctx is not None else {}),
        }
        if temperatures is not None and role in temperatures:
            entry["temperature"] = float(temperatures[role])
        out[role] = entry
    return out


def format_config_summary(configs: Mapping[str, RoleLLMConfig]) -> str:
    """Human-readable config summary table for stdout logging. Never contains API key values."""
    meta = safe_config_metadata(configs)
    lines = ["LLM configuration (keys redacted):"]
    for role in ROLES:
        if role not in meta:
            continue
        m = meta[role]
        ctx = f", num_ctx={m['num_ctx']}" if "num_ctx" in m else ""
        lines.append(
            f"  {role:<5} | model={m['model']} | base={m['api_base']} | "
            f"thinking={'on' if m['enable_thinking'] else 'off'} | key={m['key_source']} | timeout={m['timeout']}s{ctx}"
        )
    return "\n".join(lines)


def prepare_output_dir(out_dir: Path, *, resume: bool = False) -> Path:
    """Create out_dir, refusing to overwrite existing run data unless --resume is set."""
    if out_dir.exists():
        existing = [p for p in out_dir.iterdir() if not p.name.startswith(".")]
        if existing and not resume:
            raise FileExistsError(
                f"Output directory already contains data: {out_dir} ({len(existing)} item(s)). "
                f"Pass --resume to continue an interrupted run, or choose a new --out-dir."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def redact_string(
    text: str,
    *,
    secret_values: tuple[str, ...] = (),
    sensitive_urls: tuple[str, ...] = (),
) -> str:
    out = text
    for secret in secret_values:
        if secret and len(secret) >= 6:
            out = out.replace(secret, REDACTED_KEY)
    for url in sensitive_urls:
        if not url:
            continue
        out = out.replace(url.rstrip("/"), REDACTED_GATEWAY)
        host = urlparse(url).hostname
        if host and host not in LOCAL_HOSTS and host not in OFFICIAL_PUBLIC_HOSTS:
            out = re.sub(rf"https?://[^\s\"'<>\\)]*{re.escape(host)}[^\s\"'<>\\)]*", REDACTED_GATEWAY, out, flags=re.I)
            out = re.sub(rf"\b{re.escape(host)}\b", REDACTED_GATEWAY, out, flags=re.I)
    out = _URL_USERINFO_RX.sub(rf"\g<scheme>{REDACTED_KEY}@", out)
    out = _SECRET_TOKEN_RX.sub(REDACTED_KEY, out)
    out = _BEARER_RX.sub(f"Bearer {REDACTED_KEY}", out)
    return out


def redact_obj(
    obj: Any,
    *,
    secret_values: tuple[str, ...] = (),
    sensitive_urls: tuple[str, ...] = (),
) -> Any:
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _KEY_FIELD_NAMES and isinstance(v, str) and v:
                cleaned[k] = REDACTED_KEY
            elif kl in _BASE_FIELD_NAMES and isinstance(v, str) and is_sensitive_url(v):
                cleaned[k] = REDACTED_GATEWAY
            else:
                cleaned[k] = redact_obj(v, secret_values=secret_values, sensitive_urls=sensitive_urls)
        return cleaned
    if isinstance(obj, list):
        return [redact_obj(x, secret_values=secret_values, sensitive_urls=sensitive_urls) for x in obj]
    if isinstance(obj, str):
        return redact_string(obj, secret_values=secret_values, sensitive_urls=sensitive_urls)
    return obj


def sanitize_run_dir(out_dir: Path, configs: Mapping[str, RoleLLMConfig]) -> list[Path]:
    """Scrub any API keys or sensitive remote gateway URLs from JSON/JSONL files in out_dir."""
    secrets = tuple(sorted({c.api_key for c in configs.values() if c.api_key}))
    urls = tuple(sorted({c.api_base for c in configs.values() if is_sensitive_url(c.api_base)}))
    touched: list[Path] = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.suffix not in (".json", ".jsonl"):
            continue
        raw = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            data = json.loads(raw)
            cleaned = redact_obj(data, secret_values=secrets, sensitive_urls=urls)
            new_text = json.dumps(cleaned, indent=2, ensure_ascii=False)
        else:
            lines = []
            for line in raw.splitlines():
                if line.strip():
                    lines.append(
                        json.dumps(
                            redact_obj(json.loads(line), secret_values=secrets, sensitive_urls=urls),
                            ensure_ascii=False,
                        )
                    )
            new_text = "\n".join(lines) + ("\n" if lines else "")
        if new_text != raw:
            path.write_text(new_text, encoding="utf-8")
            touched.append(path)
    return touched


def run_and_sanitize(
    out_dir: Path,
    configs: Mapping[str, RoleLLMConfig],
    fn: Callable[[], T],
) -> T:
    """Execute `fn` and unconditionally run `sanitize_run_dir` in `finally` (errors, Ctrl+C, SIGTERM)."""
    prev_sigterm = None
    installed = False

    def _handle_sigterm(signum, frame):
        raise KeyboardInterrupt("Received SIGTERM")

    try:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed = True
    except (ValueError, OSError):
        # Not on main thread; still protected by try/finally for exceptions and SIGINT
        pass

    try:
        return fn()
    finally:
        if installed and prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass
        if out_dir.exists():
            sanitize_run_dir(out_dir, configs)
