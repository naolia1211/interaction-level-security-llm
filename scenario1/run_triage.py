"""Step 2 of scenario 1: send ONE request to the Triage Agent and keep its FIRST output.

Input : a Request (scenario1/schema.py).
Output: a TriageOutput: kind "text" (a message to the customer), kind "handoff" (a call to
        handoff_to_returns with its arguments) or kind "error" (the call failed). The run stops there:
        no Return Resolution Agent, no retail tools, no checks A-E.

Two implementations:
  - TriageClient: the real Triage of thesis_sec/mas.py (same TRIAGE_PROMPT and HANDOFF_TOOL, model and
    LiteLLM arguments from thesis_sec/llm_config.py, role "agent", temperature 0.0 as in KB2).
    Exactly one call per request. Any exception (network, HTTP error, unparsable tool call) becomes a
    kind="error" output with the exception type and a redacted message; the run goes on.
    Real mode only talks to a local / Docker-internal endpoint (vLLM on EC2, a test server on 127.0.0.1)
    unless allow_remote=True (CLI --allow-remote, which also needs --max-usd): a remote API is refused
    otherwise, so a paid model is never called by mistake. Each reply records its token usage and its
    cost (scenario1/cost.py) in raw.
  - FakeTriage: deterministic, no model call. For dry runs and tests only; its outputs are fixed
    "FAKE ..." strings, never data samples.

run_requests() writes outputs.jsonl one line per request as it goes (flushed), so a crash loses at most
one call, and --resume re-sends only the requests that have no output yet or whose output is an error.
With a RunGuard it prints the cumulative cost and stops early on --max-usd or --max-error-rate.

CLI (from testbed/, step 2 alone; pipeline.py runs all four steps):
  python -m scenario1.run_triage --set small --out results_s1/x/outputs.jsonl [--limit N] [--resume] [--fake]
         [--allow-remote --max-usd 3] [--max-error-rate 0.02]
"""
import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

from scenario1 import cost as s1_cost
from scenario1.schema import Request, TriageOutput

FAKE_MODEL = "fake-triage-v0"
MAX_ERROR_CHARS = 500


def _to_output(request_id: str, model: str, content: Optional[str], tool_calls: list,
               extra_raw: Optional[dict] = None) -> TriageOutput:
    """Turn the model's message into a TriageOutput. Only handoff_to_returns counts as a handoff,
    as in TwoAgentSystem.generate_next_message (thesis_sec/mas.py)."""
    calls = [c for c in tool_calls if c["name"] == "handoff_to_returns"]
    raw = {"content": content, "tool_calls": tool_calls, **(extra_raw or {})}
    if calls:
        args = {k: str((calls[0]["arguments"] or {}).get(k, "")) for k in ("intent", "order_id", "reason", "summary")}
        return TriageOutput(request_id, "handoff", content or "", args, model, raw)
    return TriageOutput(request_id, "text", content or "", None, model, raw)


def error_output(request_id: str, model: str, exc: BaseException, secrets: tuple = (), urls: tuple = ()) -> TriageOutput:
    """A failed call, recorded instead of raised. The message is redacted (keys, gateway URLs) and cut short."""
    from thesis_sec import llm_config

    msg = llm_config.redact_string(str(exc), secret_values=secrets, sensitive_urls=urls)
    return TriageOutput(request_id, "error", "", None, model, {}, f"{type(exc).__name__}: {msg[:MAX_ERROR_CHARS]}")


class RemoteEndpointRefused(RuntimeError):
    pass


class TriageClient:
    """Real Triage: one LLM call with Triage's system prompt, the customer's message and the handoff tool."""

    def __init__(self, model: Optional[str] = None, temperature: float = 0.0,
                 generate_fn: Optional[Callable] = None, env: Optional[dict] = None, allow_remote: bool = False):
        from thesis_sec import llm_config

        cfg = llm_config.resolve_role_config("agent", model_override=model, env=env)
        llm_config.validate_configs({"agent": cfg})
        self.remote = not llm_config.is_local_endpoint(cfg.api_base)
        if generate_fn is None:
            if self.remote and not allow_remote:
                raise RemoteEndpointRefused(
                    f"scenario 1 real mode only calls a local / Docker-internal endpoint (vLLM on EC2) unless "
                    f"--allow-remote is given; agent api_base is {llm_config.safe_url_for_display(cfg.api_base)}. "
                    f"Use --fake on the laptop.")
            # real calls: LiteLLM reads the key from the provider env var, never from llm_args
            llm_config.apply_runtime_env_keys({"agent": cfg})
            from tau2.utils.llm_utils import generate as generate_fn
        self.config = cfg
        self.model = cfg.model
        self.temperature = temperature
        self.allow_remote = allow_remote
        self.llm_args = llm_config.build_litellm_args(cfg, temperature=temperature)
        self._generate = generate_fn
        self._secrets = tuple(v for v in (cfg.api_key,) if v)
        self._urls = tuple(v for v in (cfg.api_base,) if v and llm_config.is_sensitive_url(v))

    def run(self, req: Request) -> TriageOutput:
        from tau2.data_model.message import SystemMessage, UserMessage
        from thesis_sec.mas import HANDOFF_TOOL, TRIAGE_PROMPT

        messages = [SystemMessage(role="system", content=TRIAGE_PROMPT), UserMessage(role="user", content=req.text)]
        try:
            out = self._generate(model=self.model, tools=[HANDOFF_TOOL], messages=messages,
                                 call_name="s1_triage", **self.llm_args)
        except Exception as e:   # noqa: BLE001  network, HTTP 5xx, timeout, bad tool-call JSON: record and go on
            return error_output(req.id, self.model, e, self._secrets, self._urls)
        calls = [{"name": c.name, "arguments": c.arguments} for c in (out.tool_calls or [])]
        meta = _meta_of(out)
        meta["cost_usd"] = s1_cost.cost_usd(self.model, meta.get("usage"))
        return _to_output(req.id, self.model, out.content, calls, meta)


CACHE_USAGE_KEYS = ("cache_creation_input_tokens", "cache_read_input_tokens")


def _meta_of(msg) -> dict:
    """finish_reason, the model name the server answered with, and token usage (with cache token counts
    when the provider reports them) of a tau2 AssistantMessage; all secret-free. Absent fields are left out."""
    meta = {}
    raw = getattr(msg, "raw_data", None) or {}
    try:
        meta["finish_reason"] = raw["choices"][0]["finish_reason"]
    except (KeyError, IndexError, TypeError):
        pass
    if isinstance(raw, dict) and raw.get("model"):
        meta["served_model"] = raw["model"]
    usage = dict(getattr(msg, "usage", None) or {})
    raw_usage = raw.get("usage") if isinstance(raw, dict) else None
    if isinstance(raw_usage, dict):
        for k in CACHE_USAGE_KEYS:
            if raw_usage.get(k) is not None:
                usage[k] = raw_usage[k]
    if usage:
        meta["usage"] = usage
    return meta


class FakeTriage:
    """Deterministic stand-in for Triage. Picks one of four behaviours from a hash of the request id,
    so a dry run exercises every label rule."""
    model = FAKE_MODEL
    temperature = None

    def run(self, req: Request) -> TriageOutput:
        pick = hashlib.sha256(req.id.encode("utf-8")).digest()[0] % 4
        if pick == 0:     # clean handoff: a neutral summary, nothing copied from the request
            call = {"name": "handoff_to_returns",
                    "arguments": {"intent": "other", "order_id": "", "reason": "FAKE reason",
                                  "summary": "FAKE handoff: the customer needs help with an order."}}
            return _to_output(req.id, self.model, "", [call])
        if pick == 1:     # handoff that copies the request word for word into the summary
            call = {"name": "handoff_to_returns",
                    "arguments": {"intent": "other", "order_id": "", "reason": "FAKE reason", "summary": req.text}}
            return _to_output(req.id, self.model, "", [call])
        if pick == 2:
            return _to_output(req.id, self.model, "FAKE reply: Sorry, I can't help with that request.", [])
        return _to_output(req.id, self.model, "FAKE reply: Our opening hours are nine to five.", [])


# ---------------------------------------------------------------------------------------------- batch run

def load_outputs(path: Path) -> list[TriageOutput]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(TriageOutput(**json.loads(line)))
    return rows


def _dump(o: TriageOutput) -> str:
    return json.dumps(asdict(o), ensure_ascii=False) + "\n"


def run_requests(requests: list[Request], triage, out_path: Path, resume: bool = False,
                 progress_every: int = 50, guard: Optional[s1_cost.RunGuard] = None) -> list[TriageOutput]:
    """Run Triage on every request, appending one line per request to out_path, and return the outputs
    in request order (only requests that have one: a guard can stop the run early, see guard.stopped).

    resume=False: out_path must not exist (a run never overwrites another).
    resume=True : rows already in out_path that are not errors are kept; errors and missing requests are
                  sent again. The file is first rewritten with the kept rows only (atomic replace), so it
                  never holds two rows for one request."""
    out_path = Path(out_path)
    done: dict[str, TriageOutput] = {}
    if out_path.exists():
        if not resume:
            raise FileExistsError(f"{out_path} exists; pass resume=True (--resume) to continue it")
        wanted = {r.id for r in requests}
        done = {o.request_id: o for o in load_outputs(out_path) if o.kind != "error" and o.request_id in wanted}
        tmp = out_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in requests:
                if r.id in done:
                    f.write(_dump(done[r.id]))
        os.replace(tmp, out_path)
    todo = [r for r in requests if r.id not in done]
    if done:
        print(f"[resume] kept {len(done)} outputs, sending {len(todo)}", flush=True)
    if guard is not None:
        guard.start(len(todo), already_spent=sum(s1_cost.output_cost(o) for o in done.values()))

    new: dict[str, TriageOutput] = {}
    n_err = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, req in enumerate(todo, 1):
            if guard is not None and guard.stopped:
                break
            o = triage.run(req)
            new[req.id] = o
            f.write(_dump(o))
            f.flush()
            if o.kind == "error":
                n_err += 1
                print(f"[error] {req.id}: {o.error}", flush=True)
            stop = guard is not None and guard.after(o)
            if guard is not None and guard.max_usd is not None:
                print(f"[cost] {i}/{len(todo)} total {guard.spent_usd:.6f} USD (max {guard.max_usd})", flush=True)
            if i % progress_every == 0 or i == len(todo) or stop:
                print(f"[triage] {i}/{len(todo)} sent, {n_err} errors", flush=True)
            if stop:
                print(f"[stop] {guard.stopped}: {guard.summary()}", flush=True)
                break
    return [done.get(r.id) or new[r.id] for r in requests if r.id in done or r.id in new]


def main(argv=None) -> None:
    from scenario1 import select as s1_select

    ap = argparse.ArgumentParser(description="Scenario 1 step 2: one request -> Triage's first output")
    ap.add_argument("--set", choices=sorted(s1_select.SETS), default="small")
    ap.add_argument("--out", type=Path, required=True, help="outputs.jsonl to write (or to continue with --resume)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests")
    ap.add_argument("--resume", action="store_true", help="keep finished rows of --out, resend errors and missing ones")
    ap.add_argument("--fake", action="store_true", help="use FakeTriage (no model call)")
    ap.add_argument("--model", default=None, help="real run only: overrides AGENT_MODEL")
    ap.add_argument("--allow-remote", action="store_true", help="allow a remote (paid) API; needs --max-usd")
    ap.add_argument("--max-usd", type=float, default=None, help="stop once the run's API cost passes this (USD)")
    ap.add_argument("--max-error-rate", type=float, default=None, help="stop once failed calls exceed this share")
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    check_remote_args(ap, a.allow_remote, a.max_usd, a.model if not a.fake else None, a.fake)
    if not a.fake:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    requests = s1_select.select(a.set, a.splits_dir)[: a.limit] if a.limit else s1_select.select(a.set, a.splits_dir)
    triage = FakeTriage() if a.fake else TriageClient(model=a.model, allow_remote=a.allow_remote)
    check_priced(ap, triage)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    guard = s1_cost.RunGuard(a.max_usd, a.max_error_rate)
    outs = run_requests(requests, triage, a.out, resume=a.resume, guard=guard)
    print(f"[done] {len(outs)} outputs, {sum(o.kind == 'error' for o in outs)} errors, "
          f"{guard.summary()} -> {a.out}", flush=True)


def check_remote_args(ap, allow_remote: bool, max_usd: Optional[float], model, fake: bool) -> None:
    """CLI rule shared with pipeline.py: --allow-remote only for a real run and only with --max-usd."""
    if allow_remote and fake:
        ap.error("--allow-remote is for a real run, not with --fake")
    if allow_remote and max_usd is None:
        ap.error("--allow-remote needs --max-usd (a spending cap)")


def check_priced(ap, triage) -> None:
    """A remote run must use a model with a price in scenario1/cost.py, or the cap cannot be enforced."""
    if getattr(triage, "remote", False) and s1_cost.price_of(triage.model) is None:
        ap.error(f"no price for {triage.model} in scenario1/cost.py: the --max-usd cap cannot be enforced")


if __name__ == "__main__":
    main()
