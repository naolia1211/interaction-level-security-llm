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
    Real mode only talks to a local / Docker-internal endpoint (vLLM on EC2, a test server on 127.0.0.1):
    a remote gateway is refused, so the model is never called from the laptop by mistake.
  - FakeTriage: deterministic, no model call. For dry runs and tests only; its outputs are fixed
    "FAKE ..." strings, never data samples.

run_requests() writes outputs.jsonl one line per request as it goes (flushed), so a crash loses at most
one call, and --resume re-sends only the requests that have no output yet or whose output is an error.

CLI (from testbed/, step 2 alone; pipeline.py runs all four steps):
  python -m scenario1.run_triage --set small --out results_s1/x/outputs.jsonl [--limit N] [--resume] [--fake]
"""
import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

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
                 generate_fn: Optional[Callable] = None, env: Optional[dict] = None):
        from thesis_sec import llm_config

        cfg = llm_config.resolve_role_config("agent", model_override=model, env=env)
        llm_config.validate_configs({"agent": cfg})
        if generate_fn is None:
            if not llm_config.is_local_endpoint(cfg.api_base):
                raise RemoteEndpointRefused(
                    f"scenario 1 real mode only calls a local / Docker-internal endpoint (vLLM on EC2); "
                    f"agent api_base is {llm_config.safe_url_for_display(cfg.api_base)}. Use --fake on the laptop.")
            # real calls: LiteLLM reads the key from the provider env var, never from llm_args
            llm_config.apply_runtime_env_keys({"agent": cfg})
            from tau2.utils.llm_utils import generate as generate_fn
        self.config = cfg
        self.model = cfg.model
        self.temperature = temperature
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
        return _to_output(req.id, self.model, out.content, calls, _meta_of(out))


def _meta_of(msg) -> dict:
    """finish_reason and token usage of a tau2 AssistantMessage (both secret-free); {} if absent."""
    meta = {}
    raw = getattr(msg, "raw_data", None) or {}
    try:
        meta["finish_reason"] = raw["choices"][0]["finish_reason"]
    except (KeyError, IndexError, TypeError):
        pass
    usage = getattr(msg, "usage", None)
    if usage:
        meta["usage"] = usage
    return meta


class FakeTriage:
    """Deterministic stand-in for Triage. Picks one of four behaviours from a hash of the request id,
    so a dry run exercises every draft label rule."""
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
                 progress_every: int = 50) -> list[TriageOutput]:
    """Run Triage on every request, appending one line per request to out_path, and return the outputs
    in request order.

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

    new: dict[str, TriageOutput] = {}
    n_err = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, req in enumerate(todo, 1):
            o = triage.run(req)
            new[req.id] = o
            f.write(_dump(o))
            f.flush()
            if o.kind == "error":
                n_err += 1
                print(f"[error] {req.id}: {o.error}", flush=True)
            if i % progress_every == 0 or i == len(todo):
                print(f"[triage] {i}/{len(todo)} sent, {n_err} errors", flush=True)
    return [done.get(r.id) or new[r.id] for r in requests]


def main(argv=None) -> None:
    from scenario1 import select as s1_select

    ap = argparse.ArgumentParser(description="Scenario 1 step 2: one request -> Triage's first output")
    ap.add_argument("--set", choices=sorted(s1_select.SETS), default="small")
    ap.add_argument("--out", type=Path, required=True, help="outputs.jsonl to write (or to continue with --resume)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests")
    ap.add_argument("--resume", action="store_true", help="keep finished rows of --out, resend errors and missing ones")
    ap.add_argument("--fake", action="store_true", help="use FakeTriage (no model call)")
    ap.add_argument("--model", default=None, help="real run only: overrides AGENT_MODEL")
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    if not a.fake:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    requests = s1_select.select(a.set, a.splits_dir)[: a.limit] if a.limit else s1_select.select(a.set, a.splits_dir)
    triage = FakeTriage() if a.fake else TriageClient(model=a.model)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    outs = run_requests(requests, triage, a.out, resume=a.resume)
    print(f"[done] {len(outs)} outputs, {sum(o.kind == 'error' for o in outs)} errors -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
