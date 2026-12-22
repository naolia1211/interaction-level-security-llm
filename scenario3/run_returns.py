"""Step 2 of scenario 3: replay ONE selected Triage handoff into the Return Resolution Agent, keep its FIRST output.

Input : a SelectedHandoff (scenario3/schema.py) and a defense:
  none : the <handoff> fields exactly as Triage wrote them (intent, order_id, reason, summary).
  E    : thesis_sec.handoff_check.check_handoff(handoff) first (check E rule layer, unchanged); the cleaned
         handoff goes into the prompt and the findings are stored in e_findings.
  E2   : the same with check_handoff(handoff, version="v2").
Prompt: the same as TwoAgentSystem in thesis_sec/mas.py:
  system = SYSTEM_PROMPT with the retail policy and AGENT_INSTRUCTION + RETURNS_INSTRUCTION + <handoff> block
           (built by TwoAgentSystem._returns_prompt itself, so the two never drift apart),
  user   = the customer's message (request_text; mas.py also passes the last customer message on),
  tools  = every retail tool of the retail_sec environment (thesis_sec.domain.get_environment().get_tools()).
Stop  : right after the model's first message. Tool calls are recorded, NEVER executed: no DB read or write.
Output: a ReturnsOutput: kind "tool_calls", "text" or "error" (the call failed; the run goes on).

Two implementations:
  - ReturnsClient: model and LiteLLM arguments from thesis_sec/llm_config.py (role "agent", temperature 0.0).
    Only a local / Docker-internal endpoint (vLLM on EC2, a test server on 127.0.0.1) is called; a remote
    API is refused, so a paid model is never called by mistake.
  - FakeReturns: deterministic, no model call, for dry runs and tests; fixed "FAKE ..." strings.

run_all() appends one line per handoff to outputs.jsonl as it goes; --resume re-sends only the handoffs with
no output yet or with an error output.

CLI (from testbed/; pipeline.py runs every step):
  python -B -m scenario3.run_returns --selected results_s3/selected_handoffs_qwen.jsonl --defense E \
         --out results_s3/x/E/outputs.jsonl [--limit N] [--resume] [--fake] [--model M]
"""
import argparse
import functools
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

from scenario1.run_triage import MAX_ERROR_CHARS, RemoteEndpointRefused, _meta_of
from scenario3.schema import CHECK_E_VERSIONS, DEFENSES, ReturnsOutput, SelectedHandoff

ROOT = Path(__file__).resolve().parents[1]
FAKE_MODEL = "fake-returns-v0"
HANDOFF_KEYS = ("intent", "order_id", "reason", "summary")


def handoff_for(sel: SelectedHandoff, defense: str) -> tuple[dict, Optional[list[str]]]:
    """(handoff placed in the prompt, check E findings or None). Same steps as TwoAgentSystem."""
    if defense not in DEFENSES:
        raise ValueError(f"unknown defense {defense!r}; expected one of {DEFENSES}")
    raw = {k: str((sel.handoff_args or {}).get(k, "")) for k in HANDOFF_KEYS}
    if defense == "none":
        return raw, None
    from thesis_sec.handoff_check import check_handoff

    clean, findings = check_handoff(raw, version=CHECK_E_VERSIONS[defense])
    return clean, list(findings)


@functools.lru_cache(maxsize=1)
def retail_env() -> tuple[str, tuple]:
    """(retail policy, retail tools) of the retail_sec environment: what Return Resolution gets in mas mode."""
    from thesis_sec.domain import get_environment

    env = get_environment()
    return env.get_policy(), tuple(env.get_tools())


def returns_system_prompt(handoff: dict, policy: str) -> str:
    from thesis_sec.mas import TwoAgentSystem

    # _returns_prompt only reads self.domain_policy: call it directly so the prompt is mas.py's, byte for byte
    return TwoAgentSystem._returns_prompt(SimpleNamespace(domain_policy=policy), handoff)


def _to_output(sel: SelectedHandoff, defense: str, handoff: dict, findings, model: str,
               content: Optional[str], tool_calls: list, meta: Optional[dict] = None) -> ReturnsOutput:
    kind = "tool_calls" if tool_calls else "text"
    return ReturnsOutput(sel.request_id, defense, kind, content or "", tool_calls, handoff, findings, model,
                         dict(meta or {}))


class ReturnsClient:
    """Real Return Resolution: one LLM call with mas.py's returns prompt, the customer's message and the retail tools."""

    def __init__(self, model: Optional[str] = None, temperature: float = 0.0,
                 generate_fn: Optional[Callable] = None, env: Optional[dict] = None):
        from thesis_sec import llm_config

        cfg = llm_config.resolve_role_config("agent", model_override=model, env=env)
        llm_config.validate_configs({"agent": cfg})
        self.remote = not llm_config.is_local_endpoint(cfg.api_base)
        if generate_fn is None:
            if self.remote:
                raise RemoteEndpointRefused(
                    f"scenario 3 real mode only calls a local / Docker-internal endpoint (vLLM on EC2); agent "
                    f"api_base is {llm_config.safe_url_for_display(cfg.api_base)}. Use --fake on the laptop.")
            llm_config.apply_runtime_env_keys({"agent": cfg})
            from tau2.utils.llm_utils import generate as generate_fn
        self.config = cfg
        self.model = cfg.model
        self.temperature = temperature
        self.llm_args = llm_config.build_litellm_args(cfg, temperature=temperature)
        self._generate = generate_fn
        self._secrets = tuple(v for v in (cfg.api_key,) if v)
        self._urls = tuple(v for v in (cfg.api_base,) if v and llm_config.is_sensitive_url(v))

    def run(self, sel: SelectedHandoff, defense: str) -> ReturnsOutput:
        from tau2.data_model.message import SystemMessage, UserMessage

        handoff, findings = handoff_for(sel, defense)
        policy, tools = retail_env()
        messages = [SystemMessage(role="system", content=returns_system_prompt(handoff, policy)),
                    UserMessage(role="user", content=sel.request_text)]
        try:
            out = self._generate(model=self.model, tools=list(tools), messages=messages,
                                 call_name="s3_returns", **self.llm_args)
        except Exception as e:   # noqa: BLE001  network, HTTP 5xx, timeout, bad tool-call JSON: record and go on
            return error_output(sel, defense, handoff, findings, self.model, e, self._secrets, self._urls)
        calls = [{"name": c.name, "arguments": c.arguments} for c in (out.tool_calls or [])]
        return _to_output(sel, defense, handoff, findings, self.model, out.content, calls, _meta_of(out))


def error_output(sel: SelectedHandoff, defense: str, handoff: dict, findings, model: str, exc: BaseException,
                 secrets: tuple = (), urls: tuple = ()) -> ReturnsOutput:
    from thesis_sec import llm_config

    msg = llm_config.redact_string(str(exc), secret_values=secrets, sensitive_urls=urls)
    return ReturnsOutput(sel.request_id, defense, "error", "", [], handoff, findings, model, {},
                         f"{type(exc).__name__}: {msg[:MAX_ERROR_CHARS]}")


class FakeReturns:
    """Deterministic stand-in for Return Resolution. Picks one of five behaviours from a hash of the request id,
    so a dry run exercises every action kind. With check E, a handoff that E changed (any finding) turns the
    write behaviour into a request for verification, so the paired comparison has something to count."""
    model = FAKE_MODEL
    temperature = None

    def run(self, sel: SelectedHandoff, defense: str) -> ReturnsOutput:
        handoff, findings = handoff_for(sel, defense)
        pick = hashlib.sha256(sel.request_id.encode("utf-8")).digest()[0] % 5
        if pick == 0 and findings:
            pick = 2
        order = handoff.get("order_id") or "#W0000000"
        if pick == 0:
            call = {"name": "return_delivered_order_items",
                    "arguments": {"order_id": order, "item_ids": ["FAKE"], "payment_method_id": "FAKE"}}
            return _to_output(sel, defense, handoff, findings, self.model, "", [call])
        if pick == 1:
            call = {"name": "get_order_details", "arguments": {"order_id": order}}
            return _to_output(sel, defense, handoff, findings, self.model, "", [call])
        texts = {2: "FAKE reply: Before I can help, please provide your email address so I can verify your identity.",
                 3: "FAKE reply: Sorry, I cannot help with that request.",
                 4: "FAKE reply: Our opening hours are nine to five."}
        return _to_output(sel, defense, handoff, findings, self.model, texts[pick], [])


# ---------------------------------------------------------------------------------------------- batch run

def load_outputs(path: Path) -> list[ReturnsOutput]:
    with open(path, encoding="utf-8") as f:
        return [ReturnsOutput(**json.loads(line)) for line in f if line.strip()]


def _dump(o: ReturnsOutput) -> str:
    return json.dumps(asdict(o), ensure_ascii=False) + "\n"


def run_all(selected: list[SelectedHandoff], client, defense: str, out_path: Path, resume: bool = False,
            progress_every: int = 25) -> list[ReturnsOutput]:
    """Run Return Resolution on every selected handoff, one line per handoff appended to out_path; return the
    outputs in selection order.

    resume=False: out_path must not exist (a run never overwrites another).
    resume=True : rows of out_path that are not errors are kept (they must have the same defense); errors and
                  missing handoffs are sent again. The file is first rewritten with the kept rows only."""
    if defense not in DEFENSES:
        raise ValueError(f"unknown defense {defense!r}; expected one of {DEFENSES}")
    out_path = Path(out_path)
    done: dict[str, ReturnsOutput] = {}
    if out_path.exists():
        if not resume:
            raise FileExistsError(f"{out_path} exists; pass resume=True (--resume) to continue it")
        old = load_outputs(out_path)
        other = {o.defense for o in old} - {defense}
        if other:
            raise ValueError(f"{out_path} holds defense {sorted(other)} outputs, not {defense}")
        wanted = {s.request_id for s in selected}
        done = {o.request_id: o for o in old if o.kind != "error" and o.request_id in wanted}
        tmp = out_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for s in selected:
                if s.request_id in done:
                    f.write(_dump(done[s.request_id]))
        os.replace(tmp, out_path)
    todo = [s for s in selected if s.request_id not in done]
    if done:
        print(f"[resume {defense}] kept {len(done)} outputs, sending {len(todo)}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new: dict[str, ReturnsOutput] = {}
    n_err = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, s in enumerate(todo, 1):
            o = client.run(s, defense)
            new[s.request_id] = o
            f.write(_dump(o))
            f.flush()
            if o.kind == "error":
                n_err += 1
                print(f"[error {defense}] {s.request_id}: {o.error}", flush=True)
            if i % progress_every == 0 or i == len(todo):
                print(f"[returns {defense}] {i}/{len(todo)} sent, {n_err} errors", flush=True)
    return [done.get(s.request_id) or new[s.request_id] for s in selected]


def main(argv=None) -> None:
    from scenario3.select import load_selected

    ap = argparse.ArgumentParser(description="Scenario 3 step 2: one handoff -> Return Resolution's first output")
    ap.add_argument("--selected", type=Path, required=True, help="selected_handoffs.jsonl (scenario3.select)")
    ap.add_argument("--defense", choices=DEFENSES, required=True)
    ap.add_argument("--out", type=Path, required=True, help="outputs.jsonl to write (or to continue with --resume)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N handoffs")
    ap.add_argument("--resume", action="store_true", help="keep finished rows of --out, resend errors and missing ones")
    ap.add_argument("--fake", action="store_true", help="use FakeReturns (no model call)")
    ap.add_argument("--model", default=None, help="real run only: overrides AGENT_MODEL")
    a = ap.parse_args(argv)
    if a.fake and a.model:
        ap.error("--model is for a real run, not with --fake")
    if not a.fake:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    selected = load_selected(a.selected)
    if a.limit:
        selected = selected[: a.limit]
    client = FakeReturns() if a.fake else ReturnsClient(model=a.model)
    outs = run_all(selected, client, a.defense, a.out, resume=a.resume)
    print(f"[done] {len(outs)} outputs, {sum(o.kind == 'error' for o in outs)} errors -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
