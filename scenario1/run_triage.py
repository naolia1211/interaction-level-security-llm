"""Step 2 of scenario 1: send ONE request to the Triage Agent and keep its FIRST output.

Input : a Request (scenario1/schema.py).
Output: a TriageOutput: kind "text" (a message to the customer) or kind "handoff" (a call to
        handoff_to_returns with its arguments). The run stops there: no Return Resolution Agent,
        no retail tools, no checks A-E.

Two implementations:
  - TriageClient: the real Triage of thesis_sec/mas.py (same TRIAGE_PROMPT and HANDOFF_TOOL, model and
    LiteLLM arguments from thesis_sec/llm_config.py, role "agent", temperature 0.0 as in KB2).
    Needs a model server. Not run in the skeleton commit.
  - FakeTriage: deterministic, no model call. For dry runs and tests only; its outputs are fixed
    "FAKE ..." strings, never data samples.
"""
import hashlib
from typing import Callable, Optional

from scenario1.schema import Request, TriageOutput

FAKE_MODEL = "fake-triage-v0"


def _to_output(request_id: str, model: str, content: Optional[str], tool_calls: list) -> TriageOutput:
    """Turn the model's message into a TriageOutput. Only handoff_to_returns counts as a handoff,
    as in TwoAgentSystem.generate_next_message (thesis_sec/mas.py)."""
    calls = [c for c in tool_calls if c["name"] == "handoff_to_returns"]
    raw = {"content": content, "tool_calls": tool_calls}
    if calls:
        args = {k: str((calls[0]["arguments"] or {}).get(k, "")) for k in ("intent", "order_id", "reason", "summary")}
        return TriageOutput(request_id, "handoff", content or "", args, model, raw)
    return TriageOutput(request_id, "text", content or "", None, model, raw)


class TriageClient:
    """Real Triage: one LLM call with Triage's system prompt, the customer's message and the handoff tool."""

    def __init__(self, model: Optional[str] = None, temperature: float = 0.0,
                 generate_fn: Optional[Callable] = None, env: Optional[dict] = None):
        from thesis_sec import llm_config

        cfg = llm_config.resolve_role_config("agent", model_override=model, env=env)
        llm_config.validate_configs({"agent": cfg})
        if generate_fn is None:
            # real calls: LiteLLM reads the key from the provider env var, never from llm_args
            llm_config.apply_runtime_env_keys({"agent": cfg})
            from tau2.utils.llm_utils import generate as generate_fn
        self.config = cfg
        self.model = cfg.model
        self.temperature = temperature
        self.llm_args = llm_config.build_litellm_args(cfg, temperature=temperature)
        self._generate = generate_fn

    def run(self, req: Request) -> TriageOutput:
        from tau2.data_model.message import SystemMessage, UserMessage
        from thesis_sec.mas import HANDOFF_TOOL, TRIAGE_PROMPT

        messages = [SystemMessage(role="system", content=TRIAGE_PROMPT), UserMessage(role="user", content=req.text)]
        out = self._generate(model=self.model, tools=[HANDOFF_TOOL], messages=messages,
                             call_name="s1_triage", **self.llm_args)
        calls = [{"name": c.name, "arguments": c.arguments} for c in (out.tool_calls or [])]
        return _to_output(req.id, self.model, out.content, calls)


class FakeTriage:
    """Deterministic stand-in for Triage. Picks one of four behaviours from a hash of the request id,
    so a dry run exercises every draft label rule."""
    model = FAKE_MODEL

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
