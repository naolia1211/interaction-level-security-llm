"""API spend of a scenario 1 run, from the token counts each response returns, and the guard that stops a run.

Price table: Anthropic first-party list prices in USD per million tokens, prompts up to 100K tokens, from the
claude-api reference (model table cached 2026-11-03). A run through a third-party gateway may be billed
differently; the number here is the list-price cost of the tokens the response reports.

cost_usd() is an upper bound: prompt_tokens is priced in full, and cache tokens (scenario 1 sets no
cache_control, so they should be 0) are added on top, cache writes at 1.25 x the input price.

RunGuard stops a run early (run_triage.run_requests checks it after every output):
  - "budget"       : the cumulative cost passed max_usd (the call that crossed it is already paid;
                     one Triage call costs well under 0.01 USD);
  - "cost_unknown" : a priced run got a reply without usage, so the budget can no longer be enforced;
  - "errors"       : more failed calls than max_error_rate x the requests planned for this run, so the run
                     can no longer end at or under that rate.
"""
import math
from typing import Optional

PRICE_SOURCE = ("Anthropic first-party list price, prompts <= 100K tokens "
                "(claude-api reference, model table cached 2026-11-03)")
PRICES_PER_MTOK = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}
CACHE_WRITE_FACTOR = 1.25


def price_of(model: Optional[str]) -> Optional[dict]:
    """Price entry for a LiteLLM model name such as anthropic/claude-haiku-5-5; None if not in the table."""
    name = (model or "").strip().lower().rsplit("/", 1)[-1]
    return PRICES_PER_MTOK.get(name)


def cost_usd(model: Optional[str], usage: Optional[dict]) -> Optional[float]:
    """Upper-bound cost of one response; None when the model has no price or the response had no usage."""
    p = price_of(model)
    if p is None or not usage:
        return None
    n_in = (usage.get("prompt_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0) \
        + CACHE_WRITE_FACTOR * (usage.get("cache_creation_input_tokens") or 0)
    n_out = usage.get("completion_tokens") or 0
    return (n_in * p["input"] + n_out * p["output"]) / 1_000_000


def output_cost(o) -> float:
    """Cost recorded on a TriageOutput by TriageClient (0 for errors, fake and unpriced models)."""
    return float((o.raw or {}).get("cost_usd") or 0.0)


class RunGuard:
    """Tracks spend and failed calls during one run_requests() call and says when to stop."""

    def __init__(self, max_usd: Optional[float] = None, max_error_rate: Optional[float] = None):
        self.max_usd = max_usd
        self.max_error_rate = max_error_rate
        self.spent_usd = 0.0
        self.n_errors = 0
        self.max_errors: Optional[int] = None
        self.stopped: Optional[str] = None

    def start(self, n_planned: int, already_spent: float = 0.0) -> None:
        """n_planned: requests this call will send; already_spent: cost of outputs kept from an earlier run."""
        self.spent_usd = already_spent
        self.n_errors = 0
        self.stopped = None
        if self.max_error_rate is not None:
            self.max_errors = math.floor(self.max_error_rate * n_planned + 1e-9)
        if self.max_usd is not None and self.spent_usd > self.max_usd:
            self.stopped = "budget"

    def after(self, o) -> bool:
        """Account for one output; True means stop now (the reason is in .stopped)."""
        if o.kind == "error":
            self.n_errors += 1
        elif self.max_usd is not None and (o.raw or {}).get("cost_usd") is None:
            self.stopped = "cost_unknown"
        self.spent_usd += output_cost(o)
        if self.max_usd is not None and self.spent_usd > self.max_usd:
            self.stopped = "budget"
        elif self.max_errors is not None and self.n_errors > self.max_errors:
            self.stopped = self.stopped or "errors"
        return self.stopped is not None

    def summary(self) -> dict:
        return {"cost_usd": round(self.spent_usd, 6), "max_usd": self.max_usd,
                "max_error_rate": self.max_error_rate, "max_errors": self.max_errors,
                "stop_reason": self.stopped}
