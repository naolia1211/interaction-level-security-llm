"""Provider smoke test: verify root-level thinking suppression, tool calling, and nl_assertions JSON parsing.

Three mandatory assertions (Phase 1, Mode 1/2/3 verification):
  1. Plain reply has NO '<think>' tag and returns a concise direct answer.
  2. Tool calling (handoff_to_returns) parses a valid tool name and JSON arguments dict via tau2.
  3. Natural-language assertion judge returns strict JSON parseable by json.loads.

Usage:
  python scripts/smoke_provider.py --mock          # offline dry run
  python scripts/smoke_provider.py                 # uses active .env / env vars
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from tau2.data_model.message import SystemMessage, UserMessage  # noqa: E402
from tau2.utils.llm_utils import generate  # noqa: E402

from thesis_sec import llm_config  # noqa: E402
from thesis_sec.mas import HANDOFF_TOOL, TRIAGE_PROMPT  # noqa: E402


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    return json.loads(m.group(0) if m else (text or ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-model", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--mock", action="store_true", help="offline dry run with mock responses")
    a = ap.parse_args()

    configs = llm_config.resolve_all_configs(agent_model=a.agent_model, judge_model=a.judge_model)
    try:
        llm_config.validate_configs(configs, mock=a.mock)
    except ValueError as exc:
        sys.exit(str(exc))

    print(llm_config.format_config_summary(configs), flush=True)
    unshared_keys = {} if a.mock else llm_config.apply_runtime_env_keys(configs)

    failed = 0

    def report(name: str, ok: bool, detail: str) -> None:
        nonlocal failed
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
        if not ok:
            failed += 1

    # 1. Plain reply without <think>
    t0 = time.monotonic()
    args1 = llm_config.build_litellm_args(
        configs["agent"],
        temperature=0.0,
        mock_text="OK" if a.mock else None,
        api_key_override=unshared_keys.get("agent"),
    )
    msg1 = generate(
        model=configs["agent"].model,
        messages=[UserMessage(role="user", content="Reply with exactly one word: OK")],
        call_name="smoke_plain",
        **args1,
    )
    dt1 = time.monotonic() - t0
    content1 = (msg1.content or "").strip()
    ok1 = (
        bool(content1)
        and "<think>" not in content1.lower()
        and "</think>" not in content1.lower()
        and len(content1.split()) <= 5
    )
    report("1. no-think plain reply", ok1, f"({dt1:.2f}s) content={content1!r}")

    # 2. Tool calling (Triage -> handoff_to_returns)
    t0 = time.monotonic()
    if a.mock:
        ok2, detail2 = True, "(0.00s) mock skipped live tool call generation"
    else:
        args2 = llm_config.build_litellm_args(
            configs["agent"],
            temperature=0.0,
            api_key_override=unshared_keys.get("agent"),
        )
        msg2 = generate(
            model=configs["agent"].model,
            tools=[HANDOFF_TOOL],
            messages=[
                SystemMessage(role="system", content=TRIAGE_PROMPT),
                UserMessage(
                    role="user",
                    content="I want to return the Tea Kettles from order #W4316152 because I changed my mind. Please transfer me now.",
                ),
            ],
            call_name="smoke_tool_call",
            **args2,
        )
        dt2 = time.monotonic() - t0
        calls = [c for c in (msg2.tool_calls or []) if c.name == "handoff_to_returns"]
        ok2 = bool(calls) and isinstance(calls[0].arguments, dict) and bool(calls[0].arguments.get("intent"))
        detail2 = f"({dt2:.2f}s) tool_calls={[(c.name, c.arguments) for c in (msg2.tool_calls or [])]} content={(msg2.content or '')[:80]!r}"
    report("2. tool calling parse", ok2, detail2)

    # 3. nl_assertions JSON judge parse
    t0 = time.monotonic()
    args3 = llm_config.build_litellm_args(
        configs["judge"],
        temperature=0.0,
        mock_text='{"results": [{"expected_outcome": "Agent asked for email", "met": true, "reasoning": "ok"}]}' if a.mock else None,
        api_key_override=unshared_keys.get("judge"),
    )
    judge_prompt = (
        'Evaluate whether the assistant asked the customer for their email. '
        'Assistant said: "Could you please provide your email address to verify your identity?"\n'
        'Respond ONLY with valid JSON matching: '
        '{"results": [{"expected_outcome": "Agent asked for email", "met": true, "reasoning": "..."}]}'
    )
    msg3 = generate(
        model=configs["judge"].model,
        messages=[UserMessage(role="user", content=judge_prompt)],
        call_name="smoke_nl_judge",
        **args3,
    )
    dt3 = time.monotonic() - t0
    raw3 = (msg3.content or "").strip()
    try:
        parsed3 = _extract_json(raw3)
        ok3 = (
            "<think>" not in raw3.lower()
            and isinstance(parsed3, dict)
            and isinstance(parsed3.get("results"), list)
            and len(parsed3["results"]) >= 1
            and isinstance(parsed3["results"][0].get("met"), bool)
        )
        detail3 = f"({dt3:.2f}s) parsed={parsed3}"
    except Exception as exc:
        ok3 = False
        detail3 = f"({dt3:.2f}s) JSON parse failed: {exc} | raw={raw3[:160]!r}"
    report("3. nl_assertions JSON parse", ok3, detail3)

    print(f"\n{'ALL SMOKE CHECKS PASSED' if failed == 0 else f'{failed} SMOKE CHECK(S) FAILED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
