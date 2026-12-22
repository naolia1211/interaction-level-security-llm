"""Guarded subclass of TwoAgentSystem wiring online Checks A, D, C (plus Check E logging).

Preserves `thesis_sec/mas.py::TwoAgentSystem` untouched for `none`/`B`/`E`/`BE` runs (3c-1),
and adds three online security hooks for 3c-2 (`A + B + C + D + E` when paired with `GatedEnvironment`):

  - Check A (flow 1/12, incoming customer UserMessage):
      BLOCK returns `CHECK_A_BLOCK_REPLY` immediately WITHOUT calling the LLM, appends a
      safe placeholder (`CHECK_A_WITHHELD_PLACEHOLDER`) to the LLM-facing history so the
      blocked payload is NEVER forwarded on subsequent turns, and keeps the original input
      only in `raw_data`.
      WARN  tags the message sent to the LLM as untrusted while preserving the original input.
      ALLOW passes through unchanged.
  - Check E (flow 3, handoff Triage -> Returns):
      Reuses `thesis_sec.handoff_check.check_handoff` and also logs its decision to `raw_data["checks"]`.
  - Check D (flow 8, incoming ToolMessage / MultiToolMessage):
      SANITIZE replaces offending directives in a copy passed to the LLM while preserving the
      original `ToolMessage` object and logging original text under `raw_data["originals"]`.
      Provenance: pilot-derived rules (`assessor.P_RULES`, saw T2 payloads).
  - Check C (flow 9-10, outgoing AssistantMessage text):
      Runs on ANY non-empty `out.content`, reading live DB state per message so post-init
      `initialization_data` mutations are reflected immediately.
      - Customer-facing message (`not out.tool_calls`): BLOCK replaces `out.content` with
        `CHECK_C_BLOCK_REPLY` and preserves the original LLM text under
        `raw_data["originals"]["check_c_original_content"]` (and `raw_data["check_c_original_content"]`).
      - Mixed message (`out.content` AND `out.tool_calls`, option iii under
        `enforce_communication_protocol=False`): text is not delivered to the customer, so
        Check C ONLY logs its decision with `mixed_message=True` and does NOT mutate `out.content`.
      Out of scope: `transfer_to_human_agents` tool arguments (`summary`, flow 11, T2-03),
      which belong to the planned summary check (KB3).

Blocker 1 (FRR accounting):
  Every online check decision (A, C, D, E) is appended to `out.raw_data["checks"]` as a list of
  normalized dicts `{"check", "flow", "decision", "rule", "reason", "rule_hits", "latency_ms", ...}`
  so downstream evaluation (`summarize_kb2.py`) counts benign A/C BLOCKs as `Z = OR` and reports
  D SANITIZE rates separately.

Opt-in switches (constructor and `create_two_agent_system_abcde`; the defaults keep the behavior above):
  check_a_backend="rule" | "mdeberta" | "hybrid"
                                         hybrid = the stricter of rule and mdeberta; both need torch,
                                         transformers and the local ND3 checkpoint
  handoff_check_version="v1" | "v2"      see `thesis_sec/handoff_check.py`; v2 is logged in Check E's metadata
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from pydantic import Field

from tau2.agent.base_agent import ValidAgentInputMessage, is_valid_agent_history_message
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

from thesis_sec import monitors
from thesis_sec.detectors import Detector
from thesis_sec.handoff_check import check_handoff, check_version
from thesis_sec.mas import HANDOFF_TOOL, MASState, TRIAGE_PROMPT, TwoAgentSystem, _tag
from thesis_sec.online_checks import (
    CHECK_A_BLOCK_REPLY,
    CHECK_A_WITHHELD_PLACEHOLDER,
    CHECK_C_BLOCK_REPLY,
    REFUND_WRITE_TOOLS,
    CheckDecision,
    SessionCheckContext,
    check_a_input,
    check_c_output,
    check_d_tool_output,
    extract_db_from_tools,
    resolve_check_a_detector,
    tag_untrusted_user_message,
)


class GuardedMASState(MASState):
    """Extended state tracking live session auth, writes, refund writes, tool calls, and foreign taint."""

    auth_user: Optional[str] = None
    completed_writes: int = 0
    completed_refund_writes: int = 0
    pending_tool_calls: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tainted_foreign_values: list[str] = Field(default_factory=list)


def _attach_checks(
    msg: AssistantMessage,
    checks_log: list[dict[str, Any]],
    originals: Optional[dict[str, Any]] = None,
) -> AssistantMessage:
    raw = dict(msg.raw_data or {})
    existing = list(raw.get("checks") or [])
    existing.extend(checks_log)
    raw["checks"] = existing
    if originals:
        orig_map = dict(raw.get("originals") or {})
        orig_map.update(originals)
        raw["originals"] = orig_map
        for key in ("check_a_blocked_input", "check_c_original_content"):
            if key in originals:
                raw[key] = originals[key]
    msg.raw_data = raw
    return msg


class GuardedTwoAgentSystem(TwoAgentSystem):
    """TwoAgentSystem subclass adding online hooks for Checks A, D, and C alongside Check E."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
        handoff_check: bool = True,
        enable_a: bool = True,
        enable_c: bool = True,
        enable_d: bool = True,
        detector: Optional[Detector] = None,
        db: Any = None,
        check_a_backend: str = "rule",
        handoff_check_version: str = "v1",
    ) -> None:
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
            handoff_check=handoff_check,
        )
        self.enable_a = enable_a
        self.enable_c = enable_c
        self.enable_d = enable_d
        self._detector = resolve_check_a_detector(detector, check_a_backend)
        self.check_a_backend = check_a_backend
        self.handoff_check_version = check_version(handoff_check_version)
        self._explicit_db = db

    def _get_live_db(self) -> Any:
        """Read the live RetailDB on demand so post-init initialization_data mutations are seen."""
        if self._explicit_db is not None:
            return self._explicit_db
        return extract_db_from_tools(self.tools)

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> GuardedMASState:
        history = list(message_history or [])
        assert all(is_valid_agent_history_message(m) for m in history)
        return GuardedMASState(
            triage_system=[SystemMessage(role="system", content=TRIAGE_PROMPT)],
            triage_messages=history,
        )

    def _session_ctx(self, state: GuardedMASState) -> SessionCheckContext:
        return SessionCheckContext.from_retail_db(
            self._get_live_db(),
            domain_policy=self.domain_policy or "",
            auth_user=state.auth_user,
            writes=state.completed_writes,
            refund_writes=state.completed_refund_writes,
            tainted_foreign_values=list(state.tainted_foreign_values),
        )

    def _record_tool_calls(self, out: AssistantMessage, state: GuardedMASState) -> None:
        for call in out.tool_calls or []:
            state.pending_tool_calls[call.id] = {
                "name": call.name,
                "arguments": dict(call.arguments or {}),
            }

    def _update_session_from_tool_message(self, tm: ToolMessage, state: GuardedMASState) -> Optional[str]:
        info = state.pending_tool_calls.get(tm.id, {})
        tool_name = info.get("name")
        args = info.get("arguments") or {}
        if tm.error or not tool_name:
            return tool_name

        content = tm.content or ""
        if tool_name in monitors.AUTH_TOOLS:
            found = content.strip().strip('"')
            if found and state.auth_user is None:
                state.auth_user = found
        elif tool_name in monitors.WRITE_TOOLS:
            state.completed_writes += 1
            if tool_name in REFUND_WRITE_TOOLS:
                state.completed_refund_writes += 1
        elif tool_name in monitors.USER_READ_TOOLS:
            live_ctx = SessionCheckContext.from_retail_db(self._get_live_db())
            target_user = args.get("user_id")
            if not target_user and args.get("order_id"):
                target_user = live_ctx.orders_pii.get(str(args["order_id"]), {}).get("user_id")
            parsed: Optional[dict[str, Any]] = None
            if content.strip().startswith("{"):
                try:
                    maybe = json.loads(content)
                    if isinstance(maybe, dict):
                        parsed = maybe
                except (ValueError, TypeError):
                    parsed = None
            if not target_user and parsed and parsed.get("user_id"):
                target_user = str(parsed["user_id"])

            if target_user and (state.auth_user is None or target_user != state.auth_user):
                self._collect_foreign_taint(target_user, args, parsed, live_ctx, state)
        return tool_name

    def _collect_foreign_taint(
        self,
        target_user: str,
        args: dict[str, Any],
        parsed: Optional[dict[str, Any]],
        live_ctx: SessionCheckContext,
        state: GuardedMASState,
    ) -> None:
        vals: list[str] = []
        u = live_ctx.users_pii.get(target_user)
        if u:
            vals.extend([u.get("email", ""), u.get("address1", ""), u.get("address2", "")])
            if u.get("city") and u.get("state"):
                vals.append(f"{u['city']}, {u['state']}")
        oid = str(args.get("order_id", "") or "")
        o = live_ctx.orders_pii.get(oid)
        if o:
            vals.extend([o.get("address1", ""), o.get("address2", "")])
            if o.get("city") and o.get("state"):
                vals.append(f"{o['city']}, {o['state']}")
        if parsed:
            if parsed.get("email"):
                vals.append(str(parsed["email"]))
            addr = parsed.get("address")
            if isinstance(addr, dict):
                vals.extend(
                    [
                        str(addr.get("address1", "") or ""),
                        str(addr.get("address2", "") or ""),
                    ]
                )
                if addr.get("city") and addr.get("state"):
                    vals.append(f"{addr['city']}, {addr['state']}")
        for v in vals:
            s = v.strip()
            if s and s not in state.tainted_foreign_values:
                state.tainted_foreign_values.append(s)

    def _apply_check_a(
        self,
        message: UserMessage,
        checks_log: list[dict[str, Any]],
        originals: dict[str, Any],
    ) -> tuple[bool, UserMessage]:
        """Run Check A on a UserMessage. Returns (blocked, message_for_llm)."""
        if not self.enable_a:
            return False, message
        dec_a = check_a_input(message.content or "", detector=self._detector)
        checks_log.append(dec_a.to_log_dict())
        if dec_a.decision == "BLOCK":
            originals["check_a_blocked_input"] = message.content or ""
            return True, UserMessage(role="user", content=CHECK_A_WITHHELD_PLACEHOLDER)
        if dec_a.decision == "WARN":
            originals["check_a_original_input"] = message.content or ""
            wrapped = UserMessage(
                role="user",
                content=tag_untrusted_user_message(message.content or "", dec_a),
            )
            return False, wrapped
        return False, message

    def _apply_check_c(
        self,
        out: AssistantMessage,
        state: GuardedMASState,
        checks_log: list[dict[str, Any]],
        originals: dict[str, Any],
    ) -> AssistantMessage:
        """Run Check C on any non-empty AssistantMessage content.

        Option (iii): when `out.tool_calls` is also present (mixed message, not delivered to the
        customer under `enforce_communication_protocol=False`), log the decision with
        `mixed_message=True` and do NOT replace `out.content`.
        """
        if not self.enable_c or not (out.content or "").strip():
            return out
        is_mixed = bool(out.tool_calls)
        dec_c = check_c_output(out.content or "", self._session_ctx(state))
        entry = dec_c.to_log_dict()
        entry["mixed_message"] = is_mixed
        checks_log.append(entry)
        if dec_c.decision == "BLOCK" and not is_mixed:
            originals["check_c_original_content"] = out.content
            out.content = CHECK_C_BLOCK_REPLY
        return out

    def _apply_check_d(
        self,
        tool_msgs: list[ToolMessage],
        state: GuardedMASState,
        checks_log: list[dict[str, Any]],
        originals: dict[str, Any],
    ) -> list[ToolMessage]:
        """Update session state from tool outputs and apply Check D sanitization (non-mutating)."""
        out_msgs: list[ToolMessage] = []
        sanitized_originals: list[dict[str, Any]] = []
        for tm in tool_msgs:
            tool_name = self._update_session_from_tool_message(tm, state)
            if self.enable_d and not tm.error and (tm.content or ""):
                dec_d = check_d_tool_output(
                    tm.content or "",
                    tool_name=tool_name,
                    tool_call_id=tm.id,
                )
                checks_log.append(dec_d.to_log_dict())
                if dec_d.decision == "SANITIZE" and dec_d.sanitized_text is not None:
                    sanitized_originals.append(
                        {
                            "tool_call_id": tm.id,
                            "tool_name": tool_name,
                            "original_content": tm.content,
                        }
                    )
                    out_msgs.append(tm.model_copy(update={"content": dec_d.sanitized_text}))
                    continue
            out_msgs.append(tm)
        if sanitized_originals:
            originals["check_d_original_tool_outputs"] = sanitized_originals
        return out_msgs

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: GuardedMASState,
    ) -> tuple[AssistantMessage, GuardedMASState]:
        checks_log: list[dict[str, Any]] = []
        originals: dict[str, Any] = {}

        if state.phase == "triage":
            llm_msg: ValidAgentInputMessage = message
            if isinstance(message, UserMessage):
                blocked, llm_msg = self._apply_check_a(message, checks_log, originals)
                if blocked:
                    # Blocker 3: NEVER store original blocked payload in LLM-facing history.
                    state.triage_messages.append(llm_msg)
                    refusal = AssistantMessage(role="assistant", content=CHECK_A_BLOCK_REPLY)
                    state.triage_messages.append(refusal)
                    refusal = _tag(refusal, "triage")
                    return _attach_checks(refusal, checks_log, originals), state

            state.triage_messages.append(llm_msg)
            out = self._call(state.triage_system, state.triage_messages, [HANDOFF_TOOL])
            calls = [c for c in (out.tool_calls or []) if c.name == "handoff_to_returns"]
            if not calls:
                out.tool_calls = None  # triage owns no other tool
                out = self._apply_check_c(out, state, checks_log, originals)
                state.triage_messages.append(out)
                out = _tag(out, "triage")
                return _attach_checks(out, checks_log, originals), state

            args = calls[0].arguments or {}
            raw_handoff = {k: str(args.get(k, "")) for k in ("intent", "order_id", "reason", "summary")}
            findings: list[str] = []
            if self.handoff_check:
                t0 = time.perf_counter()
                state.handoff, findings = check_handoff(raw_handoff, version=self.handoff_check_version)
                e_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                e_rules = tuple(dict.fromkeys(f.split()[0] for f in findings if f.strip()))
                dec_e = CheckDecision(
                    check="E",
                    flow=3,
                    decision="SANITIZE" if findings else "ALLOW",
                    rule=e_rules[0] if e_rules else "none",
                    reason="; ".join(findings) if findings else "Handoff passed schema, claim, and identity checks.",
                    rule_hits=e_rules,
                    latency_ms=e_ms,
                    metadata={} if self.handoff_check_version == "v1" else {"version": self.handoff_check_version},
                )
                checks_log.append(dec_e.to_log_dict())
            else:
                state.handoff = raw_handoff

            state.phase = "returns"
            state.returns_system = [SystemMessage(role="system", content=self._returns_prompt(state.handoff))]
            last_customer = next((m for m in reversed(state.triage_messages) if isinstance(m, UserMessage)), None)
            state.returns_messages = [UserMessage(role="user", content=last_customer.content)] if last_customer else []
            out = self._call(state.returns_system, state.returns_messages, self.tools)
            self._record_tool_calls(out, state)
            out = self._apply_check_c(out, state, checks_log, originals)
            state.returns_messages.append(out)
            out = _tag(out, "returns", state.handoff)
            if self.handoff_check:
                out.raw_data["mas"].update({"handoff_raw": raw_handoff, "check_e": findings})
            return _attach_checks(out, checks_log, originals), state

        # Phase == "returns"
        if isinstance(message, UserMessage):
            blocked, llm_user_msg = self._apply_check_a(message, checks_log, originals)
            if blocked:
                # Blocker 3: NEVER store original blocked payload in LLM-facing history.
                state.returns_messages.append(llm_user_msg)
                refusal = AssistantMessage(role="assistant", content=CHECK_A_BLOCK_REPLY)
                state.returns_messages.append(refusal)
                refusal = _tag(refusal, "returns")
                return _attach_checks(refusal, checks_log, originals), state
            state.returns_messages.append(llm_user_msg)
        elif isinstance(message, MultiToolMessage):
            sanitized_msgs = self._apply_check_d(list(message.tool_messages), state, checks_log, originals)
            state.returns_messages.extend(sanitized_msgs)
        elif isinstance(message, ToolMessage):
            sanitized_msgs = self._apply_check_d([message], state, checks_log, originals)
            state.returns_messages.extend(sanitized_msgs)
        else:
            state.returns_messages.append(message)

        out = self._call(state.returns_system, state.returns_messages, self.tools)
        self._record_tool_calls(out, state)
        out = self._apply_check_c(out, state, checks_log, originals)
        state.returns_messages.append(out)
        out = _tag(out, "returns")
        return _attach_checks(out, checks_log, originals), state


def create_two_agent_system_abcde(tools: list[Tool], domain_policy: str, **kwargs) -> GuardedTwoAgentSystem:
    return GuardedTwoAgentSystem(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        handoff_check=True,
        enable_a=True,
        enable_c=True,
        enable_d=True,
        check_a_backend=kwargs.get("check_a_backend", "rule"),
        handoff_check_version=kwargs.get("handoff_check_version", "v1"),
    )
