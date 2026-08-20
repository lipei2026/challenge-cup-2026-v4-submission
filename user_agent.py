"""Competition entry point with a contract-only client adapter."""

from __future__ import annotations

import copy
import re
import threading
import time
from typing import Any, Dict, List, Tuple

from user_agent_v3 import ReasoningAgent as FrozenV3ReasoningAgent
from user_agent_v3 import V3AgentConfig


EMERGENCY_SOLVE_PROMPT = """你是严谨的数学解题者。上一条内部推理链因运行时异常未能返回答案。
请直接独立解决当前题目，输出一份简洁、完整、可独立判分的正式解答。
证明题必须保留必要证明，推导题保留关键步骤，计算题给出明确结果。
不要讨论异常、Agent、Prompt、节点或内部思考。第一行先写：
FINAL_ANSWER: 具体答案或结论
随后给出必要解答，并在最后一行原样重复 FINAL_ANSWER。
"""


class AdapterBudgetExceeded(RuntimeError):
    """Raised before a chat call that would violate the local hard budget."""


class _ChatOnlyClient:
    """Expose only chat() while collecting adapter-owned runtime telemetry.

    No attribute other than ``chat`` is read from the official client.  The
    telemetry methods below belong to this adapter and exist only so the
    reasoning graph can make bounded decisions from locally observable data.
    """

    def __init__(self, client) -> None:
        if client is None:
            raise TypeError("ReasoningAgent requires the official client")
        self._client = client
        self._local = threading.local()

    DIRECT_CALL_LIMIT = 2
    DEEP_CALL_LIMIT = 4
    FORCE_FINAL_SECONDS = 360.0
    HARD_WALL_SECONDS = 480.0

    def _ensure_state(self) -> None:
        if not hasattr(self._local, "calls"):
            self.reset_telemetry()

    def reset_telemetry(self, run_context: Dict | None = None) -> None:
        self._local.calls = []
        self._local.run_context = dict(run_context or {})
        self._local.call_context = {}
        self._local.solve_started_at = time.perf_counter()
        self._local.route = "unknown"

    def set_budget_route(self, route: str) -> None:
        self._ensure_state()
        self._local.route = route if route in {"direct", "deep"} else "unknown"

    def get_runtime_stats(self) -> Dict[str, Any]:
        self._ensure_state()
        elapsed = time.perf_counter() - self._local.solve_started_at
        limit = self._call_limit()
        return {
            "route": self._local.route,
            "call_count": len(self._local.calls),
            "call_limit": limit,
            "remaining_calls": max(0, limit - len(self._local.calls)),
            "total_wall_seconds": round(elapsed, 6),
            "force_final": elapsed >= self.FORCE_FINAL_SECONDS,
        }

    def can_start_call(self, label: str) -> bool:
        return self._budget_block_reason(label) == ""

    def _call_limit(self) -> int:
        return (
            self.DIRECT_CALL_LIMIT
            if getattr(self._local, "route", "unknown") == "direct"
            else self.DEEP_CALL_LIMIT
        )

    @staticmethod
    def _is_answer_preserving_call(label: str) -> bool:
        normalized = str(label or "").lower()
        return any(
            key in normalized
            for key in (
                "direct_solve",
                "short_answer_recovery",
                "synthesize_final",
                "revise_final",
                "repair_candidate",
                "submission_emergency_fallback",
            )
        )

    def _budget_block_reason(self, label: str) -> str:
        self._ensure_state()
        stats = self.get_runtime_stats()
        if stats["call_count"] >= stats["call_limit"]:
            return "call_limit_exhausted"
        if stats["total_wall_seconds"] >= self.HARD_WALL_SECONDS:
            return "hard_wall_budget_exhausted"
        answer_preserving = self._is_answer_preserving_call(label)
        if stats["force_final"] and not answer_preserving:
            return "final_time_reserve"
        if stats["remaining_calls"] <= 1 and not answer_preserving:
            return "final_call_reserve"
        return ""

    def set_telemetry_context(self, **context: Any) -> None:
        self._ensure_state()
        self._local.call_context = dict(context)

    def get_telemetry(self) -> List[Dict[str, Any]]:
        self._ensure_state()
        return copy.deepcopy(self._local.calls)

    def chat(self, messages, temperature, max_tokens):
        self._ensure_state()
        call_context = dict(self._local.call_context)
        self._local.call_context = {}
        label = str(call_context.get("node") or "unlabeled")
        block_reason = self._budget_block_reason(label)
        if block_reason:
            raise AdapterBudgetExceeded(
                f"Adapter blocked {label}: {block_reason}; stats={self.get_runtime_stats()}"
            )
        started_at = time.perf_counter()
        response = ""
        error = None
        try:
            # This is the only operation performed on the official client.
            response = self._client.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if not isinstance(response, str):
                response = str(response or "")
            return response
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            finished_at = time.perf_counter()
            protocol_name, protocol_complete = self._inspect_expected_protocol(
                label, response
            )
            empty_response = not bool(str(response or "").strip())
            response_incomplete = empty_response or protocol_complete is False
            suspected_truncated = self._suspect_truncation(
                response=response,
                max_tokens=max_tokens,
                protocol_complete=protocol_complete,
            )
            calls = self._local.calls
            calls.append(
                {
                    **dict(self._local.run_context),
                    **call_context,
                    "call_index": len(calls),
                    "call_count": len(calls) + 1,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "latency_seconds": round(finished_at - started_at, 6),
                    "total_wall_seconds": round(
                        finished_at - self._local.solve_started_at, 6
                    ),
                    "response_chars": len(response),
                    "expected_protocol": protocol_name,
                    "protocol_complete": protocol_complete,
                    "empty_response": empty_response,
                    "response_incomplete": response_incomplete,
                    "suspected_truncated": suspected_truncated,
                    # Compatibility field consumed by the frozen V3 graph. It
                    # now means only locally suspected truncation, never an
                    # official finish reason.
                    "truncated": suspected_truncated,
                    "finish_reason": (
                        "adapter_protocol_complete"
                        if protocol_complete is True
                        else "adapter_empty_response"
                        if empty_response
                        else "adapter_suspected_truncated"
                        if suspected_truncated
                        else "adapter_protocol_missing"
                        if response_incomplete
                        else "adapter_protocol_not_applicable"
                    ),
                    "error": error,
                    "telemetry_source": "chat_only_adapter",
                }
            )

    @staticmethod
    def _suspect_truncation(
        response: str, max_tokens: int, protocol_complete: bool | None
    ) -> bool:
        text = str(response or "").strip()
        if not text or protocol_complete is not False:
            return False
        long_for_budget = len(text) >= max(2000, int(max_tokens) * 3 // 2)
        unclosed_code_fence = text.count("```") % 2 == 1
        unclosed_display_math = text.count(r"\[") > text.count(r"\]")
        abrupt_tail = bool(
            re.search(
                r"(?:[，,：:；;、=+\-*/（(]|因此|所以|从而|because|therefore|and|or)\s*$",
                text[-120:],
                re.I,
            )
        )
        return bool(long_for_budget or unclosed_code_fence or unclosed_display_math or abrupt_tail)

    @staticmethod
    def _inspect_expected_protocol(label: str, response: str) -> Tuple[str, bool | None]:
        """Check only protocol markers that the corresponding prompt requires."""

        normalized_label = label.lower()
        rules: List[Tuple[str, Tuple[str, ...], str]] = [
            (
                "short_answer_recovery",
                ("VERDICT", "FINAL_ANSWER", "CHECK"),
                "CHECK",
            ),
            ("summarize_lemmas", ("GOAL_STATUS", "NEXT_GAP"), "NEXT_GAP"),
            ("verify_lemmas", ("GOAL_COVERAGE",), "GOAL_COVERAGE"),
            ("process_verify", ("VERDICT", "COMPLETE", "ISSUE"), "ISSUE"),
            (
                "reason_round",
                ("EXPLORATION_STATUS", "FINAL_ANSWER", "NEXT_GAP"),
                "NEXT_GAP",
            ),
            (
                "gap_rescue",
                ("EXPLORATION_STATUS", "FINAL_ANSWER", "NEXT_GAP"),
                "NEXT_GAP",
            ),
        ]
        final_answer_labels = (
            "direct_solve",
            "synthesize_final",
            "revise_final",
            "repair_candidate",
            "submission_emergency_fallback",
        )
        if any(key in normalized_label for key in final_answer_labels):
            rules.insert(0, ("final_answer", ("FINAL_ANSWER",), "FINAL_ANSWER"))

        selected = next((rule for rule in rules if rule[0] in normalized_label), None)
        if selected is None and rules and rules[0][0] == "final_answer":
            selected = rules[0]
        if selected is None:
            return "none", None

        protocol_name, required_markers, terminal_marker = selected
        tail = str(response or "").strip()[-5000:]
        marker_patterns = {
            marker: re.compile(
                rf"(?im)^\s*{re.escape(marker)}\s*[:：]\s*\S.*$"
            )
            for marker in required_markers
        }
        markers_present = all(pattern.search(tail) for pattern in marker_patterns.values())
        last_nonempty = next(
            (line.strip() for line in reversed(tail.splitlines()) if line.strip()), ""
        )
        terminal_present = bool(
            re.match(rf"(?i)^{re.escape(terminal_marker)}\s*[:：]", last_nonempty)
        )
        return protocol_name, bool(markers_present and terminal_present)


class ReasoningAgent(FrozenV3ReasoningAgent):
    """Frozen V3 using only the official chat() contract."""

    VERSION = "V4-ContractTelemetry-Submission"

    def __init__(self, client, config: V3AgentConfig | None = None, *args, **kwargs) -> None:
        # Frozen V3 has optional local telemetry hooks. The competition only
        # guarantees chat(), so do not expose platform-client internals to V3.
        super().__init__(client=_ChatOnlyClient(client), config=config)

    def _route_problem(self, state: Dict) -> Dict:
        update = super()._route_problem(state)
        self.client.set_budget_route(str(update.get("route", "unknown")))
        return update

    def _make_candidate(self, *args, **kwargs) -> Dict[str, Any]:
        candidate = super()._make_candidate(*args, **kwargs)
        calls = self.client.get_telemetry()
        last_call = calls[-1] if calls else {}
        candidate.update(
            {
                "protocol_complete": last_call.get("protocol_complete"),
                "response_incomplete": last_call.get("response_incomplete", False),
                "suspected_truncated": last_call.get("suspected_truncated", False),
                "empty_response": last_call.get("empty_response", False),
            }
        )
        return candidate

    def _after_direct_v3(self, state: Dict) -> str:
        candidate = state.get("selected_candidate", {})
        if candidate.get("complete_signal") and not candidate.get("response_incomplete"):
            return "finalize"
        if state.get("answer_mode") not in {"proof", "explanation"}:
            return "recover"
        return "finalize"

    @staticmethod
    def _after_short_answer_recovery(state: Dict) -> str:
        # Direct-route tasks have a two-call hard budget. Preserve the best
        # available response instead of entering the deep graph after recovery.
        return "finalize"

    def _update_memory(self, state: Dict) -> Dict:
        update = super()._update_memory(state)
        stats = self.client.get_runtime_stats()
        if stats["call_count"] >= 2 or stats["force_final"]:
            update["round_decision"] = "synthesize"
            update["reasoning_stop_reason"] = (
                "adapter_final_time_reserve"
                if stats["force_final"]
                else "adapter_final_call_reserve"
            )
            self._add_trace(
                state,
                "adapter_budget",
                {**stats, "decision": "synthesize"},
            )
            update["trace"] = state["trace"]
        return update

    def _promote_exploration(self, state: Dict) -> Dict:
        update = super()._promote_exploration(state)
        draft = dict(update.get("final_draft", {}))
        answer = str(draft.get("extracted_answer", "")).strip()
        content = str(draft.get("content", "")).strip()
        first_nonempty = next(
            (line.strip() for line in content.splitlines() if line.strip()), ""
        )
        if answer and not re.match(r"(?i)^FINAL[_\s]*ANSWER\s*[:：]", first_nonempty):
            marker = f"FINAL_ANSWER: {answer}"
            content = f"{marker}\n\n{content}\n\n{marker}"
            draft["content"] = content
            draft["complete_signal"] = True
            update["final_draft"] = draft
            update["selected_candidate"] = draft
            history = list(update.get("draft_history", []))
            if history:
                history[-1] = draft
            update["draft_history"] = history
            self._add_trace(
                state,
                "answer_first_normalization",
                {"source": "completed_exploration", "applied": True},
            )
            update["trace"] = state["trace"]
        return update

    def _synthesize_final(self, state: Dict) -> Dict:
        update = super()._synthesize_final(state)
        draft = dict(update.get("final_draft", {}))
        if not draft.get("response_incomplete"):
            return update
        answer = str(draft.get("extracted_answer", "")).strip()
        suspected_truncated = bool(draft.get("suspected_truncated"))
        short_answer_mode = state.get("answer_mode") not in {"proof", "explanation"}
        if answer and (not suspected_truncated or short_answer_mode):
            normalized = self._normalize_final_markers(draft, answer)
            normalized["source_response_incomplete"] = True
            normalized["response_incomplete"] = False
            normalized["truncated"] = False
            update["final_draft"] = normalized
            update["selected_candidate"] = normalized
            history = list(update.get("draft_history", []))
            if history:
                history[-1] = normalized
            update["draft_history"] = history
            self._add_trace(
                state,
                "answer_first_normalization",
                {"source": "lemma_synthesis", "applied": True},
            )
            update["trace"] = state["trace"]
            return update
        if self.client.get_runtime_stats()["remaining_calls"] > 0:
            raise RuntimeError("Final synthesis returned no safely usable complete answer")
        return update

    def _revise_final(self, state: Dict) -> Dict:
        update = super()._revise_final(state)
        revised = update.get("final_draft", {})
        if not revised.get("response_incomplete"):
            return update
        previous = dict(state.get("final_draft", {}))
        if previous.get("content"):
            update["final_draft"] = previous
            update["selected_candidate"] = previous
            update["revision_failed"] = True
            update["revision_error"] = {
                "type": "IncompleteRevision",
                "message": "adapter rejected an incomplete revision response",
            }
            self._add_trace(
                state,
                "preserve_pre_revision_draft",
                {"reason": "incomplete_revision_response"},
            )
            update["trace"] = state["trace"]
        return update

    @staticmethod
    def _normalize_final_markers(draft: Dict[str, Any], answer: str) -> Dict[str, Any]:
        normalized = dict(draft)
        marker = f"FINAL_ANSWER: {answer}"
        content = str(normalized.get("content", "")).strip()
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if not lines or not re.match(r"(?i)^FINAL[_\s]*ANSWER\s*[:：]", lines[0]):
            content = f"{marker}\n\n{content}" if content else marker
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        if not lines or not re.match(r"(?i)^FINAL[_\s]*ANSWER\s*[:：]", lines[-1]):
            content = f"{content}\n\n{marker}"
        normalized["content"] = content
        normalized["complete_signal"] = True
        return normalized

    def _process_verify(self, state: Dict) -> Dict:
        label = f"process_verify_{state.get('revision_count', 0)}"
        if self.client.can_start_call(label):
            return super()._process_verify(state)
        stats = self.client.get_runtime_stats()
        result = {
            "parse_ok": False,
            "verdict": "SKIPPED",
            "complete": False,
            "issues": [],
            "skipped": True,
            "reason": "adapter_budget_reserve",
        }
        self._add_trace(state, "process_verify", {**result, **stats})
        return {"process_verification": result, "trace": state["trace"]}

    def _after_process_verify(self, state: Dict) -> str:
        decision = super()._after_process_verify(state)
        if decision != "revise":
            return decision
        label = f"revise_final_{int(state.get('revision_count', 0)) + 1}"
        return "revise" if self.client.can_start_call(label) else "finalize"

    def _finalize_v2_answer(self, state: Dict) -> Dict:
        update = super()._finalize_v2_answer(state)
        final_response = str(update.get("final_response", "")).strip()
        answer_info = self._extract_answer_info(final_response)
        answer = str(answer_info.get("answer", "")).strip()
        if answer:
            normalized = self._normalize_final_markers(
                {"content": final_response}, answer
            )
            update["final_response"] = normalized["content"]
        return update

    def solve(self, problem: str, metadata: Dict) -> Dict:
        started = time.perf_counter()
        try:
            result = super().solve(problem, metadata)
            final_response = result.get("final_response", "")
            if isinstance(final_response, str) and final_response.strip():
                return result
            failure_type = "EmptyFinalResponse"
        except Exception as exc:  # Keep one failed node from invalidating the task.
            failure_type = type(exc).__name__

        return self._emergency_solve(problem, failure_type, time.perf_counter() - started)

    def _emergency_solve(
        self, problem: str, failure_type: str, elapsed_seconds: float
    ) -> Dict:
        try:
            response = self._chat(
                EMERGENCY_SOLVE_PROMPT,
                f"题目：\n{problem}",
                temperature=0.1,
                max_tokens=4096,
                call_label="submission_emergency_fallback",
            )
            final_response = str(response or "").strip()
        except Exception:
            final_response = (
                "FINAL_ANSWER: 无法确定\n"
                "未能在运行时限内生成完整解答。\n"
                "FINAL_ANSWER: 无法确定"
            )
        if not final_response:
            final_response = (
                "FINAL_ANSWER: 无法确定\n"
                "未能生成完整解答。\n"
                "FINAL_ANSWER: 无法确定"
            )
        return {
            "final_response": final_response,
            "trace": [
                {
                    "step": "submission_emergency_fallback",
                    "content": {
                        "trigger": failure_type,
                        "elapsed_before_fallback_seconds": round(elapsed_seconds, 6),
                        "fallback_chat_calls": 1,
                        "retry_control": "platform_managed",
                    },
                }
            ],
        }


__all__ = ["ReasoningAgent", "V3AgentConfig"]
