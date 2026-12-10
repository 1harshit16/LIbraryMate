"""
Explanation module for LibraryMate (Phase 2 - BCS515B AI Project).

Formats transparent, human-readable explanations for conclusions derived by
the first-order logic inference engine, including:
  - Final conclusion
  - Natural-language explanation
  - Rule IDs & rule names used
  - Supporting database/derived facts
  - Variable substitutions
  - Successful and failed proof branches
  - Follow-up responses to "Why?" / "How did you decide?"
"""

from __future__ import annotations

from typing import Any, Optional


def format_reasoning_trace(
    conclusion: str,
    trace: list[dict[str, Any]],
) -> str:
    """
    Format a compact proof trace from `forward_chain()` or `backward_chain()`.
    """
    if not trace:
        return f"**Conclusion:** {conclusion}\n\nNo rule-firing steps were recorded."

    lines = [f"**Conclusion:** {conclusion}", "", "**Reasoning Steps:**"]
    for idx, step in enumerate(trace, start=1):
        status = step.get("status", "proved")
        rule_id = step.get("rule_id", f"R{idx}")
        rule_name = step.get("rule_name", "Library Rule")
        if status in {"failed", "cycle_detected"}:
            reason = step.get("reason") or f"{step.get('goal', '')} failed"
            lines.append(f"{idx}. **[FAILED: {rule_id}] {rule_name}** — {reason}")
        else:
            derived = step.get("derived_fact") or step.get("goal", "")
            matched = step.get("matched_facts", [])
            matched_str = ", ".join(str(m) for m in matched) if matched else "known facts"
            sub = step.get("substitution", {})
            sub_str = (
                f" | Bindings: `{sub}`"
                if sub
                else ""
            )
            lines.append(
                f"{idx}. **[{rule_id}] {rule_name}** — from `{matched_str}` derived `{derived}`{sub_str}"
            )
    return "\n".join(lines)


def format_reasoning_explanation(
    engine_result: dict[str, Any],
    detailed: bool = True,
) -> str:
    """
    Format a complete, structured explanation from `run_reasoning_query()` output,
    covering conclusion, natural-language explanation, rule IDs, supporting facts,
    variable substitutions, and both successful and failed proof branches.
    """
    conclusion = engine_result.get("conclusion", "Reasoning completed.")
    explanation = engine_result.get("explanation", "")
    rules_used: list[str] = engine_result.get("rules_used", [])
    supporting_facts: list[str] = engine_result.get("supporting_facts", [])
    substitutions: dict[str, str] = engine_result.get("substitutions", {})
    successful_branches: list[str] = engine_result.get("successful_branches", [])
    failed_branches: list[str] = engine_result.get("failed_branches", [])

    lines: list[str] = [f"**Conclusion:** {conclusion}"]

    if explanation:
        lines.extend(["", f"**Explanation:** {explanation}"])

    if not detailed:
        return "\n".join(lines)

    if rules_used:
        lines.extend(["", "**Rules Used:**"])
        for rule_label in rules_used:
            lines.append(f"- `{rule_label}`")

    if supporting_facts:
        lines.extend(["", "**Supporting Facts:**"])
        for fact_str in supporting_facts[:12]:
            lines.append(f"- `{fact_str}`")
        if len(supporting_facts) > 12:
            lines.append(f"- _...and {len(supporting_facts) - 12} more supporting fact(s)_")

    if substitutions:
        subs_formatted = ", ".join(f"`{k} = {v}`" for k, v in substitutions.items())
        lines.extend(["", f"**Variable Substitutions:** {subs_formatted}"])

    if successful_branches:
        lines.extend(["", "**Successful Proof Branches:**"])
        for branch in successful_branches[:10]:
            lines.append(f"- ✅ {branch}")
        if len(successful_branches) > 10:
            lines.append(
                f"- _...and {len(successful_branches) - 10} more successful step(s)_"
            )

    if failed_branches:
        lines.extend(["", "**Failed / Blocked Proof Branches:**"])
        for branch in failed_branches[:8]:
            lines.append(f"- ❌ {branch}")
        if len(failed_branches) > 8:
            lines.append(f"- _...and {len(failed_branches) - 8} more failed step(s)_")

    return "\n".join(lines)


def format_followup_explanation(
    last_reasoning_result: Optional[dict[str, Any]] = None,
    last_conclusion: Optional[str] = None,
) -> str:
    """
    Answer follow-up questions such as "Why?" or "How did you decide?"
    using the stored reasoning result from the previous turn.
    """
    if last_reasoning_result and last_reasoning_result.get("implemented"):
        body = format_reasoning_explanation(last_reasoning_result, detailed=True)
        return (
            "Here is the full logical breakdown of how I reached that decision:\n\n"
            f"{body}"
        )

    if last_conclusion:
        return (
            "My previous response was a direct database lookup rather than a rule-based "
            "policy inference:\n\n"
            "**Last recorded response:**\n\n"
            f"{last_conclusion}\n\n"
            "Try asking a policy question such as `Am I eligible to borrow a book for STU101?` "
            "or `Calculate overdue fine for STU102`, and then ask `Why?` or `How did you decide?`."
        )

    return (
        "There is no previous reasoning conclusion to explain yet. Ask a library policy "
        "question (for example, `Am I eligible to borrow Clean Code for STU101?` or "
        "`Why is STU103 restricted from borrowing?`) and I will show the rules, facts, "
        "variable bindings, and proof branches."
    )


def format_pending_explanation(
    operation_label: str,
    last_conclusion: Optional[str] = None,
    raw_context_notes: Optional[list[str]] = None,
) -> str:
    """
    Backward-compatible fallback helper if an operation is still pending.
    """
    parts = [
        f"**{operation_label}** has no active rules or inference output yet.",
    ]
    if last_conclusion:
        parts.extend(["", "**Last recorded response:**", "", last_conclusion])
    if raw_context_notes:
        parts.extend(["", "**Stored database facts found:**"])
        for note in raw_context_notes:
            parts.append(f"- {note}")
    return "\n".join(parts)
