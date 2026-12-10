"""
First-order logic inference engine for LibraryMate (Phase 2 - BCS515B AI Project).

Implements:
  1. `unify(expr1, expr2, substitution=None)` — General-purpose first-order
     unification with occurs-check, repeated variable consistency, and compound
     predicate support.
  2. `forward_chain(facts, rules, max_iterations=100, goal=None)` — Stratified,
     data-driven forward chaining with loop/duplicate prevention and proof traces.
  3. `backward_chain(goal, facts, rules, visited=None)` — Goal-driven backward
     chaining with variable standardization, cycle detection, and tracking of
     both successful and failed proof branches.
  4. `run_reasoning_query(intent, context, db_path=None)` — Connects all five
     LibraryMate reasoning intents to database-derived facts and `LIBRARY_RULES`.
"""

from __future__ import annotations

from datetime import date
from itertools import count
from pathlib import Path
from typing import Any, Optional, Union

from database import (
    get_book_availability,
    get_book_by_id,
    get_loans_by_student,
    get_member,
)
from knowledge_base import Fact, Rule, get_rules, load_facts_from_db

_RENAME_COUNTER = count(1)
_BUILTIN_PREDICATES = {"gt", "ge", "lt", "le", "eq", "neq", "mul", "add"}


# ---------------------------------------------------------------------------
# 1. Unification & Substitution Helpers
# ---------------------------------------------------------------------------
def is_variable(expr: Any) -> bool:
    """
    Return True if `expr` represents a logical variable (string starting with '?').

    Example:
        >>> is_variable("?student")
        True
        >>> is_variable("STU101")
        False
    """
    return isinstance(expr, str) and expr.startswith("?") and len(expr) > 1


def apply_substitution(expr: Any, substitution: Optional[dict[str, Any]]) -> Any:
    """
    Recursively substitute bound variables in `expr` using `substitution`.

    Follows variable chains safely (e.g. `?x -> ?y -> STU101`) with a cycle
    guard and reconstructs compound `Fact` or `tuple`/`list` structures.
    """
    if not substitution:
        return expr

    if is_variable(expr):
        seen: set[str] = set()
        current: Any = expr
        while is_variable(current) and current in substitution and current not in seen:
            seen.add(current)
            current = substitution[current]
        if current != expr:
            return apply_substitution(current, substitution)
        return current

    if isinstance(expr, Fact):
        new_args = tuple(apply_substitution(arg, substitution) for arg in expr.args)
        return Fact(expr.predicate, new_args)

    if isinstance(expr, tuple):
        return tuple(apply_substitution(item, substitution) for item in expr)

    if isinstance(expr, list):
        return [apply_substitution(item, substitution) for item in expr]

    return expr


def _occurs_check(var: str, value: Any, substitution: dict[str, Any]) -> bool:
    """
    Return True if `var` occurs anywhere inside `value` (preventing cyclic
    bindings such as `?x = f(?x)`).
    """
    resolved = apply_substitution(value, substitution)
    if var == resolved:
        return True
    if isinstance(resolved, Fact):
        return any(_occurs_check(var, arg, substitution) for arg in resolved.args)
    if isinstance(resolved, (tuple, list)):
        return any(_occurs_check(var, item, substitution) for item in resolved)
    return False


def _unify_var(
    var: str, value: Any, substitution: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """Bind variable `var` to `value` consistently within `substitution`."""
    if var in substitution:
        return unify(substitution[var], value, substitution)
    if is_variable(value) and value in substitution:
        return unify(var, substitution[value], substitution)
    if _occurs_check(var, value, substitution):
        return None
    updated = dict(substitution)
    updated[var] = value
    return updated


def unify(
    expr1: Any,
    expr2: Any,
    substitution: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    Unify two logical expressions (`Fact`, variable, constant, or compound term).

    Examples:
        >>> unify(Fact("member", ("?s", "active")), Fact("member", ("STU101", "active")))
        {'?s': 'STU101'}

        >>> unify(Fact("pair", ("?x", "?x")), Fact("pair", ("A", "B")))
        None  # Repeated variable ?x cannot match both 'A' and 'B'

        >>> unify(
        ...     Fact("not", (Fact("reserved", ("?b",)),)),
        ...     Fact("not", (Fact("reserved", ("B002",)),)),
        ... )
        {'?b': 'B002'}
    """
    sub = {} if substitution is None else dict(substitution)

    if expr1 == expr2:
        return sub

    if is_variable(expr1):
        return _unify_var(expr1, expr2, sub)

    if is_variable(expr2):
        return _unify_var(expr2, expr1, sub)

    if isinstance(expr1, Fact) and isinstance(expr2, Fact):
        if expr1.predicate != expr2.predicate or len(expr1.args) != len(expr2.args):
            return None
        current_sub: Optional[dict[str, Any]] = sub
        for a1, a2 in zip(expr1.args, expr2.args):
            current_sub = unify(a1, a2, current_sub)
            if current_sub is None:
                return None
        return current_sub

    if (
        isinstance(expr1, (tuple, list))
        and type(expr1) is type(expr2)
        and len(expr1) == len(expr2)
    ):
        current_sub = sub
        for item1, item2 in zip(expr1, expr2):
            current_sub = unify(item1, item2, current_sub)
            if current_sub is None:
                return None
        return current_sub

    return None


# ---------------------------------------------------------------------------
# Built-in Relational / Arithmetic Predicate Evaluation
# ---------------------------------------------------------------------------
def _to_number(value: Any) -> Optional[float]:
    """Convert a scalar string/number to float if numeric, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _format_number(value: float) -> str:
    """Format an integer-valued float cleanly as an int string (e.g. '70')."""
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}"


def _evaluate_builtin(
    premise: Fact, substitution: dict[str, Any]
) -> Optional[tuple[dict[str, Any], str]]:
    """
    Evaluate built-in comparison and arithmetic predicates (`gt`, `ge`, `lt`,
    `le`, `eq`, `neq`, `mul`, `add`). Returns `(new_sub, description)` or None.
    """
    resolved = apply_substitution(premise, substitution)
    pred = resolved.predicate
    args = resolved.args

    if pred in {"gt", "ge", "lt", "le"} and len(args) == 2:
        n1, n2 = _to_number(args[0]), _to_number(args[1])
        if n1 is None or n2 is None:
            return None
        ok = (
            (pred == "gt" and n1 > n2)
            or (pred == "ge" and n1 >= n2)
            or (pred == "lt" and n1 < n2)
            or (pred == "le" and n1 <= n2)
        )
        return (dict(substitution), str(resolved)) if ok else None

    if pred in {"eq", "neq"} and len(args) == 2:
        n1, n2 = _to_number(args[0]), _to_number(args[1])
        if n1 is not None and n2 is not None:
            equal = n1 == n2
        else:
            equal = str(args[0]) == str(args[1])
        ok = equal if pred == "eq" else not equal
        return (dict(substitution), str(resolved)) if ok else None

    if pred in {"mul", "add"} and len(args) == 3:
        n1, n2 = _to_number(args[0]), _to_number(args[1])
        if n1 is None or n2 is None:
            return None
        result = n1 * n2 if pred == "mul" else n1 + n2
        result_str = _format_number(result)
        target = args[2]
        if is_variable(target):
            new_sub = unify(target, result_str, substitution)
            if new_sub is None:
                return None
            return new_sub, str(apply_substitution(resolved, new_sub))
        n3 = _to_number(target)
        if n3 is not None and n3 == result:
            return dict(substitution), str(resolved)
        return None

    return None


def _match_premises_against_facts(
    premises: list[Fact],
    known_facts: list[Fact],
    substitution: Optional[dict[str, Any]] = None,
    matched: Optional[list[str]] = None,
) -> list[tuple[dict[str, Any], list[str]]]:
    """
    Find all substitutions and matched fact strings that satisfy every premise
    in `premises` against `known_facts` (used by `forward_chain`).
    """
    sub = {} if substitution is None else substitution
    matched_list = [] if matched is None else matched

    if not premises:
        return [(sub, matched_list)]

    first, rest = premises[0], premises[1:]
    results: list[tuple[dict[str, Any], list[str]]] = []

    if first.predicate in _BUILTIN_PREDICATES:
        evaluated = _evaluate_builtin(first, sub)
        if evaluated is not None:
            new_sub, desc = evaluated
            results.extend(
                _match_premises_against_facts(
                    rest, known_facts, new_sub, matched_list + [desc]
                )
            )
        return results

    if first.predicate == "not" and len(first.args) == 1 and isinstance(first.args[0], Fact):
        negated_target = apply_substitution(first.args[0], sub)
        has_match = any(
            unify(negated_target, fact, sub) is not None for fact in known_facts
        )
        if not has_match:
            results.extend(
                _match_premises_against_facts(
                    rest,
                    known_facts,
                    sub,
                    matched_list + [f"NOT({negated_target})"],
                )
            )
        return results

    for fact in known_facts:
        new_sub = unify(first, fact, sub)
        if new_sub is not None:
            results.extend(
                _match_premises_against_facts(
                    rest,
                    known_facts,
                    new_sub,
                    matched_list + [str(fact)],
                )
            )
    return results


# ---------------------------------------------------------------------------
# 2. Forward Chaining
# ---------------------------------------------------------------------------
def forward_chain(
    facts: list[Fact],
    rules: list[Rule],
    max_iterations: int = 100,
    goal: Optional[Fact] = None,
) -> tuple[list[Fact], list[dict[str, Any]]]:
    """
    Perform stratified, data-driven forward chaining over `facts` and `rules`.

    Starts from known facts, evaluates rules stratum-by-stratum (so negated
    premises only inspect lower-stratum/base facts), applies substitutions to
    derive new facts, avoids duplicate derivations, stops when a fixpoint is
    reached or `goal` is proved, and returns `(all_facts, trace)`.
    """
    known_facts: list[Fact] = []
    known_set: set[Fact] = set()
    for fact in facts:
        if fact not in known_set:
            known_set.add(fact)
            known_facts.append(fact)

    trace: list[dict[str, Any]] = []

    if goal is not None and any(unify(goal, f) is not None for f in known_facts):
        return known_facts, trace

    strata = sorted({rule.stratum for rule in rules}) if rules else []
    total_iterations = 0

    for stratum in strata:
        stratum_rules = [r for r in rules if r.stratum == stratum]
        while total_iterations < max_iterations:
            total_iterations += 1
            new_derived_in_pass = False

            for rule in stratum_rules:
                matches = _match_premises_against_facts(rule.premises, known_facts)
                for sub, matched_facts in matches:
                    derived = apply_substitution(rule.conclusion, sub)
                    if derived not in known_set:
                        known_set.add(derived)
                        known_facts.append(derived)
                        new_derived_in_pass = True
                        trace.append(
                            {
                                "status": "derived",
                                "rule_id": rule.rule_id,
                                "rule_name": rule.name,
                                "matched_facts": matched_facts,
                                "derived_fact": str(derived),
                                "substitution": dict(sub),
                            }
                        )
                        if goal is not None and unify(goal, derived) is not None:
                            return known_facts, trace

            if not new_derived_in_pass:
                break

    return known_facts, trace


# ---------------------------------------------------------------------------
# 3. Backward Chaining
# ---------------------------------------------------------------------------
def _canonical_goal_key(goal: Fact) -> str:
    """
    Create a variable-canonical key for cycle detection so `a(?x)` and `a(?y)`
    are recognized as equivalent subgoals.
    """
    var_map: dict[str, str] = {}

    def _canon(expr: Any) -> Any:
        if is_variable(expr):
            if expr not in var_map:
                var_map[expr] = f"?_v{len(var_map)}"
            return var_map[expr]
        if isinstance(expr, Fact):
            return Fact(expr.predicate, tuple(_canon(a) for a in expr.args))
        if isinstance(expr, tuple):
            return tuple(_canon(i) for i in expr)
        return expr

    return str(_canon(goal))


def _collect_variables(expr: Any, out: Optional[set[str]] = None) -> set[str]:
    """Collect all variable names appearing inside `expr`."""
    vars_found = set() if out is None else out
    if is_variable(expr):
        vars_found.add(expr)
    elif isinstance(expr, Fact):
        for arg in expr.args:
            _collect_variables(arg, vars_found)
    elif isinstance(expr, (tuple, list)):
        for item in expr:
            _collect_variables(item, vars_found)
    return vars_found


def _standardize_rule_apart(rule: Rule) -> tuple[Rule, dict[str, str]]:
    """
    Rename all variables in `rule` with a unique suffix to prevent variable
    name collisions across recursive or multi-rule backward-chaining calls.
    Returns `(renamed_rule, internal_to_original_var_map)`.
    """
    suffix = next(_RENAME_COUNTER)
    rule_vars: set[str] = _collect_variables(rule.conclusion)
    for prem in rule.premises:
        _collect_variables(prem, rule_vars)

    orig_to_internal: dict[str, str] = {}
    internal_to_orig: dict[str, str] = {}
    for var in sorted(rule_vars):
        internal = f"?_r{suffix}_{var[1:]}"
        orig_to_internal[var] = internal
        internal_to_orig[internal] = var

    renamed = Rule(
        rule_id=rule.rule_id,
        name=rule.name,
        premises=[apply_substitution(p, orig_to_internal) for p in rule.premises],
        conclusion=apply_substitution(rule.conclusion, orig_to_internal),
        description=rule.description,
        metadata=rule.metadata,
        stratum=rule.stratum,
    )
    return renamed, internal_to_orig


def _readable_sub(
    sub: dict[str, Any], internal_to_orig: dict[str, str]
) -> dict[str, str]:
    """Extract clean `{original_var: resolved_value}` bindings for display."""
    readable: dict[str, str] = {}
    for internal_var, orig_var in internal_to_orig.items():
        if internal_var in sub:
            val = apply_substitution(internal_var, sub)
            if not is_variable(val):
                readable[orig_var] = str(val)
    return readable


def _prove_goal_list(
    premises: list[Fact],
    facts: list[Fact],
    rules: list[Rule],
    visited: set[str],
    substitution: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """
    Recursively prove a sequence of rule premises under `substitution`.
    Returns `(any_proved, valid_substitutions, trace_steps, matched_fact_strs)`.
    """
    if not premises:
        return True, [substitution], [], []

    first_premise = apply_substitution(premises[0], substitution)
    remaining_premises = premises[1:]

    proved_first, first_subs, first_trace = _bc_prove(
        first_premise, facts, rules, visited, substitution
    )
    if not proved_first:
        return False, [], first_trace, []

    all_subs: list[dict[str, Any]] = []
    combined_trace: list[dict[str, Any]] = list(first_trace)
    matched_facts: list[str] = [str(apply_substitution(first_premise, first_subs[0]))]

    for next_sub in first_subs:
        proved_rest, rest_subs, rest_trace, rest_facts = _prove_goal_list(
            remaining_premises, facts, rules, visited, next_sub
        )
        combined_trace.extend(rest_trace)
        if proved_rest:
            all_subs.extend(rest_subs)
            if len(all_subs) == len(rest_subs):
                matched_facts = [str(apply_substitution(first_premise, rest_subs[0]))] + rest_facts

    if all_subs:
        return True, all_subs, combined_trace, matched_facts
    return False, [], combined_trace, []


def _bc_prove(
    goal: Fact,
    facts: list[Fact],
    rules: list[Rule],
    visited: set[str],
    substitution: dict[str, Any],
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Internal backward-chaining proof search returning
    `(proved, list_of_resulting_substitutions, trace)`.
    """
    resolved_goal = apply_substitution(goal, substitution)
    goal_key = _canonical_goal_key(resolved_goal)

    if goal_key in visited:
        return (
            False,
            [],
            [
                {
                    "status": "cycle_detected",
                    "rule_id": "CYCLE",
                    "rule_name": "Cycle Prevention",
                    "goal": str(resolved_goal),
                    "matched_facts": [],
                    "substitution": {},
                    "reason": f"Subgoal `{resolved_goal}` already on active proof path.",
                }
            ],
        )

    trace: list[dict[str, Any]] = []

    # 1. Built-in relational / arithmetic predicates
    if resolved_goal.predicate in _BUILTIN_PREDICATES:
        evaluated = _evaluate_builtin(resolved_goal, substitution)
        if evaluated is not None:
            new_sub, desc = evaluated
            trace.append(
                {
                    "status": "builtin",
                    "rule_id": "BUILTIN",
                    "rule_name": f"Evaluate {resolved_goal.predicate}",
                    "goal": desc,
                    "derived_fact": desc,
                    "matched_facts": [desc],
                    "substitution": {
                        k: str(v) for k, v in new_sub.items() if not k.startswith("?_r")
                    },
                }
            )
            return True, [new_sub], trace
        trace.append(
            {
                "status": "failed",
                "rule_id": "BUILTIN",
                "rule_name": f"Evaluate {resolved_goal.predicate}",
                "goal": str(resolved_goal),
                "matched_facts": [],
                "substitution": {},
                "reason": f"Condition `{resolved_goal}` evaluated to False.",
            }
        )
        return False, [], trace

    # 2. Compound Negation-as-Failure: not(inner_fact)
    if (
        resolved_goal.predicate == "not"
        and len(resolved_goal.args) == 1
        and isinstance(resolved_goal.args[0], Fact)
    ):
        inner = apply_substitution(resolved_goal.args[0], substitution)
        inner_proved, _, inner_trace = _bc_prove(
            inner, facts, rules, visited, substitution
        )
        trace.extend(inner_trace)
        if not inner_proved:
            trace.append(
                {
                    "status": "proved",
                    "rule_id": "NAF",
                    "rule_name": "Negation-as-Failure",
                    "goal": str(resolved_goal),
                    "derived_fact": str(resolved_goal),
                    "matched_facts": [f"unproved({inner})"],
                    "substitution": {},
                }
            )
            return True, [dict(substitution)], trace
        trace.append(
            {
                "status": "failed",
                "rule_id": "NAF",
                "rule_name": "Negation-as-Failure",
                "goal": str(resolved_goal),
                "matched_facts": [],
                "substitution": {},
                "reason": f"Negated condition `{inner}` holds, so `{resolved_goal}` fails.",
            }
        )
        return False, [], trace

    # 3. Direct lookup against known facts
    fact_subs: list[dict[str, Any]] = []
    for fact in facts:
        new_sub = unify(resolved_goal, fact, substitution)
        if new_sub is not None:
            fact_subs.append(new_sub)
            trace.append(
                {
                    "status": "fact_match",
                    "rule_id": "FACT",
                    "rule_name": "Database Fact Match",
                    "goal": str(resolved_goal),
                    "derived_fact": str(fact),
                    "matched_facts": [str(fact)],
                    "substitution": {
                        k: str(v) for k, v in new_sub.items() if not k.startswith("?_r")
                    },
                }
            )
    if fact_subs:
        return True, fact_subs, trace

    # 4. Try rules whose conclusion unifies with `resolved_goal`
    next_visited = visited | {goal_key}
    goal_vars = _collect_variables(resolved_goal)
    all_rule_subs: list[dict[str, Any]] = []
    matching_rule_found = False

    for rule in rules:
        renamed_rule, internal_to_orig = _standardize_rule_apart(rule)
        head_sub = unify(renamed_rule.conclusion, resolved_goal, substitution)
        if head_sub is None:
            continue

        matching_rule_found = True
        proved_premises, premise_subs, premise_trace, matched_facts = _prove_goal_list(
            renamed_rule.premises, facts, rules, next_visited, head_sub
        )
        trace.extend(premise_trace)

        if proved_premises:
            for p_sub in premise_subs:
                clean_sub = dict(substitution)
                for gv in goal_vars:
                    val = apply_substitution(gv, p_sub)
                    if not is_variable(val):
                        clean_sub[gv] = val
                all_rule_subs.append(clean_sub)
                derived_fact = str(apply_substitution(resolved_goal, p_sub))
                trace.append(
                    {
                        "status": "proved",
                        "rule_id": rule.rule_id,
                        "rule_name": rule.name,
                        "goal": str(resolved_goal),
                        "derived_fact": derived_fact,
                        "matched_facts": matched_facts,
                        "substitution": _readable_sub(p_sub, internal_to_orig),
                    }
                )
        else:
            trace.append(
                {
                    "status": "failed",
                    "rule_id": rule.rule_id,
                    "rule_name": rule.name,
                    "goal": str(resolved_goal),
                    "matched_facts": [],
                    "substitution": _readable_sub(head_sub, internal_to_orig),
                    "reason": f"Rule [{rule.rule_id}] {rule.name} failed to satisfy all premises.",
                }
            )

    if all_rule_subs:
        return True, all_rule_subs, trace

    if not matching_rule_found:
        trace.append(
            {
                "status": "failed",
                "rule_id": "FACT",
                "rule_name": "No Matching Fact or Rule",
                "goal": str(resolved_goal),
                "matched_facts": [],
                "substitution": {},
                "reason": f"No known fact or rule conclusion matches `{resolved_goal}`.",
            }
        )

    return False, [], trace


def backward_chain_with_bindings(
    goal: Fact,
    facts: list[Fact],
    rules: list[Rule],
    visited: Optional[set[str]] = None,
    substitution: Optional[dict[str, Any]] = None,
) -> tuple[bool, list[dict[str, str]], list[dict[str, Any]]]:
    """
    Execute goal-driven backward chaining and return `(proved, bindings, trace)`
    where `bindings` contains resolved variable mappings for variables in `goal`.
    """
    init_visited = set() if visited is None else set(visited)
    init_sub = {} if substitution is None else dict(substitution)
    goal_vars = sorted(_collect_variables(goal))

    proved, raw_subs, trace = _bc_prove(goal, facts, rules, init_visited, init_sub)
    bindings: list[dict[str, str]] = []
    seen_bindings: set[tuple[tuple[str, str], ...]] = set()

    for sub in raw_subs:
        resolved_map = {
            var: str(apply_substitution(var, sub))
            for var in goal_vars
            if not is_variable(apply_substitution(var, sub))
        }
        key = tuple(sorted(resolved_map.items()))
        if key not in seen_bindings:
            seen_bindings.add(key)
            bindings.append(resolved_map)

    return proved, bindings, trace


def backward_chain(
    goal: Fact,
    facts: list[Fact],
    rules: list[Rule],
    visited: Optional[set[str]] = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """
    Perform goal-driven backward chaining to prove whether `goal` is entailed
    by `facts` and `rules`.

    Returns `(proved, trace)` where `trace` records fact matches, fired rules,
    variable substitutions, failed branches, and cycle-prevention checks.
    """
    proved, _, trace = backward_chain_with_bindings(goal, facts, rules, visited=visited)
    return proved, trace


# ---------------------------------------------------------------------------
# 4. Chatbot Query Bridge (All 5 Reasoning Intents)
# ---------------------------------------------------------------------------
def _resolve_book_record(
    context: dict[str, Any], db_path: Optional[Union[str, Path]] = None
) -> Optional[dict[str, Any]]:
    """Resolve a book record from `book_id` or `book_query` if provided."""
    book_id = context.get("book_id")
    if book_id:
        return get_book_by_id(str(book_id), db_path=db_path)
    book_query = context.get("book_query")
    if book_query:
        matches = get_book_availability(str(book_query), db_path=db_path)
        if matches:
            return matches[0]
    return None


def _summarize_trace_metadata(
    trace: list[dict[str, Any]],
) -> tuple[list[str], list[str], dict[str, str], list[str], list[str]]:
    """
    Extract rule IDs used, supporting facts, variable substitutions, successful
    branches, and failed branches from a proof trace.
    """
    rules_used: list[str] = []
    supporting_facts: list[str] = []
    substitutions: dict[str, str] = {}
    successful_branches: list[str] = []
    failed_branches: list[str] = []

    for step in trace:
        status = step.get("status", "")
        rule_id = step.get("rule_id", "")
        rule_name = step.get("rule_name", "")

        if rule_id and rule_id.startswith("R") and status in {"proved", "derived"}:
            label = f"[{rule_id}] {rule_name}"
            if label not in rules_used:
                rules_used.append(label)

        for mf in step.get("matched_facts", []):
            if mf not in supporting_facts:
                supporting_facts.append(mf)

        for k, v in step.get("substitution", {}).items():
            if k not in substitutions:
                substitutions[k] = str(v)

        if status == "proved":
            derived = step.get("derived_fact") or step.get("goal", "")
            msg = f"[{rule_id}] {rule_name} -> `{derived}`"
            if msg not in successful_branches:
                successful_branches.append(msg)
        elif status == "fact_match":
            derived = step.get("derived_fact") or step.get("goal", "")
            msg = f"[FACT] `{derived}`"
            if msg not in successful_branches:
                successful_branches.append(msg)
        elif status == "builtin":
            derived = step.get("derived_fact") or step.get("goal", "")
            msg = f"[BUILTIN] `{derived}`"
            if msg not in successful_branches:
                successful_branches.append(msg)
        elif status in {"failed", "cycle_detected"}:
            reason = step.get("reason") or f"`{step.get('goal', '')}` failed"
            if reason not in failed_branches:
                failed_branches.append(reason)

    return (
        rules_used,
        supporting_facts,
        substitutions,
        successful_branches,
        failed_branches,
    )


def _format_restriction_reasons(reasons: list[str]) -> str:
    """Convert internal restriction codes into readable English phrases."""
    labels = {
        "membership_status": "membership is suspended or expired",
        "overdue_loan": "student has at least one overdue loan",
        "excessive_fine": "unpaid overdue fines exceed the allowed threshold",
        "max_books_reached": "maximum simultaneous active loan limit has been reached",
        "max_renewals_reached": "maximum renewal count has already been reached",
        "loan_is_overdue": "the loan is already overdue",
        "book_reserved_by_another": "another student has an active reservation on the book",
        "invalid_membership": "student membership is not active",
        "copies_already_available": "copies of the book are currently available on the shelf",
        "already_reserved_by_student": "the student already has an active reservation for this book",
        "already_borrowed_by_student": "the student currently has this book checked out",
    }
    return "; ".join(labels.get(r, r) for r in reasons)


def run_reasoning_query(
    intent: str,
    context: dict[str, Any],
    db_path: Optional[Union[str, Path]] = None,
    reference_date: Optional[date] = None,
) -> dict[str, Any]:
    """
    Connect a chatbot reasoning intent to SQLite-derived facts, `LIBRARY_RULES`,
    and the backward/forward chaining inference engine.
    """
    facts = load_facts_from_db(db_path=db_path, reference_date=reference_date)
    rules = get_rules()

    student_id = str(context.get("student_id", "")).strip().upper()
    if not student_id:
        return {
            "implemented": True,
            "status": "missing_student_id",
            "intent": intent,
            "conclusion": "Student ID is required to evaluate this policy.",
            "explanation": "Please provide a valid Student ID (e.g., `STU101`).",
            "trace": [],
            "rules_used": [],
            "supporting_facts": [],
            "substitutions": {},
            "successful_branches": [],
            "failed_branches": [],
        }

    member = get_member(student_id, db_path=db_path)
    if not member:
        return {
            "implemented": True,
            "status": "member_not_found",
            "intent": intent,
            "conclusion": f"Student `{student_id}` was not found.",
            "explanation": f"No library member record exists for `{student_id}`.",
            "trace": [],
            "rules_used": [],
            "supporting_facts": [],
            "substitutions": {},
            "successful_branches": [],
            "failed_branches": [],
        }

    student_name = member["student_name"]
    book_record = _resolve_book_record(context, db_path=db_path)

    # ---- 1. Borrowing Eligibility ----
    if intent == "borrowing_eligibility":
        if book_record:
            book_id = book_record["book_id"]
            goal = Fact("eligible_to_borrow", (student_id, book_id))
            proved, _, trace = backward_chain_with_bindings(goal, facts, rules)
            if proved:
                conclusion = (
                    f"YES — {student_name} (`{student_id}`) is eligible to borrow "
                    f"**{book_record['title']}** (`{book_id}`)."
                )
                explanation = (
                    f"`{student_id}` has an active membership, is below the maximum borrowing limit, "
                    f"has no borrowing restrictions, and `{book_id}` has available copies not already "
                    "loaned to this student."
                )
            else:
                _, rest_bindings, rest_trace = backward_chain_with_bindings(
                    Fact("borrowing_restricted", (student_id, "?reason")), facts, rules
                )
                trace.extend(rest_trace)
                reasons = [b["?reason"] for b in rest_bindings if "?reason" in b]
                if book_record["available_copies"] <= 0:
                    reasons.append("0 available copies in stock")
                reason_text = (
                    _format_restriction_reasons(reasons)
                    if reasons
                    else "one or more eligibility premises were not satisfied"
                )
                conclusion = (
                    f"NO — {student_name} (`{student_id}`) is not eligible to borrow "
                    f"**{book_record['title']}** (`{book_id}`)."
                )
                explanation = f"Eligibility check failed because: {reason_text}."
        else:
            goal = Fact("eligible_to_borrow_general", (student_id,))
            proved, _, trace = backward_chain_with_bindings(goal, facts, rules)
            if proved:
                conclusion = f"YES — {student_name} (`{student_id}`) is eligible to borrow books."
                explanation = (
                    f"`{student_id}` holds an active membership, has fewer active loans than "
                    "`max_books_allowed`, and has no active borrowing restrictions."
                )
            else:
                _, rest_bindings, rest_trace = backward_chain_with_bindings(
                    Fact("borrowing_restricted", (student_id, "?reason")), facts, rules
                )
                trace.extend(rest_trace)
                reasons = [b["?reason"] for b in rest_bindings if "?reason" in b]
                reason_text = (
                    _format_restriction_reasons(reasons)
                    if reasons
                    else "eligibility conditions were not met"
                )
                conclusion = f"NO — {student_name} (`{student_id}`) is not eligible to borrow books."
                explanation = f"Borrowing is currently blocked because: {reason_text}."

        rules_used, facts_used, subs, succ, fail = _summarize_trace_metadata(trace)
        return {
            "implemented": True,
            "status": "completed",
            "intent": intent,
            "allowed": proved,
            "conclusion": conclusion,
            "explanation": explanation,
            "rules_used": rules_used,
            "supporting_facts": facts_used,
            "substitutions": subs,
            "successful_branches": succ,
            "failed_branches": fail,
            "trace": trace,
        }

    # ---- 2. Borrowing Restriction ----
    if intent == "borrowing_restriction":
        goal = Fact("borrowing_restricted", (student_id, "?reason"))
        proved, bindings, trace = backward_chain_with_bindings(goal, facts, rules)
        if proved:
            reasons = [b["?reason"] for b in bindings if "?reason" in b]
            reason_text = _format_restriction_reasons(reasons)
            conclusion = (
                f"RESTRICTED — {student_name} (`{student_id}`) has active borrowing restriction(s): "
                f"**{', '.join(reasons)}**."
            )
            explanation = f"Policy rules triggered restriction(s) because {reason_text}."
        else:
            _, elig_trace = backward_chain(
                Fact("eligible_to_borrow_general", (student_id,)), facts, rules
            )
            trace.extend(elig_trace)
            conclusion = (
                f"NO RESTRICTIONS — {student_name} (`{student_id}`) has no borrowing restrictions."
            )
            explanation = (
                f"All restriction rules failed for `{student_id}`: membership is `{member['membership_status']}`, "
                "no overdue loans or excessive fines exist, and the loan limit has not been reached."
            )

        rules_used, facts_used, subs, succ, fail = _summarize_trace_metadata(trace)
        return {
            "implemented": True,
            "status": "completed",
            "intent": intent,
            "restricted": proved,
            "conclusion": conclusion,
            "explanation": explanation,
            "rules_used": rules_used,
            "supporting_facts": facts_used,
            "substitutions": subs,
            "successful_branches": succ,
            "failed_branches": fail,
            "trace": trace,
        }

    # ---- 3. Fine Calculation ----
    if intent == "fine_calculation":
        total_goal = Fact("total_overdue_fine", (student_id, "?total_fine"))
        total_proved, total_bindings, trace = backward_chain_with_bindings(
            total_goal, facts, rules
        )
        loan_goal = Fact("loan_fine", ("?loan", student_id, "?fine"))
        loan_proved, loan_bindings, loan_trace = backward_chain_with_bindings(
            loan_goal, facts, rules
        )
        trace.extend(loan_trace)

        total_fine = (
            total_bindings[0].get("?total_fine", "0")
            if total_proved and total_bindings
            else "0"
        )
        if loan_proved and loan_bindings:
            breakdown = ", ".join(
                f"Loan `{b['?loan']}` = INR {b['?fine']}" for b in loan_bindings
            )
            conclusion = (
                f"Total overdue fine for {student_name} (`{student_id}`): "
                f"**INR {total_fine}** ({breakdown})."
            )
            explanation = (
                f"Each overdue active loan was multiplied by `daily_fine_inr` using rule `[R11]` "
                f"and summed across total overdue days via `[R12]` to derive INR {total_fine}."
            )
        else:
            conclusion = f"Total overdue fine for {student_name} (`{student_id}`): **INR {total_fine}**."
            explanation = (
                f"`{student_id}` has 0 overdue days across active loans, so rule `[R12]` "
                "computes a total fine of INR 0."
            )

        rules_used, facts_used, subs, succ, fail = _summarize_trace_metadata(trace)
        return {
            "implemented": True,
            "status": "completed",
            "intent": intent,
            "total_fine_inr": int(float(total_fine)),
            "conclusion": conclusion,
            "explanation": explanation,
            "rules_used": rules_used,
            "supporting_facts": facts_used,
            "substitutions": subs,
            "successful_branches": succ,
            "failed_branches": fail,
            "trace": trace,
        }

    # ---- 4. Renewal Eligibility (with confirmation-gated DB transaction) ----
    if intent == "renewal":
        active_loans = get_loans_by_student(student_id, active_only=True, db_path=db_path)
        if not active_loans:
            return {
                "implemented": True,
                "status": "no_active_loans",
                "intent": intent,
                "allowed": False,
                "conclusion": f"NO — {student_name} (`{student_id}`) has no active loans to renew.",
                "explanation": "There are no unreturned loans for this student in the database.",
                "rules_used": [],
                "supporting_facts": [],
                "substitutions": {},
                "successful_branches": [],
                "failed_branches": ["No active_loan facts exist for this student."],
                "trace": [],
            }

        target_loans = active_loans
        if book_record:
            matching = [ln for ln in active_loans if ln["book_id"] == book_record["book_id"]]
            if matching:
                target_loans = matching
            else:
                return {
                    "implemented": True,
                    "status": "loan_not_found",
                    "intent": intent,
                    "allowed": False,
                    "conclusion": (
                        f"NO — {student_name} (`{student_id}`) does not currently hold an active "
                        f"loan for **{book_record['title']}** (`{book_record['book_id']}`)."
                    ),
                    "explanation": "Only books currently checked out by the student can be renewed.",
                    "rules_used": [],
                    "supporting_facts": [],
                    "substitutions": {},
                    "successful_branches": [],
                    "failed_branches": [
                        f"No active_loan fact found for ({student_id}, {book_record['book_id']})."
                    ],
                    "trace": [],
                }

        combined_trace: list[dict[str, Any]] = []
        eligible_loans: list[dict[str, Any]] = []
        ineligible_details: list[str] = []

        for loan in target_loans:
            lid = loan["loan_id"]
            bid = loan["book_id"]
            goal = Fact("eligible_to_renew", (student_id, lid, bid))
            proved, _, trace = backward_chain_with_bindings(goal, facts, rules)
            combined_trace.extend(trace)
            if proved:
                eligible_loans.append(loan)
            else:
                _, r_bindings, r_trace = backward_chain_with_bindings(
                    Fact("renewal_restricted", (lid, "?reason")), facts, rules
                )
                combined_trace.extend(r_trace)
                reasons = [b["?reason"] for b in r_bindings if "?reason" in b]
                reason_text = _format_restriction_reasons(reasons) if reasons else "conditions unmet"
                ineligible_details.append(
                    f"Loan `{lid}` (**{loan['book_title']}**, `{bid}`): {reason_text}"
                )

        pending_action: Optional[dict[str, Any]] = None
        if eligible_loans:
            elig_labels = ", ".join(
                f"Loan `{ln['loan_id']}` (**{ln['book_title']}**, `{ln['book_id']}`, due `{ln['due_date']}`)"
                for ln in eligible_loans
            )
            conclusion = (
                f"YES — {student_name} (`{student_id}`) is eligible to renew: {elig_labels}."
            )
            if ineligible_details:
                conclusion += f" (Ineligible: {'; '.join(ineligible_details)})"
            explanation = (
                "Membership is active, renewal count is below `max_renewals`, the loan is not "
                "overdue, and no active reservation holds the book."
            )
            if len(eligible_loans) == 1:
                chosen = eligible_loans[0]
                pending_action = {
                    "type": "renew_loan",
                    "student_id": student_id,
                    "loan_id": chosen["loan_id"],
                    "book_id": chosen["book_id"],
                    "book_title": chosen["book_title"],
                }
            else:
                explanation += " Specify a Book ID or title (e.g., `Renew B001`) to renew one."
        else:
            conclusion = (
                f"NO — {student_name} (`{student_id}`) cannot renew: "
                + "; ".join(ineligible_details)
                + "."
            )
            explanation = (
                "Rule `[R25]` failed because one or more renewal restriction rules (`[R21]`–`[R24]`) "
                "triggered for the checked-out loan(s)."
            )

        rules_used, facts_used, subs, succ, fail = _summarize_trace_metadata(combined_trace)
        return {
            "implemented": True,
            "status": "completed",
            "intent": intent,
            "allowed": bool(eligible_loans),
            "conclusion": conclusion,
            "explanation": explanation,
            "rules_used": rules_used,
            "supporting_facts": facts_used,
            "substitutions": subs,
            "successful_branches": succ,
            "failed_branches": fail,
            "trace": combined_trace,
            "pending_action": pending_action,
        }

    # ---- 5. Reservation Eligibility (with confirmation-gated DB transaction) ----
    if intent == "reservation":
        if not book_record:
            return {
                "implemented": True,
                "status": "book_not_found",
                "intent": intent,
                "allowed": False,
                "conclusion": "Could not find the requested book in the catalog.",
                "explanation": "Provide a valid Book ID (e.g. `B002`) or exact book title.",
                "rules_used": [],
                "supporting_facts": [],
                "substitutions": {},
                "successful_branches": [],
                "failed_branches": ["No matching book record in catalog."],
                "trace": [],
            }

        book_id = book_record["book_id"]
        goal = Fact("eligible_to_reserve", (student_id, book_id))
        proved, _, trace = backward_chain_with_bindings(goal, facts, rules)
        pending_action = None

        if proved:
            conclusion = (
                f"YES — {student_name} (`{student_id}`) is eligible to reserve "
                f"**{book_record['title']}** (`{book_id}`)."
            )
            explanation = (
                f"`{student_id}` has an active membership without restrictions, `{book_id}` currently "
                "has 0 available copies, and the student does not already borrow or reserve this book."
            )
            pending_action = {
                "type": "create_reservation",
                "student_id": student_id,
                "book_id": book_id,
                "book_title": book_record["title"],
            }
        else:
            _, res_bindings, res_trace = backward_chain_with_bindings(
                Fact("reservation_restricted", (student_id, book_id, "?reason")),
                facts,
                rules,
            )
            _, bor_bindings, bor_trace = backward_chain_with_bindings(
                Fact("borrowing_restricted", (student_id, "?reason")),
                facts,
                rules,
            )
            trace.extend(res_trace)
            trace.extend(bor_trace)
            reasons = [b["?reason"] for b in res_bindings + bor_bindings if "?reason" in b]
            reason_text = (
                _format_restriction_reasons(reasons)
                if reasons
                else "reservation conditions were not met"
            )
            conclusion = (
                f"NO — {student_name} (`{student_id}`) cannot reserve "
                f"**{book_record['title']}** (`{book_id}`)."
            )
            explanation = f"Reservation check failed because: {reason_text}."

        rules_used, facts_used, subs, succ, fail = _summarize_trace_metadata(trace)
        return {
            "implemented": True,
            "status": "completed",
            "intent": intent,
            "allowed": proved,
            "conclusion": conclusion,
            "explanation": explanation,
            "rules_used": rules_used,
            "supporting_facts": facts_used,
            "substitutions": subs,
            "successful_branches": succ,
            "failed_branches": fail,
            "trace": trace,
            "pending_action": pending_action,
        }

    # Generic fallback using forward chaining for any other logical query
    derived_facts, fc_trace = forward_chain(facts, rules)
    rules_used, facts_used, subs, succ, fail = _summarize_trace_metadata(fc_trace)
    return {
        "implemented": True,
        "status": "completed",
        "intent": intent,
        "conclusion": f"Forward chaining derived {len(derived_facts)} total facts.",
        "explanation": "Evaluated all library rules from current database facts.",
        "rules_used": rules_used,
        "supporting_facts": facts_used,
        "substitutions": subs,
        "successful_branches": succ,
        "failed_branches": fail,
        "trace": fc_trace,
    }
