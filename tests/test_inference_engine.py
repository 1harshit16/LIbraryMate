"""Comprehensive unit tests for LibraryMate Phase 2 inference engine, rules, explainability, and safe DB transactions."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

PHASE2_DIR = Path(__file__).resolve().parent.parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from app import generate_bot_reply  # noqa: E402
from database import (  # noqa: E402
    get_loans_by_student,
    get_reservations_by_student,
    init_db,
)
from dialogue_manager import DialogueManager  # noqa: E402
from explanation import format_reasoning_explanation  # noqa: E402
from inference_engine import (  # noqa: E402
    apply_substitution,
    backward_chain,
    backward_chain_with_bindings,
    forward_chain,
    unify,
)
from knowledge_base import Fact, Rule, get_rules, load_facts_from_db  # noqa: E402


class TestUnification(unittest.TestCase):
    """Tests for first-order logic unification and variable substitution."""

    def test_unify_variables_and_constants(self) -> None:
        sub = unify(
            Fact("member_status", ("?student", "active")),
            Fact("member_status", ("STU101", "active")),
        )
        self.assertEqual(sub, {"?student": "STU101"})

    def test_unify_multiple_and_repeated_variables(self) -> None:
        sub_multi = unify(
            Fact("loan", ("?loan", "?student", "B001")),
            Fact("loan", ("L001", "STU101", "?book")),
        )
        self.assertEqual(
            sub_multi,
            {"?loan": "L001", "?student": "STU101", "?book": "B001"},
        )

        # Repeated variable ?x must bind to the same constant
        sub_same = unify(Fact("pair", ("?x", "?x")), Fact("pair", ("A", "A")))
        self.assertEqual(sub_same, {"?x": "A"})

        sub_diff = unify(Fact("pair", ("?x", "?x")), Fact("pair", ("A", "B")))
        self.assertIsNone(sub_diff)

    def test_unify_compound_predicates_and_substitution(self) -> None:
        expr1 = Fact("not", (Fact("active_reservation", ("?r", "?s", "B002")),))
        expr2 = Fact("not", (Fact("active_reservation", ("R001", "STU104", "?b")),))
        sub = unify(expr1, expr2)
        self.assertEqual(sub, {"?r": "R001", "?s": "STU104", "?b": "B002"})

        applied = apply_substitution(expr1, sub)
        self.assertEqual(
            applied,
            Fact("not", (Fact("active_reservation", ("R001", "STU104", "B002")),)),
        )

    def test_unify_failures_and_occurs_check(self) -> None:
        # Incompatible predicate
        self.assertIsNone(unify(Fact("book", ("B001",)), Fact("member", ("B001",))))
        # Incompatible arity
        self.assertIsNone(unify(Fact("book", ("B001",)), Fact("book", ("B001", "Title"))))
        # Incompatible constants
        self.assertIsNone(unify(Fact("status", ("?s", "active")), Fact("status", ("STU103", "suspended"))))
        # Occurs check prevents ?x = f(?x)
        self.assertIsNone(unify("?x", Fact("wrap", ("?x",))))


class TestChainingAndKnowledgeBase(unittest.TestCase):
    """Tests for forward chaining, backward chaining, cycles, and 20+ rules."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_reasoning.db"
        init_db(self.db_path)
        self.ref_date = date(2026, 12, 8)
        self.facts = load_facts_from_db(self.db_path, reference_date=self.ref_date)
        self.rules = get_rules()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_knowledge_base_has_at_least_20_rules(self) -> None:
        self.assertGreaterEqual(len(self.rules), 20)

    def test_forward_chain_derives_multi_premise_conclusions(self) -> None:
        derived, trace = forward_chain(self.facts, self.rules)
        self.assertIn(Fact("eligible_to_borrow", ("STU101", "B003")), derived)
        self.assertIn(Fact("total_overdue_fine", ("STU102", "115")), derived)
        self.assertIn(Fact("borrowing_restricted", ("STU102", "excessive_fine")), derived)
        self.assertNotIn(Fact("eligible_to_borrow", ("STU102", "B003")), derived)
        self.assertTrue(len(trace) > 0)
        # No duplicate facts derived
        self.assertEqual(len(derived), len(set(derived)))

    def test_backward_chain_success_and_failure_with_multi_premise(self) -> None:
        proved_yes, trace_yes = backward_chain(
            Fact("eligible_to_borrow", ("STU101", "B003")), self.facts, self.rules
        )
        self.assertTrue(proved_yes)
        self.assertTrue(any(step.get("rule_id") == "R18" for step in trace_yes))

        proved_no, trace_no = backward_chain(
            Fact("eligible_to_borrow", ("STU102", "B003")), self.facts, self.rules
        )
        self.assertFalse(proved_no)
        self.assertTrue(any(step.get("status") == "failed" for step in trace_no))

    def test_backward_chain_bindings_for_variables(self) -> None:
        proved, bindings, _ = backward_chain_with_bindings(
            Fact("total_overdue_fine", ("STU102", "?fine")), self.facts, self.rules
        )
        self.assertTrue(proved)
        self.assertEqual(bindings, [{"?fine": "115"}])

    def test_cyclic_rule_protection(self) -> None:
        cyclic_rules = [
            Rule("C1", "Cycle AB", [Fact("b", ("?x",))], Fact("a", ("?x",))),
            Rule("C2", "Cycle BA", [Fact("a", ("?x",))], Fact("b", ("?x",))),
        ]
        proved, trace = backward_chain(Fact("a", ("STU101",)), [], cyclic_rules)
        self.assertFalse(proved)
        self.assertTrue(any(step.get("status") == "cycle_detected" for step in trace))

        # Forward chain also terminates cleanly on cyclic rules
        derived, _ = forward_chain([Fact("a", ("STU101",))], cyclic_rules, max_iterations=20)
        self.assertIn(Fact("b", ("STU101",)), derived)


class TestReasoningIntentsExplainabilityAndTransactions(unittest.TestCase):
    """End-to-end tests for all 5 reasoning intents, explanations, and confirmed writes."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_intents.db"
        init_db(self.db_path)
        self.ref_date = date(2026, 12, 8)
        self.dm = DialogueManager()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_borrowing_eligibility_yes_and_no(self) -> None:
        yes_resp = generate_bot_reply(
            "Am I eligible to borrow Clean Code for STU101?",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(yes_resp["intent"], "borrowing_eligibility")
        self.assertIn("YES", yes_resp["reply"])
        self.assertIn("Rules Used", yes_resp["reply"])
        self.assertIn("Variable Substitutions", yes_resp["reply"])

        no_resp = generate_bot_reply(
            "Am I eligible to borrow Clean Code for STU102?",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(no_resp["intent"], "borrowing_eligibility")
        self.assertIn("NO", no_resp["reply"])
        self.assertIn("Failed / Blocked Proof Branches", no_resp["reply"])

    def test_all_five_intents_and_followup_explanations(self) -> None:
        # 1. Fine calculation
        fine_resp = generate_bot_reply(
            "Calculate overdue fine for STU102",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(fine_resp["intent"], "fine_calculation")
        self.assertIn("INR 115", fine_resp["reply"])

        # Follow-up "Why?" / "How did you decide?"
        why_resp = generate_bot_reply(
            "How did you decide?",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(why_resp["intent"], "explanation_request")
        self.assertIn("R12", why_resp["reply"])
        self.assertIn("Supporting Facts", why_resp["reply"])

        # 2. Borrowing restriction
        rest_resp = generate_bot_reply(
            "Why is STU103 restricted from borrowing?",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(rest_resp["intent"], "borrowing_restriction")
        self.assertIn("RESTRICTED", rest_resp["reply"])

        # 3. Renewal check (NO for STU102)
        ren_no = generate_bot_reply(
            "Can I renew my book for STU102?",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(ren_no["intent"], "renewal")
        self.assertIn("NO", ren_no["reply"])

        # 4. Reservation check (NO duplicate for STU104 on B002)
        res_no = generate_bot_reply(
            "Reserve Introduction to Algorithms for STU104",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertEqual(res_no["intent"], "reservation")
        self.assertIn("NO", res_no["reply"])

    def test_reservation_and_renewal_require_explicit_confirmation(self) -> None:
        # Reservation: eligible for B005 by STU104 -> must NOT write until confirmed
        before_res = get_reservations_by_student("STU104", db_path=self.db_path)
        res_ask = generate_bot_reply(
            "Reserve B005 for STU104",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertIn("YES", res_ask["reply"])
        self.assertIn("Confirmation required", res_ask["reply"])
        self.assertEqual(
            len(get_reservations_by_student("STU104", db_path=self.db_path)),
            len(before_res),
        )

        # Cancel leaves DB untouched
        cancel_resp = generate_bot_reply(
            "No", self.dm, db_path=self.db_path, reference_date=self.ref_date
        )
        self.assertIn("cancelled", cancel_resp["reply"].lower())
        self.assertEqual(
            len(get_reservations_by_student("STU104", db_path=self.db_path)),
            len(before_res),
        )

        # Ask again and confirm -> persists new reservation
        generate_bot_reply(
            "Reserve B005 for STU104",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        confirm_res = generate_bot_reply(
            "Yes", self.dm, db_path=self.db_path, reference_date=self.ref_date
        )
        self.assertEqual(confirm_res["intent"], "action_confirmed")
        self.assertIn("R004", confirm_res["reply"])
        after_res = get_reservations_by_student("STU104", db_path=self.db_path)
        self.assertEqual(len(after_res), len(before_res) + 1)

        # Renewal: eligible for B001 by STU101 -> requires confirmation
        loans_before = get_loans_by_student("STU101", active_only=True, db_path=self.db_path)
        b001_before = next(l for l in loans_before if l["book_id"] == "B001")
        ren_ask = generate_bot_reply(
            "Renew B001 for STU101",
            self.dm,
            db_path=self.db_path,
            reference_date=self.ref_date,
        )
        self.assertIn("Confirmation required", ren_ask["reply"])
        # Confirm renewal -> due_date extended by 14 days, renewal_count incremented
        ren_confirm = generate_bot_reply(
            "Confirm", self.dm, db_path=self.db_path, reference_date=self.ref_date
        )
        self.assertEqual(ren_confirm["intent"], "action_confirmed")
        loans_after = get_loans_by_student("STU101", active_only=True, db_path=self.db_path)
        b001_after = next(l for l in loans_after if l["book_id"] == "B001")
        self.assertEqual(b001_after["renewal_count"], b001_before["renewal_count"] + 1)
        self.assertEqual(b001_after["due_date"], "2026-12-29")

    def test_format_reasoning_explanation_structure(self) -> None:
        sample_result = {
            "implemented": True,
            "conclusion": "YES — Eligible",
            "explanation": "All rules passed.",
            "rules_used": ["[R18] Eligible To Borrow Specific Book"],
            "supporting_facts": ["valid_membership(STU101)"],
            "substitutions": {"?student": "STU101"},
            "successful_branches": ["[R18] Eligible To Borrow Specific Book"],
            "failed_branches": [],
        }
        formatted = format_reasoning_explanation(sample_result)
        self.assertIn("YES — Eligible", formatted)
        self.assertIn("[R18]", formatted)
        self.assertIn("?student = STU101", formatted)


if __name__ == "__main__":
    unittest.main()
