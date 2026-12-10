"""Unit tests for dialogue state management and controller integration."""

from __future__ import annotations

from datetime import date
import sys
import tempfile
import unittest
from pathlib import Path

PHASE2_DIR = Path(__file__).resolve().parent.parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from app import generate_bot_reply  # noqa: E402
from database import init_db  # noqa: E402
from dialogue_manager import DialogueManager  # noqa: E402
from inference_engine import backward_chain, forward_chain, unify  # noqa: E402
from intent_recognition import recognize_intent  # noqa: E402
from knowledge_base import Fact, Rule  # noqa: E402


class TestDialogueManager(unittest.TestCase):
    """Tests for multi-turn state tracking, slot filling, and reset."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_dialogue.db"
        init_db(self.db_path)
        self.dm = DialogueManager()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_remembers_student_and_book_across_turns(self) -> None:
        resp1 = generate_bot_reply("Is Clean Code available?", self.dm, db_path=self.db_path)
        self.assertEqual(resp1["intent"], "book_availability")
        self.assertEqual(self.dm.state.selected_book_id, "B003")
        self.assertEqual(self.dm.state.selected_book_title, "Clean Code")

        resp2 = generate_bot_reply("Show borrowed books for STU101", self.dm, db_path=self.db_path)
        self.assertEqual(resp2["intent"], "loan_information")
        self.assertEqual(self.dm.state.student_id, "STU101")
        self.assertIn("Artificial Intelligence", resp2["reply"])

    def test_asks_for_missing_student_id_and_resolves_followup(self) -> None:
        turn1 = generate_bot_reply("Show my borrowed books", self.dm, db_path=self.db_path)
        self.assertEqual(turn1["intent"], "loan_information")
        self.assertEqual(self.dm.state.pending_intent, "loan_information")
        self.assertEqual(self.dm.state.pending_slot, "student_id")
        self.assertIn("Student ID", turn1["reply"])

        turn2 = generate_bot_reply("STU101", self.dm, db_path=self.db_path)
        self.assertEqual(turn2["intent"], "loan_information")
        self.assertIsNone(self.dm.state.pending_slot)
        self.assertEqual(self.dm.state.student_id, "STU101")
        self.assertIn("Aarav Sharma", turn2["reply"])
        self.assertTrue(turn2["context_based"])
        self.assertEqual(turn2["resolution_source"], "context_followup")
        self.assertIn("conversation context", turn2["reply"].lower())
        # Confidence must reflect context resolution rather than raw 0.15 or inflated 1.0
        self.assertGreater(turn2["confidence"], 0.30)
        self.assertLessEqual(turn2["confidence"], 0.65)

    def test_missing_student_followup_for_borrowing_and_reservation_title_flow(self) -> None:
        # Missing student ID asks follow-up instead of guessing
        t1 = generate_bot_reply(
            "Is this student permitted to check out books?",
            self.dm,
            db_path=self.db_path,
            reference_date=date(2026, 12, 8),
        )
        self.assertEqual(t1["intent"], "borrowing_eligibility")
        self.assertEqual(self.dm.state.pending_slot, "student_id")

        t2 = generate_bot_reply(
            "STU103",
            self.dm,
            db_path=self.db_path,
            reference_date=date(2026, 12, 8),
        )
        self.assertEqual(t2["intent"], "borrowing_eligibility")
        self.assertTrue(t2["context_based"])
        self.assertLessEqual(t2["confidence"], 0.65)
        self.assertIn("NO", t2["reply"])

        # Full title reservation reaches inference engine & requires confirmation
        dm2 = DialogueManager()
        res_turn = generate_bot_reply(
            "Can STU101 reserve Introduction to Algorithms?",
            dm2,
            db_path=self.db_path,
            reference_date=date(2026, 12, 8),
        )
        self.assertEqual(res_turn["intent"], "reservation")
        self.assertEqual(res_turn["entities"].get("student_id"), "STU101")
        self.assertIn("B002", res_turn["reply"])
        self.assertIn("Confirmation required", res_turn["reply"])

    def test_asks_for_missing_book_and_resolves_followup(self) -> None:
        turn1 = generate_bot_reply("Check availability", self.dm, db_path=self.db_path)
        self.assertEqual(self.dm.state.pending_intent, "book_availability")
        self.assertEqual(self.dm.state.pending_slot, "book")

        turn2 = generate_bot_reply("Clean Code", self.dm, db_path=self.db_path)
        self.assertEqual(turn2["intent"], "book_availability")
        self.assertIsNone(self.dm.state.pending_slot)
        self.assertEqual(self.dm.state.selected_book_id, "B003")
        self.assertIn("3 / 5", turn2["reply"])

    def test_reset_clears_state(self) -> None:
        self.dm.set_student("STU102")
        self.dm.set_selected_book("B001", "Artificial Intelligence: A Modern Approach")
        self.dm.ask_for_missing_info("renewal", "student_id")
        self.dm.record_turn("user", "test")

        self.dm.reset()
        self.assertIsNone(self.dm.state.student_id)
        self.assertIsNone(self.dm.state.selected_book_id)
        self.assertIsNone(self.dm.state.selected_book_title)
        self.assertIsNone(self.dm.state.pending_intent)
        self.assertIsNone(self.dm.state.pending_slot)
        self.assertEqual(self.dm.state.turn_count, 0)
        self.assertEqual(self.dm.state.history, [])

    def test_reasoning_intents_execute_inference_engine(self) -> None:
        resp = generate_bot_reply(
            "Calculate overdue fine for STU102",
            self.dm,
            db_path=self.db_path,
            reference_date=date(2026, 12, 8),
        )
        self.assertEqual(resp["intent"], "fine_calculation")
        self.assertIn("INR 115", resp["reply"])
        self.assertIn("Rules Used", resp["reply"])

    def test_pivots_cleanly_from_pending_slot_and_syncs_book_state(self) -> None:
        turn1 = generate_bot_reply("Check availability", self.dm, db_path=self.db_path)
        self.assertEqual(self.dm.state.pending_slot, "book")

        turn2 = generate_bot_reply("List all books", self.dm, db_path=self.db_path)
        self.assertEqual(turn2["intent"], "book_search")
        self.assertIsNone(self.dm.state.pending_slot)
        self.assertIn("B010", turn2["reply"])

        self.dm.set_selected_book("B003", "Clean Code")
        self.dm.set_selected_book(book_title="Design Patterns")
        self.assertIsNone(self.dm.state.selected_book_id)
        self.assertEqual(self.dm.state.selected_book_title, "Design Patterns")

    def test_inference_engine_core_algorithms_work(self) -> None:
        self.assertEqual(unify(Fact("a", ("?x",)), Fact("a", ("y",))), {"?x": "y"})
        rules = [Rule("T1", "Test", [Fact("a", ("?x",))], Fact("b", ("?x",)))]
        derived, _ = forward_chain([Fact("a", ("y",))], rules)
        self.assertIn(Fact("b", ("y",)), derived)
        proved, _ = backward_chain(Fact("b", ("y",)), [Fact("a", ("y",))], rules)
        self.assertTrue(proved)


if __name__ == "__main__":
    unittest.main()
