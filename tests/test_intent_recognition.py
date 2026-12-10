"""Unit tests for LibraryMate rule-based intent recognition."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PHASE2_DIR = Path(__file__).resolve().parent.parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from intent_recognition import recognize_intent  # noqa: E402


class TestIntentRecognition(unittest.TestCase):
    """Verify all 13 supported intent labels and key entity extractions."""

    def test_all_supported_intents(self) -> None:
        cases = [
            ("Hello!", "greeting"),
            ("Search books on Artificial Intelligence", "book_search"),
            ("Is Clean Code available?", "book_availability"),
            ("Am I eligible to borrow a book for STU101?", "borrowing_eligibility"),
            ("Show borrowed books for STU101", "loan_information"),
            ("When are my books due for STU102?", "due_date"),
            ("Can I renew my book?", "renewal"),
            ("Calculate overdue fine for STU102", "fine_calculation"),
            ("Reserve Introduction to Algorithms", "reservation"),
            ("Why is STU103 restricted from borrowing?", "borrowing_restriction"),
            ("Explain why you reached that conclusion", "explanation_request"),
            ("What is the weather forecast today?", "out_of_domain"),
            ("zxqv plmk", "unknown"),
        ]

        for text, expected_intent in cases:
            with self.subTest(text=text):
                result = recognize_intent(text)
                self.assertEqual(result.intent, expected_intent)

    def test_entity_extraction(self) -> None:
        res1 = recognize_intent("Show borrowed books for stu-101")
        self.assertEqual(res1.entities.get("student_id"), "STU101")

        res2 = recognize_intent("Check availability of B003")
        self.assertEqual(res2.entities.get("book_id"), "B003")

        res3 = recognize_intent("Find books by Robert Martin")
        self.assertEqual(res3.entities.get("author"), "Robert Martin")

        res4 = recognize_intent("Is Clean Code available?")
        self.assertEqual(res4.entities.get("book_query"), "Clean Code")

        res5 = recognize_intent("List all books")
        self.assertEqual(res5.intent, "book_search")
        self.assertEqual(res5.entities, {})

        res6 = recognize_intent("Find books in category Software Engineering")
        self.assertEqual(res6.intent, "book_search")
        self.assertEqual(res6.entities.get("category"), "Software Engineering")
        self.assertNotIn("book_query", res6.entities)

        res7 = recognize_intent("Can I renew Clean Code for STU101?")
        self.assertEqual(res7.intent, "renewal")
        self.assertEqual(res7.entities.get("student_id"), "STU101")
        self.assertEqual(res7.entities.get("book_query"), "Clean Code")

    def test_borrowing_eligibility_natural_variations(self) -> None:
        cases = [
            ("Can STU103 borrow books?", "STU103"),
            ("Is STU103 allowed to borrow books?", "STU103"),
            ("Can I borrow another book?", None),
            ("Am I eligible for borrowing?", None),
            ("Is this student permitted to check out books?", None),
            ("Is STU103 allowed to take a book?", "STU103"),
        ]
        for query, expected_sid in cases:
            with self.subTest(query=query):
                res = recognize_intent(query)
                self.assertEqual(res.intent, "borrowing_eligibility")
                self.assertEqual(res.entities.get("student_id"), expected_sid)
                self.assertNotIn("book_query", res.entities)

        neg = recognize_intent("Is STU103 not allowed to borrow?")
        self.assertEqual(neg.intent, "borrowing_restriction")

    def test_reservation_full_title_extraction(self) -> None:
        titles = [
            "Introduction to Algorithms",
            "Database System Concepts",
            "Artificial Intelligence: A Modern Approach",
            "Computer Networking: A Top-Down Approach",
            "Clean Code",
        ]
        for title in titles:
            with self.subTest(title=title):
                res = recognize_intent(f"Can STU101 reserve {title}?")
                self.assertEqual(res.intent, "reservation")
                self.assertEqual(res.entities.get("student_id"), "STU101")
                self.assertTrue(res.entities.get("book_query"))
                self.assertFalse(res.entities["book_query"].lower().startswith("can "))


if __name__ == "__main__":
    unittest.main()
