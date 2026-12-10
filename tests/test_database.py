"""Unit tests for LibraryMate database initialization and lookup helpers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PHASE2_DIR = Path(__file__).resolve().parent.parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from database import (  # noqa: E402
    get_all_books,
    get_all_members,
    get_book_availability,
    get_book_by_id,
    get_library_policies,
    get_loans_by_student,
    get_member,
    get_reservations_by_book,
    init_db,
    search_books,
)


class TestDatabase(unittest.TestCase):
    """Tests for SQLite schema creation, idempotent seeding, and queries."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_library.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_init_db_is_idempotent(self) -> None:
        books_before = len(get_all_books(self.db_path))
        members_before = len(get_all_members(self.db_path))
        policies_before = len(get_library_policies(self.db_path))

        # Re-running init_db must not duplicate sample records
        init_db(self.db_path)

        self.assertEqual(len(get_all_books(self.db_path)), books_before)
        self.assertEqual(len(get_all_members(self.db_path)), members_before)
        self.assertEqual(len(get_library_policies(self.db_path)), policies_before)
        self.assertGreaterEqual(books_before, 10)
        self.assertGreaterEqual(members_before, 6)

    def test_search_books_by_title_author_and_category(self) -> None:
        by_title = search_books(title="Clean Code", db_path=self.db_path)
        self.assertEqual(len(by_title), 1)
        self.assertEqual(by_title[0]["book_id"], "B003")

        by_author = search_books(author="Silberschatz", db_path=self.db_path)
        self.assertEqual(len(by_author), 2)

        by_category = search_books(category="Algorithms", db_path=self.db_path)
        self.assertEqual(len(by_category), 1)
        self.assertEqual(by_category[0]["book_id"], "B002")

        by_general = search_books(query="Artificial Intelligence", db_path=self.db_path)
        self.assertEqual(len(by_general), 1)
        self.assertEqual(by_general[0]["book_id"], "B001")

        by_author_no_middle = search_books(author="Robert Martin", db_path=self.db_path)
        self.assertEqual(len(by_author_no_middle), 1)
        self.assertEqual(by_author_no_middle[0]["book_id"], "B003")

    def test_book_availability_retrieval(self) -> None:
        avail_by_title = get_book_availability("Clean Code", db_path=self.db_path)
        self.assertEqual(len(avail_by_title), 1)
        self.assertEqual(avail_by_title[0]["available_copies"], 3)
        self.assertEqual(avail_by_title[0]["total_copies"], 5)

        avail_by_id = get_book_availability("b002", db_path=self.db_path)
        self.assertEqual(len(avail_by_id), 1)
        self.assertEqual(avail_by_id[0]["available_copies"], 0)

        book_b002 = get_book_by_id("B002", db_path=self.db_path)
        self.assertIsNotNone(book_b002)
        self.assertEqual(book_b002["title"], "Introduction to Algorithms")

        # Variations with colons, hyphens, and stripped articles
        variation_cases = [
            ("Artificial Intelligence Modern Approach", "B001"),
            ("Computer Networking Top Down Approach", "B005"),
            ("Database System Concepts", "B004"),
            ("Introduction to Algorithms", "B002"),
        ]
        for query, expected_id in variation_cases:
            with self.subTest(query=query):
                matched = get_book_availability(query, db_path=self.db_path)
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0]["book_id"], expected_id)

        # Must not produce false matches for non-existent titles
        self.assertEqual(
            get_book_availability("Introduction to Quantum Physics", db_path=self.db_path),
            [],
        )
        self.assertEqual(
            get_book_availability("Clean Architecture", db_path=self.db_path),
            [],
        )

    def test_member_lookup(self) -> None:
        member = get_member("stu101", db_path=self.db_path)
        self.assertIsNotNone(member)
        self.assertEqual(member["student_name"], "Aarav Sharma")
        self.assertEqual(member["membership_status"], "active")

        suspended = get_member("STU103", db_path=self.db_path)
        self.assertIsNotNone(suspended)
        self.assertEqual(suspended["membership_status"], "suspended")

        missing = get_member("STU999", db_path=self.db_path)
        self.assertIsNone(missing)

    def test_loan_and_reservation_lookup(self) -> None:
        all_loans = get_loans_by_student("STU101", active_only=False, db_path=self.db_path)
        self.assertEqual(len(all_loans), 2)

        returned_student_all = get_loans_by_student(
            "STU104", active_only=False, db_path=self.db_path
        )
        returned_student_active = get_loans_by_student(
            "STU104", active_only=True, db_path=self.db_path
        )
        self.assertEqual(len(returned_student_all), 1)
        self.assertEqual(len(returned_student_active), 0)

        active_res = get_reservations_by_book("B002", active_only=True, db_path=self.db_path)
        self.assertEqual(len(active_res), 1)
        self.assertEqual(active_res[0]["student_id"], "STU104")


if __name__ == "__main__":
    unittest.main()
