"""
SQLite database module for LibraryMate (Phase 2 - BCS515B AI Project).

Manages schema creation, idempotent fictional sample data seeding, and
read-only / lookup query helpers for books, members, loans, reservations,
and configurable demonstration library policies.

NOTE: All records and library policies here are fictional demonstration
data only and do not represent official RVITM library policies.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional, Union

# Default SQLite database location inside phase2/data/library.db
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "library.db"


def get_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Create and return a SQLite connection with foreign keys and Row factory enabled."""
    target_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if str(target_path) != ":memory:":
        target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def create_tables(conn: sqlite3.Connection) -> None:
    """Create all LibraryMate database tables if they do not already exist."""
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS books (
            book_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            category TEXT NOT NULL,
            total_copies INTEGER NOT NULL CHECK (total_copies >= 0),
            available_copies INTEGER NOT NULL CHECK (
                available_copies >= 0 AND available_copies <= total_copies
            )
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS members (
            student_id TEXT PRIMARY KEY,
            student_name TEXT NOT NULL,
            membership_status TEXT NOT NULL CHECK (
                membership_status IN ('active', 'suspended', 'expired')
            )
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS loans (
            loan_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            book_id TEXT NOT NULL,
            issue_date TEXT NOT NULL,
            due_date TEXT NOT NULL,
            return_date TEXT,
            renewal_count INTEGER NOT NULL DEFAULT 0 CHECK (renewal_count >= 0),
            FOREIGN KEY (student_id) REFERENCES members (student_id),
            FOREIGN KEY (book_id) REFERENCES books (book_id)
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS reservations (
            reservation_id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL,
            book_id TEXT NOT NULL,
            reservation_status TEXT NOT NULL CHECK (
                reservation_status IN ('active', 'fulfilled', 'cancelled')
            ),
            reservation_date TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES members (student_id),
            FOREIGN KEY (book_id) REFERENCES books (book_id)
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS library_policy (
            policy_key TEXT PRIMARY KEY,
            policy_value TEXT NOT NULL,
            description TEXT NOT NULL
        );
        """
    )

    conn.commit()


def seed_sample_data(conn: sqlite3.Connection) -> None:
    """
    Insert fictional sample books, members, loans, reservations, and policies.

    Uses INSERT OR IGNORE with deterministic primary keys so calling this
    function multiple times never creates duplicate sample records.
    """
    sample_books = [
        (
            "B001",
            "Artificial Intelligence: A Modern Approach",
            "Stuart Russell and Peter Norvig",
            "Artificial Intelligence",
            4,
            2,
        ),
        (
            "B002",
            "Introduction to Algorithms",
            "Thomas H. Cormen",
            "Algorithms",
            3,
            0,
        ),
        (
            "B003",
            "Clean Code",
            "Robert C. Martin",
            "Software Engineering",
            5,
            3,
        ),
        (
            "B004",
            "Database System Concepts",
            "Abraham Silberschatz",
            "Databases",
            3,
            1,
        ),
        (
            "B005",
            "Computer Networking: A Top-Down Approach",
            "James F. Kurose",
            "Computer Networks",
            2,
            0,
        ),
        (
            "B006",
            "Operating System Concepts",
            "Abraham Silberschatz",
            "Operating Systems",
            4,
            2,
        ),
        (
            "B007",
            "Pattern Recognition and Machine Learning",
            "Christopher M. Bishop",
            "Machine Learning",
            2,
            1,
        ),
        (
            "B008",
            "Discrete Mathematics and Its Applications",
            "Kenneth H. Rosen",
            "Mathematics",
            4,
            4,
        ),
        (
            "B009",
            "Design Patterns",
            "Erich Gamma",
            "Software Engineering",
            3,
            1,
        ),
        (
            "B010",
            "Python Crash Course",
            "Eric Matthes",
            "Programming",
            5,
            4,
        ),
    ]

    sample_members = [
        ("STU101", "Aarav Sharma", "active"),
        ("STU102", "Diya Nair", "active"),
        ("STU103", "Rohan Kulkarni", "suspended"),
        ("STU104", "Meera Iyer", "active"),
        ("STU105", "Karthik Rao", "expired"),
        ("STU106", "Ananya Verma", "active"),
    ]

    sample_loans = [
        ("L001", "STU101", "B001", "2026-12-01", "2026-12-15", None, 0),
        ("L002", "STU101", "B004", "2026-11-28", "2026-12-12", None, 1),
        ("L003", "STU102", "B002", "2026-11-10", "2026-11-24", None, 0),
        ("L004", "STU102", "B005", "2026-11-15", "2026-11-29", None, 2),
        ("L005", "STU104", "B003", "2026-10-15", "2026-10-29", "2026-10-27", 0),
        ("L006", "STU103", "B006", "2026-10-01", "2026-10-15", None, 1),
    ]

    sample_reservations = [
        ("R001", "STU104", "B002", "active", "2026-12-05"),
        ("R002", "STU106", "B005", "active", "2026-12-06"),
        ("R003", "STU101", "B003", "fulfilled", "2026-11-18"),
    ]

    # Fictional, configurable demonstration policies (NOT official RVITM policies)
    sample_policies = [
        (
            "max_books_allowed",
            "3",
            "Fictional demo maximum simultaneous active loans per student.",
        ),
        (
            "loan_duration_days",
            "14",
            "Fictional demo standard borrowing duration in days.",
        ),
        (
            "max_renewals",
            "2",
            "Fictional demo maximum number of renewals allowed per loan.",
        ),
        (
            "daily_fine_inr",
            "5",
            "Fictional demo overdue fine per day in INR.",
        ),
        (
            "max_unpaid_fine_threshold_inr",
            "100",
            "Fictional demo unpaid fine threshold before borrowing restrictions apply.",
        ),
        (
            "reservation_hold_days",
            "3",
            "Fictional demo days a reserved book is held after becoming available.",
        ),
    ]

    cursor = conn.cursor()
    cursor.executemany(
        """
        INSERT OR IGNORE INTO books
            (book_id, title, author, category, total_copies, available_copies)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        sample_books,
    )
    cursor.executemany(
        """
        INSERT OR IGNORE INTO members
            (student_id, student_name, membership_status)
        VALUES (?, ?, ?);
        """,
        sample_members,
    )
    cursor.executemany(
        """
        INSERT OR IGNORE INTO loans
            (loan_id, student_id, book_id, issue_date, due_date, return_date, renewal_count)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        sample_loans,
    )
    cursor.executemany(
        """
        INSERT OR IGNORE INTO reservations
            (reservation_id, student_id, book_id, reservation_status, reservation_date)
        VALUES (?, ?, ?, ?, ?);
        """,
        sample_reservations,
    )
    cursor.executemany(
        """
        INSERT OR IGNORE INTO library_policy
            (policy_key, policy_value, description)
        VALUES (?, ?, ?);
        """,
        sample_policies,
    )

    conn.commit()


def init_db(db_path: Optional[Union[str, Path]] = None) -> Path:
    """
    Initialize the SQLite database safely and idempotently.

    Returns the resolved Path of the initialized database file.
    """
    resolved = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    conn = get_connection(resolved)
    try:
        create_tables(conn)
        seed_sample_data(conn)
    finally:
        conn.close()
    return resolved


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    """Convert a list of sqlite3.Row objects into plain dictionaries."""
    return [dict(row) for row in rows]


def get_all_books(db_path: Optional[Union[str, Path]] = None) -> list[dict[str, Any]]:
    """Return all books ordered by book_id."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM books ORDER BY book_id ASC;").fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_book_by_id(
    book_id: str, db_path: Optional[Union[str, Path]] = None
) -> Optional[dict[str, Any]]:
    """Fetch a single book record by its exact book_id (case-insensitive)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM books WHERE UPPER(book_id) = UPPER(?);",
            (book_id.strip(),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def search_books(
    query: Optional[str] = None,
    title: Optional[str] = None,
    author: Optional[str] = None,
    category: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """
    Search books by general query (matching title, author, category, or ID)
    and/or specific field filters.
    """
    conditions: list[str] = []
    params: list[str] = []

    if query and query.strip():
        like_q = f"%{query.strip()}%"
        conditions.append(
            "(title LIKE ? COLLATE NOCASE "
            "OR author LIKE ? COLLATE NOCASE "
            "OR category LIKE ? COLLATE NOCASE "
            "OR book_id LIKE ? COLLATE NOCASE)"
        )
        params.extend([like_q, like_q, like_q, like_q])

    if title and title.strip():
        conditions.append("title LIKE ? COLLATE NOCASE")
        params.append(f"%{title.strip()}%")

    if author and author.strip():
        author_tokens = [tok for tok in author.strip().split() if tok]
        for tok in author_tokens:
            conditions.append("author LIKE ? COLLATE NOCASE")
            params.append(f"%{tok}%")

    if category and category.strip():
        conditions.append("category LIKE ? COLLATE NOCASE")
        params.append(f"%{category.strip()}%")

    sql = "SELECT * FROM books"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY book_id ASC;"

    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_book_availability(
    book_identifier: str, db_path: Optional[Union[str, Path]] = None
) -> list[dict[str, Any]]:
    """
    Retrieve availability details for a book by exact book_id or partial title match.
    """
    cleaned = book_identifier.strip()
    if not cleaned:
        return []

    conn = get_connection(db_path)
    try:
        exact = conn.execute(
            """
            SELECT book_id, title, author, category, total_copies, available_copies
            FROM books
            WHERE UPPER(book_id) = UPPER(?);
            """,
            (cleaned,),
        ).fetchall()
        if exact:
            return _rows_to_dicts(exact)

        normalized = re.sub(r"[^\w\s-]", " ", cleaned).strip()
        if normalized:
            rows = conn.execute(
                """
                SELECT book_id, title, author, category, total_copies, available_copies
                FROM books
                WHERE title LIKE ? COLLATE NOCASE
                ORDER BY book_id ASC;
                """,
                (f"%{normalized}%",),
            ).fetchall()
            if rows:
                return _rows_to_dicts(rows)

        stopwords = {"a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "and", "or", "is"}
        raw_tokens = [
            tok for tok in re.split(r"[\s:,\-./?!]+", cleaned) if len(tok) >= 2
        ]
        meaningful_tokens = [tok for tok in raw_tokens if tok.lower() not in stopwords]
        if meaningful_tokens:
            where_clause = " AND ".join(
                "REPLACE(REPLACE(title, ':', ' '), '-', ' ') LIKE ? COLLATE NOCASE"
                for _ in meaningful_tokens
            )
            params = [f"%{tok}%" for tok in meaningful_tokens]
            token_rows = conn.execute(
                f"""
                SELECT book_id, title, author, category, total_copies, available_copies
                FROM books
                WHERE {where_clause}
                ORDER BY book_id ASC;
                """,
                params,
            ).fetchall()
            return _rows_to_dicts(token_rows)
        return []
    finally:
        conn.close()


def get_member(
    student_id: str, db_path: Optional[Union[str, Path]] = None
) -> Optional[dict[str, Any]]:
    """Look up a library member by student_id (case-insensitive)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM members WHERE UPPER(student_id) = UPPER(?);",
            (student_id.strip(),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_all_members(db_path: Optional[Union[str, Path]] = None) -> list[dict[str, Any]]:
    """Return all sample members ordered by student_id."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM members ORDER BY student_id ASC;").fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_loans_by_student(
    student_id: str,
    active_only: bool = False,
    db_path: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """
    Retrieve loan records joined with book titles for a given student_id.
    When active_only=True, only unreturned loans (return_date IS NULL) are returned.
    """
    sql = """
        SELECT
            l.loan_id,
            l.student_id,
            l.book_id,
            b.title AS book_title,
            b.author AS book_author,
            l.issue_date,
            l.due_date,
            l.return_date,
            l.renewal_count
        FROM loans l
        JOIN books b ON l.book_id = b.book_id
        WHERE UPPER(l.student_id) = UPPER(?)
    """
    if active_only:
        sql += " AND l.return_date IS NULL"
    sql += " ORDER BY l.due_date ASC, l.loan_id ASC;"

    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, (student_id.strip(),)).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_reservations_by_student(
    student_id: str, db_path: Optional[Union[str, Path]] = None
) -> list[dict[str, Any]]:
    """Retrieve reservation records joined with book titles for a given student_id."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                r.reservation_id,
                r.student_id,
                r.book_id,
                b.title AS book_title,
                r.reservation_status,
                r.reservation_date
            FROM reservations r
            JOIN books b ON r.book_id = b.book_id
            WHERE UPPER(r.student_id) = UPPER(?)
            ORDER BY r.reservation_date DESC, r.reservation_id ASC;
            """,
            (student_id.strip(),),
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_reservations_by_book(
    book_id: str,
    active_only: bool = True,
    db_path: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """Retrieve reservations for a specific book_id."""
    sql = """
        SELECT
            r.reservation_id,
            r.student_id,
            r.book_id,
            r.reservation_status,
            r.reservation_date
        FROM reservations r
        WHERE UPPER(r.book_id) = UPPER(?)
    """
    if active_only:
        sql += " AND r.reservation_status = 'active'"
    sql += " ORDER BY r.reservation_date ASC, r.reservation_id ASC;"

    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, (book_id.strip(),)).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def get_library_policies(
    db_path: Optional[Union[str, Path]] = None,
) -> list[dict[str, Any]]:
    """Return all configurable demonstration library policy rows."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM library_policy ORDER BY policy_key ASC;"
        ).fetchall()
        return _rows_to_dicts(rows)
    finally:
        conn.close()


def update_library_policy(
    policy_key: str,
    policy_value: str,
    db_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Update a configurable demonstration policy value. Returns True if updated."""
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """
            UPDATE library_policy
            SET policy_value = ?
            WHERE policy_key = ?;
            """,
            (str(policy_value), policy_key),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def _get_policy_int(conn: sqlite3.Connection, policy_key: str, default: int) -> int:
    """Read an integer policy setting from an open SQLite connection."""
    row = conn.execute(
        "SELECT policy_value FROM library_policy WHERE policy_key = ?;",
        (policy_key,),
    ).fetchone()
    if row is None:
        return default
    try:
        return int(row["policy_value"])
    except (TypeError, ValueError):
        return default


def create_reservation(
    student_id: str,
    book_id: str,
    reservation_date: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """
    Safely insert a new active reservation inside an atomic SQLite transaction.

    Validates member status, book availability (must be 0 copies), and duplicate
    loan/reservation rules before committing. Intended to be called ONLY after
    explicit user confirmation.
    """
    sid = student_id.strip().upper()
    bid = book_id.strip().upper()
    res_date = reservation_date or date.today().isoformat()

    conn = get_connection(db_path)
    try:
        with conn:
            member = conn.execute(
                "SELECT * FROM members WHERE UPPER(student_id) = ?;",
                (sid,),
            ).fetchone()
            if not member:
                return {"success": False, "message": f"Member `{sid}` not found."}
            if member["membership_status"] != "active":
                return {
                    "success": False,
                    "message": (
                        f"Member `{sid}` has status `{member['membership_status']}` "
                        "and cannot place reservations."
                    ),
                }

            book = conn.execute(
                "SELECT * FROM books WHERE UPPER(book_id) = ?;",
                (bid,),
            ).fetchone()
            if not book:
                return {"success": False, "message": f"Book `{bid}` not found."}
            if book["available_copies"] > 0:
                return {
                    "success": False,
                    "message": (
                        f"Book `{bid}` ({book['title']}) has {book['available_copies']} "
                        "available copy/copies on shelf; reservation is not needed."
                    ),
                }

            existing_res = conn.execute(
                """
                SELECT reservation_id FROM reservations
                WHERE UPPER(student_id) = ? AND UPPER(book_id) = ?
                  AND reservation_status = 'active';
                """,
                (sid, bid),
            ).fetchone()
            if existing_res:
                return {
                    "success": False,
                    "message": (
                        f"Student `{sid}` already has an active reservation "
                        f"(`{existing_res['reservation_id']}`) for `{bid}`."
                    ),
                }

            existing_loan = conn.execute(
                """
                SELECT loan_id FROM loans
                WHERE UPPER(student_id) = ? AND UPPER(book_id) = ?
                  AND return_date IS NULL;
                """,
                (sid, bid),
            ).fetchone()
            if existing_loan:
                return {
                    "success": False,
                    "message": (
                        f"Student `{sid}` currently holds an active loan "
                        f"(`{existing_loan['loan_id']}`) for `{bid}`."
                    ),
                }

            rows = conn.execute("SELECT reservation_id FROM reservations;").fetchall()
            max_num = 0
            for row in rows:
                rid = str(row["reservation_id"])
                if rid.startswith("R") and rid[1:].isdigit():
                    max_num = max(max_num, int(rid[1:]))
            new_res_id = f"R{max_num + 1:03d}"

            conn.execute(
                """
                INSERT INTO reservations
                    (reservation_id, student_id, book_id, reservation_status, reservation_date)
                VALUES (?, ?, ?, 'active', ?);
                """,
                (new_res_id, member["student_id"], book["book_id"], res_date),
            )
            return {
                "success": True,
                "reservation_id": new_res_id,
                "student_id": member["student_id"],
                "book_id": book["book_id"],
                "book_title": book["title"],
                "reservation_date": res_date,
                "message": (
                    f"Reservation `{new_res_id}` confirmed for **{book['title']}** "
                    f"(`{book['book_id']}`) under `{member['student_id']}` on `{res_date}`."
                ),
            }
    finally:
        conn.close()


def renew_loan(
    loan_id: str,
    student_id: Optional[str] = None,
    reference_date: Optional[date] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """
    Safely renew an active loan inside an atomic SQLite transaction.

    Validates loan existence, active membership, non-overdue status,
    `renewal_count < max_renewals`, and absence of active reservations on the
    book before extending `due_date` by `loan_duration_days` and incrementing
    `renewal_count`. Intended to be called ONLY after explicit user confirmation.
    """
    lid = loan_id.strip().upper()
    ref_date = reference_date or date.today()

    conn = get_connection(db_path)
    try:
        with conn:
            loan = conn.execute(
                """
                SELECT l.*, b.title AS book_title, m.membership_status
                FROM loans l
                JOIN books b ON l.book_id = b.book_id
                JOIN members m ON l.student_id = m.student_id
                WHERE UPPER(l.loan_id) = ?;
                """,
                (lid,),
            ).fetchone()
            if not loan:
                return {"success": False, "message": f"Loan `{lid}` not found."}

            if student_id and loan["student_id"].upper() != student_id.strip().upper():
                return {
                    "success": False,
                    "message": f"Loan `{lid}` does not belong to `{student_id.strip().upper()}`.",
                }
            if loan["return_date"] is not None:
                return {"success": False, "message": f"Loan `{lid}` has already been returned."}
            if loan["membership_status"] != "active":
                return {
                    "success": False,
                    "message": (
                        f"Membership status `{loan['membership_status']}` is not active; "
                        "cannot renew."
                    ),
                }

            max_renewals = _get_policy_int(conn, "max_renewals", 2)
            if loan["renewal_count"] >= max_renewals:
                return {
                    "success": False,
                    "message": (
                        f"Loan `{lid}` has already reached the maximum of "
                        f"{max_renewals} renewal(s)."
                    ),
                }

            due_dt = date.fromisoformat(str(loan["due_date"]))
            if ref_date > due_dt:
                return {
                    "success": False,
                    "message": (
                        f"Loan `{lid}` is overdue (due `{loan['due_date']}`) and cannot "
                        "be renewed."
                    ),
                }

            active_res = conn.execute(
                """
                SELECT reservation_id FROM reservations
                WHERE book_id = ? AND reservation_status = 'active';
                """,
                (loan["book_id"],),
            ).fetchone()
            if active_res:
                return {
                    "success": False,
                    "message": (
                        f"Book `{loan['book_id']}` has an active reservation "
                        f"(`{active_res['reservation_id']}`) and cannot be renewed."
                    ),
                }

            extension_days = _get_policy_int(conn, "loan_duration_days", 14)
            new_due_date = (due_dt + timedelta(days=extension_days)).isoformat()
            new_renewal_count = int(loan["renewal_count"]) + 1

            conn.execute(
                """
                UPDATE loans
                SET due_date = ?, renewal_count = ?
                WHERE loan_id = ?;
                """,
                (new_due_date, new_renewal_count, loan["loan_id"]),
            )
            return {
                "success": True,
                "loan_id": loan["loan_id"],
                "student_id": loan["student_id"],
                "book_id": loan["book_id"],
                "book_title": loan["book_title"],
                "previous_due_date": loan["due_date"],
                "new_due_date": new_due_date,
                "new_renewal_count": new_renewal_count,
                "message": (
                    f"Loan `{loan['loan_id']}` (**{loan['book_title']}**, `{loan['book_id']}`) "
                    f"renewed for `{loan['student_id']}`: new due date is **`{new_due_date}`** "
                    f"(renewals used: {new_renewal_count}/{max_renewals})."
                ),
            }
    finally:
        conn.close()


if __name__ == "__main__":
    db_file = init_db()
    print(f"LibraryMate database initialized at: {db_file}")
