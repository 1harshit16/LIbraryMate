"""
Knowledge base module for LibraryMate (Phase 2 - BCS515B AI Project).

Defines the first-order logic data structures (`Fact` and `Rule`), loads
observable facts from the SQLite database, and defines 29 domain-specific
Horn-clause rules (`LIBRARY_RULES`) using logical variables (`?student`,
`?book`, `?loan`, etc.) across all core library policies:
  1. Membership validity
  2. Book availability
  3. Maximum borrowing limits
  4. Overdue loans & fine calculation
  5. Borrowing restrictions
  6. Book borrowing eligibility
  7. Renewal eligibility & renewal restrictions
  8. Reservation eligibility & reservation restrictions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional, Union

from database import (
    get_all_books,
    get_all_members,
    get_library_policies,
    get_loans_by_student,
    get_reservations_by_book,
)


@dataclass(frozen=True)
class Fact:
    """
    Represents a logical predicate fact or compound predicate expression,
    e.g. `Fact("member_status", ("STU101", "active"))` or a compound predicate
    such as `Fact("not", (Fact("book_reserved", ("?book",)),))`.

    Variables inside rule templates are prefixed with '?' (for example,
    `?student` or `?book`) so `unify()` distinguishes variables from constants.
    """

    predicate: str
    args: tuple[Any, ...]

    def __str__(self) -> str:
        joined = ", ".join(str(arg) for arg in self.args)
        return f"{self.predicate}({joined})"


@dataclass
class Rule:
    """
    Represents a Horn-clause style rule: IF all `premises` hold THEN `conclusion`.

    `stratum` supports stratified evaluation in forward chaining:
      - stratum 0: base/numeric/membership/overdue/fine derivations
      - stratum 1: restriction derivations (may negate stratum 0 predicates)
      - stratum 2: final eligibility conclusions (may negate stratum 0/1 predicates)
    """

    rule_id: str
    name: str
    premises: list[Fact]
    conclusion: Fact
    description: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    stratum: int = 0

    def __str__(self) -> str:
        lhs = " AND ".join(str(p) for p in self.premises)
        return f"[{self.rule_id}] IF {lhs} THEN {self.conclusion}"


# ---------------------------------------------------------------------------
# 29 First-Order Logic Domain Rules for LibraryMate
# ---------------------------------------------------------------------------
LIBRARY_RULES: list[Rule] = [
    # ---- Group 1: Membership Validity (Stratum 0) ----
    Rule(
        rule_id="R01",
        name="Active Membership Validity",
        premises=[Fact("member_status", ("?student", "active"))],
        conclusion=Fact("valid_membership", ("?student",)),
        description="A student with membership status 'active' has a valid library membership.",
        stratum=0,
    ),
    Rule(
        rule_id="R02",
        name="Suspended Membership Invalidity",
        premises=[Fact("member_status", ("?student", "suspended"))],
        conclusion=Fact("invalid_membership", ("?student", "suspended")),
        description="A student whose membership is 'suspended' does not have valid borrowing privileges.",
        stratum=0,
    ),
    Rule(
        rule_id="R03",
        name="Expired Membership Invalidity",
        premises=[Fact("member_status", ("?student", "expired"))],
        conclusion=Fact("invalid_membership", ("?student", "expired")),
        description="A student whose membership is 'expired' must renew membership before borrowing.",
        stratum=0,
    ),
    # ---- Group 2: Book Availability & Reservations (Stratum 0) ----
    Rule(
        rule_id="R04",
        name="Book Available In Stock",
        premises=[
            Fact("book", ("?book", "?title", "?category", "?copies")),
            Fact("gt", ("?copies", "0")),
        ],
        conclusion=Fact("book_available", ("?book",)),
        description="A book is available when its available copy count is greater than zero.",
        stratum=0,
    ),
    Rule(
        rule_id="R05",
        name="Book Out Of Stock",
        premises=[
            Fact("book", ("?book", "?title", "?category", "?copies")),
            Fact("eq", ("?copies", "0")),
        ],
        conclusion=Fact("book_unavailable", ("?book",)),
        description="A book is unavailable for immediate borrowing when available copies equal zero.",
        stratum=0,
    ),
    Rule(
        rule_id="R06",
        name="Book Has Active Reservation",
        premises=[Fact("active_reservation", ("?res_id", "?holder", "?book"))],
        conclusion=Fact("book_reserved", ("?book",)),
        description="A book is marked reserved when at least one active reservation exists for it.",
        stratum=0,
    ),
    # ---- Group 3: Maximum Borrowing Limits (Stratum 0) ----
    Rule(
        rule_id="R07",
        name="Within Maximum Borrowing Limit",
        premises=[
            Fact("student_loan_count", ("?student", "?count")),
            Fact("policy", ("max_books_allowed", "?max_books")),
            Fact("lt", ("?count", "?max_books")),
        ],
        conclusion=Fact("within_borrowing_limit", ("?student",)),
        description="A student is within the borrowing limit if active loans are below max_books_allowed.",
        stratum=0,
    ),
    Rule(
        rule_id="R08",
        name="Borrowing Limit Reached",
        premises=[
            Fact("student_loan_count", ("?student", "?count")),
            Fact("policy", ("max_books_allowed", "?max_books")),
            Fact("ge", ("?count", "?max_books")),
        ],
        conclusion=Fact("borrowing_limit_reached", ("?student",)),
        description="A student has reached the borrowing limit when active loans meet or exceed max_books_allowed.",
        stratum=0,
    ),
    # ---- Group 4: Overdue Loans & Fine Calculation (Stratum 0) ----
    Rule(
        rule_id="R09",
        name="Identify Overdue Loan",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due_date", "?renewals")),
            Fact("loan_overdue_days", ("?loan", "?days")),
            Fact("gt", ("?days", "0")),
        ],
        conclusion=Fact("overdue_loan", ("?loan", "?student", "?book", "?days")),
        description="An active loan is overdue when its overdue day count is greater than zero.",
        stratum=0,
    ),
    Rule(
        rule_id="R10",
        name="Identify On-Time Loan",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due_date", "?renewals")),
            Fact("loan_overdue_days", ("?loan", "?days")),
            Fact("eq", ("?days", "0")),
        ],
        conclusion=Fact("loan_on_time", ("?loan", "?student", "?book")),
        description="An active loan is on time when its overdue day count is zero.",
        stratum=0,
    ),
    Rule(
        rule_id="R11",
        name="Calculate Per-Loan Overdue Fine",
        premises=[
            Fact("overdue_loan", ("?loan", "?student", "?book", "?days")),
            Fact("policy", ("daily_fine_inr", "?rate")),
            Fact("mul", ("?days", "?rate", "?fine")),
        ],
        conclusion=Fact("loan_fine", ("?loan", "?student", "?fine")),
        description="Overdue fine for a loan equals overdue days multiplied by daily_fine_inr.",
        stratum=0,
    ),
    Rule(
        rule_id="R12",
        name="Calculate Total Student Fine",
        premises=[
            Fact("student_total_overdue_days", ("?student", "?total_days")),
            Fact("policy", ("daily_fine_inr", "?rate")),
            Fact("mul", ("?total_days", "?rate", "?total_fine")),
        ],
        conclusion=Fact("total_overdue_fine", ("?student", "?total_fine")),
        description="Total overdue fine for a student equals total overdue days across active loans times daily_fine_inr.",
        stratum=0,
    ),
    # ---- Group 5: Borrowing Restrictions (Stratum 1) ----
    Rule(
        rule_id="R13",
        name="Borrowing Restricted By Membership Status",
        premises=[Fact("invalid_membership", ("?student", "?status"))],
        conclusion=Fact("borrowing_restricted", ("?student", "membership_status")),
        description="Borrowing is restricted if the student's membership is suspended or expired.",
        stratum=1,
    ),
    Rule(
        rule_id="R14",
        name="Borrowing Restricted By Overdue Loan",
        premises=[Fact("overdue_loan", ("?loan", "?student", "?book", "?days"))],
        conclusion=Fact("borrowing_restricted", ("?student", "overdue_loan")),
        description="Borrowing is restricted while the student holds at least one overdue loan.",
        stratum=1,
    ),
    Rule(
        rule_id="R15",
        name="Borrowing Restricted By Excessive Fine",
        premises=[
            Fact("total_overdue_fine", ("?student", "?fine")),
            Fact("policy", ("max_unpaid_fine_threshold_inr", "?threshold")),
            Fact("gt", ("?fine", "?threshold")),
        ],
        conclusion=Fact("borrowing_restricted", ("?student", "excessive_fine")),
        description="Borrowing is restricted when unpaid overdue fines exceed max_unpaid_fine_threshold_inr.",
        stratum=1,
    ),
    Rule(
        rule_id="R16",
        name="Borrowing Restricted By Maximum Book Limit",
        premises=[Fact("borrowing_limit_reached", ("?student",))],
        conclusion=Fact("borrowing_restricted", ("?student", "max_books_reached")),
        description="Borrowing is restricted when the student already holds the maximum allowed books.",
        stratum=1,
    ),
    Rule(
        rule_id="R17",
        name="Student Has Active Borrowing Restriction",
        premises=[Fact("borrowing_restricted", ("?student", "?reason"))],
        conclusion=Fact("has_borrowing_restriction", ("?student",)),
        description="Summarizes that at least one borrowing restriction applies to the student.",
        stratum=1,
    ),
    # ---- Group 6: Book Borrowing Eligibility (Stratum 2) ----
    Rule(
        rule_id="R18",
        name="Eligible To Borrow Specific Book",
        premises=[
            Fact("valid_membership", ("?student",)),
            Fact("within_borrowing_limit", ("?student",)),
            Fact("book_available", ("?book",)),
            Fact("not", (Fact("has_borrowing_restriction", ("?student",)),)),
            Fact("not", (Fact("active_loan", ("?loan", "?student", "?book", "?due", "?ren")),)),
        ],
        conclusion=Fact("eligible_to_borrow", ("?student", "?book")),
        description=(
            "A student is eligible to borrow a specific book if membership is active, "
            "under loan limit, book has copies available, no restrictions apply, and "
            "the student does not already hold an active loan for that book."
        ),
        stratum=2,
    ),
    Rule(
        rule_id="R19",
        name="General Borrowing Eligibility",
        premises=[
            Fact("valid_membership", ("?student",)),
            Fact("within_borrowing_limit", ("?student",)),
            Fact("not", (Fact("has_borrowing_restriction", ("?student",)),)),
        ],
        conclusion=Fact("eligible_to_borrow_general", ("?student",)),
        description=(
            "A student is generally eligible to borrow books when membership is active, "
            "active loans are below max_books_allowed, and no borrowing restrictions apply."
        ),
        stratum=2,
    ),
    # ---- Group 7: Renewal Eligibility & Restrictions (Stratum 1 & 2) ----
    Rule(
        rule_id="R20",
        name="Within Maximum Renewal Limit",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count")),
            Fact("policy", ("max_renewals", "?max_renewals")),
            Fact("lt", ("?count", "?max_renewals")),
        ],
        conclusion=Fact("within_renewal_limit", ("?loan",)),
        description="A loan is within the renewal limit if its renewal count is below max_renewals.",
        stratum=1,
    ),
    Rule(
        rule_id="R21",
        name="Renewal Restricted By Max Renewals",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count")),
            Fact("policy", ("max_renewals", "?max_renewals")),
            Fact("ge", ("?count", "?max_renewals")),
        ],
        conclusion=Fact("renewal_restricted", ("?loan", "max_renewals_reached")),
        description="A loan cannot be renewed once renewal_count reaches max_renewals.",
        stratum=1,
    ),
    Rule(
        rule_id="R22",
        name="Renewal Restricted By Overdue Status",
        premises=[Fact("overdue_loan", ("?loan", "?student", "?book", "?days"))],
        conclusion=Fact("renewal_restricted", ("?loan", "loan_is_overdue")),
        description="An overdue loan cannot be renewed online and must be returned/settled first.",
        stratum=1,
    ),
    Rule(
        rule_id="R23",
        name="Renewal Restricted By Active Reservation",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count")),
            Fact("book_reserved", ("?book",)),
        ],
        conclusion=Fact("renewal_restricted", ("?loan", "book_reserved_by_another")),
        description="A loan cannot be renewed when another student has an active reservation on the book.",
        stratum=1,
    ),
    Rule(
        rule_id="R24",
        name="Renewal Restricted By Invalid Membership",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count")),
            Fact("invalid_membership", ("?student", "?status")),
        ],
        conclusion=Fact("renewal_restricted", ("?loan", "invalid_membership")),
        description="A loan cannot be renewed while the student's membership is suspended or expired.",
        stratum=1,
    ),
    Rule(
        rule_id="R25",
        name="Eligible To Renew Loan",
        premises=[
            Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count")),
            Fact("valid_membership", ("?student",)),
            Fact("within_renewal_limit", ("?loan",)),
            Fact("loan_on_time", ("?loan", "?student", "?book")),
            Fact("not", (Fact("book_reserved", ("?book",)),)),
        ],
        conclusion=Fact("eligible_to_renew", ("?student", "?loan", "?book")),
        description=(
            "A student can renew an active loan if membership is active, renewal count is below "
            "max_renewals, the loan is not overdue, and no active reservation exists on the book."
        ),
        stratum=2,
    ),
    # ---- Group 8: Reservation Eligibility & Restrictions (Stratum 1 & 2) ----
    Rule(
        rule_id="R26",
        name="Reservation Unnecessary When Copies Available",
        premises=[
            Fact("member_status", ("?student", "?status")),
            Fact("book_available", ("?book",)),
        ],
        conclusion=Fact("reservation_restricted", ("?student", "?book", "copies_already_available")),
        description="Reservation is unnecessary when copies of the book are currently available on shelf.",
        stratum=1,
    ),
    Rule(
        rule_id="R27",
        name="Reservation Restricted By Duplicate Reservation",
        premises=[Fact("active_reservation", ("?res_id", "?student", "?book"))],
        conclusion=Fact("reservation_restricted", ("?student", "?book", "already_reserved_by_student")),
        description="A student cannot place a duplicate active reservation for the same book.",
        stratum=1,
    ),
    Rule(
        rule_id="R28",
        name="Reservation Restricted By Active Loan",
        premises=[Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count"))],
        conclusion=Fact("reservation_restricted", ("?student", "?book", "already_borrowed_by_student")),
        description="A student cannot reserve a book that they currently have checked out.",
        stratum=1,
    ),
    Rule(
        rule_id="R29",
        name="Eligible To Reserve Book",
        premises=[
            Fact("valid_membership", ("?student",)),
            Fact("book_unavailable", ("?book",)),
            Fact("not", (Fact("has_borrowing_restriction", ("?student",)),)),
            Fact("not", (Fact("active_reservation", ("?res", "?student", "?book")),)),
            Fact("not", (Fact("active_loan", ("?loan", "?student", "?book", "?due", "?count")),)),
        ],
        conclusion=Fact("eligible_to_reserve", ("?student", "?book")),
        description=(
            "A student is eligible to reserve a book when membership is active, 0 copies are "
            "available, no borrowing restrictions apply, and no duplicate loan/reservation exists."
        ),
        stratum=2,
    ),
]


def load_facts_from_db(
    db_path: Optional[Union[str, Path]] = None,
    reference_date: Optional[date] = None,
) -> list[Fact]:
    """
    Load observable ground facts directly from the SQLite database.

    Emits database records and observable numeric measurements (loan counts,
    overdue day counts relative to `reference_date`) without precomputing
    policy conclusions; all eligibility, restriction, and fine conclusions are
    derived by `LIBRARY_RULES` in the inference engine.
    """
    ref_date = reference_date or date.today()
    facts: list[Fact] = [Fact("current_date", (ref_date.isoformat(),))]

    books = get_all_books(db_path=db_path)
    for book in books:
        facts.append(
            Fact(
                "book",
                (
                    str(book["book_id"]),
                    str(book["title"]),
                    str(book["category"]),
                    str(book["available_copies"]),
                ),
            )
        )

    members = get_all_members(db_path=db_path)
    for member in members:
        student_id = str(member["student_id"])
        facts.append(
            Fact("member_status", (student_id, str(member["membership_status"])))
        )

        active_loans = get_loans_by_student(
            student_id, active_only=True, db_path=db_path
        )
        facts.append(Fact("student_loan_count", (student_id, str(len(active_loans)))))

        total_overdue_days = 0
        for loan in active_loans:
            loan_id = str(loan["loan_id"])
            due_str = str(loan["due_date"])
            due_dt = date.fromisoformat(due_str)
            overdue_days = max(0, (ref_date - due_dt).days)
            total_overdue_days += overdue_days

            facts.append(
                Fact(
                    "active_loan",
                    (
                        loan_id,
                        student_id,
                        str(loan["book_id"]),
                        due_str,
                        str(loan["renewal_count"]),
                    ),
                )
            )
            facts.append(Fact("loan_overdue_days", (loan_id, str(overdue_days))))

        facts.append(
            Fact("student_total_overdue_days", (student_id, str(total_overdue_days)))
        )

    for book in books:
        for res in get_reservations_by_book(
            str(book["book_id"]), active_only=True, db_path=db_path
        ):
            facts.append(
                Fact(
                    "active_reservation",
                    (
                        str(res["reservation_id"]),
                        str(res["student_id"]),
                        str(res["book_id"]),
                    ),
                )
            )

    for policy in get_library_policies(db_path=db_path):
        facts.append(
            Fact(
                "policy",
                (str(policy["policy_key"]), str(policy["policy_value"])),
            )
        )

    return facts


def get_rules() -> list[Rule]:
    """Return the list of configured domain reasoning rules."""
    return list(LIBRARY_RULES)
