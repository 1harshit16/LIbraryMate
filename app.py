"""
LibraryMate – Rule-Based Library Management and Book Assistance Chatbot
Phase 2 | Artificial Intelligence (BCS515B) | RV Institute of Technology and Management

Offline Streamlit interface and chatbot controller integrating regex-based
intent recognition, multi-turn dialogue state, SQLite lookups/transactions,
and first-order logic forward/backward chaining with full proof explainability.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any, Optional, Union

import streamlit as st

PHASE2_DIR = Path(__file__).resolve().parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from database import (  # noqa: E402
    create_reservation,
    get_all_books,
    get_all_members,
    get_book_availability,
    get_book_by_id,
    get_library_policies,
    get_loans_by_student,
    get_member,
    get_reservations_by_book,
    init_db,
    renew_loan,
    search_books,
)
from dialogue_manager import DialogueManager  # noqa: E402
from explanation import (  # noqa: E402
    format_followup_explanation,
    format_pending_explanation,
    format_reasoning_explanation,
)
from inference_engine import run_reasoning_query  # noqa: E402
from intent_recognition import recognize_intent  # noqa: E402
from knowledge_base import get_rules  # noqa: E402

REASONING_INTENT_LABELS = {
    "borrowing_eligibility": "Borrowing Eligibility Check",
    "renewal": "Book Renewal Eligibility",
    "fine_calculation": "Overdue Fine Calculation",
    "borrowing_restriction": "Borrowing Restriction Analysis",
    "reservation": "Book Reservation Eligibility",
}

EXAMPLE_QUESTIONS = [
    "Search books on Artificial Intelligence",
    "Is Clean Code available?",
    "Show borrowed books for STU101",
    "When are my books due for STU102?",
    "Am I eligible to borrow a book for STU101?",
    "Calculate overdue fine for STU102",
    "Can I renew my book for STU101?",
    "Reserve Introduction to Algorithms for STU104",
]


def _format_books_markdown(books: list[dict[str, Any]]) -> str:
    """Format a list of book rows as a clean Markdown table."""
    lines = [
        "| Book ID | Title | Author | Category | Available |",
        "| :--- | :--- | :--- | :--- | :---: |",
    ]
    for b in books:
        avail = f"{b['available_copies']} / {b['total_copies']}"
        lines.append(
            f"| `{b['book_id']}` | {b['title']} | {b['author']} | {b['category']} | {avail} |"
        )
    return "\n".join(lines)


def _format_loans_markdown(loans: list[dict[str, Any]]) -> str:
    """Format a student's loan rows as a clean Markdown table."""
    lines = [
        "| Loan ID | Book | Issue Date | Due Date | Status | Renewals |",
        "| :--- | :--- | :--- | :--- | :--- | :---: |",
    ]
    for loan in loans:
        status = f"Returned ({loan['return_date']})" if loan["return_date"] else "Active"
        lines.append(
            f"| `{loan['loan_id']}` | {loan['book_title']} (`{loan['book_id']}`) | "
            f"{loan['issue_date']} | {loan['due_date']} | {status} | {loan['renewal_count']} |"
        )
    return "\n".join(lines)


def _collect_raw_context_notes(
    entities: dict[str, str],
    db_path: Optional[Union[str, Path]] = None,
) -> tuple[list[str], Optional[str]]:
    """
    Gather factual database context notes (without performing rule inference)
    and return `(notes, error_message)` if a referenced student/book ID is invalid.
    """
    notes: list[str] = []

    student_id = entities.get("student_id")
    if student_id:
        member = get_member(student_id, db_path=db_path)
        if not member:
            return [], (
                f"I could not find Student ID `{student_id}` in the sample database. "
                "Try a sample ID such as `STU101`, `STU102`, `STU103`, or `STU104`."
            )
        active_loans = get_loans_by_student(student_id, active_only=True, db_path=db_path)
        notes.append(
            f"Member `{member['student_id']}` ({member['student_name']}) — "
            f"stored status: `{member['membership_status']}`"
        )
        notes.append(f"Stored active loans count: {len(active_loans)}")
        for loan in active_loans:
            notes.append(
                f"Loan `{loan['loan_id']}`: {loan['book_title']} (`{loan['book_id']}`), "
                f"due `{loan['due_date']}`, renewals used: {loan['renewal_count']}"
            )

    book_id = entities.get("book_id")
    book_query = entities.get("book_query")
    book_record: Optional[dict[str, Any]] = None
    if book_id:
        book_record = get_book_by_id(book_id, db_path=db_path)
    elif book_query:
        matches = get_book_availability(book_query, db_path=db_path)
        if matches:
            book_record = matches[0]

    if book_record:
        active_res = get_reservations_by_book(
            book_record["book_id"], active_only=True, db_path=db_path
        )
        notes.append(
            f"Book `{book_record['book_id']}` ({book_record['title']}): "
            f"{book_record['available_copies']}/{book_record['total_copies']} copies available, "
            f"{len(active_res)} active reservation(s)"
        )

    return notes, None


_CONFIRM_WORDS = {
    "yes",
    "y",
    "confirm",
    "proceed",
    "ok",
    "okay",
    "sure",
    "go ahead",
    "do it",
    "please do",
}
_CANCEL_WORDS = {
    "no",
    "n",
    "cancel",
    "stop",
    "skip",
    "never mind",
    "nevermind",
    "abort",
    "dont",
    "don't",
}


def _execute_confirmed_action(
    action: dict[str, Any],
    db_path: Optional[Union[str, Path]] = None,
    reference_date: Optional[date] = None,
) -> str:
    """Execute a pending reservation or loan-renewal DB transaction after confirmation."""
    action_type = action.get("type")
    if action_type == "create_reservation":
        res_date = reference_date.isoformat() if reference_date else None
        tx_result = create_reservation(
            student_id=action["student_id"],
            book_id=action["book_id"],
            reservation_date=res_date,
            db_path=db_path,
        )
        return tx_result["message"]

    if action_type == "renew_loan":
        tx_result = renew_loan(
            loan_id=action["loan_id"],
            student_id=action["student_id"],
            reference_date=reference_date,
            db_path=db_path,
        )
        return tx_result["message"]

    return "Unknown pending action."


def generate_bot_reply(
    user_text: str,
    dialogue_manager: DialogueManager,
    db_path: Optional[Union[str, Path]] = None,
    reference_date: Optional[date] = None,
) -> dict[str, Any]:
    """
    Process a single user message through confirmation handling, intent
    recognition, dialogue management, SQLite lookups, or the FOL inference engine.
    """
    cleaned_input = (user_text or "").strip()
    if not cleaned_input:
        return {
            "reply": "Please enter a library question or choose an example from above.",
            "intent": "unknown",
            "confidence": 0.0,
            "entities": {},
        }

    # Handle explicit confirmation/cancellation for a pending DB write action
    if dialogue_manager.state.pending_action:
        normalized_reply = cleaned_input.lower().strip(" .!?")
        pending_action = dialogue_manager.state.pending_action
        if normalized_reply in _CONFIRM_WORDS:
            tx_msg = _execute_confirmed_action(
                pending_action, db_path=db_path, reference_date=reference_date
            )
            dialogue_manager.clear_pending_action()
            dialogue_manager.state.last_conclusion = tx_msg
            return {
                "reply": tx_msg,
                "intent": "action_confirmed",
                "confidence": 0.80,
                "context_based": True,
                "resolution_source": "confirmation_followup",
                "entities": {
                    "student_id": pending_action.get("student_id", ""),
                    "book_id": pending_action.get("book_id", ""),
                },
            }
        if normalized_reply in _CANCEL_WORDS:
            dialogue_manager.clear_pending_action()
            cancel_msg = "Action cancelled. No changes were made to the library database."
            dialogue_manager.state.last_conclusion = cancel_msg
            return {
                "reply": cancel_msg,
                "intent": "action_cancelled",
                "confidence": 0.80,
                "context_based": True,
                "resolution_source": "confirmation_followup",
                "entities": {},
            }
        # User pivoted to another query; discard the unconfirmed action safely
        dialogue_manager.clear_pending_action()

    intent_result = recognize_intent(cleaned_input)
    effective_intent, entities = dialogue_manager.resolve_turn(
        cleaned_input, intent_result
    )

    reply_text = ""

    if effective_intent == "greeting":
        rule_count = len(get_rules())
        reply_text = (
            "Hello! Welcome to **LibraryMate** (Offline Rule-Based Library Assistant).\n\n"
            "**Active capabilities:**\n"
            "- Search books by title, author, or category\n"
            "- Check stored book availability & view student loans/due dates\n"
            f"- First-order logic reasoning ({rule_count} domain rules) for borrowing eligibility, "
            "restrictions, renewals, overdue fines, and reservations\n"
            "- Proof-trace explanations (`Why?` / `How did you decide?`) and confirmation-gated "
            "reservation/renewal updates"
        )

    elif effective_intent == "book_search":
        author = entities.get("author")
        category = entities.get("category")
        book_id = entities.get("book_id")
        query = entities.get("book_query")

        if book_id:
            found = get_book_by_id(book_id, db_path=db_path)
            books = [found] if found else []
        elif any([author, category, query]):
            books = search_books(
                query=query,
                author=author,
                category=category,
                db_path=db_path,
            )
        else:
            books = get_all_books(db_path=db_path)

        if books:
            if len(books) == 1:
                dialogue_manager.set_selected_book(
                    books[0]["book_id"], books[0]["title"]
                )
            reply_text = (
                f"Found **{len(books)}** matching book(s):\n\n"
                f"{_format_books_markdown(books)}"
            )
        else:
            reply_text = (
                "No books matched your search criteria. Try searching by a broader "
                "keyword (for example, `Algorithms`, `Silberschatz`, or `Software Engineering`), "
                "or ask to `list all books`."
            )

    elif effective_intent == "book_availability":
        missing = dialogue_manager.get_missing_slot("book_availability", entities)
        if missing:
            reply_text = dialogue_manager.ask_for_missing_info(
                "book_availability", missing
            )
        else:
            identifier = entities.get("book_id") or entities.get("book_query", "")
            matches = get_book_availability(identifier, db_path=db_path)
            if not matches:
                reply_text = (
                    f"I could not find any book matching `{identifier}` in the catalog. "
                    "Please check the title or Book ID (for example, `B001` or `Clean Code`)."
                )
            else:
                first = matches[0]
                dialogue_manager.set_selected_book(first["book_id"], first["title"])
                lines = ["**Stored Book Availability:**", ""]
                for b in matches:
                    active_res = get_reservations_by_book(
                        b["book_id"], active_only=True, db_path=db_path
                    )
                    status_tag = (
                        "Available"
                        if b["available_copies"] > 0
                        else "Currently Unavailable (0 copies left)"
                    )
                    lines.append(
                        f"- **{b['title']}** (`{b['book_id']}`) by {b['author']} — "
                        f"**{b['available_copies']} / {b['total_copies']}** copies available "
                        f"({status_tag}; {len(active_res)} active reservation(s))"
                    )
                reply_text = "\n".join(lines)

    elif effective_intent == "loan_information":
        missing = dialogue_manager.get_missing_slot("loan_information", entities)
        if missing:
            reply_text = dialogue_manager.ask_for_missing_info("loan_information", missing)
        else:
            student_id = entities["student_id"]
            member = get_member(student_id, db_path=db_path)
            if not member:
                reply_text = (
                    f"Student ID `{student_id}` was not found in the sample database. "
                    "Available sample IDs include `STU101` through `STU106`."
                )
            else:
                loans = get_loans_by_student(student_id, active_only=False, db_path=db_path)
                if not loans:
                    reply_text = (
                        f"Member **{member['student_name']}** (`{member['student_id']}`, "
                        f"status: `{member['membership_status']}`) currently has no loan records."
                    )
                else:
                    reply_text = (
                        f"**Loan records for {member['student_name']} (`{member['student_id']}`, "
                        f"status: `{member['membership_status']}`):**\n\n"
                        f"{_format_loans_markdown(loans)}"
                    )

    elif effective_intent == "due_date":
        missing = dialogue_manager.get_missing_slot("due_date", entities)
        if missing:
            reply_text = dialogue_manager.ask_for_missing_info("due_date", missing)
        else:
            student_id = entities["student_id"]
            member = get_member(student_id, db_path=db_path)
            if not member:
                reply_text = (
                    f"Student ID `{student_id}` was not found in the sample database."
                )
            else:
                active_loans = get_loans_by_student(
                    student_id, active_only=True, db_path=db_path
                )
                if not active_loans:
                    reply_text = (
                        f"Member **{member['student_name']}** (`{student_id}`) has no "
                        "active unreturned books right now."
                    )
                else:
                    lines = [
                        f"**Stored Due Dates for {member['student_name']} (`{student_id}`):**",
                        "",
                    ]
                    for loan in active_loans:
                        lines.append(
                            f"- **{loan['book_title']}** (`{loan['book_id']}`, Loan `{loan['loan_id']}`) "
                            f"— Due on **`{loan['due_date']}`** (Renewals used: {loan['renewal_count']})"
                        )
                    reply_text = "\n".join(lines)

    elif effective_intent in REASONING_INTENT_LABELS:
        missing = dialogue_manager.get_missing_slot(effective_intent, entities)
        if missing:
            reply_text = dialogue_manager.ask_for_missing_info(effective_intent, missing)
        else:
            notes, error_msg = _collect_raw_context_notes(entities, db_path=db_path)
            if error_msg:
                reply_text = error_msg
            else:
                # Track selected book if matched during context check
                if entities.get("book_id"):
                    b_rec = get_book_by_id(entities["book_id"], db_path=db_path)
                    if b_rec:
                        dialogue_manager.set_selected_book(
                            b_rec["book_id"], b_rec["title"]
                        )
                elif entities.get("book_query"):
                    b_matches = get_book_availability(
                        entities["book_query"], db_path=db_path
                    )
                    if b_matches:
                        dialogue_manager.set_selected_book(
                            b_matches[0]["book_id"], b_matches[0]["title"]
                        )

                engine_result = run_reasoning_query(
                    effective_intent,
                    entities,
                    db_path=db_path,
                    reference_date=reference_date,
                )
                if engine_result.get("implemented"):
                    dialogue_manager.state.last_reasoning_result = engine_result
                    reply_text = format_reasoning_explanation(
                        engine_result, detailed=True
                    )
                    pending_action = engine_result.get("pending_action")
                    if pending_action:
                        dialogue_manager.state.pending_action = pending_action
                        if pending_action["type"] == "create_reservation":
                            reply_text += (
                                "\n\n---\n**Confirmation required:** Would you like me to save "
                                f"this reservation for **{pending_action['book_title']}** "
                                f"(`{pending_action['book_id']}`) under `{pending_action['student_id']}`? "
                                "Reply **Yes** to confirm or **No** to cancel."
                            )
                        elif pending_action["type"] == "renew_loan":
                            reply_text += (
                                "\n\n---\n**Confirmation required:** Would you like me to renew "
                                f"Loan `{pending_action['loan_id']}` (**{pending_action['book_title']}**, "
                                f"`{pending_action['book_id']}`) for `{pending_action['student_id']}`? "
                                "Reply **Yes** to confirm or **No** to cancel."
                            )
                else:
                    reply_text = format_pending_explanation(
                        REASONING_INTENT_LABELS[effective_intent],
                        raw_context_notes=notes,
                    )

    elif effective_intent == "explanation_request":
        reply_text = format_followup_explanation(
            last_reasoning_result=dialogue_manager.state.last_reasoning_result,
            last_conclusion=dialogue_manager.state.last_conclusion,
        )

    elif effective_intent == "out_of_domain":
        reply_text = (
            "I am **LibraryMate**, an offline library assistance chatbot, so I can only "
            "help with library queries such as book search, availability, loans, due dates, "
            "and rule-based library policy reasoning."
        )

    else:
        reply_text = (
            "I am not sure what you meant. Could you rephrase your library question?\n\n"
            "For example, you can ask:\n"
            "- `Search books on Algorithms`\n"
            "- `Is Clean Code available?`\n"
            "- `Show borrowed books for STU101`"
        )

    resolution_source = dialogue_manager.state.last_resolution_source
    effective_confidence = (
        dialogue_manager.state.last_effective_confidence
        if dialogue_manager.state.last_effective_confidence is not None
        else intent_result.confidence
    )
    context_based = resolution_source != "direct"

    if resolution_source == "context_followup":
        reply_text = (
            f"_Resolved `{effective_intent}` from conversation context using your follow-up input._\n\n"
            f"{reply_text}"
        )

    if effective_intent not in REASONING_INTENT_LABELS and effective_intent != "explanation_request":
        dialogue_manager.state.last_reasoning_result = None
    dialogue_manager.state.last_conclusion = reply_text
    return {
        "reply": reply_text,
        "intent": effective_intent,
        "confidence": effective_confidence,
        "context_based": context_based,
        "resolution_source": resolution_source,
        "entities": entities,
    }


def _apply_custom_css() -> None:
    """Apply clean, academic library-themed styling."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 960px;
        }
        .lm-header {
            background: linear-gradient(135deg, #1b365d 0%, #274c77 100%);
            color: #f8f6f0;
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            border-left: 6px solid #d4a373;
        }
        .lm-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #ffffff;
        }
        .lm-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #e6edf5;
        }
        .lm-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            margin-right: 0.4rem;
            margin-top: 0.45rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize SQLite DB and Streamlit session state cleanly."""
    if "db_initialized" not in st.session_state:
        init_db()
        st.session_state.db_initialized = True

    if "dialogue_manager" not in st.session_state:
        st.session_state.dialogue_manager = DialogueManager()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **LibraryMate**! I am an offline, rule-based library "
                    "assistant built for **BCS515B Phase 2**.\n\n"
                    "Try searching for a book, checking availability, or looking up a sample "
                    "student's loans (e.g. `STU101`, `STU102`)."
                ),
                "meta": "System greeting",
            }
        ]


def _handle_user_prompt(prompt_text: str) -> None:
    """Process a submitted prompt and append both user and assistant messages."""
    dm: DialogueManager = st.session_state.dialogue_manager
    dm.record_turn("user", prompt_text)
    st.session_state.messages.append({"role": "user", "content": prompt_text})

    result = generate_bot_reply(prompt_text, dm)
    dm.record_turn("assistant", result["reply"], intent=result["intent"])
    source = result.get("resolution_source", "direct")
    if source == "context_followup":
        source_note = " | Source: `conversation context (follow-up)`"
    elif source == "context_memory":
        source_note = " | Source: `conversation context (remembered ID/book)`"
    elif source == "confirmation_followup":
        source_note = " | Source: `confirmation follow-up`"
    else:
        source_note = ""
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["reply"],
            "meta": f"Intent: `{result['intent']}` | Confidence: `{result['confidence']:.2f}`{source_note}",
        }
    )


def main() -> None:
    """Run the LibraryMate Streamlit web application."""
    st.set_page_config(
        page_title="LibraryMate – AI Library Assistant",
        page_icon="📚",
        layout="wide",
    )
    _apply_custom_css()
    _init_session_state()

    dm: DialogueManager = st.session_state.dialogue_manager

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.title("📚 LibraryMate")
        st.caption("BCS515B Artificial Intelligence – Phase 2\nRV Institute of Technology and Management")

        st.divider()
        st.subheader("Conversation Context")
        st.write(f"**Student ID:** `{dm.state.student_id or 'Not set'}`")
        book_label = (
            f"{dm.state.selected_book_title} ({dm.state.selected_book_id})"
            if dm.state.selected_book_title and dm.state.selected_book_id
            else (dm.state.selected_book_id or dm.state.selected_book_title or "None")
        )
        st.write(f"**Selected Book:** `{book_label}`")
        st.write(f"**Pending Slot:** `{dm.state.pending_slot or 'None'}`")

        if st.button("Reset Conversation", use_container_width=True, type="secondary"):
            dm.reset()
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Conversation reset. How can I help you with the library today?",
                    "meta": "Conversation reset",
                }
            ]
            st.rerun()

        st.divider()
        st.subheader("Module Status")
        rule_count = len(get_rules())
        st.markdown(
            "- **DB Lookups & Confirmed Transactions:** Active\n"
            "- **Intent Recognition & Dialogue State:** Active\n"
            "- **Inference Engine (`unify`, `forward_chain`, `backward_chain`):** Active\n"
            f"- **Domain Logic Rules (`knowledge_base.py`):** Active ({rule_count} rules)"
        )

        with st.expander("Sample Demo IDs (Fictional Data)"):
            members = get_all_members()
            for m in members:
                st.caption(
                    f"`{m['student_id']}` — {m['student_name']} ({m['membership_status']})"
                )

        with st.expander("Fictional Demo Policies"):
            st.caption("Configurable demonstration settings (not official RVITM policies):")
            for pol in get_library_policies():
                st.caption(f"• `{pol['policy_key']}` = **{pol['policy_value']}**")

    # ---------------- Main Area ----------------
    st.markdown(
        """
        <div class="lm-header">
            <h1>LibraryMate – Rule-Based Library Assistant</h1>
            <p>Offline SQLite, First-Order Logic Inference &amp; Rule-Based Assistant (No External AI APIs)</p>
            <span class="lm-badge">Offline Mode</span>
            <span class="lm-badge">FOL Inference Engine</span>
            <span class="lm-badge">Multi-Turn Context</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Example Questions (Click to Try)", expanded=False):
        cols = st.columns(2)
        for idx, example in enumerate(EXAMPLE_QUESTIONS):
            if cols[idx % 2].button(example, key=f"ex_{idx}", use_container_width=True):
                _handle_user_prompt(example)
                st.rerun()

    # Render chat history
    for msg in st.session_state.messages:
        avatar = "🧑‍🎓" if msg["role"] == "user" else "📚"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    # Chat input
    user_input = st.chat_input("Ask about books, availability, loans, due dates, or policies...")
    if user_input:
        _handle_user_prompt(user_input)
        st.rerun()


if __name__ == "__main__":
    main()
