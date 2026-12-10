"""
Dialogue management module for LibraryMate (Phase 2 - BCS515B AI Project).

Maintains multi-turn conversation state including:
- Currently remembered `student_id`
- Currently selected book (`selected_book_id`, `selected_book_title`)
- Pending intent and missing slot when the assistant asks a follow-up question
- Safe conversation reset
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from intent_recognition import IntentResult

# Intents that normally need a student_id to answer accurately
STUDENT_REQUIRED_INTENTS = {
    "loan_information",
    "due_date",
    "borrowing_eligibility",
    "renewal",
    "fine_calculation",
    "borrowing_restriction",
    "reservation",
}

# Intents that normally refer to a specific book
BOOK_REQUIRED_INTENTS = {
    "book_availability",
    "reservation",
}


@dataclass
class DialogueState:
    """Serializable conversation state stored across turns."""

    student_id: Optional[str] = None
    selected_book_id: Optional[str] = None
    selected_book_title: Optional[str] = None
    pending_intent: Optional[str] = None
    pending_slot: Optional[str] = None
    pending_confidence: Optional[float] = None
    last_intent: Optional[str] = None
    last_confidence: Optional[float] = None
    last_effective_confidence: Optional[float] = None
    last_resolution_source: str = "direct"
    last_conclusion: Optional[str] = None
    last_reasoning_result: Optional[dict[str, Any]] = None
    pending_action: Optional[dict[str, Any]] = None
    turn_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


class DialogueManager:
    """
    Coordinates multi-turn context, slot filling, and follow-up resolution.
    """

    def __init__(self, state: Optional[DialogueState] = None) -> None:
        self.state = state if state is not None else DialogueState()

    def reset(self) -> None:
        """Safely reset all remembered slots, pending questions, and history."""
        self.state = DialogueState()

    def record_turn(self, role: str, message: str, intent: Optional[str] = None) -> None:
        """Append a turn to conversation history."""
        self.state.history.append(
            {
                "role": role,
                "message": message,
                "intent": intent,
            }
        )
        if role == "user":
            self.state.turn_count += 1

    def set_student(self, student_id: str) -> None:
        """Remember the active student ID in dialogue state."""
        cleaned = student_id.strip().upper()
        if cleaned:
            self.state.student_id = cleaned

    def set_selected_book(
        self,
        book_id: Optional[str] = None,
        book_title: Optional[str] = None,
    ) -> None:
        """Remember the currently selected book in dialogue state."""
        if book_id and book_title:
            self.state.selected_book_id = book_id.strip().upper()
            self.state.selected_book_title = book_title.strip()
        elif book_id:
            cleaned_id = book_id.strip().upper()
            if cleaned_id != self.state.selected_book_id:
                self.state.selected_book_title = None
            self.state.selected_book_id = cleaned_id
        elif book_title:
            cleaned_title = book_title.strip()
            if cleaned_title != self.state.selected_book_title:
                self.state.selected_book_id = None
            self.state.selected_book_title = cleaned_title

    def ask_for_missing_info(self, intent: str, slot_name: str) -> str:
        """
        Store the pending intent & missing slot, then return a clear follow-up prompt.
        """
        self.state.pending_intent = intent
        self.state.pending_slot = slot_name
        self.state.pending_confidence = self.state.last_confidence

        if slot_name == "student_id":
            return (
                "Could you please share your **Student ID** "
                "(for example, `STU101` or `STU102`) so I can look up your record?"
            )
        if slot_name == "book":
            return (
                "Which **book title** or **Book ID** (for example, `Clean Code` "
                "or `B001`) are you asking about?"
            )
        return f"Could you please provide the missing `{slot_name}` information?"

    def clear_pending(self) -> None:
        """Clear any pending slot-filling request."""
        self.state.pending_intent = None
        self.state.pending_slot = None
        self.state.pending_confidence = None

    def clear_pending_action(self) -> None:
        """Clear any pending database mutation awaiting user confirmation."""
        self.state.pending_action = None

    def resolve_turn(
        self, user_text: str, intent_result: IntentResult
    ) -> tuple[str, dict[str, str]]:
        """
        Resolve the effective intent and merged entities for the current turn.

        Handles:
        1. Filling a previously requested slot (`pending_slot`) when the user
           replies with the requested value (even if `recognize_intent` classified
           the short reply as `unknown`).
        2. Switching cleanly to a new high-confidence intent if the user changed topic.
        3. Updating remembered `student_id` and selected book context.
        """
        merged_entities = dict(intent_result.entities)
        self.state.last_confidence = intent_result.confidence
        resolution_source = "direct"
        effective_confidence = intent_result.confidence

        # Persist newly mentioned student_id or book_id right away
        if "student_id" in merged_entities:
            self.set_student(merged_entities["student_id"])
        if "book_id" in merged_entities:
            self.set_selected_book(book_id=merged_entities["book_id"])

        effective_intent = intent_result.intent

        # Check if we were waiting on a specific missing value from the previous turn
        if self.state.pending_intent and self.state.pending_slot:
            slot = self.state.pending_slot
            orig_conf = self.state.pending_confidence

            # Allow user to pivot cleanly if they asked a completely new, clear question
            is_clear_new_topic = (
                intent_result.intent not in {"unknown"}
                and intent_result.intent != self.state.pending_intent
                and (
                    intent_result.confidence >= 0.65
                    or intent_result.intent in {"greeting", "out_of_domain"}
                )
            )

            if not is_clear_new_topic:
                if slot == "student_id":
                    provided_id = merged_entities.get("student_id")
                    if not provided_id and len(user_text.strip().split()) <= 2:
                        # Handle plain short IDs if formatted slightly differently
                        candidate = user_text.strip().upper()
                        if any(ch.isdigit() for ch in candidate):
                            provided_id = candidate
                    if provided_id:
                        self.set_student(provided_id)
                        merged_entities["student_id"] = self.state.student_id or provided_id
                        effective_intent = self.state.pending_intent
                        resolution_source = "context_followup"
                        base = orig_conf if orig_conf is not None else 0.65
                        effective_confidence = round(min(0.65, base * 0.85), 2)
                        self.clear_pending()

                elif slot == "book":
                    provided_book = (
                        merged_entities.get("book_id")
                        or merged_entities.get("book_query")
                        or user_text.strip()
                    )
                    if provided_book and intent_result.intent not in {"greeting", "out_of_domain"}:
                        if merged_entities.get("book_id"):
                            self.set_selected_book(book_id=merged_entities["book_id"])
                        else:
                            merged_entities["book_query"] = provided_book
                            self.set_selected_book(book_title=provided_book)
                        effective_intent = self.state.pending_intent
                        resolution_source = "context_followup"
                        base = orig_conf if orig_conf is not None else 0.65
                        effective_confidence = round(min(0.65, base * 0.85), 2)
                        self.clear_pending()
            else:
                self.clear_pending()

        # Fill missing entities from remembered state if not explicitly restated
        if (
            "student_id" not in merged_entities
            and self.state.student_id
            and effective_intent in STUDENT_REQUIRED_INTENTS
        ):
            merged_entities["student_id"] = self.state.student_id
            if resolution_source == "direct":
                resolution_source = "context_memory"

        if (
            "book_id" not in merged_entities
            and "book_query" not in merged_entities
            and effective_intent in BOOK_REQUIRED_INTENTS
        ):
            if self.state.selected_book_id:
                merged_entities["book_id"] = self.state.selected_book_id
                if resolution_source == "direct":
                    resolution_source = "context_memory"
            elif self.state.selected_book_title:
                merged_entities["book_query"] = self.state.selected_book_title
                if resolution_source == "direct":
                    resolution_source = "context_memory"

        self.state.last_intent = effective_intent
        self.state.last_resolution_source = resolution_source
        self.state.last_effective_confidence = effective_confidence
        return effective_intent, merged_entities

    def get_missing_slot(
        self, intent: str, entities: dict[str, str]
    ) -> Optional[str]:
        """Return the name of a required slot that is still missing, or None."""
        if intent in BOOK_REQUIRED_INTENTS:
            if not (entities.get("book_id") or entities.get("book_query")):
                return "book"

        if intent in STUDENT_REQUIRED_INTENTS:
            if not entities.get("student_id"):
                return "student_id"

        return None
