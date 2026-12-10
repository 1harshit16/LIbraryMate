"""
Rule-based intent recognition module for LibraryMate (Phase 2 - BCS515B AI Project).

Uses transparent regular expressions and keyword/phrase scoring (no external
AI models or APIs) to classify user queries into supported library intents and
extract simple entities such as `student_id`, `book_id`, `book_query`, `author`,
and `category`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

SUPPORTED_INTENTS = (
    "greeting",
    "book_search",
    "book_availability",
    "borrowing_eligibility",
    "loan_information",
    "due_date",
    "renewal",
    "fine_calculation",
    "reservation",
    "borrowing_restriction",
    "explanation_request",
    "out_of_domain",
    "unknown",
)

STUDENT_ID_PATTERN = re.compile(
    r"\b(?:STU[-_\s]?\d{2,4}|1RV\d{2}[A-Z]{2}\d{3})\b",
    re.IGNORECASE,
)
BOOK_ID_PATTERN = re.compile(r"\bB\d{3,4}\b", re.IGNORECASE)
QUOTED_TEXT_PATTERN = re.compile(r"""["']([^"']{2,120})["']""")


@dataclass
class IntentResult:
    """Structured output returned by `recognize_intent()`."""

    intent: str
    confidence: float
    matched_patterns: list[str] = field(default_factory=list)
    entities: dict[str, str] = field(default_factory=dict)


# Each rule maps an intent name to regex patterns with weights.
# Higher total score wins; ties are broken by specificity order below.
INTENT_RULES: dict[str, list[tuple[str, float]]] = {
    "greeting": [
        (r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|greetings|namaste)\b", 2.0),
        (r"\b(?:help\s+me|what\s+can\s+you\s+do|who\s+are\s+you)\b", 1.2),
    ],
    "explanation_request": [
        (r"\b(?:why\s+did\s+you|how\s+did\s+you(?:\s+decide)?|explain\s+(?:that|this|your|why|the\s+reason))\b", 2.5),
        (r"\b(?:reason\s+for\s+that|show\s+(?:the\s+)?(?:reasoning|proof)|explain\s+conclusion|justif(?:y|ication)|what\s+rules)\b", 2.4),
        (r"^(?:why(?:\s+not)?|explain)\??$", 2.2),
    ],
    "borrowing_restriction": [
        (r"\b(?:borrow(?:ing)?\s+restriction|restricted|blocked|suspended|expired\s+membership)\b", 2.6),
        (r"\b(?:why\s+can'?t\s+i\s+borrow|cannot\s+borrow|not\s+allowed\s+to\s+borrow|ban(?:ned)?)\b", 2.6),
        (r"\b(?:restriction|hold\s+on\s+account|account\s+status)\b", 1.8),
    ],
    "fine_calculation": [
        (r"\b(?:fine|fines|overdue\s+fee|late\s+fee|penalty|penalties)\b", 2.5),
        (r"\b(?:how\s+much\s+do\s+i\s+owe|calculate\s+(?:my\s+)?fine|overdue\s+charge)\b", 2.6),
    ],
    "renewal": [
        (r"\b(?:renew|renewal|extend\s+(?:loan|due\s+date|book)|extension)\b", 2.5),
        (r"\b(?:can\s+i\s+keep\s+the\s+book\s+longer|renew\s+my\s+book)\b", 2.3),
    ],
    "due_date": [
        (r"\b(?:due\s+dates?|when\s+(?:is|are)\s+.+\s+due|when\s+do\s+i\s+return|return\s+date)\b", 2.5),
        (r"\b(?:last\s+date\s+to\s+return|deadline\s+to\s+return)\b", 2.2),
    ],
    "reservation": [
        (r"\b(?:reserve|reservation|waitlist|book\s+on\s+hold|place\s+a\s+hold)\b", 2.5),
        (r"\b(?:pre-?book|hold\s+this\s+book|queue\s+for\s+book)\b", 2.2),
    ],
    "borrowing_eligibility": [
        (r"\b(?:eligib(?:le|ility)(?:\s+(?:to|for)\s+(?:borrow(?:ing)?|take|check\s+out))?|qualify\s+(?:to|for)\s+borrow(?:ing)?)\b", 2.4),
        (r"(?<!not\s)\b(?:can|may|could)\s+(?:i|we|you|he|she|they|someone|anyone|(?:this|the|a)\s+student|stu[-_\s]?\d{2,4}|1rv\d{2}[a-z]{2}\d{3})\s+(?:borrow|check\s+out|take(?:\s+(?:out|a|an|the|another|more|some))?)\b", 2.4),
        (r"(?<!not\s)\b(?:allowed|permitted|able)\s+to\s+(?:borrow|check\s+out|take(?:\s+(?:a|an|the|another|more|books?))?)\b", 2.4),
        (r"\b(?:borrowing\s+limit|how\s+many\s+books\s+can\s+(?:i|a\s+student|stu[-_\s]?\d{2,4})\s+borrow)\b", 2.3),
    ],
    "loan_information": [
        (r"\b(?:borrowed\s+books|my\s+loans|current\s+loans|active\s+loans|loan\s+history)\b", 2.4),
        (r"\b(?:books\s+(?:have\s+i|i\s+have|issued\s+to)|what\s+books\s+did\s+i\s+borrow|show\s+loans)\b", 2.3),
    ],
    "book_availability": [
        (r"\b(?:availab(?:le|ility)|in\s+stock|copies\s+left|how\s+many\s+copies|any\s+copy)\b", 2.4),
        (r"\b(?:is\s+.+\s+available|check\s+copies|copies\s+of)\b", 2.3),
    ],
    "book_search": [
        (r"\b(?:search|find|look\s+up|list\s+(?:all\s+)?books|show\s+(?:all\s+)?books|catalog|catalogue)\b", 2.0),
        (r"\b(?:books\s+(?:are\s+)?(?:on|about|by|in)|recommend\s+(?:a\s+)?book|author|category|title)\b", 1.8),
    ],
    "out_of_domain": [
        (r"\b(?:weather|forecast|temperature|cricket|football|movie|netflix|recipe|pizza|burger)\b", 2.4),
        (r"\b(?:stock\s+market|bitcoin|crypto|flight|hotel|shopping|shoes|laptop\s+price)\b", 2.4),
        (r"\b(?:joke|song|lyrics|translate|politics|election|horoscope)\b", 2.0),
    ],
}

# Tie-break priority when multiple intents receive identical scores
INTENT_PRIORITY = [
    "explanation_request",
    "borrowing_restriction",
    "fine_calculation",
    "renewal",
    "due_date",
    "reservation",
    "borrowing_eligibility",
    "loan_information",
    "book_availability",
    "book_search",
    "greeting",
    "out_of_domain",
]


def _normalize_student_id(raw_id: str) -> str:
    """Normalize student ID format (e.g. 'stu-101' -> 'STU101')."""
    return re.sub(r"[-_\s]+", "", raw_id.strip().upper())


def extract_entities(text: str) -> dict[str, str]:
    """
    Extract library-relevant entities from raw user text using regex rules.

    Extracted keys may include:
      - `student_id`: e.g. 'STU101'
      - `book_id`: e.g. 'B001'
      - `author`: author name after 'by <name>'
      - `category`: category name after 'category <name>'
      - `book_query`: cleaned book title or topic keywords
    """
    entities: dict[str, str] = {}
    cleaned = text.strip()

    student_match = STUDENT_ID_PATTERN.search(cleaned)
    if student_match:
        entities["student_id"] = _normalize_student_id(student_match.group(0))

    book_id_match = BOOK_ID_PATTERN.search(cleaned)
    if book_id_match:
        entities["book_id"] = book_id_match.group(0).upper()

    quoted = QUOTED_TEXT_PATTERN.search(cleaned)
    if quoted:
        entities["book_query"] = quoted.group(1).strip()
        return entities

    query_candidate = STUDENT_ID_PATTERN.sub(" ", cleaned)
    query_candidate = BOOK_ID_PATTERN.sub(" ", query_candidate)
    query_candidate = re.sub(r"\s+", " ", query_candidate).strip()

    author_match = re.search(
        r"\bbooks?\s+by\s+([A-Za-z][A-Za-z.\s]{1,50}?)(?:\?|$|\bfor\b|\bin\b)",
        cleaned,
        re.IGNORECASE,
    )
    if author_match:
        entities["author"] = author_match.group(1).strip(" .,?!")
        query_candidate = query_candidate.replace(author_match.group(0), " ")

    category_match = re.search(
        r"\b(?:in\s+)?(?:category|subject|topic)\s+(?:is\s+)?([A-Za-z][A-Za-z\s]{1,40}?)(?:\?|$)",
        cleaned,
        re.IGNORECASE,
    )
    if category_match:
        entities["category"] = category_match.group(1).strip(" .,?!")
        query_candidate = query_candidate.replace(category_match.group(0), " ")

    # Remove common question/intent boilerplate to isolate a book query
    strip_patterns = [
        r"^(?:please\s+)?(?:can|could|may|would|should|will|do|does|did|is|are|am)\b(?:\s+(?:i|you|we|they|he|she|this\s+student|the\s+student|a\s+student|student))?",
        r"^(?:i\s+(?:want|would\s+like|need)\s+to\s+)",
        r"^(?:please\s+)?(?:search|find|look\s+up|show|list|get|check|calculate|explain)\b",
        r"\b(?:can\s+i|am\s+i|may\s+i|could\s+i|do\s+i|should\s+i|would\s+i)\b",
        r"\b(?:when\s+(?:is|are)|what\s+(?:is|are)|why\s+(?:is|are)|how\s+much|how\s+many)\b",
        r"\b(?:(?:allowed|permitted|eligible|able)\s+(?:to|for)|qualify\s+(?:to|for)|restricted\s+from)\b",
        r"\b(?:check\s+out|take\s+out|take|borrow(?:ing)?)\b",
        r"\b(?:overdue\s+fines?|late\s+fees?|overdue\s+charges?|fines?|penalt(?:y|ies)|overdue)\b",
        r"\b(?:availability\s+of|available\s+copies\s+of|copies\s+of|availability)\b",
        r"\b(?:is\s+the\s+book|is\s+book|is|are)\b",
        r"\b(?:available|in\s+stock|for\s+borrowing|right\s+now|currently)\b",
        r"\b(?:reserve|reservation|place\s+a\s+hold\s+on|hold|renew|renewal|extend|borrowed|return)\b",
        r"\b(?:the\s+book|books\s+(?:are\s+)?(?:on|about|by|in)|book\s+called|book\s+titled|books?)\b",
        r"\b(?:this\s+student|the\s+student|a\s+student|for\s+student|for\s+id|student\s+id|my\s+id\s+is|student|for|from|on|in)\b",
        r"\b(?:all|any|some|another|more|extra|me|my|i|you|please|titled|called|of|the|a|an|due|why|what)\b",
    ]
    for pattern in strip_patterns:
        query_candidate = re.sub(pattern, " ", query_candidate, flags=re.IGNORECASE)

    query_candidate = re.sub(r"[?!.,:;]+", " ", query_candidate)
    query_candidate = re.sub(r"\s+", " ", query_candidate).strip()

    if query_candidate and len(query_candidate) >= 2:
        # Avoid capturing generic standalone words as a book query
        generic_only = {
            "hello",
            "hi",
            "hey",
            "loans",
            "loan",
            "fine",
            "fines",
            "due",
            "date",
            "dates",
            "renew",
            "renewal",
            "eligible",
            "eligibility",
            "restrict",
            "restricted",
            "restriction",
            "restrictions",
            "availability",
            "available",
            "reserve",
            "reservation",
            "check",
            "status",
            "why",
            "explain",
            "help",
            "borrowed",
            "borrow",
            "borrowing",
            "allowed",
            "permitted",
            "take",
            "another",
            "student",
            "catalog",
            "catalogue",
            "it",
            "this",
            "that",
            "these",
            "those",
        }
        if query_candidate.lower() not in generic_only:
            entities["book_query"] = query_candidate

    return entities


def recognize_intent(user_text: str) -> IntentResult:
    """
    Classify a user message into one of the 13 supported LibraryMate intents.

    Returns an `IntentResult` containing the predicted intent, normalized
    confidence score in [0.0, 1.0], matched regex labels, and extracted entities.
    """
    text = (user_text or "").strip()
    entities = extract_entities(text)

    if not text:
        return IntentResult(intent="unknown", confidence=0.0, entities=entities)

    scores: dict[str, float] = {}
    matches: dict[str, list[str]] = {}

    for intent_name, pattern_list in INTENT_RULES.items():
        total_score = 0.0
        matched_list: list[str] = []
        for pattern, weight in pattern_list:
            if re.search(pattern, text, re.IGNORECASE):
                total_score += weight
                matched_list.append(pattern)
        if total_score > 0:
            scores[intent_name] = total_score
            matches[intent_name] = matched_list

    if not scores:
        return IntentResult(intent="unknown", confidence=0.15, entities=entities)

    best_score = max(scores.values())
    top_candidates = [
        intent_name for intent_name, score in scores.items() if score == best_score
    ]

    chosen_intent = top_candidates[0]
    for preferred in INTENT_PRIORITY:
        if preferred in top_candidates:
            chosen_intent = preferred
            break

    # Map cumulative regex weight into a clean [0.5, 0.98] confidence band
    confidence = min(0.98, 0.50 + (best_score / 5.0) * 0.45)

    return IntentResult(
        intent=chosen_intent,
        confidence=round(confidence, 2),
        matched_patterns=matches.get(chosen_intent, []),
        entities=entities,
    )
