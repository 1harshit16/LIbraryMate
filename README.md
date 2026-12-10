# LibraryMate – Rule-Based Library Management and Book Assistance Chatbot

Phase 2 of the **Artificial Intelligence (BCS515B)** project at **RV Institute of Technology and Management**.

LibraryMate is an offline, rule-based library management and book assistance chatbot built in Python with Streamlit and SQLite. It uses transparent regular-expression and keyword-based intent recognition, multi-turn dialogue state tracking, and fictional demonstration library data—without any external AI APIs or internet connectivity.

> **Disclaimer:** All books, student IDs (`STU101`–`STU106`), loan records, reservations, and library policy values stored in `data/library.db` are **fictional demonstration settings** and do **not** represent official RVITM library policies or records.

---

## Technologies Used

- **Python 3.12+**
- **Streamlit** (Chat UI and sidebar)
- **SQLite (`sqlite3`)** (Local relational database)
- **Regular Expressions (`re`) & Keyword Rules** (Offline intent recognition and entity extraction)
- **`unittest`** (Built-in Python testing framework)

---

## Project Folder Structure

```text
LibraryMate_AI_Experimental/
├── app.py                     # Streamlit UI, chatbot controller & confirmation flow
├── database.py                # SQLite schema, safe seeding, lookups & atomic transactions
├── intent_recognition.py      # Regex & keyword-based classifier (13 intents) + entity extraction
├── dialogue_manager.py        # Multi-turn state, slot tracking, reasoning history & safe reset
├── knowledge_base.py          # Fact/Rule data structures, DB-to-Fact loader & 29 FOL rules
├── inference_engine.py        # First-order unify(), forward_chain(), backward_chain() & query bridge
├── explanation.py             # Proof-trace, substitution, branch & follow-up explainability
├── requirements.txt           # Python package dependencies
├── README.md                  # Project documentation
├── data/
│   └── library.db             # Local SQLite database (created on initialization)
└── tests/
    ├── __init__.py
    ├── test_database.py
    ├── test_intent_recognition.py
    ├── test_dialogue_manager.py
    └── test_inference_engine.py
```

---

## Installation (Windows PowerShell)

1. Navigate to the `phase2` directory:

   ```powershell
   cd phase2
   ```

2. (Optional) Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

---

## Database Initialization

Initialize the SQLite database (`phase2/data/library.db`) safely and idempotently (running this multiple times will **not** duplicate sample records):

```powershell
python database.py
```

---

## Running the Streamlit Application

From inside `phase2`:

```powershell
streamlit run app.py
```

Or from the repository root:

```powershell
streamlit run phase2/app.py
```

Once installed, the application runs completely offline.

---

## Running Unit Tests

From inside `phase2`:

```powershell
python -m unittest discover -s tests -v
```

---

## Component Status

### Implemented Components
- **`database.py` & `data/library.db`**: Tables for `books`, `members`, `loans`, `reservations`, and configurable `library_policy` settings, with fictional sample data, idempotent `init_db()`, read queries, and confirmation-gated atomic transactions (`create_reservation()`, `renew_loan()`).
- **`intent_recognition.py`**: Classifies all 13 intents (`greeting`, `book_search`, `book_availability`, `borrowing_eligibility`, `loan_information`, `due_date`, `renewal`, `fine_calculation`, `reservation`, `borrowing_restriction`, `explanation_request`, `out_of_domain`, `unknown`) and extracts `student_id`, `book_id`, `author`, `category`, and `book_query`.
- **`dialogue_manager.py`**: Tracks remembered `student_id`, `selected_book_id`/`title`, `last_reasoning_result`, `pending_action`, asks for missing slots, resolves multi-turn follow-up answers, and resets cleanly.
- **`knowledge_base.py`**: Defines `Fact` and `Rule`, loads observable SQLite facts via `load_facts_from_db()`, and provides **29 first-order logic Horn-clause rules** (`R01`–`R29`) covering membership validity, book availability, borrowing limits, overdue loans, fine calculation, borrowing restrictions, borrowing eligibility, renewals, and reservations.
- **`inference_engine.py`**: Implements general-purpose first-order `unify()` (with occurs check, repeated variables, and compound predicates), stratified `forward_chain()`, goal-driven `backward_chain()` / `backward_chain_with_bindings()` (with cycle detection and successful/failed branch tracking), and `run_reasoning_query()` for all 5 reasoning intents.
- **`explanation.py`**: Formats final conclusions, natural-language explanations, rule IDs, supporting facts, variable substitutions, successful/failed proof branches, and follow-up `"Why?"` / `"How did you decide?"` responses.
- **`app.py`**: Offline Streamlit chat UI integrating lookups, rule-based reasoning, explainability, and explicit confirmation prompts before saving reservations or loan renewals.
- **`tests/`**: 27 unit tests covering database operations, intent/entity extraction, dialogue management, unification, forward chaining, backward chaining, cyclic-rule protection, all 5 reasoning intents, explainability, and confirmed DB transactions.
