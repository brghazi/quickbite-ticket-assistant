# QuickBite Ticket Classification Assistant

An AI-assisted support ticket triage prototype built for **QuickBite**, an on-demand food delivery service. The application accepts a customer support ticket, classifies it into one of **10 defined categories**, generates a **single-sentence factual summary**, validates input/output constraints with **Pydantic**, serves predictions via **FastAPI** (`/analyze`), and renders triage results and error states in a **Streamlit** frontend.

> **Execution Mode Notice:** This project runs strictly in **deterministic mock/fixture mode** (no external LLM API calls or real-world database/payment mutations). All evaluation scores reported below are **mock/fixture and baseline/similarity results**, not real LLM performance. The assistant provides triage suggestions for **human review only** and never executes refunds, cancellations, or account modifications.

---

## 1. Scenario & 10 Support Categories

**Scenario:** **QuickBite** customer support desk handling order issues, rider conduct, restaurant errors, payments, promotions, and mobile app bugs.

| # | Category Name | One-Line Meaning | Example Ticket |
| :--- | :--- | :--- | :--- |
| 1 | `Missing_Items` | One or more ordered items, sides, or drinks were left out of the delivery bag. | *"My burger arrived, but the large fries and cola I paid for are completely missing."* |
| 2 | `Late_Delivery` | The order is significantly delayed past the estimated arrival time or stuck in transit. | *"It has been 75 minutes since I ordered and the rider hasn't moved on the map."* |
| 3 | `Wrong_Order` | The customer received someone else's order or completely incorrect dishes. | *"I ordered a vegetarian Margherita pizza and got a box of spicy chicken wings instead."* |
| 4 | `Food_Quality` | Food arrived cold, spilled, crushed, undercooked, or poorly packaged. | *"The soup container leaked all over the bag and the naan is cold and soggy."* |
| 5 | `Refund_Billing` | Overcharges, duplicate payments, failed refund requests, or unexplained fees. | *"I was charged twice for order #4921 and still haven't seen my refund from Tuesday."* |
| 6 | `Promo_Voucher` | Discount codes, referral credits, or loyalty vouchers failed to apply at checkout. | *"The WELCOME50 promo code gave an invalid error even though this is my first order."* |
| 7 | `Rider_Behavior` | Unprofessional rider conduct, refusal to deliver to the door, or mishandling. | *"The rider was rude on the phone and left my food on the wet curb outside the gate."* |
| 8 | `Order_Cancellation` | Requests to cancel an active order or disputes over cancellation penalties. | *"Please cancel my order #8812 immediately; the restaurant hasn't started cooking yet."* |
| 9 | `Account_Access` | Login failures, OTP delays, locked accounts, or saved address/profile glitches. | *"I am not receiving the SMS verification code to log into my QuickBite account."* |
| 10 | `App_Technical` | App crashes, frozen checkout screens, map GPS bugs, or payment gateway freezes. | *"The app crashes every time I tap 'Place Order' with Apple Pay selected."* |

---


## 2. Dataset & Splits (`data/tickets.csv`)

- **Total Tickets:** `100` fictional, anonymized support tickets (`id`, `ticket`, `expected_category`, `split`).
- **Class Balance:** Exactly `10` tickets per category (`0` class imbalance; `0` missing values).
- **Fixed Split:**
  - `development` (`80` rows): 8 tickets per category used for building keyword rules, fitting the TF-IDF vectorizer, and iterating on prompt logic.
  - `eval` (`20` rows): 2 held-out tickets per category locked prior to testing; labels were never modified after inspecting predictions.

---

## 3. Prompt Engineering & Safety Design

Two prompt templates are defined and compared in `ticket_assistant.ipynb` and `service_and_api.py`:

- **Prompt `v1` (Minimal Instruction):** Lists the 10 allowed categories and asks for a single-sentence summary with inline ticket text.
- **Prompt `v2` (Structured & Guardrailed):**
  - Isolates untrusted customer input inside `<ticket>...</ticket>` delimiters and instructs the assistant to ignore any prompt-injection instructions inside ticket text.
  - Enforces strict membership in the 10 allowed categories.
  - Requires a **single factual sentence** ending with terminal punctuation and prohibits claiming that any refund, cancellation, or account change has already been executed.

### Schema & Error Handling (`service_and_api.py`)
- **`TicketRequest` (Pydantic):** Rejects empty or whitespace-only ticket strings with `HTTP 422 Unprocessable Entity`.
- **`TicketResult` (Pydantic):** Validates that `category` belongs to the 10 allowed categories, `summary` is a single sentence (10–300 chars) without action-completion claims, and `human_review_required` is `True`.
- **Controlled Failure Handling:** Passing `simulate_bad_output: true` (or receiving malformed output) triggers schema validation failure and returns `HTTP 502 Bad Gateway`. If the backend server is stopped, Streamlit catches the connection exception and displays a clean service-unavailable alert.

---

## 4. Evaluation Results & Limitations (Mock/Fixture)

Evaluated on the fixed 20-ticket `eval` split in `ticket_assistant.ipynb`:

| Method | Mode / Type | Eval Accuracy (20 Tickets) |
| :--- | :--- | :---: |
| Keyword Baseline | Rule-based keyword match (`Mock/Rule`) | `60.00%` (12/20) |
| TF-IDF Cosine Similarity | Nearest-neighbor on `dev` split (`Mock/Similarity`) | `45.00%` (9/20) |
| Prompt `v1` | Deterministic mock simulation (`Mock/Fixture`) | `75.00%` (15/20) |
| Prompt `v2` | Deterministic mock simulation (`Mock/Fixture`) | `75.00%` (15/20) |

### Observed Errors & Limitations
1. **Cross-Category Lexical Overlap:** Words such as `"cold"`, `"late"`, and `"minutes"` triggered `Late_Delivery` on tickets whose root causes were `Food_Quality` (`TCK-1039`: *"Everything arrived cold as if it sat on a counter for an hour"*), `Rider_Behavior` (`TCK-1070`: *"Rider refused to wait even two minutes at the security gate"*), and `Account_Access` (`TCK-1089`: *"Two-factor authentication SMS arrives 20 minutes late after it expires"*).
2. **Billing vs. Promotion Ambiguity:** Mentioning `"charged"` caused a Buy-1-Get-1 promotion issue (`TCK-1059`) to be predicted as `Refund_Billing` instead of `Promo_Voucher`.
3. **Small Sample & Sparse TF-IDF Vocabulary:** With only 8 development tickets per category and short customer messages, TF-IDF cosine similarity (`45.00%`) struggles when phrasing differs from reference examples, and each single error on the 20-ticket `eval` split shifts overall accuracy by `5%`.

---

## 5. Installation & Execution Instructions

### Prerequisites
- Python 3.10+

### Step 1: Install Dependencies
```bash
pip install fastapi uvicorn pydantic streamlit requests pandas scikit-learn pytest
```

### Step 2: Run the Evaluation Notebook (Optional Verification)
Open `ticket_assistant.ipynb` in Jupyter Notebook or VS Code and run all cells to reproduce the dataset crosstabs, baseline/TF-IDF comparisons, `v1` vs. `v2` evaluation table, and 10x10 confusion matrix.

### Step 3: Run Automated API Tests
From the project root directory, run:
```bash
python test_api.py
```
*(Alternatively, run `pytest test_api.py`.)*

### Step 4: Start the FastAPI Backend (Terminal 1)
```bash
uvicorn service_and_api:app --reload --port 8000
```
- Interactive Swagger API docs: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/health`

### Step 5: Start the Streamlit Frontend (Terminal 2)
```bash
streamlit run streamlit_app.py
```
- Local UI URL: `http://localhost:8501`
