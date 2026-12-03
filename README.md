# 5_qn_sm

A lightweight, terminal-only Python CLI question-answering application built for a university **Intelligent Systems** assignment. It answers **5 predefined questions** about Intelligent Systems using **TF-IDF vectorization and cosine similarity** (`scikit-learn`)—completely offline, with no GUI, no web server, and no external APIs or LLMs.

---

## Installation & Setup by Shell

Choose the commands matching your terminal shell to create a virtual environment, activate it, and install dependencies (`scikit-learn`).

### Windows — Git Bash (`bash`)

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

### Windows — PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note**: If PowerShell blocks script execution, allow local scripts once with:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

### Windows — Command Prompt (`cmd.exe`)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### macOS / Linux (`bash` or `zsh`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Alternative: Using `uv` (Any Shell)

```bash
uv venv .venv
uv pip install -r requirements.txt
```

---

## How to Run

### 1. Activate Your Shell (Each New Terminal Session)

| Shell | Activate Command | Deactivate |
| :--- | :--- | :--- |
| **Git Bash (Windows)** | `source .venv/Scripts/activate` | `deactivate` |
| **PowerShell (Windows)** | `.\.venv\Scripts\Activate.ps1` | `deactivate` |
| **Command Prompt (`cmd`)** | `.venv\Scripts\activate.bat` | `deactivate` |
| **macOS / Linux (`bash`/`zsh`)** | `source .venv/bin/activate` | `deactivate` |

Once activated, the commands below are identical in every shell:

### 2. Interactive Terminal Mode

Run `qa.py` with no arguments to start the interactive loop:

```bash
python qa.py
```

Available interactive commands:
- `help` — Lists the 5 predefined questions the system can answer.
- `quit` or `exit` — Exits the program.

### 3. One-Shot CLI Mode

Pass a question (or `help`) directly as a command-line argument:

```bash
python qa.py "what is machine learning"
python qa.py "AI vs ML"
python qa.py help
```

### 4. Running Without Activating the Virtual Environment

You can also invoke the virtual environment's Python binary directly (or via `uv run`):

- **Git Bash**: `./.venv/Scripts/python qa.py "what is machine learning"`
- **PowerShell**: `.\.venv\Scripts\python.exe qa.py "what is machine learning"`
- **Command Prompt (`cmd`)**: `.venv\Scripts\python.exe qa.py "what is machine learning"`
- **macOS / Linux**: `./.venv/bin/python qa.py "what is machine learning"`
- **With `uv`**: `uv run qa.py "what is machine learning"` *(if `PYTHONHOME` is set globally on Windows, unset it first: `unset PYTHONHOME` in Git Bash, `Remove-Item Env:PYTHONHOME` in PowerShell, or `set PYTHONHOME=` in CMD)*

### 5. Running Tests

Run the test suite using Python's built-in `unittest` runner (or `pytest` if installed):

```bash
python test_qa.py
```

---

## Predefined Questions

1. **What is an intelligent system?**
2. **What is machine learning?**
3. **What is the difference between AI and machine learning?**
4. **What is a neural network?**
5. **What are the applications of intelligent systems?**

---

## How the Matching Works

This project implements **(Similarity-Based Retrieval)** using `TfidfVectorizer` and `cosine_similarity` from `scikit-learn`:

1. **Training Corpus Expansion**:
   Each of the 5 canonical questions in `knowledge_base.py` is paired with **5 rephrased variants** (for example, *"AI vs ML"* and *"Compare artificial intelligence and machine learning"*), creating 30 training phrases in total. Every variant maps back to the same canonical question and answer.
2. **Text Preprocessing & N-Grams**:
   `TfidfVectorizer` lowercases input text, removes English filler/question-starter words (while preserving key domain words like `"system"` and `"same"`), and extracts both **unigrams** (single words) and **bigrams** (two-word phrases such as `"machine learning"` and `"neural network"`).
3. **TF-IDF Vectorization**:
   Each phrase is converted into a normalized numerical vector where distinctive terms receive higher weight (high Inverse Document Frequency) and widely shared terms receive lower weight.
4. **Cosine Similarity, Vocabulary Coverage & Threshold (`0.3`)**:
   When a user enters a question, it is projected into the same TF-IDF vector space and compared against all 30 training phrases using cosine similarity (`0.0` to `1.0`), scaled by `sqrt(known_words / total_content_words)` so unknown words in an unrelated sentence properly reduce similarity:
   - If the highest similarity score is **`>= 0.3`**, the system prints the matched canonical question, its similarity score, and the corresponding answer.
   - If the highest similarity score is **`< 0.3`**, the system replies:
     `"Sorry, I can only answer my 5 predefined questions."`

---

## Limitations

- **Closed-Domain Scope**: The system can only return answers for its 5 predefined topics and cannot generate new explanations or combine answers across multiple questions.
- **Lexical Overlap vs. True Semantic Understanding**: TF-IDF matches shared words and bigrams rather than deep meaning. If a user uses unseen vocabulary not present in `knowledge_base.py` (for example, asking *"What is a multilayer perceptron?"* instead of *"neural network"*), similarity will be `0.0` unless that phrasing is added as a variant.
- **Limited Handling of Negation and Nuance**: Because bag-of-n-grams representations focus on term presence, queries such as *"Why is traditional software NOT machine learning?"* still match *"What is machine learning?"* due to shared keywords.
- **Incidental Keyword Overlap in Off-Topic Queries**: Unknown words are ignored by `TfidfVectorizer` before L2 normalization. As a result, an unrelated question that still uses domain keywords (for example, *"Did neural implants appear in a movie?"* containing `"neural"`) may exceed the `0.3` threshold.
- **Stateless Single-Turn Interaction**: Each input is evaluated independently; follow-up pronouns like *"Where is it used?"* are not resolved against previous turns.


# Author details

| **Name**                       | **Email Address**                             | **Student ID** | **Student Type** |
| ------------------------------ | ------------------------------------------- | -------------- | ---------------- |
| **Ronald Gosso**| ronaldgosso@gmail.com | **25050513176**  | *Student*        |

