"""
qa.py

Main command-line application for "intelligent-system-qa".
Matches user questions to 5 predefined Intelligent Systems topics using
TF-IDF vectorization and cosine similarity (scikit-learn).

Usage:
  Interactive mode:  python qa.py
  One-shot mode:     python qa.py "what is machine learning"
"""

import math
import sys
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from knowledge_base import KNOWLEDGE_BASE

# Minimum cosine similarity required to accept a match.
# Queries scoring below this threshold receive the fallback message.
SIMILARITY_THRESHOLD = 0.3

# Exact reply returned when a question is out of scope.
FALLBACK_MESSAGE = "Sorry, I can only answer my 5 predefined questions."

# Customize stop words:
# 1. Keep "system" and "same" because scikit-learn's default list removes them,
#    even though they carry important meaning in our questions.
# 2. Ignore generic question-framing words (like "define" or "explain") so that
#    off-topic inputs such as "Define photosynthesis" do not match by accident.
QUESTION_FILLER_WORDS = {
    "define",
    "explain",
    "describe",
    "meaning",
    "mean",
    "work",
    "works",
    "simple",
    "terms",
}
STOP_WORDS = sorted((ENGLISH_STOP_WORDS - {"system", "same"}) | QUESTION_FILLER_WORDS)


def build_qa_model(knowledge_base=KNOWLEDGE_BASE):
    """
    Build the TF-IDF vectorizer and feature matrix from the knowledge base.

    Each canonical question and all of its rephrased variants are added to a
    flat training corpus, with a parallel list mapping every phrase back to
    its canonical question and answer.
    """
    training_phrases = []
    phrase_records = []

    for entry in knowledge_base:
        all_phrases = [entry["question"]] + entry["variants"]
        for phrase in all_phrases:
            training_phrases.append(phrase)
            phrase_records.append(
                {
                    "question": entry["question"],
                    "answer": entry["answer"],
                }
            )

    # Convert all training phrases into normalized TF-IDF vectors using
    # single words and two-word phrases (unigrams + bigrams).
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(training_phrases)

    return vectorizer, tfidf_matrix, phrase_records


def find_best_answer(
    user_query,
    vectorizer,
    tfidf_matrix,
    phrase_records,
    threshold=SIMILARITY_THRESHOLD,
):
    """
    Match the user's query to the closest predefined question using cosine similarity.

    Returns a dictionary containing:
    - "answer": The matched answer string, or FALLBACK_MESSAGE if below threshold.
    - "matched_question": The canonical question matched, or None if below threshold.
    - "score": The highest cosine similarity score (0.0 to 1.0).
    """
    cleaned_query = user_query.strip()
    if not cleaned_query:
        return {
            "answer": FALLBACK_MESSAGE,
            "matched_question": None,
            "score": 0.0,
        }

    # Check how many content words in the query belong to our known vocabulary.
    # TfidfVectorizer ignores unknown words before normalizing the query vector,
    # so scaling by sqrt(known_words / total_words) prevents an unrelated query
    # that shares just one incidental word (e.g. "world") from scoring too high.
    tokenize = vectorizer.build_tokenizer()
    content_words = [
        word for word in tokenize(cleaned_query.lower()) if word not in STOP_WORDS
    ]
    if not content_words:
        return {
            "answer": FALLBACK_MESSAGE,
            "matched_question": None,
            "score": 0.0,
        }

    known_words = [word for word in content_words if word in vectorizer.vocabulary_]
    coverage = math.sqrt(len(known_words) / len(content_words))

    # Transform the user input into the same TF-IDF vector space.
    query_vector = vectorizer.transform([cleaned_query])

    # Compute cosine similarity between the user query and every training phrase.
    scores = cosine_similarity(query_vector, tfidf_matrix)[0] * coverage
    best_index = int(scores.argmax())
    best_score = float(scores[best_index])

    # Fall back when the closest phrase is still below the confidence threshold.
    if best_score < threshold:
        return {
            "answer": FALLBACK_MESSAGE,
            "matched_question": None,
            "score": best_score,
        }

    matched_record = phrase_records[best_index]
    return {
        "answer": matched_record["answer"],
        "matched_question": matched_record["question"],
        "score": best_score,
    }


def format_help_text(knowledge_base=KNOWLEDGE_BASE):
    """Return a numbered list of the 5 predefined questions."""
    lines = ["Available questions I can answer:"]
    for index, entry in enumerate(knowledge_base, start=1):
        lines.append(f"  {index}. {entry['question']}")
    return "\n".join(lines)


def format_response(result):
    """Format a lookup result for terminal output."""
    if result["matched_question"] is None:
        return result["answer"]

    return (
        f"Matched question: {result['matched_question']} "
        f"(similarity: {result['score']:.2f})\n"
        f"Answer: {result['answer']}"
    )


def handle_input(user_text, vectorizer, tfidf_matrix, phrase_records):
    """
    Process a single user input string (either a command or a question).
    Returns (should_exit, output_text).
    """
    command = user_text.strip().lower()

    if command in ("quit", "exit"):
        return True, "Goodbye!"

    if command == "help":
        return False, format_help_text()

    result = find_best_answer(user_text, vectorizer, tfidf_matrix, phrase_records)
    return False, format_response(result)


def run_interactive(vectorizer, tfidf_matrix, phrase_records):
    """Run the interactive terminal question-answering loop."""
    print("=== Intelligent Systems Q&A (intelligent-system-qa) ===")
    print("Ask one of my 5 predefined questions about Intelligent Systems.")
    print("Commands: 'help' to list questions, 'quit' or 'exit' to leave.\n", flush=True)

    while True:
        try:
            print("You: ", end="", flush=True)
            user_text = input()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!", flush=True)
            break

        if not user_text.strip():
            continue

        should_exit, output_text = handle_input(
            user_text, vectorizer, tfidf_matrix, phrase_records
        )
        print(output_text)
        print(flush=True)

        if should_exit:
            break


def main(argv=None):
    """Entry point supporting both one-shot CLI arguments and interactive mode."""
    if argv is None:
        argv = sys.argv[1:]

    vectorizer, tfidf_matrix, phrase_records = build_qa_model()

    # One-shot mode: e.g. python qa.py "what is machine learning"
    if argv:
        query = " ".join(argv)
        _, output_text = handle_input(query, vectorizer, tfidf_matrix, phrase_records)
        print(output_text)
        return

    # Interactive terminal loop when no arguments are passed.
    run_interactive(vectorizer, tfidf_matrix, phrase_records)


if __name__ == "__main__":
    main()
