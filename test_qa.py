"""
test_qa.py

Automated tests for intelligent-system-qa.
Uses Python's built-in unittest module (also compatible with pytest) so no
extra dependencies beyond scikit-learn are needed.

Run with:
  python test_qa.py
  python -m unittest -v
"""

import subprocess
import sys
import unittest
from pathlib import Path

from knowledge_base import KNOWLEDGE_BASE
from qa import (
    FALLBACK_MESSAGE,
    SIMILARITY_THRESHOLD,
    build_qa_model,
    find_best_answer,
    handle_input,
)


class TestIntelligentSystemQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build the TF-IDF model once for all test methods."""
        cls.vectorizer, cls.tfidf_matrix, cls.phrase_records = build_qa_model()

    def test_knowledge_base_structure(self):
        """Knowledge base must have exactly 5 questions, each with 3-5 variants."""
        self.assertEqual(len(KNOWLEDGE_BASE), 5)
        for entry in KNOWLEDGE_BASE:
            self.assertTrue(entry["question"].strip())
            self.assertGreaterEqual(len(entry["variants"]), 3)
            self.assertLessEqual(len(entry["variants"]), 5)
            self.assertTrue(entry["answer"].strip())

    def test_all_five_canonical_questions_match(self):
        """Every canonical question should match itself with high similarity."""
        for entry in KNOWLEDGE_BASE:
            with self.subTest(question=entry["question"]):
                result = find_best_answer(
                    entry["question"],
                    self.vectorizer,
                    self.tfidf_matrix,
                    self.phrase_records,
                )
                self.assertEqual(result["matched_question"], entry["question"])
                self.assertEqual(result["answer"], entry["answer"])
                self.assertGreaterEqual(result["score"], SIMILARITY_THRESHOLD)

    def test_rephrased_questions_for_all_five_topics(self):
        """At least two rephrased queries per topic must map to the right answer."""
        rephrased_cases = [
            # Topic 0: What is an intelligent system?
            (0, "Can you tell me what an intelligent system is?"),
            (0, "How do intelligent systems perceive and reason?"),
            # Topic 1: What is machine learning?
            (1, "How does a machine learn patterns from data?"),
            (1, "Explain what machine learning means"),
            # Topic 2: What is the difference between AI and machine learning?
            (2, "How is AI different from ML?"),
            (2, "Compare artificial intelligence and machine learning"),
            # Topic 3: What is a neural network?
            (3, "How do artificial neural networks work?"),
            (3, "What are layers and neurons in neural nets?"),
            # Topic 4: What are the applications of intelligent systems?
            (4, "What are real-world uses of intelligent systems?"),
            (4, "Give practical applications of intelligent systems"),
        ]

        for kb_index, rephrased_query in rephrased_cases:
            expected = KNOWLEDGE_BASE[kb_index]
            with self.subTest(query=rephrased_query):
                result = find_best_answer(
                    rephrased_query,
                    self.vectorizer,
                    self.tfidf_matrix,
                    self.phrase_records,
                )
                self.assertEqual(result["matched_question"], expected["question"])
                self.assertEqual(result["answer"], expected["answer"])
                self.assertGreaterEqual(result["score"], SIMILARITY_THRESHOLD)

    def test_off_topic_questions_fall_back(self):
        """Unrelated or empty inputs must return the exact fallback message."""
        off_topic_queries = [
            "What is the weather like in London?",
            "How do I bake a chocolate cake?",
            "Define photosynthesis in plants",
            "Explain gravity in physics",
            "Who won the football World Cup?",
            "   ",
        ]

        for query in off_topic_queries:
            with self.subTest(query=query):
                result = find_best_answer(
                    query,
                    self.vectorizer,
                    self.tfidf_matrix,
                    self.phrase_records,
                )
                self.assertIsNone(result["matched_question"])
                self.assertEqual(result["answer"], FALLBACK_MESSAGE)
                self.assertLess(result["score"], SIMILARITY_THRESHOLD)

    def test_help_and_quit_commands(self):
        """'help' lists all 5 predefined questions; 'quit'/'exit' signal termination."""
        should_exit, help_output = handle_input(
            "help", self.vectorizer, self.tfidf_matrix, self.phrase_records
        )
        self.assertFalse(should_exit)
        for entry in KNOWLEDGE_BASE:
            self.assertIn(entry["question"], help_output)

        for cmd in ("quit", "EXIT"):
            should_exit, exit_output = handle_input(
                cmd, self.vectorizer, self.tfidf_matrix, self.phrase_records
            )
            self.assertTrue(should_exit)
            self.assertEqual(exit_output, "Goodbye!")

    def test_cli_one_shot_mode(self):
        """Running `python qa.py "<question>"` prints the matching answer."""
        qa_script = Path(__file__).resolve().parent / "qa.py"
        completed = subprocess.run(
            [sys.executable, str(qa_script), "what is machine learning"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(KNOWLEDGE_BASE[1]["answer"], completed.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
