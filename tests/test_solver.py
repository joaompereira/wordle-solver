"""Behavioral tests for the solver's core scoring and data APIs."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exe4 import solution
from main import WordleTester, word_loader
from solvers import (
    EntropyRSolver,
    EntropySolver,
    EntropySolver_,
    MinMaxSolver,
    MinMaxSolver_,
    SolutionMatrixSolver,
    count_feedback_buckets,
    maximize_solved_words_within_tries,
    maximize_solved_words_within_tries_without_matrix,
    minimize_expected_guesses,
    remove_accents,
    word_checker,
    word_table,
)


class FixedStrategy:
    """Minimal deterministic strategy fixture for tester behavior."""

    def __init__(self, guesses):
        """Store the ordered guesses and count follow-up requests."""
        self.guesses = iter(guesses)
        self.guess_calls = 0

    def start(self, n_words=1):
        """Return the first configured guess."""
        return next(self.guesses)

    def guess(self, answer):
        """Return the next configured guess after feedback."""
        self.guess_calls += 1
        return next(self.guesses)


class WordScoringTests(unittest.TestCase):
    def test_duplicate_letters_are_scored_only_once(self):
        """Do not award more duplicate letters than the target contains."""
        feedback = word_checker("allee", "apple")

        self.assertEqual(feedback.tolist(), [2, 1, 0, 0, 2])

    def test_accents_are_normalized_before_scoring(self):
        """Normalize supported accented letters before comparing words."""
        feedback = word_checker("águas", "aguas")

        self.assertEqual(feedback.tolist(), [2, 2, 2, 2, 2])
        self.assertEqual(remove_accents(np.array(["águas"]))[0], "aguas")

    def test_word_table_matches_word_checker_feedback(self):
        """Ensure encoded feedback agrees with the public scoring helper."""
        words = np.array(["allee", "apple", "angle"])

        table = word_table(words, len(words))

        for row, guess in enumerate(words):
            for column, target in enumerate(words):
                feedback = word_checker(guess, target)
                expected = sum(int(value) * 3 ** (4 - index)
                               for index, value in enumerate(feedback))
                self.assertEqual(table[row, column], expected)


class DatasetTests(unittest.TestCase):
    def test_builtin_dataset_loads_independently_of_working_directory(self):
        """Resolve bundled word lists relative to the source module."""
        original_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                tester = WordleTester("wordle")
            finally:
                os.chdir(original_directory)

        self.assertGreater(tester.n_bestwords, 0)
        self.assertGreaterEqual(tester.n_words, tester.n_bestwords)
        self.assertEqual(tester.words.dtype.kind, "U")
        self.assertTrue(all(len(word) == 5 for word in tester.words))

    def test_word_loader_reports_missing_separator(self):
        """Reject malformed word lists with a specific error."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.txt"
            path.write_text("apple\n", encoding="utf8")

            with self.assertRaisesRegex(ValueError, "separator"):
                word_loader(path)

    def test_simulation_honors_the_inclusive_attempt_limit(self):
        """Allow the final configured guess without requesting another."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "sample.txt"
            path.write_text("angle\n-----\napple\n", encoding="utf8")
            tester = WordleTester(path)
            strategy = FixedStrategy(("apple", "angle"))

            attempts = tester.test_algorithm_word(
                strategy,
                np.array([0]),
                maxtries=2,
            )

        self.assertEqual(attempts, 2)
        self.assertEqual(strategy.guess_calls, 1)

    def test_interactive_feedback_accepts_five_status_digits(self):
        """Convert valid human feedback digits to numeric feedback values."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "sample.txt"
            path.write_text("angle\n-----\napple\n", encoding="utf8")
            tester = WordleTester(path)
            strategy = FixedStrategy(("apple",))

            with patch("builtins.input", return_value="22222"), redirect_stdout(
                io.StringIO()
            ):
                attempts = tester.test_algorithm_word_input(strategy)

        self.assertEqual(attempts, 1)


class StrategyTests(unittest.TestCase):
    def test_strategies_select_a_followup_guess(self):
        """Exercise candidate filtering and entropy without optional SciPy."""
        words = np.array(["apple", "allee", "angle"])
        strategy_types = (
            EntropySolver,
            EntropySolver_,
            EntropyRSolver,
            MinMaxSolver,
            MinMaxSolver_,
        )

        for strategy_type in strategy_types:
            with self.subTest(strategy=strategy_type.__name__):
                strategy = strategy_type(words, len(words))
                first_guess = strategy.start()
                target_index = (strategy.first_word_ind + 1) % len(words)
                feedback = np.array([word_checker(first_guess, words[target_index])])

                next_guess = strategy.guess(feedback)

                self.assertIn(next_guess, words)

    def test_solution_matrix_strategy_uses_target_row(self):
        """Select the next precomputed guess for the identified target."""
        words = np.array(["apple", "allee", "angle"])
        matrix = np.array([[0, 0], [0, 1], [0, 2]])
        strategy = SolutionMatrixSolver(words, len(words), matrix)

        self.assertEqual(strategy.start(), "apple")
        feedback = np.array([word_checker("apple", "allee")])
        self.assertEqual(strategy.guess(feedback), "allee")


class OptimizationTests(unittest.TestCase):
    def test_renamed_optimization_helpers_return_expected_shapes(self):
        """Exercise the clearer public names and recursive helper references."""
        words = np.array(["apple", "allee", "angle"])
        table = word_table(words, len(words))
        buckets = count_feedback_buckets(table)
        max_words = np.array([3, 2, 1])

        self.assertEqual(buckets.shape, (len(words), 243))
        self.assertEqual(
            maximize_solved_words_within_tries_without_matrix(
                table,
                max_words=max_words,
                tries=2,
                print_level=-1,
            )[0],
            len(words),
        )

        solved, solution_matrix = maximize_solved_words_within_tries(
            table,
            max_words=max_words,
            tries=2,
            print_level=-1,
        )
        self.assertEqual(solved, len(words))
        self.assertEqual(solution_matrix.shape[0], len(words))

        expected, solution_matrix = minimize_expected_guesses(
            table,
            max_words=max_words,
            E_max=100,
            print_level=-1,
        )
        self.assertGreater(expected, 0)
        self.assertEqual(solution_matrix.shape[0], len(words))


class InversionTests(unittest.TestCase):
    def test_inversion_count_includes_strictly_descending_pairs(self):
        """Count each strictly descending pair exactly once."""
        self.assertEqual(solution([3, 1, 2]), 2)

    def test_equal_values_are_not_inversions(self):
        """Treat equal values as ordered rather than as inversions."""
        self.assertEqual(solution([1, 1]), 0)


class NotebookTests(unittest.TestCase):
    def test_notebook_is_valid_json_without_bulk_rename_code(self):
        """Keep the analysis notebook safe to open and run."""
        notebook = json.loads(Path("tests.ipynb").read_text(encoding="utf8"))
        source = "\n".join(
            line
            for cell in notebook["cells"]
            for line in cell.get("source", [])
        )

        self.assertNotIn("os.rename", source)
        self.assertNotIn("os.chdir", source)
        self.assertNotIn("C:/Users/", source)


if __name__ == "__main__":
    unittest.main()
