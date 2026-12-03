"""Behavioral tests for the solver's core scoring and data APIs."""

import io
import json
import os
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import solvers
import minimize_expected_guesses as expected_script
from main import WordleTester, word_loader
from solvers import (
    BucketSolver,
    EntropyRSolver,
    EntropySolver,
    EntropySolver_,
    MinMaxSolver,
    MinMaxSolver_,
    SolutionMatrixSolver,
    _group_identical_candidate_masks,
    calculate_entropy,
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


class FirstCandidateSolver(BucketSolver):
    """Choose the first remaining candidate to exercise matrix recursion."""

    def guess_ind_from_cb(self, cb):
        """Return the index of the first candidate in the first state."""
        return np.flatnonzero(cb[0])[0]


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
    def test_identical_candidate_masks_are_grouped(self):
        """Keep multiplicities when collapsing repeated multi-game states."""
        words = np.array(["apple", "allee", "angle"])
        table = word_table(words, len(words))
        strategy = EntropySolver(words, len(words), table=table)
        candidate_masks = np.array(
            [
                [True, False, False],
                [True, False, False],
                [False, True, True],
            ]
        )

        states, multiplicities = _group_identical_candidate_masks(candidate_masks)

        self.assertEqual(multiplicities, [2, 1])
        np.testing.assert_array_equal(states[0], candidate_masks[0])
        np.testing.assert_array_equal(states[1], candidate_masks[2])

        reference_scores = np.zeros(len(words))
        for mask in candidate_masks:
            candidate_count = np.count_nonzero(mask)
            buckets = count_feedback_buckets(table, mask)
            reference_scores += calculate_entropy(buckets / candidate_count)
            reference_scores[:len(words)][mask] += (
                np.log(candidate_count) / candidate_count
            )

        self.assertEqual(
            strategy.guess_ind_from_cb(candidate_masks),
            reference_scores.argmax(),
        )

        reference_scores = np.zeros(len(words))
        for mask in candidate_masks:
            candidate_count = np.count_nonzero(mask)
            buckets = count_feedback_buckets(table, mask)
            reference_scores += calculate_entropy(buckets / candidate_count)
            reference_scores[:len(words)][mask] += (
                np.log(candidate_count) / candidate_count
            )

        self.assertEqual(
            strategy.guess_ind_from_cb(candidate_masks),
            reference_scores.argmax(),
        )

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

    def test_feedback_table_can_be_reused(self):
        """Avoid rebuilding the same table for multiple strategies."""
        words = np.array(["apple", "allee", "angle"])
        table = word_table(words, len(words))
        matrix = np.array([[0, 0], [0, 1], [0, 2]])

        entropy_strategy = EntropySolver(words, len(words), table=table)
        minimax_strategy = MinMaxSolver(words, len(words), table=table)
        direct_entropy_strategy = EntropySolver_(
            words,
            len(words),
            table=table,
        )
        direct_minimax_strategy = MinMaxSolver_(
            words,
            len(words),
            table=table,
        )
        matrix_strategy = SolutionMatrixSolver(
            words,
            len(words),
            matrix,
            table=table,
        )

        self.assertIs(entropy_strategy.table, table)
        self.assertIs(minimax_strategy.table, table)
        self.assertIs(direct_entropy_strategy.table, table)
        self.assertIs(direct_minimax_strategy.table, table)
        self.assertIs(matrix_strategy.table, table)
        with self.assertRaises(ValueError):
            EntropySolver(words, len(words), table=table[:, :-1])

    def test_solution_matrix_builder_handles_shared_feedback_buckets(self):
        """Recurse through a multi-answer bucket using one mask at a time."""
        words = np.array(["aaaaa", "bbbbb", "ccccc"])
        strategy = FirstCandidateSolver(words, len(words))

        matrix = strategy.get_solution_matrix(max_tries=3)

        self.assertEqual(matrix.tolist(), [[0, 0, -1], [0, 1, 1], [0, 1, 2]])


class OptimizationTests(unittest.TestCase):
    def test_intermediate_improvements_are_saved_before_search_finishes(self):
        """A later interruption leaves the last completed opening on disk."""
        table = np.zeros((13, 11), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        table[11] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
        table[12] = np.arange(11)
        save = solvers._save_expected_solution_matrix
        checkpoints = []

        def interrupt_after_first(path, matrix):
            if checkpoints:
                raise RuntimeError("interrupt search")
            save(path, matrix)
            with open(path, "rb") as saved:
                checkpoints.append(pickle.load(saved))

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "strategy.sm"
            with patch.object(
                solvers, "_save_expected_solution_matrix",
                side_effect=interrupt_after_first,
            ), self.assertRaisesRegex(RuntimeError, "interrupt search"):
                minimize_expected_guesses(
                    table,
                    max_words=np.zeros(10, dtype=np.int64),
                    E_max=100,
                    first_guesses=[11, 0, 12],
                    print_level=-1,
                    save_to=path,
                )

            with path.open("rb") as saved:
                matrix = pickle.load(saved)
            np.testing.assert_array_equal(matrix, checkpoints[0])
            self.assertTrue(np.all(matrix[:, 0] == 11))
            for target in range(11):
                self.assertIn(target, matrix[target])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_no_improvement_preserves_existing_matrix(self):
        """A bound with no solution cannot overwrite a prior checkpoint."""
        words = np.array(["apple", "angle", "allee"])
        table = word_table(words, len(words))
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "strategy.sm"
            path.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "below E_max"):
                minimize_expected_guesses(
                    table, E_max=1, print_level=-1, save_to=path,
                )
            self.assertEqual(path.read_bytes(), b"existing")

    def test_completed_search_saves_improvements_and_final_matrix(self):
        """Checkpoints are complete matrices and progress output still works."""
        table = np.zeros((13, 11), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        table[11] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
        table[12] = np.arange(11)
        words = np.array([f"word{i}" for i in range(13)])
        save = solvers._save_expected_solution_matrix
        checkpoints = []

        def record(path, matrix):
            save(path, matrix)
            with open(path, "rb") as saved:
                checkpoints.append(pickle.load(saved))

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "strategy.sm"
            with patch.object(
                solvers, "_save_expected_solution_matrix", side_effect=record,
            ), redirect_stdout(io.StringIO()) as output:
                total, matrix = minimize_expected_guesses(
                    table,
                    max_words=np.zeros(10, dtype=np.int64),
                    E_max=100,
                    first_guesses=[11, 0, 12],
                    print_level=0,
                    save_to=path,
                    words=words,
                )

            self.assertGreaterEqual(len(checkpoints), 3)
            costs = [
                sum(np.flatnonzero(row == i)[0] + 1
                    for i, row in enumerate(checkpoint))
                for checkpoint in checkpoints
            ]
            self.assertTrue(all(a > b for a, b in zip(costs[:-2], costs[1:-1])))
            self.assertEqual(costs[-1], total)
            self.assertEqual(total, 22)
            np.testing.assert_array_equal(checkpoints[-1], matrix)
            self.assertIn("Best expected guesses: 2.00", output.getvalue())

    def test_failed_atomic_save_preserves_previous_matrix(self):
        """A failed replacement leaves the old file and removes its temporary."""
        matrix = np.array([[0, -1], [0, 1]])
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "strategy.sm"
            path.write_bytes(b"existing")
            with patch.object(solvers.os, "replace", side_effect=OSError("failure")):
                with self.assertRaisesRegex(OSError, "failure"):
                    solvers._save_expected_solution_matrix(path, matrix)
            self.assertEqual(path.read_bytes(), b"existing")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_priority_openings_precede_other_guesses_and_count_toward_cap(self):
        """Prioritize supplied guesses in order, then search other openings."""
        table = np.zeros((13, 11), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        table[11] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
        table[12] = np.arange(11)
        words = np.array([f"word{i}" for i in range(13)])

        for root_cap, expected_total in ((2, 26), (0, 22)):
            with self.subTest(root_cap=root_cap):
                limits = np.zeros(10, dtype=np.int64)
                limits[0] = root_cap
                output = io.StringIO()
                with redirect_stdout(output):
                    total, _ = minimize_expected_guesses(
                        table,
                        max_words=limits,
                        E_max=100,
                        first_guesses=[11, 0],
                        words=words,
                        print_level=0,
                    )

                self.assertEqual(total, expected_total)
                lines = [line for line in output.getvalue().splitlines()
                         if "opening guess" in line]
                self.assertIn("word11", lines[0])
                self.assertIn("word0", lines[1])
                if root_cap == 0:
                    self.assertTrue(any("word12" in line for line in lines[2:]))
                self.assertRegex(output.getvalue(), r"Best expected guesses: \d+\.\d{2}")

    def test_expected_script_validates_and_passes_priority_words(self):
        """Resolve valid CLI words and reject unknown words before table building."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "sample.txt"
            path.write_text("apple\nangle\n-----\nslate\n", encoding="utf8")
            base_args = ["minimize_expected_guesses.py", "--dataset", str(path),
                         "--e-max", "100", "--first-guesses"]
            with patch("sys.argv", base_args + ["slate", "apple"]), \
                 patch.object(expected_script.solvers, "word_table",
                              return_value=np.zeros((3, 2), dtype=np.uint8)), \
                 patch.object(expected_script.solvers, "minimize_expected_guesses",
                              return_value=(5, None)) as search, \
                 redirect_stdout(io.StringIO()) as output:
                expected_script.main()

            self.assertEqual(search.call_args.kwargs["first_guesses"], [2, 0])
            self.assertIn("Average guesses per solution: 2.50", output.getvalue())

            for invalid in (["missing"], ["apple", "apple"]):
                with self.subTest(invalid=invalid), \
                     patch("sys.argv", base_args + invalid), \
                     patch.object(expected_script.solvers, "word_table") as build, \
                     redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                     self.assertRaises(SystemExit):
                    expected_script.main()
                build.assert_not_called()

    def test_renamed_optimization_helpers_return_expected_shapes(self):
        """Exercise the clearer public names and recursive helper references."""
        words = np.array(["apple", "allee", "angle"])
        table = word_table(words, len(words))
        buckets = count_feedback_buckets(table)
        max_words = np.array([3, 2, 1])

        self.assertEqual(buckets.shape, (len(words), 243))
        self.assertEqual(buckets.dtype, np.uint32)
        self.assertTrue(np.all(buckets.sum(axis=1) == len(words)))
        guess_mask = np.array([True, False, True])
        target_mask = np.array([True, False, True])
        expected_buckets = count_feedback_buckets(table[guess_mask][:, target_mask])
        subset_buckets = count_feedback_buckets(table, target_mask, guess_mask)
        np.testing.assert_array_equal(subset_buckets, expected_buckets)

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

        entropy_solver = EntropySolver(words, len(words), table=table)
        entropy_matrix = entropy_solver.get_solution_matrix()
        solution_indices = np.arange(len(words))
        solved_on_turn = entropy_matrix == solution_indices[:, np.newaxis]
        self.assertTrue(np.all(np.any(solved_on_turn, axis=1)))
        entropy_total = int(np.sum(np.argmax(solved_on_turn, axis=1) + 1))

        expected, solution_matrix = minimize_expected_guesses(
            table,
            max_words=max_words,
            E_max=entropy_total + 1,
            print_level=-1,
            words=words,
        )
        self.assertEqual(expected, 5)
        self.assertEqual(solution_matrix.shape[0], len(words))
        self.assertEqual(solution_matrix.tolist(), [[0, -1], [0, 1], [0, 2]])

    def test_candidate_guess_shortcut_handles_one_pair_bucket(self):
        """Finish a three-answer bucket when a candidate guess leaves one pair."""
        words = np.array(["aaaaa", "aaaab", "aaaac"])
        table = word_table(words, len(words))

        total, solution_matrix = minimize_expected_guesses(
            table,
            max_words=np.zeros(10, dtype=np.int64),
            E_max=100,
            print_level=-1,
        )

        self.assertEqual(total, 6)
        self.assertEqual(
            solution_matrix.tolist(),
            [[0, -1, -1], [0, 1, -1], [0, 1, 2]],
        )

    def test_candidate_guess_shortcut_handles_a_larger_one_pair_bucket(self):
        """Use a candidate split with one pair and two singleton outcomes."""
        words = np.array(["abcde", "fghij", "fghik", "aghij"])
        table = word_table(words, len(words))
        allowed_first_guess = np.array([True, False, False, False])

        total, solution_matrix = minimize_expected_guesses(
            table,
            row_subset=allowed_first_guess,
            max_words=np.zeros(10, dtype=np.int64),
            E_max=100,
            print_level=-1,
        )

        self.assertEqual(total, 8)
        self.assertEqual(
            solution_matrix.tolist(),
            [[0, -1, -1], [0, 1, -1], [0, 1, 2], [0, 3, -1]],
        )

    def test_multiple_pairs_stop_when_the_lower_bound_is_reached(self):
        """Stop after a multi-pair split proves optimal among allowed guesses."""
        table = np.zeros((11, 11), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        allowed_guesses = np.zeros(11, dtype=bool)
        allowed_guesses[:2] = True
        output = io.StringIO()

        with redirect_stdout(output):
            total, matrix = minimize_expected_guesses(
                table,
                row_subset=allowed_guesses,
                max_words=np.zeros(10, dtype=np.int64),
                E_max=100,
                print_level=0,
            )

        self.assertEqual(total, 26)
        self.assertTrue(np.all(matrix[:, 0] == 0))
        self.assertEqual(output.getvalue().count("opening guess"), 1)

    def test_maximum_entropy_multiple_pairs_need_not_be_optimal(self):
        """A lower-entropy split with a larger bucket can have a lower cost."""
        words = np.array([
            "aaaaa", "abbbb", "dacde", "facff", "ggadh", "ijake",
            "mnoap", "qbraz", "uvbxa", "uvxba", "acbcd",
        ])
        table = word_table(words, len(words))
        allowed_guesses = np.zeros(11, dtype=bool)
        allowed_guesses[:2] = True
        buckets = count_feedback_buckets(table, row_subset=allowed_guesses)
        entropy = calculate_entropy(buckets / 11)
        self.assertGreater(entropy[0], entropy[1])

        totals = []
        for allowed in (np.arange(11) == 0, np.arange(11) == 1, allowed_guesses):
            total, _ = minimize_expected_guesses(
                table,
                row_subset=allowed,
                max_words=np.zeros(10, dtype=np.int64),
                E_max=100,
                print_level=-1,
            )
            totals.append(total)

        self.assertEqual(totals, [26, 25, 25])

    def test_evaluate_first_guesses_reports_each_opening_without_pruning(self):
        """Priority openings are all reported, even when worse than the best."""
        words = np.array([
            "aaaaa", "abbbb", "dacde", "facff", "ggadh", "ijake",
            "mnoap", "qbraz", "uvbxa", "uvxba", "acbcd",
        ])
        table = word_table(words, len(words))
        allowed_guesses = np.zeros(11, dtype=bool)
        allowed_guesses[:2] = True
        output = io.StringIO()
        with redirect_stdout(output):
            total, _ = minimize_expected_guesses(
                table,
                row_subset=allowed_guesses,
                E_max=26,
                print_level=-1,
                words=words,
                first_guesses=[1, 0],
                evaluate_first_guesses=True,
            )
        self.assertEqual(total, 25)
        self.assertIn("Opening abbbb: total 25, expected 2.27", output.getvalue())
        self.assertIn("Opening aaaaa: total 26, expected 2.36", output.getvalue())

    def test_lower_bound_accounts_for_non_candidate_guesses(self):
        """A non-answer can beat a candidate with multiple pair buckets."""
        table = np.zeros((8, 7), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 3]
        table[7] = [0, 1, 2, 3, 4, 5, 6]
        allowed_guesses = np.zeros(8, dtype=bool)
        allowed_guesses[[0, 7]] = True

        for root_cap in (0, 1):
            with self.subTest(root_cap=root_cap):
                max_words = np.zeros(10, dtype=np.int64)
                max_words[0] = root_cap
                total, matrix = minimize_expected_guesses(
                    table,
                    row_subset=allowed_guesses,
                    max_words=max_words,
                    E_max=100,
                    print_level=-1,
                )

                self.assertEqual(total, 14)
                self.assertTrue(np.all(matrix[:, 0] == 7))

    def test_entropy_skips_guesses_excluded_by_updated_bound(self):
        """Filter candidates before ranking and other guesses after candidates."""
        table = np.zeros((12, 11), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        table[11] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
        allowed_guesses = np.zeros(12, dtype=bool)
        allowed_guesses[[0, 1, 11]] = True
        recursive = solvers._minimize_expected_guesses_recursive
        recursive = getattr(recursive, "py_func", recursive)

        with patch(
            "solvers._order_guesses_by_scaled_entropy",
            wraps=solvers._order_guesses_by_scaled_entropy,
        ) as rank:
            total, matrix = recursive(
                table,
                max_words=np.zeros(10, dtype=np.int64),
                E_max=28,
                row_subset_level=allowed_guesses,
                print_level=-1,
            )

        self.assertEqual(total, 26)
        self.assertTrue(np.all(matrix[:, 0] == 0))
        self.assertEqual(rank.call_count, 1)
        self.assertEqual(rank.call_args.args[0].shape[0], 1)

    def test_cached_bounds_and_solutions_respect_budget_and_prefix(self):
        """A failed bound is not an exact result; cached suffixes keep prefixes."""
        table = np.zeros((12, 11), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        allowed_guesses = np.zeros(12, dtype=bool)
        allowed_guesses[[0, 11]] = True
        candidates = np.ones(11, dtype=bool)
        recursive = solvers._minimize_expected_guesses_recursive
        recursive = getattr(recursive, "py_func", recursive)
        cache = solvers._new_expected_guess_cache()

        def search(bound, prefix, rows=allowed_guesses):
            matrix = np.full((11, 10), -1, dtype=np.int64)
            matrix[:, 0] = prefix
            return recursive(
                table,
                max_words=np.zeros(10, dtype=np.int64),
                E_max=bound,
                row_subset=rows,
                col_subset=candidates,
                level=1,
                solution_matrix=matrix,
                print_level=-1,
                cache=cache,
            )

        with patch(
            "solvers._order_guesses_by_scaled_entropy",
            wraps=solvers._order_guesses_by_scaled_entropy,
        ) as rank:
            failed_total, failed_matrix = search(26, 10)
            total, matrix = search(100, 20)
            reduced_rows = allowed_guesses.copy()
            reduced_rows[11] = False
            cached_total, cached_matrix = search(100, 30, reduced_rows)
            pruned_total, pruned_matrix = search(26, 40)

        self.assertEqual((failed_total, total, cached_total, pruned_total),
                         (26, 26, 26, 26))
        self.assertTrue(np.all(failed_matrix[:, 1:] == -1))
        self.assertTrue(np.all(pruned_matrix[:, 1:] == -1))
        self.assertTrue(np.all(cached_matrix[:, 0] == 30))
        np.testing.assert_array_equal(cached_matrix[:, 1:], matrix[:, 1:])
        self.assertEqual(rank.call_count, 1)

    def test_recursive_matrix_rows_track_only_active_candidates(self):
        """Preserve global answer rows while recursion uses compact row slices."""
        words = np.array(["aaaaa", "aaaab", "aaaac", "aaaad", "bbbbb"])
        table = word_table(words, 4)
        root_guess_only = np.array([False, False, False, False, True])

        total, solution_matrix = minimize_expected_guesses(
            table,
            max_words=np.array([5, 4, 3, 2, 1]),
            E_max=1000,
            row_subset=root_guess_only,
            print_level=-1,
        )

        self.assertEqual(total, 11)
        self.assertEqual(
            solution_matrix.tolist(),
            [
                [4, 0, -1, -1],
                [4, 1, -1, -1],
                [4, 0, 2, -1],
                [4, 0, 2, 3],
            ],
        )

    def test_recursive_buckets_are_visited_smallest_first(self):
        """Visit nonempty unsolved buckets by size, breaking ties by feedback."""
        table = np.zeros((12, 12), dtype=np.uint8)
        np.fill_diagonal(table, 242)
        table[0] = [242, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3]
        allowed_guesses = np.zeros(12, dtype=bool)
        allowed_guesses[0] = True
        recursive = solvers._minimize_expected_guesses_recursive
        parent = getattr(recursive, "py_func", recursive)
        visited = []

        def trace_child(*args, **kwargs):
            if args[5] == 1:
                visited.append(np.flatnonzero(args[4]).tolist())
            return parent(*args, **kwargs)

        with patch("solvers._minimize_expected_guesses_recursive", trace_child):
            total, matrix = parent(
                table,
                max_words=np.zeros(10, dtype=np.int64),
                E_max=100,
                row_subset_level=allowed_guesses,
                print_level=-1,
            )

        self.assertEqual(visited, [[5, 6, 7], [8, 9, 10], [1, 2, 3, 4]])
        self.assertEqual(total, 35)
        self.assertEqual(
            sum(np.flatnonzero(matrix[i] == i)[0] + 1 for i in range(12)),
            total,
        )


if __name__ == "__main__":
    unittest.main()
