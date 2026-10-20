"""Dataset loading and interactive strategy testing for Wordle-style games."""

from itertools import count
from pathlib import Path
from time import perf_counter

import numpy as np

import solvers
from solvers import word_checker


def word_loader(string):
    """Load a word-list file and return its words and solution count.

    The separator line ``-----`` divides solution words from valid guesses.
    A ``.txt`` suffix is added when the supplied path has no suffix.
    """
    path = Path(string)
    if not path.suffix:
        path = path.with_suffix(".txt")
    lines = path.read_text(encoding="utf8").splitlines()
    try:
        words_before = lines.index("-----")
    except ValueError as error:
        raise ValueError(f"Word list is missing the '-----' separator: {path}") from error
    words = lines[:words_before] + lines[words_before + 1:]
    return np.array(words), words_before


class WordleTester:
    """Run solver strategies against datasets or interactively with a player."""

    def __init__(self, words_file):
        """Load a named built-in dataset or a path to a word-list file."""
        dataset_path = Path(words_file)
        if not dataset_path.suffix:
            dataset_path = dataset_path.with_suffix(".txt")
        if not dataset_path.is_absolute() and not dataset_path.exists():
            dataset_path = (
                Path(__file__).resolve().parent
                / "words_datasets"
                / dataset_path.name
            )

        self.words, self.n_bestwords = word_loader(dataset_path)
        self.n_words = len(self.words)
        self.rng = np.random.default_rng()

    def tester(
        self,
        algorithm=None,
        algorithm_class=None,
        n_words=1,
        n_test_words=100,
        maxtries=0,
    ):
        """Benchmark a strategy and return tries, average time, and setup time."""
        self._validate_test_options(n_words, n_test_words, maxtries)
        if n_words == 1 and n_test_words > self.n_bestwords:
            raise ValueError("n_test_words cannot exceed the number of solution words")

        test_word_inds = self.rng.choice(
            self.n_bestwords,
            (n_test_words, n_words),
            replace=(n_words != 1),
        )
        timer = perf_counter()
        algorithm = self.__get_algorithm(algorithm, algorithm_class)
        setup_time = perf_counter() - timer
        tries = np.empty(n_test_words, dtype=np.int32)
        timer = perf_counter()
        for test_index in range(n_test_words):
            tries[test_index] = self.test_algorithm_word(
                algorithm,
                test_word_inds[test_index],
                n_words,
                maxtries,
            )
        average_time = (perf_counter() - timer) / n_test_words

        return tries, average_time, setup_time

    def test_algorithm_word(self, algorithm, true_word_inds, n_words=1, maxtries=0):
        """Play one simulated challenge and return the number of guesses used."""
        if n_words < 1 or len(true_word_inds) != n_words:
            raise ValueError("true_word_inds must contain one index per target word")
        if maxtries < 0:
            raise ValueError("maxtries must be zero (unlimited) or a positive integer")

        still = np.full(n_words, True)
        guess = algorithm.start(n_words)
        answer = np.zeros((n_words, 5), dtype=np.int8)
        attempts = count(1) if maxtries == 0 else range(1, maxtries + 1)

        for tries in attempts:
            for index in np.flatnonzero(still):
                answer[index, :] = word_checker(
                    guess,
                    self.words[true_word_inds[index]],
                )
                if np.all(answer[index, :] == 2):
                    still[index] = False

            if not np.any(still) or (maxtries and tries == maxtries):
                break
            guess = algorithm.guess(answer)

        return tries

    def __get_algorithm(self, algorithm, algorithm_class):
        """Return the supplied strategy or construct one from the word list."""
        if algorithm is None:
            if algorithm_class is None:
                raise TypeError("Provide either algorithm or algorithm_class")
            algorithm = algorithm_class(self.words, self.n_bestwords)
        return algorithm

    def test_algorithm_word_input(
        self,
        algorithm=None,
        algorithm_class=None,
        n_words=1,
        maxtries=0,
    ):
        """Play interactively, accepting five feedback digits (0, 1, or 2)."""
        if n_words < 1 or maxtries < 0:
            raise ValueError("n_words must be positive and maxtries cannot be negative")

        algorithm = self.__get_algorithm(algorithm, algorithm_class)
        still = np.full(n_words, True)
        guess = algorithm.start(n_words)
        answer = np.zeros((n_words, 5), dtype=np.int8)
        attempts = count(1) if maxtries == 0 else range(1, maxtries + 1)

        for tries in attempts:
            print(f"Write '{guess}' (feedback digits: gray=0, yellow=1, green=2)")
            for index in np.flatnonzero(still):
                while True:
                    feedback = input(f"Answer {tries}, word {index + 1}: ").strip()
                    if len(feedback) == 5 and all(
                        digit in "012" for digit in feedback
                    ):
                        break
                    print("Enter exactly five digits, each 0, 1, or 2.")
                answer[index] = [int(digit) for digit in feedback]
                if np.all(answer[index] == 2):
                    still[index] = False

            if not np.any(still) or (maxtries and tries == maxtries):
                break
            guess = algorithm.guess(answer)

        return tries

    @staticmethod
    def _validate_test_options(n_words, n_test_words, maxtries):
        """Reject invalid benchmark sizes and attempt limits."""
        if n_words < 1:
            raise ValueError("n_words must be positive")
        if n_test_words < 1:
            raise ValueError("n_test_words must be positive")
        if maxtries < 0:
            raise ValueError("maxtries must be zero (unlimited) or a positive integer")


def main():
    """Run the default interactive Termo.oo strategy."""
    tester = WordleTester("termooo")
    algorithm = solvers.EntropyRSolver(tester.words, tester.n_bestwords)
    tester.test_algorithm_word_input(algorithm, n_words=1)


if __name__ == "__main__":
    main()
