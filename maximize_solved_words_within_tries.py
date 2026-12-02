"""Search for the largest fraction of answers solved within a turn limit."""

import argparse
import pickle
from pathlib import Path

import numpy as np

import solvers
from main import WordleTester


def _max_words_from_args(parser, values):
    """Build the per-depth search caps, defaulting to an uncapped search."""
    limits = np.zeros(10, dtype=np.int64)
    if values is None:
        return limits
    if len(values) > limits.size:
        parser.error("--max-words accepts at most 10 depth limits")
    if any(value < 0 for value in values):
        parser.error("--max-words values must be non-negative")
    limits[:len(values)] = values
    return limits


def main():
    """Run the solve-count search for a two- or three-guess limit."""
    parser = argparse.ArgumentParser(
        description=(
            "Maximize the number of solution words solved within the selected "
            "number of guesses. The default search has no per-depth guess caps "
            "and may take a long time."
        )
    )
    parser.add_argument(
        "--dataset",
        default="wordle",
        help="built-in dataset name or path to a compatible word list",
    )
    parser.add_argument(
        "--tries",
        type=int,
        choices=(2, 3),
        required=True,
        help="maximum guesses allowed (2 or 3)",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        nargs="+",
        help=(
            "optional guess limits by search depth; zero means no limit, "
            "and limits can miss the global optimum"
        ),
    )
    parser.add_argument(
        "--print-level",
        type=int,
        default=-1,
        help=(
            "show search progress through this recursion level; "
            "-1 suppresses progress, 0 shows the root level"
        ),
    )
    args = parser.parse_args()

    max_words = _max_words_from_args(parser, args.max_words)
    tester = WordleTester(args.dataset)
    if tester.n_bestwords == 0:
        parser.error("the dataset contains no solution words")

    table = solvers.word_table(tester.words, tester.n_bestwords)
    solved_count, matrix = solvers.maximize_solved_words_within_tries(
        table,
        max_words=max_words,
        tries=args.tries,
        print_level=args.print_level,
    )

    dataset_name = Path(args.dataset).stem
    output_path = (
        Path(__file__).resolve().parent
        / "solvers"
        / f"{dataset_name}-max-{args.tries}-tries.sm"
    )
    with output_path.open("wb") as output_file:
        pickle.dump(matrix, output_file)

    print(f"Dataset: {args.dataset}")
    print(f"Solutions solved within {args.tries} guesses: {solved_count}")
    print(
        f"Probability under uniform answers: "
        f"{solved_count / tester.n_bestwords:.2%}"
    )
    print("Saved matrix:", output_path)
    if args.max_words is not None:
        print("Search used per-depth guess caps; the result may not be globally optimal.")


if __name__ == "__main__":
    main()
