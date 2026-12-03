"""Search for a low-expected-guesses strategy and save its solution matrix."""

import argparse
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
    """Run the expected-guesses search for one dataset."""
    parser = argparse.ArgumentParser(
        description=(
            "Find a strategy with the lowest expected number of guesses. "
            "The default search has no per-depth guess caps and may take a "
            "long time."
        )
    )
    parser.add_argument(
        "--dataset",
        default="wordle",
        help="built-in dataset name or path to a compatible word list",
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
        "--e-max",
        type=int,
        help=(
            "override the search upper bound; by default it is derived from "
            "the entropy strategy"
        ),
    )
    parser.add_argument(
        "--first-guesses",
        nargs="+",
        metavar="WORD",
        help=(
            "try these valid opening guesses first, in the supplied order; "
            "they count toward any root --max-words limit"
        ),
    )
    parser.add_argument(
        "--evaluate-first-guesses",
        action="store_true",
        help=(
            "evaluate each --first-guesses word without pruning and print its "
            "total and expected guesses; use a larger --e-max for weak words"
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
    if args.e_max is not None and args.e_max <= 0:
        parser.error("--e-max must be positive")
    if args.evaluate_first_guesses and not args.first_guesses:
        parser.error("--evaluate-first-guesses requires --first-guesses")

    print(f"Loading dataset: {args.dataset}", flush=True)
    tester = WordleTester(args.dataset)
    if tester.n_bestwords == 0:
        parser.error("the dataset contains no solution words")

    first_guesses = []
    if args.first_guesses:
        word_indices = {word: index for index, word in enumerate(tester.words)}
        missing = [word for word in args.first_guesses if word not in word_indices]
        if missing:
            parser.error("unknown --first-guesses words: " + ", ".join(missing))
        if len(set(args.first_guesses)) != len(args.first_guesses):
            parser.error("--first-guesses must not contain duplicates")
        first_guesses = [word_indices[word] for word in args.first_guesses]

    print(
        f"Loaded {tester.n_bestwords} solutions and {tester.n_words} valid guesses.",
        flush=True,
    )
    print("Building the feedback table...", flush=True)
    table = solvers.word_table(tester.words, tester.n_bestwords)
    print(
        f"Feedback table ready ({table.shape[0]} guesses x {table.shape[1]} solutions).",
        flush=True,
    )
    if args.e_max is None:
        print("Building an entropy-strategy starting bound...", flush=True)
        entropy_solver = solvers.EntropySolver(
            tester.words,
            tester.n_bestwords,
            table=table,
        )
        entropy_matrix = entropy_solver.get_solution_matrix()
        solution_indices = np.arange(tester.n_bestwords)
        solved_on_turn = entropy_matrix == solution_indices[:, np.newaxis]
        if not np.all(np.any(solved_on_turn, axis=1)):
            parser.error(
                "the entropy strategy did not solve every word within 20 guesses; "
                "cannot derive a search bound"
            )
        entropy_total = int(
            np.sum(np.argmax(solved_on_turn, axis=1) + 1)
        )
        e_max = entropy_total + 1
        print(
            f"Entropy strategy total: {entropy_total}; "
            f"starting E_max: {e_max}",
            flush=True,
        )
    else:
        e_max = args.e_max

    dataset_name = Path(args.dataset).stem
    output_name = f"{dataset_name}-min-expected"

    print(
        f"Starting expected-guesses search (E_max={e_max}, "
        f"print_level={args.print_level})...",
        flush=True,
    )
    total_guesses, _ = solvers.minimize_expected_guesses(
        table,
        max_words=max_words,
        E_max=e_max,
        print_level=args.print_level,
        save_to=output_name,
        words=tester.words,
        first_guesses=first_guesses,
        evaluate_first_guesses=args.evaluate_first_guesses,
    )

    print(f"Dataset: {args.dataset}")
    print(f"Solutions: {tester.n_bestwords}")
    print(f"Total guesses across solutions: {total_guesses}")
    print(f"Average guesses per solution: {total_guesses / tester.n_bestwords:.2f}")
    print(
        "Saved matrix:",
        Path(__file__).resolve().parent / "solvers" / f"{output_name}.sm",
    )
    if args.max_words is not None:
        print("Search used per-depth guess caps; the result may not be globally optimal.")


if __name__ == "__main__":
    main()
