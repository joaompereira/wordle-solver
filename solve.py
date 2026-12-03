"""Play an interactive Wordle game with a chosen solver."""

import argparse
from pathlib import Path

import solvers
from main import WordleTester

BUILTIN_SOLVERS = {
    "entropy": solvers.EntropySolver,
    "entropyr": solvers.EntropyRSolver,
    "minmax": solvers.MinMaxSolver,
}


def _saved_solver_names():
    """Return the names of the saved solution matrices in the solvers folder."""
    folder = Path(__file__).resolve().parent / "solvers"
    return sorted(path.stem for path in folder.glob("*.sm"))


def main():
    """Parse options, build the solver, and run the interactive game."""
    saved = _saved_solver_names()
    parser = argparse.ArgumentParser(
        description="Solve Wordle interactively; enter feedback as five digits "
        "(0 gray, 1 yellow, 2 green)."
    )
    parser.add_argument(
        "--dataset",
        default="wordle",
        help="built-in dataset name or path to a word list (default: wordle)",
    )
    parser.add_argument(
        "--solver",
        default="entropy",
        help=(
            "built-in solver (" + ", ".join(BUILTIN_SOLVERS) + ") or a saved "
            "solver from the solvers folder ("
            + (", ".join(saved) if saved else "none found")
            + "); a path to a .sm file also works (default: entropy)"
        ),
    )
    parser.add_argument(
        "--max-tries",
        type=int,
        default=0,
        help="stop after this many guesses; 0 means no limit (default: 0)",
    )
    args = parser.parse_args()

    if args.max_tries < 0:
        parser.error("--max-tries cannot be negative")

    tester = WordleTester(args.dataset)
    name = args.solver.lower()
    if name in BUILTIN_SOLVERS:
        strategy = BUILTIN_SOLVERS[name](tester.words, tester.n_bestwords)
    else:
        try:
            strategy = solvers.SolutionMatrixSolver(
                tester.words, tester.n_bestwords, args.solver
            )
        except FileNotFoundError:
            parser.error(
                f"unknown solver '{args.solver}'; choose from "
                + ", ".join(list(BUILTIN_SOLVERS) + saved)
            )

    tester.test_algorithm_word_input(
        strategy, n_words=1, maxtries=args.max_tries
    )


if __name__ == "__main__":
    main()
