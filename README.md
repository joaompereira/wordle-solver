# Wordle Solver

A Python solver and strategy tester for Wordle and Termo.oo. It supports games
with one or more target words, entropy- and minimax-based strategies, and
precomputed solution matrices.

## Requirements

- Python 3.11 or newer (validated on Python 3.11 and 3.13)
- [uv](https://docs.astral.sh/uv/)

NumPy is required. Numba is an optional speed-up; the solver also runs without
it. Jupyter is available as an optional extra for `tests.ipynb`.

## Install

On Windows, install uv with WinGet if it is not already available:

```powershell
winget install --id=astral-sh.uv -e
```

From the repository root, create or synchronize the project environment from
the committed lockfile:

```powershell
uv sync --locked --all-extras
```

This creates a local `.venv` and installs the optional Numba and notebook
dependencies. For a smaller environment, use `uv sync --locked` to install
only required dependencies, or select extras individually:

```powershell
uv sync --locked --extra numba
uv sync --locked --extra notebook
```

In VS Code, select the interpreter at `.venv\Scripts\python.exe` on Windows
(or `.venv/bin/python` on macOS/Linux).

To update dependency versions after changing `pyproject.toml`, run
`uv lock`, then `uv sync --all-extras`.

## Run

Start the default interactive Termo.oo solver:

```powershell
uv run python main.py
```

For each guess, enter five feedback digits: `0` for gray, `1` for yellow, and
`2` for green.

Use the tester and a strategy directly from Python:

```python
import solvers
from main import WordleTester

tester = WordleTester("wordle")
strategy = solvers.EntropySolver(tester.words, tester.n_bestwords)
first_guess = strategy.start()
print(first_guess)
```

Benchmark a strategy against randomly selected solution words:

```python
tries, average_seconds, setup_seconds = tester.tester(
    algorithm_class=solvers.EntropySolver,
    n_words=1,
    n_test_words=100,
)
```

The built-in strategies are `EntropySolver`, `EntropyRSolver`, and
`MinMaxSolver`. `SolutionMatrixSolver` follows a precomputed plan:

```python
strategy = solvers.SolutionMatrixSolver(
    tester.words,
    tester.n_bestwords,
    "wordle",  # loads solvers/wordle.sm
)
```

The feedback table is the same for every strategy that uses the same word
list and ordering. Build it once and pass it to multiple solvers with `table=`
to avoid recomputing it:

```python
table = solvers.word_table(tester.words, tester.n_bestwords)
entropy_strategy = solvers.EntropySolver(
    tester.words, tester.n_bestwords, table=table
)
minimax_strategy = solvers.MinMaxSolver(
    tester.words, tester.n_bestwords, table=table
)
```

Use the exact same `words` order to build and reuse a table; matching shapes
alone cannot detect a different ordering.

Advanced helpers in `solvers.py` build feedback tables and calculate
expected-tries or solve-count solution matrices. These searches can be
computationally expensive for large word lists.

## Generate optimized strategies

From the repository root, these are the three commands for the default
`wordle` dataset:

```powershell
uv run python minimize_expected_guesses.py --dataset wordle
uv run python maximize_solved_words_within_tries.py --dataset wordle --tries 2
uv run python maximize_solved_words_within_tries.py --dataset wordle --tries 3
```

The first command reports the mean guesses and saves
`solvers/wordle-min-expected.sm`. The other two report the fraction of
possible answers solved within the requested number of guesses and save
`solvers/wordle-max-2-tries.sm` and `solvers/wordle-max-3-tries.sm`.
Probabilities assume all listed solutions are equally likely.

The minimum-expected search updates its matrix file whenever it finds a better
opening, including when progress output is disabled. Thus a completed
improvement is preserved if a long search is interrupted. Each update replaces
the previous file atomically.

The searches are uncapped by default and may take a long time. To limit the
number of guesses considered at each depth, add `--max-words` followed by the
limits, for example `--max-words 100 30 15 6 2 1 1 1 1`. A capped search can
be faster, but may miss the globally best strategy. Use `--dataset termooo`
to run the same commands on the other built-in list.

The minimum-expected-guesses script first builds a fixed entropy-based
strategy, totals its guesses over all solutions, and uses that total plus one
as the initial search bound. This is only a starting bound; the exact search
still tries to find a lower total. You can override it with `--e-max`.

To try specific valid opening words first, in the order supplied:

```powershell
uv run python minimize_expected_guesses.py --dataset wordle --first-guesses crane slate --max-words 100 --print-level 0
```

The script rejects words absent from the dataset. These openings count toward
the root `--max-words` limit; remaining openings are considered afterward.
Normal lower-bound pruning still applies, so a requested opening may be
skipped if it cannot improve the current best result. The final average and
root-level improvements are displayed to two decimal places.

Add `--evaluate-first-guesses` to evaluate every `--first-guesses` word at the
root without pruning against the best result so far, printing each word's total
and expected guesses (for example `Opening crane: total 7500, expected 3.25`).
Deeper levels still prune, but each listed opening gets an unlimited budget, so
its printed total is always exact, even when it exceeds `--e-max`. Only openings
below the current best are saved as the result:

```powershell
uv run python minimize_expected_guesses.py --first-guesses crane slate adieu --evaluate-first-guesses --e-max 20000
```

By default the scripts print the final summary but suppress search progress.
They always announce dataset loading, feedback-table generation, and search
startup. Add `--print-level 0` to show periodic opening-guess progress, or
`--print-level 1` or higher to also show improvements at deeper recursion
levels. For example:

```powershell
uv run python maximize_solved_words_within_tries.py --dataset wordle --tries 3 --print-level 0
```

## How the math works

### Feedback codes and candidate filtering

The solver asks: "If this word were the answer, what colors would this guess
get?" It records each color as a digit: `0` for gray, `1` for yellow, and `2`
for green.

For example, guess `allee` when the answer is `apple`:

```text
guess:    a l l e e
answer:   a p p l e
feedback: 2 1 0 0 2
```

The first `a` is green. The first `l` is yellow because the answer has an `l`,
but in a different position. The second `l` is gray because that `l` has
already been matched. One `e` is green at the end, so the extra `e` is gray.
This is how the solver handles repeated letters: it never awards more copies
of a letter than the answer contains.

The five digits are packed into a number so the program can compare feedback
quickly. You do not need to do this arithmetic by hand. For example,
`21002` becomes `191` in base 3:

```text
2*81 + 1*27 + 0*9 + 0*3 + 2 = 191
```

An all-green response is `22222`, which is code `242`.

`word_table(words, n_solutions)` precomputes these codes for every
combination of a valid guess and a possible answer. For the possible answers
`apple`, `allee`, and `angle`, the row for guess `apple` is:

```text
possible answer | feedback | stored code
----------------+----------+------------
apple            | 22222    | 242
allee            | 20012    | 167
angle            | 20022    | 170
```

Suppose the real answer is `allee`. After guessing `apple`, the player
reports code `167`. The solver keeps only words whose table entry for guess
`apple` is `167`; in this small example, only `allee` remains. In general,
each response removes answers that would have produced different feedback.

### Entropy and minimax strategies

Think of the remaining answers as cards. A guess deals those cards into
feedback buckets. The best guess usually makes small, similar-sized piles:
then whichever feedback comes back, many answers have been ruled out.
A bucket is simply the group of answers that would produce the same feedback.

For example, imagine eight possible answers:

```text
guess A: 2 | 2 | 2 | 2
guess B: 7 | 1
```

Guess A is more helpful on average. No matter which response appears, only
two answers remain. Guess B is risky because most responses leave seven
answers. The program scores this idea with entropy:

```text
entropy = -sum(bucket_fraction * ln(bucket_fraction))
```

Here `bucket_fraction` is the fraction of remaining answers in that bucket.
Entropy is just a score for comparing guesses: a larger score means a more
informative split. You can use the strategy without calculating it yourself.
`EntropySolver` prefers high-entropy guesses and gives a small preference to
guesses that are themselves still possible answers. `EntropyRSolver` uses a
related bucket-based heuristic.

`MinMaxSolver` uses a simpler worst-case rule: find the biggest bucket for
each guess, then prefer the guess whose biggest bucket is smallest. In the
example above, it prefers `2 | 2 | 2 | 2` over `7 | 1`. Entropy focuses on
average information; minimax focuses on the worst response.

### Minimum expected guesses

The function `minimize_expected_guesses` compares strategies by playing each
one against every possible answer and counting the guesses. In the small
example, if the first guess is `apple`:

```text
answer apple: 1 guess  (the first guess solves it)
answer allee: 2 guesses (apple, then allee)
answer angle: 2 guesses (apple, then angle)
                     ----
total:                5 guesses
average:             5 / 3, or about 1.67 guesses per answer
```

The same calculation can be drawn as a game tree:

```text
guess apple
|-- response 242: answer apple  -> done       (1 guess)
|-- response 167: answer allee  -> guess allee (2 guesses total)
`-- response 170: answer angle  -> guess angle (2 guesses total)
```

There is one first guess for each of the three possible answers (3 guesses
total). The two non-green branches each need one more guess, so the total is
`3 + 1 + 1 = 5`. The average is `5 / 3`. `WordleTester.tester(...)` measures
the performance of a chosen strategy on sampled answers;
`minimize_expected_guesses` instead searches for a strategy with a lower
total.

The search repeats this process for different first guesses. If a response
leaves several possible answers, it recursively searches for the best next
guess for that smaller group. In short:

```text
total cost for a first guess =
    one guess per possible answer
    + best follow-up cost for each unsolved feedback bucket
```

For each guess, nonempty unsolved feedback buckets are processed from smallest
to largest, with feedback code breaking ties. Singleton and pair buckets are
solved directly; larger buckets are searched recursively. The search may
stop early when the remaining buckets cannot improve the current best total.

It assumes every remaining answer is equally likely. Therefore the result's
total divided by the number of answers is the average guesses per game.
`E_max` is a starting upper bound the search uses to discard strategies that
cannot improve the result; it is not a limit on the number of turns.

Before entropy ranking a bucket with up to 244 answers, the optimizer checks
candidate words for a particularly strong split. If one candidate guess
produces only singleton feedback buckets, it solves this state in `2 * N - 1`
total guesses (`N` is the number of remaining answers), which is the best
possible. If the split has only singletons plus one pair, its total is `2 * N`,
also optimal unless another allowed candidate gives the all-singleton split.
No other allowed first guess can beat these totals: a guess that is not one
of the remaining answers needs at least two guesses for every answer. This
shortcut can finish buckets without calculating entropy for every legal
guess.

For the remaining guesses, the search also computes a lower bound from each
feedback partition. A bucket of `m` unsolved answers needs at least `2 * m - 1`
additional guesses: at most one answer can be solved on the next guess, and
every other answer needs at least two more. Adding these bounds to the `N`
guesses already made gives a lower bound for each opening. It is exact when
all unsolved buckets have at most two answers. A guess is skipped if its bound
cannot improve the best result, and the search stops when the best result
reaches every remaining guess's bound. These bounds also apply recursively.
Maximum entropy alone does not guarantee minimum expected guesses, even when
its buckets are all singletons or pairs.

In an uncapped search, the optimizer ranks remaining answer words first. It
counts their feedback buckets and filters out guesses whose lower bound cannot
improve the current total before calculating entropy. After searching those
answers, it repeats the process for other legal guesses using the updated
bound. Entropy is still calculated for a whole surviving group at once, so a
bound improvement within that group cannot avoid its earlier entropy work.
With a per-depth cap, all guesses retain the original global entropy ranking
so the cap applies to the same guesses as before.

The expected-guesses search also caches small recursive answer sets within a
single run. It reuses solved subtrees when the same set occurs again at the
same depth, and reuses a failed search only as a lower bound, not as a solution.
The cache holds at most 8,192 states with up to 32 answers each.

Here is the complete three-word example:

```python
import numpy as np
import solvers

words = np.array(["apple", "allee", "angle"])
n_solutions = len(words)
table = solvers.word_table(words, n_solutions)

total_guesses, matrix = solvers.minimize_expected_guesses(
    table,
    max_words=np.array([3, 2, 1]),
    E_max=100,
    print_level=-1,
)
print(total_guesses)                  # 5
print(total_guesses / n_solutions)    # about 1.67 guesses per answer
print(matrix.tolist())                # [[0, -1], [0, 1], [0, 2]]
```

`max_words` is a speed control. Its first number limits how many opening
guesses are tried; the next number limits guesses after the first response,
and so on. Smaller limits make large searches faster but can skip the best
strategy. The small example checks up to three opening guesses, two guesses
at the next level, and one at the following level. Use `print_level=-1` to
silence progress messages.

### Solution matrices

A solution matrix stores the chosen *guess indices* for each possible answer:

- Each row corresponds to one of the first `n_solutions` words in the
  solution list.
- Each column is a turn, starting at turn 1.
- A cell contains a zero-based index into the full `words` array, not a word
  itself.
- `-1` marks an unused cell after that answer has already been solved.

For the example above, index `0` is `apple`, index `1` is `allee`, and index
`2` is `angle`:

```text
answer row | turn 1 | turn 2
-----------+--------+-------
apple (0)  |   0    |   -1
allee (1)  |   0    |    1
angle (2)  |   0    |    2
```

The solver starts with the first guess in the matrix. After each response it
uses the feedback table to identify the remaining answer row, then reads the
next guess index from that row. Think of each row as one line in a playbook:

1. For answer `allee`, start with row 1. Its first entry is `0`, so guess
   `words[0]`, which is `apple`.
2. The response is `167`, leaving `allee` as the answer. Stay on row 1 and
   move to turn 2; its entry is `1`, so guess `words[1]`, or `allee`.
3. That guess is all green, so the game ends.

For answer `apple`, row 0 starts with the same first guess and has `-1` next,
because it is solved immediately. The matrix therefore solves `apple` in one
guess and the other two answers in two guesses each: five guesses total, or
`5 / 3` on average.

To calculate and save a matrix, supply `save_to`; the file is written under
`solvers/` with the `.sm` extension:

```python
total_guesses, matrix = solvers.minimize_expected_guesses(
    table,
    max_words=np.array([3, 2, 1]),
    E_max=100,
    print_level=-1,
    save_to="toy-example",
)

in_memory_solver = solvers.SolutionMatrixSolver(
    words, n_solutions, matrix
)
saved_solver = solvers.SolutionMatrixSolver(
    words, n_solutions, "toy-example"
)
```

For a built-in dataset, `table` can be obtained from an entropy solver:

```python
tester = WordleTester("wordle")
entropy_solver = solvers.EntropySolver(tester.words, tester.n_bestwords)
total_guesses, matrix = solvers.minimize_expected_guesses(
    entropy_solver.table,
    max_words=np.array([100, 30, 15, 6, 2, 1, 1, 1, 1]),
    E_max=10_000,
    print_level=-1,
)
average_guesses = total_guesses / tester.n_bestwords
```

The matrix is tied to the exact solution-word order and guess list used to
build it. Regenerate it if the dataset changes. The function
`maximize_solved_words_within_tries` solves a different optimization
problem: it maximizes the number of answers solved within a fixed number of
guesses and returns `(solved_count, solution_matrix)`. Its
`maximize_solved_words_within_tries_without_matrix` variant avoids storing
the full matrix and returns `(solved_count, first_guess_index)`.

## Word-list format

Built-in lists are stored under `words_datasets/`. Each UTF-8 file contains
five-letter words, one per line. Lines before `-----` are possible solutions;
lines after it are additional valid guesses. The separator is required.
`WordleTester` accepts a built-in dataset name such as `"wordle"` or
`"termooo"`, and can also load a path to a compatible list.

## Main API

- `main.WordleTester`: load word lists, simulate strategy performance, or play
  interactively.
- `main.word_loader`: parse a word-list file and return its words and solution
  count.
- `solvers.word_checker`: return one feedback value per letter (`0`, `1`, or
  `2`); duplicate letters are scored using Wordle's one-use matching rule.
- `solvers.word_table`: precompute feedback codes for every guess/solution
  pair. Codes use base 3, with five digits and `242` representing all green.
- `solvers.count_feedback_buckets`: count candidate targets by feedback code.
- `solvers.EntropySolver`, `solvers.EntropyRSolver`, and
  `solvers.MinMaxSolver`: select guesses from the remaining candidates.
- `solvers.SolutionMatrixSolver`: play from an existing solution matrix.
- `solvers.minimize_expected_guesses` and
  `solvers.maximize_solved_words_within_tries`: search for precomputed
  strategies.
- `exe4.solution`: return the strict inversion count for a sequence.

Public functions and methods have docstrings in their source modules.

## Tests

Run the focused test suite with the project environment:

```powershell
uv run python -m unittest discover -s tests -v
```

The tests cover feedback (including duplicate and accented letters), feedback
table encoding, dataset loading and validation, attempt limits, strategy
updates, inversion counting, and notebook safety.

## Limitations

- `SolutionMatrixSolver` supports one target word per game.
- The interactive feedback format is five digits rather than colored tiles.
- The repository does not currently document the provenance or licensing of
  its bundled word lists.
- Solution matrices are loaded with Python pickle; only load files you trust.
