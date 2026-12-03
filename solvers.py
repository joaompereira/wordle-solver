"""Word scoring, guess-selection strategies, and solution-matrix generation."""

import os
import sys
import tempfile

import numpy as np
import pickle
from pathlib import Path
from compiler_options import NUMBA_COMPILER, compiler_decorator, prange, objmode

if NUMBA_COMPILER:
    from numba.extending import overload

def word_checker(test_word, true_word):
    """Return Wordle feedback for a five-letter guess and target."""
    test_word = remove_accents(np.array((test_word,))).view(np.int32)
    true_word = remove_accents(np.array((true_word,))).view(np.int32)
    return _score_encoded_word(test_word, true_word)

@compiler_decorator()
def _score_encoded_word(test_word, true_word):
    """Score letters as absent (0), present (1), or exact (2)."""
    test_checked = test_word == true_word
    test = 2*test_checked

    true_checked = test_checked.copy()

    for i in range(5):
        if not test_checked[i]:
           for j in range(5):
               if not true_checked[j] and test_word[i]==true_word[j]:
                   test[i] = 1
                   true_checked[j] = True

    return test

class KeyDict(dict):
    """Dictionary that leaves unmapped characters unchanged."""

    def __missing__(self, key):
        """Return an unmapped key as its own replacement."""
        return key


def remove_accents(words):
    """Replace supported accented letters in a NumPy array of words."""
    accent_dictionary = KeyDict(
        á='a', â='a', ã='a', ç='c', è='e', é='e',
        ê='e', í='i', ï='i', ó='o', ô='o', õ='o',
        ú='u', û='u', ü='u'
    )
    letters, indices = np.unique(words.view('U1'), return_inverse=True)
    letters_na = np.array([accent_dictionary[k] for k in letters])
    return letters_na[indices].view('U5')

class WordleSolver():
    """Base class for strategies that suggest guesses from feedback."""

    def __init__(self, words, n_bestwords):
        """Store allowed guesses and the number of possible target words."""
        self.n_bestwords = n_bestwords
        self.words = words
        self.n_words = len(self.words)

    def start(self, n_words):
        """Return the first guess for a challenge with ``n_words`` targets."""
        raise NotImplementedError

    def guess(self, answer_2_previous):
        """Return the next guess from a batch of five-letter feedback rows."""
        raise NotImplementedError

def word_table(words, words_before):
    """Build the base-3 feedback table for every guess and target word."""
    encoded_words = remove_accents(words).view(np.int32).reshape(-1, 5)
    return _build_feedback_table(encoded_words, words_before)


def _resolve_feedback_table(words, n_bestwords, table):
    """Reuse a shape-compatible table for the same word ordering or build one."""
    if table is None:
        return word_table(words, n_bestwords)
    if not isinstance(table, np.ndarray):
        raise TypeError("table must be a NumPy array")
    if table.shape != (len(words), n_bestwords):
        raise ValueError(
            "table shape must match the guess list and number of solutions"
        )
    return table


def _group_identical_candidate_masks(candidate_masks):
    """Return unique candidate masks and their multiplicities."""
    if candidate_masks.shape[0] <= 1:
        return candidate_masks, [1] * candidate_masks.shape[0]

    states = []
    multiplicities = []
    state_indices = {}
    for mask in candidate_masks:
        key = mask.tobytes()
        state_index = state_indices.get(key)
        if state_index is None:
            state_indices[key] = len(states)
            states.append(mask)
            multiplicities.append(1)
        else:
            multiplicities[state_index] += 1

    return states, multiplicities


@compiler_decorator()
def _group_feedback_positions(feedback_values):
    """Group local candidate positions by feedback code in one pass."""
    bucket_counts = np.bincount(feedback_values, minlength=243)
    bucket_offsets = np.empty(244, dtype=np.int64)
    bucket_offsets[0] = 0
    for bucket in range(243):
        bucket_offsets[bucket + 1] = bucket_offsets[bucket] + bucket_counts[bucket]

    grouped_positions = np.empty(feedback_values.shape[0], dtype=np.int64)
    next_position = bucket_offsets[:-1].copy()
    for position in range(feedback_values.shape[0]):
        bucket = feedback_values[position]
        grouped_positions[next_position[bucket]] = position
        next_position[bucket] += 1

    return bucket_counts, bucket_offsets, grouped_positions


@compiler_decorator()
def _solve_candidate_bucket_in_two_guesses(
    table,
    candidate_indices,
    guess_indices,
    guess_buckets,
    solution_matrix,
    level,
):
    """Solve a small bucket optimally when a candidate guess gives a sharp split."""
    candidate_count = candidate_indices.shape[0]
    if candidate_count > 244:
        return -1, solution_matrix, False

    best_pair_guess = -1
    best_pair_pattern = -1
    selected_guess = -1
    selected_pair_pattern = -1

    for guess_index in candidate_indices:
        guess_row = np.searchsorted(guess_indices, guess_index)
        if (
            guess_row >= guess_indices.shape[0]
            or guess_indices[guess_row] != guess_index
        ):
            continue

        bucket_counts = guess_buckets[guess_row]
        if bucket_counts[242] != 1:
            continue

        pair_pattern = -1
        valid_split = True
        for pattern in range(243):
            count = bucket_counts[pattern]
            if count > 2:
                valid_split = False
                break
            if count == 2:
                if pair_pattern != -1:
                    valid_split = False
                    break
                pair_pattern = pattern

        if not valid_split:
            continue

        if pair_pattern == -1:
            selected_guess = guess_index
            break
        if best_pair_guess == -1:
            best_pair_guess = guess_index
            best_pair_pattern = pair_pattern

    if selected_guess == -1:
        selected_guess = best_pair_guess
        selected_pair_pattern = best_pair_pattern
    if selected_guess == -1:
        return -1, solution_matrix, False

    if (
        selected_pair_pattern != -1
        and level + 2 >= solution_matrix.shape[1]
    ):
        return -1, solution_matrix, False
    if (
        selected_pair_pattern == -1
        and candidate_count > 1
        and level + 1 >= solution_matrix.shape[1]
    ):
        return -1, solution_matrix, False

    completed_matrix = solution_matrix.copy()
    for candidate_position in range(candidate_count):
        for column in range(level, completed_matrix.shape[1]):
            completed_matrix[candidate_position, column] = -1
        completed_matrix[candidate_position, level] = selected_guess

    feedback_values = table[selected_guess, candidate_indices]
    _, bucket_offsets, grouped_positions = _group_feedback_positions(feedback_values)
    for pattern in range(243):
        start = bucket_offsets[pattern]
        stop = bucket_offsets[pattern + 1]
        if start == stop or pattern == 242:
            continue

        if stop - start == 1:
            candidate_position = grouped_positions[start]
            target_index = candidate_indices[candidate_position]
            completed_matrix[candidate_position, level + 1] = target_index
        else:
            first_position = grouped_positions[start]
            second_position = grouped_positions[start + 1]
            first_target = candidate_indices[first_position]
            second_target = candidate_indices[second_position]
            completed_matrix[first_position, level + 1] = first_target
            completed_matrix[second_position, level + 1] = first_target
            completed_matrix[second_position, level + 2] = second_target

    if selected_pair_pattern == -1:
        return 2 * candidate_count - 1, completed_matrix, True
    return 2 * candidate_count, completed_matrix, True


@compiler_decorator(parallel=True)
def _build_feedback_table(lines, words_before):
    """Encode feedback for pre-normalized words represented as letter codes."""
    nw = lines.shape[0]
    table = np.zeros((nw, words_before), dtype=np.ubyte)

    for i in prange(nw):
        for j in range(words_before):
            v = _score_encoded_word(lines[i], lines[j])
            s = v[0]
            for k in range(1, 5):
                s = 3 * s + v[k]
            table[i, j] = s

    return table

@compiler_decorator(parallel=True)
def count_feedback_buckets(table, subset=None, row_subset=None):
    """Count feedback buckets, optionally filtering target columns and guess rows."""
    nw, _ = table.shape
    if row_subset is None:
        row_indices = np.arange(nw)
    else:
        row_indices = np.nonzero(row_subset)[0]
    bucket_counts = np.empty((row_indices.shape[0], 243), dtype=np.uint32)

    if subset is None:
        for output_row in prange(row_indices.shape[0]):
            guess_index = row_indices[output_row]
            bucket_counts[output_row, :] = np.bincount(
                table[guess_index, :],
                minlength=243,
            )
    else:
        for output_row in prange(row_indices.shape[0]):
            guess_index = row_indices[output_row]
            bucket_counts[output_row, :] = np.bincount(
                table[guess_index, subset],
                minlength=243,
            )

    return bucket_counts

@compiler_decorator(parallel=True)
def calculate_entropy(word_buckets_scaled):
    """Compute Shannon entropy for each row of normalized bucket counts."""
    nw = word_buckets_scaled.shape[0]
    word_entropy = np.empty(nw)

    for i in prange(nw):
        v = word_buckets_scaled[i, :]
        entropy = 0.0
        for j in range(v.shape[0]):
            count = v[j]
            if count > 0:
                entropy -= count * np.log(count)
        word_entropy[i] = entropy

    return word_entropy

@compiler_decorator(parallel=True)
def max_per_row(M):
    """Return the maximum value from each row of ``M``."""
    a = M.shape[0]
    res = np.zeros(a, dtype=M.dtype)
    for i in prange(a):
        res[i] = M[i].max()

    return res

class BucketSolver(WordleSolver):
    """Base strategy that filters candidate words using feedback buckets."""

    def __init__(self, words, n_bestwords, table=None):
        """Precompute or reuse feedback and select the opening guess."""
        super().__init__(words, n_bestwords)
        self.table = _resolve_feedback_table(words, n_bestwords, table)
        self.first_word_ind = self.guess_ind_from_cb(np.full((1, self.n_bestwords), True))
        self.first_word = self.words[self.first_word_ind]

    def guess_ind_from_cb(self, cb):
        """Select a guess index for each row of remaining candidates."""
        raise NotImplementedError

    def start(self, n_words=1):
        """Reset candidate state and return the precomputed opening guess."""
        self.cb = np.full((n_words, self.n_bestwords), True)
        self.still = np.full((n_words,), True)
        self.last_guess_ind = self.first_word_ind
        return self.first_word

    def guess(self, answer_2_previous):
        """Filter candidates from feedback and select the next guess."""
        answer_short = np.matmul(answer_2_previous, 3**np.arange(5)[::-1])
        self.still[answer_short == 242] = False

        for j in np.nonzero(self.still)[0]:
            self.cb[j][self.cb[j]] = (self.table[self.last_guess_ind, self.cb[j]] == answer_short[j])

        scb = np.count_nonzero(self.cb, axis=1)
        found_word = (scb==1) & self.still
        if np.any(found_word):
            j = np.nonzero(found_word)[0][0]
            guess_ind = np.nonzero(self.cb[j])[0][0]
        else:
            guess_ind = self.guess_ind_from_cb(self.cb[self.still])

        self.last_guess_ind = guess_ind
        return self.words[guess_ind]

    def get_solution_matrix(self, cb=None, max_tries = 20):
        """Build a recursive guess matrix for the supplied candidate subset."""
        if cb is None:
            i = self.first_word_ind
            candidate_indices = np.arange(self.n_bestwords)
        else:
            i = self.guess_ind_from_cb(cb.reshape(1, -1))
            candidate_indices = np.nonzero(cb)[0]

        solution_matrix = np.full((candidate_indices.shape[0], max_tries), -1)
        if max_tries >= 1:
            solution_matrix[:, 0] = i
        if max_tries <= 1:
            return solution_matrix

        feedback_values = self.table[i, candidate_indices]
        bucket_counts, bucket_offsets, grouped_positions = (
            _group_feedback_positions(feedback_values)
        )
        for pattern in range(243):
            start = bucket_offsets[pattern]
            stop = bucket_offsets[pattern + 1]
            if start == stop:
                continue
            if bucket_counts[pattern] == 1:
                row = grouped_positions[start]
                solution_matrix[row, 1] = candidate_indices[row]
            else:
                bucket_positions = grouped_positions[start:stop]
                child_candidates = candidate_indices[bucket_positions]
                child_subset = np.zeros(self.n_bestwords, dtype=np.bool_)
                child_subset[child_candidates] = True
                solution_matrix[bucket_positions, 1:] = self.get_solution_matrix(
                    child_subset,
                    max_tries - 1,
                )

        return solution_matrix


class EntropySolver_(WordleSolver):
    """Entropy strategy with direct candidate-state management."""

    def __init__(self, words, n_bestwords, table=None):
        """Precompute or reuse feedback and choose the first guess."""
        super().__init__(words, n_bestwords)
        self.table = _resolve_feedback_table(words, n_bestwords, table)
        buckets = count_feedback_buckets(self.table)
        self.first_word_ind = calculate_entropy(buckets / self.n_bestwords).argmax()
        self.first_word = self.words[self.first_word_ind]

    def start(self, n_words=1):
        """Reset candidate state and return the maximum-entropy first guess."""
        self.cb = np.full((n_words, self.n_bestwords), True)
        self.still = np.full((n_words,), True)
        self.last_guess_ind = self.first_word_ind
        return self.first_word

    def guess(self, answer_2_previous):
        """Filter candidates and maximize expected information gain."""
        answer_short = np.matmul(answer_2_previous, 3**np.arange(5)[::-1])
        self.still[answer_short == 242] = False

        for j in np.nonzero(self.still)[0]:
            self.cb[j][self.cb[j]] = (self.table[self.last_guess_ind, self.cb[j]] == answer_short[j])

        scb = np.count_nonzero(self.cb, axis=1)
        found_word = (scb==1) & self.still
        if np.any(found_word):
            j = np.nonzero(found_word)[0][0]
            guess_ind = np.nonzero(self.cb[j])[0][0]
        else:
            entropy = np.zeros((self.n_words))
            candidate_masks, multiplicities = _group_identical_candidate_masks(
                self.cb[self.still]
            )
            for candidate_mask, multiplicity in zip(
                candidate_masks,
                multiplicities,
            ):
                candidate_count = np.count_nonzero(candidate_mask)
                buckets = count_feedback_buckets(self.table, candidate_mask)
                entropy += multiplicity * calculate_entropy(
                    buckets / candidate_count
                )
                entropy[:self.n_bestwords][candidate_mask] += (
                    multiplicity * np.log(candidate_count) / candidate_count
                )

            guess_ind = entropy.argmax()

        self.last_guess_ind = guess_ind
        return self.words[guess_ind]


class EntropySolver(BucketSolver):
    """Choose guesses that maximize the expected entropy reduction."""

    def guess_ind_from_cb(self, cb):
        """Rank guesses by summed entropy over the candidate subsets."""
        entropy = np.zeros(self.n_words)
        candidate_masks, multiplicities = _group_identical_candidate_masks(cb)
        for candidate_mask, multiplicity in zip(
            candidate_masks,
            multiplicities,
        ):
            candidate_count = np.count_nonzero(candidate_mask)
            buckets = count_feedback_buckets(self.table, candidate_mask)
            entropy += multiplicity * calculate_entropy(
                buckets / candidate_count
            )
            entropy[:self.n_bestwords][candidate_mask] += (
                multiplicity * np.log(candidate_count) / candidate_count
            )

        return entropy.argmax()

class EntropyRSolver(BucketSolver):
    """Entropy-based strategy with a reward for solving and splitting."""

    def guess_ind_from_cb(self, cb):
        """Rank guesses using entropy, solved buckets, and bucket count."""
        entropy = np.zeros(self.n_words)
        candidate_masks, multiplicities = _group_identical_candidate_masks(cb)
        for candidate_mask, multiplicity in zip(
            candidate_masks,
            multiplicities,
        ):
            buckets = count_feedback_buckets(self.table, candidate_mask)
            entropy += multiplicity * (
                calculate_entropy(buckets) / np.log(200)
                + buckets[:, 242]
                + np.count_nonzero(buckets, axis=1)
            )

        return entropy.argmax()

class MinMaxSolver_(WordleSolver):
    """Minimize the largest feedback bucket using direct state management."""

    def __init__(self, words, n_bestwords, table=None):
        """Precompute or reuse feedback and choose the minimax opening guess."""
        super().__init__(words, n_bestwords)
        self.table = _resolve_feedback_table(words, n_bestwords, table)
        buckets = count_feedback_buckets(self.table)
        self.first_word_ind = np.max(buckets, axis=1).argmin()
        self.first_word = self.words[self.first_word_ind]

    def start(self, n_words=1):
        """Reset candidate state and return the minimax opening guess."""
        self.cb = np.full((n_words, self.n_bestwords), True)
        self.still = np.full((n_words,), True)
        self.last_guess_ind = self.first_word_ind
        return self.first_word

    def guess(self, answer_2_previous):
        """Filter candidates and choose a guess with small worst-case buckets."""
        answer_short = np.matmul(answer_2_previous, 3**np.arange(5)[::-1])
        self.still[answer_short == 242] = False

        for j in np.nonzero(self.still)[0]:
            self.cb[j][self.cb[j]] = (self.table[self.last_guess_ind, self.cb[j]] == answer_short[j])

        scb = np.count_nonzero(self.cb, axis=1)
        found_word = (scb==1) & self.still
        if np.any(found_word):
            j = np.nonzero(found_word)[0][0]
            guess_ind = np.nonzero(self.cb[j])[0][0]
        else:
            log_bag = np.zeros((self.n_words))
            candidate_masks, multiplicities = _group_identical_candidate_masks(
                self.cb[self.still]
            )
            for candidate_mask, multiplicity in zip(
                candidate_masks,
                multiplicities,
            ):
                candidate_count = np.count_nonzero(candidate_mask)
                buckets = count_feedback_buckets(self.table, candidate_mask)
                log_bag += multiplicity * -np.log(np.max(buckets, axis=1))
                log_bag[:self.n_bestwords][candidate_mask] += (
                    multiplicity * np.log(candidate_count) / candidate_count
                )

            guess_ind = log_bag.argmax()

        self.last_guess_ind = guess_ind
        return self.words[guess_ind]

class MinMaxSolver(BucketSolver):
    """Choose guesses that minimize the size of the largest feedback bucket."""

    def guess_ind_from_cb(self, cb):
        """Rank guesses by the largest bucket across candidate subsets."""
        log_bag = np.zeros(self.n_words)
        candidate_masks, multiplicities = _group_identical_candidate_masks(cb)
        for candidate_mask, multiplicity in zip(
            candidate_masks,
            multiplicities,
        ):
            candidate_count = np.count_nonzero(candidate_mask)
            buckets = count_feedback_buckets(self.table, candidate_mask)
            log_bag += multiplicity * -np.log(np.max(buckets, axis=1))
            log_bag[:self.n_bestwords][candidate_mask] += (
                multiplicity * np.log(candidate_count) / candidate_count
            )

        return log_bag.argmax()


class SolutionMatrixSolver(WordleSolver):
    """Follow a precomputed per-target sequence of guess indices."""

    def __init__(self, words, n_bestwords, solution_matrix=None, table=None):
        """Load a plan and precompute or reuse its feedback table."""
        super().__init__(words, n_bestwords)
        self.table = _resolve_feedback_table(words, n_bestwords, table)
        if isinstance(solution_matrix, np.ndarray):
            self.solution_matrix = solution_matrix
        elif isinstance(solution_matrix, (str, Path)):
            matrix_path = Path(solution_matrix)
            if not matrix_path.suffix:
                matrix_path = Path(__file__).resolve().parent / "solvers" / f"{matrix_path}.sm"
            elif not matrix_path.is_absolute():
                matrix_path = Path(__file__).resolve().parent / matrix_path
            with matrix_path.open("rb") as f:
                self.solution_matrix = pickle.load(f)
        elif solution_matrix is None:
            raise TypeError('SolutionMatrixSolver() missing required argument \'solution_matrix\' (pos 2)')
        else:
            raise TypeError("solution_matrix must be a NumPy array, path, or matrix name")
        self.first_word_ind = self.solution_matrix[0,0]
        self.first_word = self.words[self.first_word_ind]

    def start(self, n_words=1):
        """Begin a single-target game with the matrix's first guess."""
        if n_words > 1:
            raise NotImplementedError
        self.cb = np.full(self.n_bestwords, True)
        self.last_guess_ind = self.first_word_ind
        self.level = 0
        return self.first_word

    def guess(self, answer_2_previous):
        """Filter the target and return its next precomputed guess."""
        self.level += 1
        answer_short = np.matmul(answer_2_previous, 3**np.arange(5)[::-1])

        self.cb[self.cb] = self.table[self.last_guess_ind, self.cb] == answer_short

        j = np.nonzero(self.cb)[0][0]
        guess_ind = self.solution_matrix[j, self.level]
        self.last_guess_ind = guess_ind
        return self.words[guess_ind]

@compiler_decorator()
def _order_guesses_by_entropy_for_subset(table, col_subset, row_subset):
    """Order candidate guesses by entropy for one search state."""
    nw, nwb = table.shape
    buckets = count_feedback_buckets(table, col_subset, row_subset)
    bmorethanone = np.count_nonzero(buckets, axis=1) > 1
    row_subset[row_subset] = bmorethanone
    buckets = buckets[bmorethanone]
    scb = np.count_nonzero(col_subset)
    entropy = np.zeros(nw)
    entropy[row_subset] = -calculate_entropy(buckets / scb)
    entropy[:nwb][col_subset] -= np.log(scb) / scb
    ind_ord = entropy.argsort()

    return ind_ord

@compiler_decorator()
def _order_guesses_by_expected_tries(buckets):
    """Order guesses by expected-tries contribution from bucket counts."""
    scb = np.sum(buckets[0, :])
    entropy = -calculate_entropy(buckets / scb) - (np.log(scb) / scb) * buckets[:, -1]
    ind_ord = entropy.argsort()

    return ind_ord

@compiler_decorator()
def _order_guesses_by_scaled_entropy(buckets):
    """Order guesses using the scaled entropy heuristic."""
    entropy = -calculate_entropy(buckets) / np.log(200) - buckets[:, -1] - np.count_nonzero(buckets, axis=1)
    ind_ord = entropy.argsort()

    return ind_ord

@compiler_decorator()
def maximize_solved_words_within_tries_without_matrix(
    table,
    max_words=np.zeros(10),
    P_min=0,
    col_subset=np.full(0, True),
    tries=2,
    level=0,
    print_level=1,
):
    """Maximize targets solved within ``tries`` without building a matrix."""
    nw, nwb = table.shape
    if col_subset.shape[0] == 0:
        col_subset = np.full(nwb, True)

    scb = np.count_nonzero(col_subset)

    buckets = count_feedback_buckets(table, col_subset)
    nz_buckets = np.count_nonzero(buckets, axis=1)
    row_subset = nz_buckets > 1
    buckets = buckets[row_subset]
    candidate_indices = np.nonzero(col_subset)[0]
    if tries-level==1:
        i = nz_buckets.argmax()
        return nz_buckets[i], i

    ind_ord = np.nonzero(row_subset)[0][_order_guesses_by_scaled_entropy(buckets)]

    max_words_ = ind_ord.shape[0]
    if max_words[0] > 0:
        max_words_ = min(max_words_, max_words[0])
    P = P_min
    for i_ in range(max_words_):
        i = ind_ord[i_]
        feedback_values = table[i, candidate_indices]
        nzss, bucket_offsets, grouped_positions = _group_feedback_positions(
            feedback_values
        )
        P_try = nzss[242]
        for j in range(242):
            start = bucket_offsets[j]
            stop = bucket_offsets[j + 1]
            if start == stop:
                continue
            if nzss[j] == 1:
                P_try += 1
            else:
                bucket_positions = grouped_positions[start:stop]
                bucket_subset = np.zeros(nwb, dtype=np.bool_)
                bucket_subset[candidate_indices[bucket_positions]] = True
                P_try += maximize_solved_words_within_tries_without_matrix(
                    table,
                    max_words[1:],
                    0,
                    bucket_subset,
                    tries,
                    level + 1,
                    print_level,
                )[0]
        if level <= print_level:
            print(level, i_, scb, P_try, i)

        if P_try > P:
            P = P_try
            ind = i

    return P, ind


@compiler_decorator()
def maximize_solved_words_within_tries(
    table,
    max_words=np.zeros(10),
    P_min=0,
    row_subset_level=np.full(0, True),
    col_subset=np.full(0, True),
    tries=2,
    level=0,
    solution_matrix=np.zeros((0, 0), dtype=np.int64),
    print_level=1,
):
    """Maximize targets solved within ``tries`` and build a solution matrix."""
    nw, nwb = table.shape
    if col_subset.shape[0] == 0:
        col_subset = np.full(nwb, True)
    if solution_matrix.shape[0] == 0:
        solution_matrix = np.full((nwb, 10), -1)

    if tries-level==0:
        row_subset_level = np.full(nw, False)
        row_subset_level[:nwb][col_subset] = True
        candidate_indices = np.nonzero(col_subset)[0]
        _, optimized_subset_matrix = _minimize_expected_guesses_recursive(
            table,
            col_subset=col_subset,
            max_words=max_words,
            level=level,
            solution_matrix=solution_matrix[candidate_indices],
            row_subset_level=row_subset_level,
        )
        solution_matrix[candidate_indices] = optimized_subset_matrix
        return 1, solution_matrix

    solution_matrix_c = solution_matrix.copy()
    scb = np.count_nonzero(col_subset)

    if np.all(row_subset_level):
        buckets = count_feedback_buckets(table, col_subset)
        row_subset = np.full(nw, True)
    else:
        buckets = count_feedback_buckets(table, col_subset, row_subset_level)
        row_subset = row_subset_level.copy()
    nz_buckets = np.count_nonzero(buckets, axis=1)
    nzbgt1 = nz_buckets > 1
    buckets = buckets[nzbgt1]
    row_subset[row_subset] = nzbgt1
    if tries-level==1:
        nz_buckets = nz_buckets[row_subset]
        these_buckets = nz_buckets == nz_buckets.max()
        ind_ord = np.nonzero(row_subset)[0][these_buckets][
            _order_guesses_by_scaled_entropy(buckets[these_buckets])
        ][:1]
    else:
        ind_ord = np.nonzero(row_subset)[0][_order_guesses_by_scaled_entropy(buckets)]

    max_words_ = ind_ord.shape[0]
    if max_words[0] > 0:
        max_words_ = min(max_words_, max_words[0])
    candidate_indices = np.nonzero(col_subset)[0]
    P = P_min
    for i_ in range(max_words_):
        if P > scb:
            return P, solution_matrix
        i = ind_ord[i_]
        feedback_values = table[i, candidate_indices]
        nzss, bucket_offsets, grouped_positions = _group_feedback_positions(
            feedback_values
        )
        P_try = nzss[242]
        at_most = scb - nzss[242]
        for j in range(242):
            start = bucket_offsets[j]
            stop = bucket_offsets[j + 1]
            if start == stop:
                continue
            at_most -= nzss[j]
            bucket_positions = grouped_positions[start:stop]
            if nzss[j] == 1:
                P_try += 1
                target_index = candidate_indices[bucket_positions[0]]
                solution_matrix_c[target_index, level + 1] = target_index
            else:
                bucket_subset = np.zeros(nwb, dtype=np.bool_)
                bucket_subset[candidate_indices[bucket_positions]] = True
                P_try += maximize_solved_words_within_tries(
                    table,
                    max_words[1:],
                    P - at_most - P_try,
                    np.full(0, True),
                    bucket_subset,
                    tries,
                    level + 1,
                    solution_matrix_c,
                    print_level,
                )[0]

            if P_try + at_most <= P:
                P_try = P
                break


        if P_try > P:
            P = P_try
            for j in candidate_indices:
                solution_matrix[j, level + 1:] = solution_matrix_c[j, level + 1:]
                solution_matrix[j, level] = i
            if level <= print_level:
                print(level, i_, scb, P, i)

    return P, solution_matrix

_EXPECTED_CACHE_MAX_ENTRIES = 8192
_EXPECTED_CACHE_MAX_CANDIDATES = 32


@compiler_decorator()
def _new_expected_guess_cache():
    """Create a Numba-compatible cache for one expected-guesses search."""
    return {"": (0.0, False, np.empty((0, 0), dtype=np.int64))}


@compiler_decorator()
def _finish_expected_guess_state(cache, cache_key, E, E_max, matrix, level):
    """Remember an exact solution or a bound established by a cutoff."""
    if cache is not None and cache_key != "" and 0 < E < 2**53:
        exact = E < E_max
        if cache_key in cache:
            previous, previous_exact, _ = cache[cache_key]
            if previous_exact or (not exact and previous >= E):
                return E, matrix
        elif len(cache) >= _EXPECTED_CACHE_MAX_ENTRIES + 1:
            return E, matrix
        if exact:
            suffix = matrix[:, level:].copy()
        else:
            suffix = np.empty((0, 0), dtype=np.int64)
        cache[cache_key] = (float(E), exact, suffix)
    return E, matrix


def _print_expected_root(total, candidate_count):
    """Report a root-level improvement with a two-decimal average."""
    print(f"Best expected guesses: {total / candidate_count:.2f}", flush=True)


def _print_expected_opening(word, total, candidate_count, limit):
    """Report one unpruned opening evaluation."""
    print(
            f"Opening {word}: total {total}, "
            f"expected {total / candidate_count:.2f}",
            flush=True,
        )
    if total >= limit:
            print(f"Opening {word}: above expected {limit / candidate_count:.2f} "
                  "of best word so far", 
                  flush=True)

def _prepare_expected_solution_matrix(solution_matrix):
    """Trim solved rows without changing the recursive search matrix."""
    matrix = solution_matrix.copy()
    max_tries = 0
    for k in range(matrix.shape[0]):
        solved = np.nonzero(matrix[k, :] == k)[0]
        if solved.size == 0:
            raise ValueError("search did not find a solution below E_max")
        tries = solved[0] + 1
        matrix[k, tries:] = -1
        max_tries = max(max_tries, tries)
    return matrix[:, :max_tries].copy()


def _save_expected_solution_matrix(matrix_path, solution_matrix):
    """Atomically save a complete solution matrix."""
    matrix = _prepare_expected_solution_matrix(solution_matrix)
    path = Path(matrix_path)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            pickle.dump(matrix, temporary)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _save_expected_checkpoint(path_bytes, solution_matrix):
    """Decode the output path when saving from the Python root search."""
    if path_bytes.size:
        _save_expected_solution_matrix(bytes(path_bytes).decode("utf-8"), solution_matrix)


if NUMBA_COMPILER:
    @overload(_save_expected_checkpoint)
    def _ignore_expected_checkpoint_in_compiled_children(path_bytes, solution_matrix):
        # Checkpoints run in the Python root; compiled calls only search children.
        def ignore(path_bytes, solution_matrix):
            return None

        return ignore


def minimize_expected_guesses(
    table,
    max_words=np.zeros(10),
    E_max=10000,
    row_subset=np.full(0, True),
    print_level=1,
    save_to=None,
    words=None,
    first_guesses=None,
    evaluate_first_guesses=False,
):
    """Minimize expected guesses, optionally prioritizing opening indices."""
    if first_guesses is None:
        first_guesses = np.empty(0, dtype=np.int64)
    else:
        first_guesses = np.asarray(first_guesses)
        if first_guesses.ndim != 1 or (
            first_guesses.size
            and not np.issubdtype(first_guesses.dtype, np.integer)
        ):
            raise ValueError("first_guesses must be a one-dimensional array of indices")
        if np.any(first_guesses < 0) or np.any(first_guesses >= table.shape[0]):
            raise ValueError("first_guesses contains an invalid guess index")
        if np.unique(first_guesses).size != first_guesses.size:
            raise ValueError("first_guesses contains duplicate indices")
        if row_subset.size and not np.all(row_subset[first_guesses]):
            raise ValueError("first_guesses must be allowed by row_subset")
        first_guesses = first_guesses.astype(np.int64)

    matrix_path = None
    if save_to is not None:
        matrix_path = Path(save_to)
        if not matrix_path.suffix:
            matrix_path = matrix_path.with_suffix(".sm")
        if not matrix_path.is_absolute():
            matrix_path = Path(__file__).resolve().parent / "solvers" / matrix_path

    search = _minimize_expected_guesses_recursive
    if matrix_path is not None:
        # Keep checkpoint I/O in Python while compiling recursive child searches.
        search = getattr(search, "py_func", search)
    E, solution_matrix = search(
        table,
        max_words,
        E_max,
        row_subset_level=row_subset,
        print_level=print_level,
        words=words,
        cache=_new_expected_guess_cache(),
        first_guesses=first_guesses,
        evaluate_first_guesses=evaluate_first_guesses,
        checkpoint_path=np.frombuffer(
            str(matrix_path).encode("utf-8") if matrix_path is not None else b"",
            dtype=np.uint8,
        ).copy(),
    )

    solution_matrix = _prepare_expected_solution_matrix(solution_matrix)
    if matrix_path is not None:
        _save_expected_solution_matrix(matrix_path, solution_matrix)

    return E, solution_matrix

@compiler_decorator()
def _minimize_expected_guesses_recursive(
    table,
    max_words=np.zeros(10),
    E_max=10000,
    row_subset=np.full(0, True),
    col_subset=np.full(0, True),
    level=0,
    solution_matrix=np.zeros((0, 0), dtype=np.int64),
    print_level=1,
    row_subset_level=np.full(0, True),
    words=None,
    cache=None,
    first_guesses=np.empty(0, dtype=np.int64),
    checkpoint_path=np.empty(0, dtype=np.uint8),
    evaluate_first_guesses=False,
):
    """Recursively minimize total guesses, storing rows only for active targets.

    At each call, solution-matrix rows correspond to the sorted indices in
    ``col_subset``; recursive children receive only the rows for their bucket.
    """
    nw, nwb = table.shape
    if row_subset.shape[0] == 0:
        row_subset = np.full(nw, True)
    if col_subset.shape[0] == 0:
        col_subset = np.full(nwb, True)
    row_subset = np.copy(row_subset)
    candidate_indices = np.nonzero(col_subset)[0]
    if solution_matrix.shape[0]==0:
        solution_matrix = np.full((candidate_indices.shape[0], 10), -1)

    scb = np.count_nonzero(col_subset)
    E = E_max

    cache_key = ""
    if (
        cache is not None
        and level > 0
        and scb <= _EXPECTED_CACHE_MAX_CANDIDATES
        and np.all(row_subset_level)
    ):
        # Removed ancestor guesses cannot split any descendant subset either.
        cache_key = str(level) + ":"
        for candidate_index in candidate_indices:
            cache_key += str(candidate_index) + ","
        if cache_key in cache:
            cached_E, exact, suffix = cache[cache_key]
            if cached_E >= E_max:
                return E_max, solution_matrix
            if exact:
                solution_matrix[:, level:] = suffix
                return int(cached_E), solution_matrix

    solution_matrix_c = solution_matrix.copy()

    if np.all(row_subset_level):
        row_subset_ = row_subset
    else:
        row_subset_ = row_subset & row_subset_level

    uncapped = max_words[0] == 0
    candidate_guess_mask = np.zeros(nw, dtype=np.bool_)
    candidate_guess_mask[:nwb] = col_subset
    has_priority = level == 0 and first_guesses.shape[0] > 0
    priority_rank = np.full(nw, nw, dtype=np.int64)
    if has_priority:
        for rank in range(first_guesses.shape[0]):
            priority_rank[first_guesses[rank]] = rank
    group_count = (2 if uncapped else 1) + int(has_priority)
    remaining_limit = max_words[0]

    for group in range(group_count):
        if not uncapped and remaining_limit <= 0:
            break
        if has_priority and group == 0:
            group_mask = row_subset_ & (priority_rank < nw)
        else:
            remaining_mask = row_subset_ & (priority_rank == nw)
            if uncapped:
                if group == int(has_priority):
                    group_mask = remaining_mask & candidate_guess_mask
                else:
                    group_mask = remaining_mask & ~candidate_guess_mask
            else:
                group_mask = remaining_mask

        guess_indices = np.nonzero(group_mask)[0]
        if guess_indices.shape[0] == 0:
            continue
        unpruned = has_priority and group == 0 and evaluate_first_guesses
        buckets = count_feedback_buckets(table, col_subset, group_mask)
        if group == 0 and not has_priority:
            shortcut_total, shortcut_matrix, shortcut_found = (
                _solve_candidate_bucket_in_two_guesses(
                    table,
                    candidate_indices,
                    guess_indices,
                    buckets,
                    solution_matrix,
                    level,
                )
            )
            if shortcut_found:
                if shortcut_total < E:
                    return _finish_expected_guess_state(
                        cache, cache_key, shortcut_total, E_max,
                        shortcut_matrix, level,
                    )
                return _finish_expected_guess_state(
                    cache, cache_key, E, E_max, solution_matrix, level,
                )

        bmorethanone = np.count_nonzero(buckets, axis=1) > 1
        row_subset_[guess_indices[~bmorethanone]] = False
        guess_indices = guess_indices[bmorethanone]
        buckets = buckets[bmorethanone]
        lower_bounds = np.empty(buckets.shape[0], dtype=np.int64)
        for guess_row in range(buckets.shape[0]):
            # N initial guesses plus 2*m - 1 for each unsolved bucket of size m.
            lower_bounds[guess_row] = (
                3 * scb
                - np.count_nonzero(buckets[guess_row])
                - int(buckets[guess_row, 242])
            )

        if uncapped and not unpruned:
            viable = lower_bounds < E
            guess_indices = guess_indices[viable]
            buckets = buckets[viable]
            lower_bounds = lower_bounds[viable]
        if guess_indices.shape[0] == 0:
            continue

        if has_priority and group == 0:
            order = np.argsort(priority_rank[guess_indices])
        else:
            order = _order_guesses_by_scaled_entropy(buckets)
        ind_ord = guess_indices[order]
        lower_bounds = lower_bounds[order]
        max_words_ = ind_ord.shape[0]
        if not uncapped:
            max_words_ = min(max_words_, remaining_limit)
            remaining_limit -= max_words_
        progress_stride = max(1, max_words_ // 100)
        best_lower_bound = np.min(lower_bounds[:max_words_])

        for i_ in range(max_words_):
            if not unpruned:
                if E <= best_lower_bound:
                    break
                if E <= 2 * scb - 2:
                    return _finish_expected_guess_state(
                        cache, cache_key, E, E_max, solution_matrix, level,
                    )
                elif (E <= 2 * scb) and i_ > 0 and not has_priority:
                    return _finish_expected_guess_state(
                        cache, cache_key, E, E_max, solution_matrix, level,
                    )
                if lower_bounds[i_] >= E:
                    continue
            i = ind_ord[i_]
            if (
                level == 0
                and print_level >= 0
                and (i_ % progress_stride == 0 or i_ == max_words_ - 1)
            ):
                with objmode():
                    print(
                        "Expected-guesses search: opening guess",
                        i_ + 1,
                        "of",
                        max_words_,
                        "(group",
                        group + 1,
                        "of",
                        group_count,
                        "; word index",
                        i,
                        ")",
                        words[i] if words is not None else "",
                        flush=True,
                    )
            E_try = scb
            # Unpruned openings get an effectively unlimited budget so the
            # reported total is exact rather than capped at E_max.
            E_limit = 1_000_000_000 if unpruned else E
            feedback_values = table[i, candidate_indices]
            nzss, bucket_offsets, grouped_positions = _group_feedback_positions(
                feedback_values
            )
            nzssgt0 = np.count_nonzero(nzss)
            at_least = 2*scb - nzssgt0 - nzss[242]
            unsolved_patterns = np.nonzero(nzss[:242])[0]
            bucket_order = np.argsort(nzss[unsolved_patterns], kind="mergesort")
            for j in unsolved_patterns[bucket_order]:
                start = bucket_offsets[j]
                stop = bucket_offsets[j + 1]
                at_least -= 2 * nzss[j] - 1
                bucket_positions = grouped_positions[start:stop]
                if nzss[j] <= 2:
                    E_try += 2 * nzss[j] - 1
                    first_position = bucket_positions[0]
                    first_target = candidate_indices[first_position]
                    solution_matrix_c[first_position, level + 1] = first_target
                    if nzss[j] == 2:
                        second_position = bucket_positions[1]
                        second_target = candidate_indices[second_position]
                        solution_matrix_c[second_position, level + 1] = first_target
                        solution_matrix_c[second_position, level + 2] = second_target
                else:
                    bucket_subset = np.zeros(nwb, dtype=np.bool_)
                    bucket_subset[candidate_indices[bucket_positions]] = True
                    child_E, child_matrix = _minimize_expected_guesses_recursive(
                        table,
                        max_words[1:],
                        E_limit - E_try - at_least,
                        row_subset,
                        bucket_subset,
                        level + 1,
                        solution_matrix_c[bucket_positions],
                        print_level,
                        np.full(0, True),
                        words,
                        cache,
                    )
                    solution_matrix_c[bucket_positions] = child_matrix
                    E_try += child_E

                if E_try + at_least >= E_limit:
                    E_try = E_limit
                    break

            if unpruned:
                opening_word = words[i] if words is not None else str(i)
                with objmode():
                    _print_expected_opening(opening_word, E_try, scb, E_limit)

            if E_try < E:
                E = E_try
                for candidate_position in range(candidate_indices.shape[0]):
                    solution_matrix[candidate_position, level+1:] = (
                        solution_matrix_c[candidate_position, level+1:]
                    )
                    solution_matrix[candidate_position, level] = i
                if level == 0 and checkpoint_path.size > 0:
                    _save_expected_checkpoint(checkpoint_path, solution_matrix)
                if level <= print_level:
                    if level == 0:
                        with objmode():
                            _print_expected_root(E, scb)
                    if words is None:
                        print(level, i_, scb, E, i)
                    else:
                        print(level, i_, scb, E, i, words[i])

    return _finish_expected_guess_state(
        cache, cache_key, E, E_max, solution_matrix, level,
    )