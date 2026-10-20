"""Word scoring, guess-selection strategies, and solution-matrix generation."""

import numpy as np
import pickle
from pathlib import Path
from compiler_options import compiler_decorator, prange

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

@compiler_decorator(parallel=True)
def _build_feedback_table(lines, words_before):
    """Encode feedback for pre-normalized words represented as letter codes."""
    nw = lines.shape[0]
    table = np.zeros((nw, words_before), dtype=np.ubyte)

    for i in range(nw):
        for j in range(words_before):
            v = _score_encoded_word(lines[i], lines[j])
            s = v[0]
            for k in range(1, 5):
                s = 3 * s + v[k]
            table[i, j] = s

    return table

@compiler_decorator(parallel=True)
def count_feedback_buckets(table, subset=None):
    """Count possible targets in each of the 243 feedback buckets."""
    nw, nw2 = table.shape
    bucket_counts = np.empty((nw, 243))

    if subset is None:
        for i in range(nw):
            bucket_counts[i, :] = np.bincount(table[i, :], minlength=243)
    else:
        for i in range(nw):
            v = table[i, :]
            bucket_counts[i, :] = np.bincount(v[subset], minlength=243)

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

    def __init__(self, words, n_bestwords):
        """Precompute feedback and select the strategy's opening guess."""
        super().__init__(words, n_bestwords)
        self.table = word_table(words, n_bestwords)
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
            subsets = np.full((243, self.n_bestwords), False)
            np.put_along_axis(subsets, self.table[i:i+1, :], True, axis=0)
            solution_matrix = np.full((self.n_bestwords, max_tries), -1)
            cb_c = np.full(self.n_bestwords, True)
            ind_cb = np.arange(self.n_bestwords)
        else:
            i = self.guess_ind_from_cb(cb.reshape(1, -1))
            nwb = np.count_nonzero(cb)
            subsets = np.full((243, nwb), False)
            np.put_along_axis(subsets, self.table[i:i+1, cb], True, axis=0)
            solution_matrix = np.full((nwb, max_tries), -1)
            ind_cb = np.nonzero(cb)[0]
            cb_c = cb.copy()

        if max_tries >= 1:
            solution_matrix[:, 0] = i
        if max_tries <= 1:
            return solution_matrix

        nzss = np.count_nonzero(subsets, axis=1)
        for j in np.nonzero(nzss)[0]:
            if nzss[j] == 1:
                solution_matrix[subsets[j], 1] = ind_cb[subsets[j]]
            else:
                cb_c[cb] = subsets[j]
                solution_matrix[subsets[j], 1:] = self.get_solution_matrix(cb_c, max_tries - 1)

        return solution_matrix


class EntropySolver_(WordleSolver):
    """Entropy strategy with direct candidate-state management."""

    def __init__(self, words, n_bestwords):
        """Precompute feedback and choose the maximum-entropy first guess."""
        super().__init__(words, n_bestwords)
        self.table = word_table(words, n_bestwords)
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
            for j in np.nonzero(self.still)[0]:
                buckets = count_feedback_buckets(self.table, self.cb[j])
                entropy += calculate_entropy(buckets / scb[j])
                entropy[:self.n_bestwords][self.cb[j]] += (np.log(scb[j]) / scb[j])

            guess_ind = entropy.argmax()

        self.last_guess_ind = guess_ind
        return self.words[guess_ind]


class EntropySolver(BucketSolver):
    """Choose guesses that maximize the expected entropy reduction."""

    def guess_ind_from_cb(self, cb):
        """Rank guesses by summed entropy over the candidate subsets."""
        scb = np.count_nonzero(cb, axis=1)
        entropy = np.zeros(self.n_words)
        for j in range(cb.shape[0]):
            buckets = count_feedback_buckets(self.table, cb[j])
            entropy += calculate_entropy(buckets / scb[j])
            entropy[:self.n_bestwords][cb[j]] += (np.log(scb[j]) / scb[j])

        return entropy.argmax()

class EntropyRSolver(BucketSolver):
    """Entropy-based strategy with a reward for solving and splitting."""

    def guess_ind_from_cb(self, cb):
        """Rank guesses using entropy, solved buckets, and bucket count."""
        entropy = np.zeros(self.n_words)
        for j in range(cb.shape[0]):
            buckets = count_feedback_buckets(self.table, cb[j])
            entropy += calculate_entropy(buckets) / np.log(200) + buckets[:, 242] + np.count_nonzero(buckets, axis=1)

        return entropy.argmax()

class MinMaxSolver_(WordleSolver):
    """Minimize the largest feedback bucket using direct state management."""

    def __init__(self, words, n_bestwords):
        """Precompute feedback and choose the minimax opening guess."""
        super().__init__(words, n_bestwords)
        self.table = word_table(words, n_bestwords)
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
            for j in np.nonzero(self.still)[0]:
                buckets = count_feedback_buckets(self.table, self.cb[j])
                log_bag += -np.log(np.max(buckets, axis=1))
                log_bag[:self.n_bestwords][self.cb[j]] += (np.log(scb[j]) / scb[j])

            guess_ind = log_bag.argmax()

        self.last_guess_ind = guess_ind
        return self.words[guess_ind]

class MinMaxSolver(BucketSolver):
    """Choose guesses that minimize the size of the largest feedback bucket."""

    def guess_ind_from_cb(self, cb):
        """Rank guesses by the largest bucket across candidate subsets."""
        log_bag = np.zeros(self.n_words)
        scb = np.count_nonzero(cb, axis=1)
        for j in range(cb.shape[0]):
            buckets = count_feedback_buckets(self.table, cb[j])
            log_bag += -np.log(np.max(buckets, axis=1))
            log_bag[:self.n_bestwords][cb[j]] += (np.log(scb[j]) / scb[j])

        return log_bag.argmax()


class SolutionMatrixSolver(WordleSolver):
    """Follow a precomputed per-target sequence of guess indices."""

    def __init__(self, words, n_bestwords, solution_matrix=None):
        """Load a solution matrix array or a ``.sm`` file from ``solvers``."""
        super().__init__(words, n_bestwords)
        self.table = word_table(words, n_bestwords)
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
    buckets = count_feedback_buckets(table[:, col_subset][row_subset])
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

    buckets = count_feedback_buckets(table[:, col_subset])
    nz_buckets = np.count_nonzero(buckets, axis=1)
    row_subset = nz_buckets > 1
    buckets = buckets[row_subset]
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
        nzss = np.zeros(243, dtype=np.int64)
        subsets = np.full((243, nwb), False)
        for k in np.nonzero(col_subset)[0]:
            j = table[i, k]
            subsets[j, k] = True
            nzss[j] += 1
        P_try = nzss[242]
        for j in range(242):
            if nzss[j] == 0:
                continue
            if nzss[j] == 1:
                P_try += 1
                ind = np.nonzero(subsets[j])[0][0]
            else:
                P_try += maximize_solved_words_within_tries_without_matrix(
                    table,
                    max_words[1:],
                    0,
                    subsets[j],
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
        _minimize_expected_guesses_recursive(
            table,
            col_subset=col_subset,
            max_words=max_words,
            level=level,
            solution_matrix=solution_matrix,
            row_subset_level=row_subset_level,
        )
        return 1, solution_matrix

    solution_matrix_c = solution_matrix.copy()
    scb = np.count_nonzero(col_subset)

    if np.all(row_subset_level):
        buckets = count_feedback_buckets(table[:, col_subset])
        row_subset = np.full(nw, True)
    else:
        buckets = count_feedback_buckets(table[row_subset_level][:, col_subset])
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
    P = P_min
    for i_ in range(max_words_):
        if P > scb:
            return P, solution_matrix
        i = ind_ord[i_]
        nzss = np.zeros(243, dtype=np.int64)
        subsets = np.full((243, nwb), False)
        for k in np.nonzero(col_subset)[0]:
            j = table[i, k]
            subsets[j, k] = True
            nzss[j] += 1
        P_try = nzss[242]
        at_most = scb - nzss[242]
        for j in range(242):
            if nzss[j] == 0:
                continue
            at_most -= nzss[j]
            if nzss[j] == 1:
                P_try += 1
                ind = np.nonzero(subsets[j])[0][0]
                solution_matrix_c[ind, level + 1] = ind
            else:
                P_try += maximize_solved_words_within_tries(
                    table,
                    max_words[1:],
                    P - at_most - P_try,
                    np.full(0, True),
                    subsets[j],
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
            for j in col_subset.nonzero()[0]:
                solution_matrix[j, level + 1:] = solution_matrix_c[j, level + 1:]
                solution_matrix[j, level] = i
            if level <= print_level:
                print(level, i_, scb, P, i)

    return P, solution_matrix

def minimize_expected_guesses(
    table,
    max_words=np.zeros(10),
    E_max=10000,
    row_subset=np.full(0, True),
    print_level=1,
    save_to=None,
):
    """Minimize expected guesses and optionally save the resulting matrix."""
    E, solution_matrix = _minimize_expected_guesses_recursive(
        table,
        max_words,
        E_max,
        row_subset_level=row_subset,
        print_level=print_level,
    )

    max_tries = 0
    for k in range(solution_matrix.shape[0]):
        tries = np.nonzero(solution_matrix[k, :] == k)[0][0] + 1
        solution_matrix[k, tries:] = -1
        if tries > max_tries:
            max_tries = tries

    solution_matrix = solution_matrix[:, :max_tries].copy()

    if save_to is not None:
        matrix_path = Path(save_to)
        if not matrix_path.suffix:
            matrix_path = matrix_path.with_suffix(".sm")
        if not matrix_path.is_absolute():
            matrix_path = Path(__file__).resolve().parent / "solvers" / matrix_path
        with matrix_path.open("wb") as f:
            pickle.dump(solution_matrix, f)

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
):
    """Recursively minimize total guesses across candidate targets."""
    nw, nwb = table.shape
    if row_subset.shape[0] == 0:
        row_subset = np.full(nw, True)
    if col_subset.shape[0] == 0:
        col_subset = np.full(nwb, True)
    row_subset = np.copy(row_subset)
    if solution_matrix.shape[0]==0:
        solution_matrix = np.full((nwb, 10), -1)

    solution_matrix_c = solution_matrix.copy()
    scb = np.count_nonzero(col_subset)
    E = E_max

    if np.all(row_subset_level):
        row_subset_ = row_subset
    else:
        row_subset_ = row_subset & row_subset_level

    buckets = count_feedback_buckets(table[:, col_subset][row_subset_])
    bmorethanone = np.count_nonzero(buckets, axis=1) > 1
    row_subset_[row_subset_] = bmorethanone
    buckets = buckets[bmorethanone]
    ind_ord = np.nonzero(row_subset_)[0][_order_guesses_by_scaled_entropy(buckets)]

    max_words_ = np.count_nonzero(row_subset_)
    if max_words[0] > 0:
        max_words_ = min(max_words_, max_words[0])
    for i_ in range(max_words_):
        if E <= 2 * scb - 2:
            return E, solution_matrix
        elif (E <= 2 * scb) and i_ > 0:
            return E, solution_matrix
        i = ind_ord[i_]
        E_try = scb
        nzss = np.zeros(243, dtype=np.int64)
        subsets = np.full((243, nwb), False)
        nzssgt0 = 0
        for k in np.nonzero(col_subset)[0]:
            j = table[i, k]
            subsets[j, k] = True
            nzss[j] += 1
            if nzss[j] == 1:
                nzssgt0 += 1
        at_least = 2*scb - nzssgt0 - nzss[242]
        for j in range(242):
            if nzss[j] == 0:
                continue
            at_least -= 2 * nzss[j] - 1
            if nzss[j] <= 2:
                E_try += 2 * nzss[j] - 1
                inds = np.nonzero(subsets[j])[0]
                solution_matrix_c[inds[0], level + 1] = inds[0]
                if nzss[j] == 2:
                    solution_matrix_c[inds[1], level + 1] = inds[0]
                    solution_matrix_c[inds[1], level + 2] = inds[1]
            else:
                E_try += _minimize_expected_guesses_recursive(
                    table,
                    max_words[1:],
                    E - E_try - at_least,
                    row_subset,
                    subsets[j],
                    level + 1,
                    solution_matrix_c,
                )[0]

            if E_try + at_least >= E:
                E_try = E
                break

        if E_try < E:
            E = E_try
            for j in col_subset.nonzero()[0]:
                solution_matrix[j, level+1:] = solution_matrix_c[j, level+1:]
                solution_matrix[j, level] = i
            if level <= print_level:
                print(level, i_, scb, E, i)

    return E, solution_matrix