"""Inversion-counting utility retained as a small standalone example."""

import numpy as np

def solution(A):
    """Return the number of inversions in ``A``."""
    return count_inversion(np.array(A))[1]

def count_inversion(a):
    """Return a sorted copy of ``a`` and its number of strict inversions."""
    n = len(a)
    if n <= 1:
        return a, 0
    elif n == 2:
        if a[1] >= a[0]:
            return a, 0
        else:
            return np.flip(a), 1
    else:
        mid = n//2
        a1, count1 = count_inversion(a[:mid])
        a2, count2 = count_inversion(a[mid:])
        count = count1 + count2
        b = np.empty(a.shape)
        i = 0
        j = 0
        k = 0
        while i<mid and j < n-mid:
            if a2[j]<a1[i]:
                b[k] = a2[j]
                count += mid - i
                j += 1
            else:
                b[k] = a1[i]
                i += 1
            k += 1
        if i==mid and j < n-mid:
            b[k:] = a2[j:]
        elif i < mid and j == n-mid:
            b[k:] = a1[i:]

    return b, count

if __name__ == '__main__':
    print(count_inversion(np.flip(np.arange(5))))
