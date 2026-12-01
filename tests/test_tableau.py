"""Check the stabilizer simulator against matrices small enough to inspect directly."""

import itertools
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from Clifford_circuit_operations import CNOT, Hadamard, Measurement, rowsum


PAULI = {
    (0, 0): np.eye(2),
    (1, 0): np.array([[0, 1], [1, 0]]),
    (0, 1): np.diag([1, -1]),
    (1, 1): np.array([[0, -1j], [1j, 0]]),
}


def pauli_row(word, sign):
    return [x for x, z in word] + [z for x, z in word] + [sign]


class TableauTests(unittest.TestCase):
    def test_commuting_pauli_products(self):
        words = list(itertools.product(PAULI, repeat=2))
        matrices = {word: np.kron(PAULI[word[0]], PAULI[word[1]]) for word in words}
        for left, right in itertools.product(words, repeat=2):
            product = matrices[left] @ matrices[right]
            if not np.array_equal(product, matrices[right] @ matrices[left]):
                continue
            for sign_l, sign_r in itertools.product(range(2), repeat=2):
                table = np.array([pauli_row(left, sign_l), pauli_row(right, sign_r)], dtype=np.int8)
                row = rowsum(table, 2, 0, 1)[0]
                word = tuple(zip(row[:2], row[2:4]))
                actual = (-1) ** int(row[-1]) * matrices[word]
                np.testing.assert_array_equal(actual, (-1) ** (sign_l + sign_r) * product)

    def test_four_qubit_cluster_measurement_distribution(self):
        n = 4
        bits = list(itertools.product(range(2), repeat=n))
        # Starting from |++++>, each CZ multiplies adjacent |11> amplitudes by -1.
        amplitudes = np.array([(-1) ** sum(a * b for a, b in zip(s, s[1:])) for s in bits]) / 4
        hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for parity in (0, 1):
            table = np.zeros((2*n + 1, 2*n + 1), dtype=np.int8)
            np.fill_diagonal(table[:2*n, :2*n], 1)
            for site in range(n):
                Hadamard(table, n, site)
            for target in range(1, n):
                Hadamard(table, n, target)
                CNOT(table, n, target - 1, target)
                Hadamard(table, n, target)
            basis_change = np.array([[1]])
            for site in range(n):
                if site % 2 == parity:
                    Hadamard(table, n, site)
                    basis_change = np.kron(basis_change, hadamard)
                else:
                    basis_change = np.kron(basis_change, np.eye(2))
            # Supply all equally likely random bit streams. Deterministic
            # measurements consume no random bit, so unused suffixes count equally.
            counts = Counter()
            for stream in bits:
                state = table.copy()
                with patch.object(np.random, "randint", side_effect=stream):
                    outcome = tuple(Measurement(state, n, site)[1] for site in range(n))
                counts[outcome] += 1
            probabilities = [counts[s] / len(bits) for s in bits]
            np.testing.assert_allclose(probabilities, abs(basis_change @ amplitudes) ** 2, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
