"""Compare the paper-era correction weights with an independent four-bit noise model."""

from itertools import product
import unittest

import numpy as np

from Readout_error_correction_functions import Stab_prod_exact_correct_func, one_index_func


class ReadoutTests(unittest.TestCase):
    def test_exact_correction_on_every_four_qubit_input(self):
        n = 4
        flip_zero = [0.05, 0.07, 0.03, 0.10]
        flip_one = [0.12, 0.08, 0.04, 0.09]
        bits = np.array(list(product((0, 1), repeat=n)))
        # Rows are observed strings, columns are ideal strings, site zero is leftmost.
        channel = np.ones((1, 1))
        for p, q in zip(flip_zero, flip_one):
            channel = np.kron(channel, [[1 - p, q], [p, 1 - q]])

        for parity in (0, 1):
            accepted = one_index_func(n, parity)
            weights = [
                Stab_prod_exact_correct_func(b, n, flip_zero, flip_one, accepted)
                for b in bits
            ]
            # Each selected generator requires even parity of its site's bit and
            # its immediate neighbors' bits (one neighbor at an open boundary).
            projectors = [
                all(
                    sum(b[max(0, k - 1) : min(n, k + 2)]) % 2 == 0
                    for k in range(parity, n, 2)
                )
                for b in bits
            ]
            with self.subTest(parity=parity):
                np.testing.assert_allclose(weights @ channel, projectors, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
