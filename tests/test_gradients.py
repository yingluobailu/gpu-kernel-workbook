"""Numerically differentiate small forward computations to check the backward oracles."""

import unittest

import numpy as np

from workbook.gradients import embedding_grad, pool_grad, softmax_vjp


def numerical_grad(loss, inputs):
    derivative = np.empty_like(inputs)
    step = 1e-5
    for pos in np.ndindex(inputs.shape):
        plus, minus = inputs.copy(), inputs.copy()
        plus[pos] += step
        minus[pos] -= step
        derivative[pos] = (loss(plus) - loss(minus)) / (2 * step)
    return derivative


class GradientTests(unittest.TestCase):
    def test_softmax_vjp_differentiates_active_logits(self):
        logits = np.array([[0.25, -1., 8.], [1., 3., 4.]])
        lengths = np.array([2, 0], dtype=np.int32)
        g = np.array([[3., -2., np.nan], [np.nan] * 3])

        def probs(x):
            w = np.exp(x[0, :2] - x[0, :2].max())
            return w / w.sum()

        p = np.full_like(logits, np.nan)
        p[0, :2] = probs(logits)
        expected = numerical_grad(lambda x: probs(x) @ g[0, :2], logits)
        np.testing.assert_allclose(softmax_vjp(p, g, lengths), expected, atol=1e-9)

    def test_embedding_vjp_accumulates_repeated_rows(self):
        table = np.arange(9, dtype=np.float64).reshape(3, 3)
        ids = np.array([2, -1, 0, 2])
        g = np.array([[1, 2, 3], [np.nan] * 3, [-3, 4, 5], [7, 0, -3]])
        live = ids >= 0
        expected = numerical_grad(lambda x: np.sum(x[ids[live]] * g[live]), table)
        np.testing.assert_allclose(embedding_grad(ids, g, len(table)), expected, atol=1e-8)

    def test_pool_vjp_adds_four_overlapping_windows(self):
        image = np.arange(25, dtype=np.float64).reshape(5, 5)
        image[2, 2] = 100
        g = np.array([[1., -2.], [4., 3.]])
        winners = np.full((2, 2), 12, dtype=np.int32)

        def loss(x):
            return sum(x[2*r:2*r+3, 2*c:2*c+3].max() * g[r, c] for r, c in np.ndindex(2, 2))

        expected = numerical_grad(loss, image)
        np.testing.assert_allclose(pool_grad(image.shape, winners, g), expected, atol=1e-7)
