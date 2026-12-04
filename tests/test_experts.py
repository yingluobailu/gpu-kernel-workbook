import unittest

import numpy as np

from workbook.experts import assign_routes, combine_slots, expert_values
from workbook.moe import direct_reference, layer_case, make_inputs


class ExpertTests(unittest.TestCase):
    def test_capacity_experiment_changes_only_first_route(self):
        balanced = make_inputs("balanced")
        hot = make_inputs("hot")
        for key in balanced.keys() - {"ids"}:
            np.testing.assert_array_equal(balanced[key], hot[key], err_msg=key)
        np.testing.assert_array_equal(balanced["ids"][:, 1], hot["ids"][:, 1])
        for layout, counts in ((balanced, [64] * 8), (hot, [288] + [32] * 7)):
            np.testing.assert_array_equal(np.bincount(layout["ids"].ravel()), counts)

    def test_capacity_sweep_keeps_first_routes_per_expert(self):
        for layout in ("balanced", "hot"):
            inputs = make_inputs(layout)
            for capacity in (32, 64, 128):
                with self.subTest(layout=layout, capacity=capacity):
                    expected = layer_case(inputs, capacity).expected
                    for expert, row in enumerate(expected["owners"]):
                        routes = np.flatnonzero(inputs["ids"].ravel() == expert)
                        admitted = routes[:capacity]
                        np.testing.assert_array_equal(row[:len(admitted)], admitted)
                        np.testing.assert_array_equal(row[len(admitted):], -1)
                        slots = expected["slots"].ravel()
                        np.testing.assert_array_equal(slots[admitted], expert * capacity + np.arange(len(admitted)))
                        np.testing.assert_array_equal(slots[routes[capacity:]], -1)

    def test_hot_expert_keeps_earliest_branches(self):
        ids = np.array([[0, 0], [1, 0], [0, 1], [0, 1]], dtype=np.int32)
        slots, owners = assign_routes(ids, 3, 2)
        np.testing.assert_array_equal(slots, [[0, 1], [2, -1], [-1, 3], [-1, -1]])
        np.testing.assert_array_equal(owners, [[0, 1], [2, 5], [-1, -1]])

    def test_padding_and_dropped_gates(self):
        owners = np.array([[0, -1], [2, -1]])
        x = np.array([[2.], [-3.]], dtype=np.float32)
        weights = np.array([[[2.]], [[1.]]], dtype=np.float32)
        bias = np.array([[1.], [2.]], dtype=np.float32)
        bank = expert_values(owners, x, weights, bias).reshape(4, 1)
        np.testing.assert_array_equal(bank[:, 0], [5, 0, 0, 0])
        slots = np.array([[0, -1], [2, -1]])
        gates = np.array([[.5, np.nan], [.25, np.nan]])
        np.testing.assert_array_equal(combine_slots(slots, gates, bank, x), [[4.5], [-3.]])

    def test_two_routes_to_same_expert_compete_independently(self):
        ids = np.zeros((2, 2), dtype=np.int32)
        x = np.ones((2, 1), dtype=np.float32)
        result = direct_reference(ids, np.array([[.5, .25], [.5, .25]]), x,
                                  np.ones((1, 1, 1)), np.zeros((1, 1)), x, 1)
        np.testing.assert_array_equal(result, [[1.5], [1.]])
