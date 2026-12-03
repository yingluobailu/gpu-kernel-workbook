"""CPU contracts for the capacity-limited, two-route expert pipeline."""

import numpy as np


def assign_routes(ids, experts, capacity):
    slots = np.full(ids.shape, -1, dtype=np.int32)
    owners = np.full((experts, capacity), -1, dtype=np.int32)
    for expert in range(experts):
        routes = np.flatnonzero(ids.ravel() == expert)[:capacity]
        owners[expert, :len(routes)] = routes
        slots.ravel()[routes] = expert * capacity + np.arange(len(routes))
    return slots, owners


def route_case(rng, tokens, experts, capacity):
    ids = rng.integers(0, experts, (tokens, 2), dtype=np.int32)
    ids[::2, 0] = 0
    return (ids,), assign_routes(ids, experts, capacity)


def small_values(rng, shape):
    return rng.integers(-4, 5, shape).astype(np.float32) / 4


def expert_values(owners, x, weights, bias):
    result = np.zeros((*owners.shape, bias.shape[1]), dtype=np.float32)
    for expert, row in enumerate(owners):
        valid = row >= 0
        tokens = row[valid] // 2
        result[expert, valid] = np.maximum(x[tokens].astype(np.float64) @ weights[expert] + bias[expert], 0)
    return result


def expert_case(rng, tokens, experts, capacity, k, width):
    _, (_, owners) = route_case(rng, tokens, experts, capacity)
    x = small_values(rng, (tokens, k))
    weights = small_values(rng, (experts, k, width))
    bias = small_values(rng, (experts, width))
    return (owners, x, weights, bias), (expert_values(owners, x, weights, bias),)


def combine_slots(slots, gates, bank, residual):
    result = residual.copy()
    for t, branch in np.ndindex(slots.shape):
        slot = slots[t, branch]
        if slot >= 0:
            result[t] += gates[t, branch] * bank[slot]
    return result


def combine_case(rng, tokens, experts, capacity, width):
    _, (slots, owners) = route_case(rng, tokens, experts, capacity)
    gates = rng.integers(1, 8, (tokens, 2)).astype(np.float32) / 8
    gates[slots < 0] = np.nan
    bank = small_values(rng, (experts * capacity, width))
    bank[owners.ravel() < 0] = np.nan
    residual = small_values(rng, (tokens, width))
    return (slots, gates, bank, residual), (combine_slots(slots, gates, bank, residual),)
