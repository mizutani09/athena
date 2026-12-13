#!/usr/bin/env python3
"""Exact weights and sharp-positive-state counterexample for normal trial."""
from fractions import Fraction as Q

weights = {'C_t': Q(1, 2), 'F0': Q(3, 4), 'F1': -Q(1, 4)}
assert sum(weights.values()) == 1
assert weights['F1'] < 0
state = {'C_t': Q(1, 100), 'F0': Q(1, 100), 'F1': Q(1)}
ghost = sum(weights[k]*state[k] for k in weights)
assert ghost == -Q(19, 80)  # -0.2375
print('weights', weights)
print('positive_cell_values', state, 'negative_ghost', float(ghost))
