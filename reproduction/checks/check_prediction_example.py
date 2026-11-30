"""Rational upper bound for the prediction certificate in the dense example."""
from fractions import Fraction as F
from recheck_dense_fractions import ZA, ZB, WA, WB, q_matrix, g, dec


def rowsum(matrix):
    return [sum(map(abs, row)) for row in matrix]


def twice(matrix):
    return [[2 * a for a in row] for row in matrix]


def difference(a, b):
    return [[x - y for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def multiply_abs(matrix, vector):
    return [sum(abs(a) * x for a, x in zip(row, vector)) for row in matrix]


def upward(x):
    denominator = 10**20
    return F(-(-x * denominator // 1), denominator)


def design(z, w):
    train, test = q_matrix(z, z), q_matrix(z, w)
    step, step_q = rowsum(train), rowsum(test)
    train, test = twice(train), twice(test)
    # Every feature row has norm at most one, and lambda = 10.
    radius = max(step)**3 / (48 * 10)
    error = [radius] * len(z)
    for _ in range(6):
        remainder = [(s + e)**3 / 48 for s, e in zip(step, error)]
        error = [upward(min(e, r)) for e, r in zip(error, multiply_abs(train, remainder))]
    remainder = [(s + e)**3 / 48 for s, e in zip(step, error)]
    error_q = [upward(min(radius, r)) for r in multiply_abs(test, remainder)]
    return train, test, step, step_q, error, error_q, remainder


def certificate():
    a, v, s, q, e, f, r = design(ZA, WA)
    b, w, t, p, h, k, u = design(ZB, WB)
    difference_train, difference_test = difference(a, b), difference(v, w)
    one_step = [x / 2 for x in rowsum(difference_train)]
    one_step_q = [x / 2 for x in rowsum(difference_test)]
    slope = [max(si + ei, ti + hi)**2 / 16 for si, ei, ti, hi in zip(s, e, t, h)]
    delta = [ei + hi for ei, hi in zip(e, h)]

    def update(current, left, right, absolute_difference, derivative):
        left_part = multiply_abs(absolute_difference, r)
        right_part = multiply_abs(absolute_difference, u)
        return [upward(min(old, first + extra_a, second + extra_b))
                for old, first, extra_a, second, extra_b in
                zip(current, left_part, multiply_abs(right, derivative),
                    right_part, multiply_abs(left, derivative))]

    for _ in range(6):
        derivative = [li * (di + hi) for li, di, hi in zip(slope, delta, one_step)]
        delta = update(delta, a, b, difference_train, derivative)
    derivative = [li * (di + hi) for li, di, hi in zip(slope, delta, one_step)]
    out = update([fi + ki for fi, ki in zip(f, k)], v, w, difference_test, derivative)
    # The derivative of logistic loss has absolute value at most one.
    row_bounds = [d + min(fi, ki) * (hq / 4 + d / 8)
                  + min(max(qi, pi)**3 * hq / 48, max(qi, pi)**4 / 192)
                  for d, fi, ki, hq, qi, pi in zip(out, f, k, one_step_q, q, p)]
    return sum(row_bounds) / len(row_bounds)


if __name__ == "__main__":
    bound = certificate()
    print("Outward rational bound:", dec(bound))
    assert bound < F(134, 10**11) < F(2425, 10**12) < g / 4
