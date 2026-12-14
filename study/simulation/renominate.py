"""Stress check: condition on paid signs and allow a fresh nominee on the remaining table.
Reset evidence only on changing the nominee. Never count a second revealed sign twice.
"""

from oof import *
from budget_order import inspect


class Replacement(Exception):
    pass


def next_choice(d, c, w, book, mu, h, g, style):
    known = book.s != 0
    u = ~known
    prediction = mu
    if style in ("ensemble", "renew"):
        logits = np.zeros_like(w)
        for _, te in d.parts:
            idx = cols(te)
            logits[:, idx] = -2 * len(idx) * len(d.parts) * w[:, idx]
        mass = softmax(-np.logaddexp(0.0, -logits[:, known] * book.s[known]).sum(1))
        prediction = np.clip(mass @ np.tanh(logits * 0.5), -0.995, 0.995)
    v = c + w @ book.s
    loss = v + w[:, u] @ prediction[u]
    other = int(np.argmin(loss))
    if style == "renew" and loss[h] - loss[other] > 0.5 * g:
        other = propose(v, w[:, u], prediction[u], g)
    return (other, prediction) if loss[h] - loss[other] > 0.5 * g else (h, mu)


def test(
    d,
    k,
    c,
    w,
    ref,
    keys,
    mu,
    h,
    g,
    style="frozen",
    checkpoints=(0.125, 0.5),
    fees=(0.8, 0.15, 0.05),
):
    n = len(c)
    assert len(fees) == 1 + len(checkpoints) and sum(fees) <= 1 + 1.0e-12
    base = len(ref.order)
    times = [round(len(keys) * v) for v in checkpoints]
    pos = 0
    changes = 0
    rnd = seed(21, d.index, k)
    trace = [name(h)]
    while True:
        ix = keys[ref.s[keys] == 0]
        keep = np.arange(n) != h
        y = c + w @ ref.s
        cost = y[h] - y[keep] + GUARD
        diff = w[h, ix] - w[keep][:, ix]

        def reveal(i):
            nonlocal pos
            if pos < len(times) and len(ref.order) - base == times[pos]:
                pos += 1
                new, pred = next_choice(d, c, w, ref, mu, h, g, style)
                if new != h:
                    raise Replacement(new, pred)
            return ref.read(ix[i])

        try:
            ok, _, cut = inspect(
                cost, diff, mu[ix], reveal, rnd, 0.05 * fees[changes], g=g, rule="quadratic"
            )
        except Replacement as r:
            h, mu = r.args
            trace.append(name(h))
            changes += 1
            # Discard all unconsumed clocks. Each new order uses fresh randomness.
            continue
        count = len(ref.order) - base
        if not ok:
            ref.buy(keys)
            choice = int(np.argmin(c + w @ ref.s))
        else:
            choice = h
        return choice, count, not ok, h, trace
