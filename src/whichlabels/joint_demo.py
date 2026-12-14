"""A complete, synthetic decision using only the public package."""

from pathlib import Path
import argparse, json
import numpy as np
from scipy.special import expit, softmax
from .fixed_grid import fixed_rows, fit_ridge
from .joint import choose_fixed, audit_population
from .pilot import PENALTIES, run_pilot


def example(seed=42, *, k=2, g=0.05, delta=0.05, reviews=False):
    """Simulate, fit, nominate and audit. Truth is read only in buy and evaluation."""
    if k not in (2, 3):
        raise ValueError("use two or three encoders in the example")
    data, plan, clocks = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    n, r = 2048, 4
    code = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
    raw, noise = data.choice([-0.5, 0.5], size=(2, n, r))

    def rows(x):
        return np.concatenate(
            [x[:, None] * code, np.broadcast_to(np.eye(r), (n, r, r))], axis=-1
        ).reshape(n * r, 2 * r) / np.sqrt(2)

    X = [rows(t) for t in (raw, 0.4 * raw + 0.6 * noise, 0.7 * raw + 0.3 * noise)][:k]
    prob = expit(4 * X[0] @ np.array([1, 0.5, -0.5, 0.25, 0, 0, 0, 0]))
    truth = 2 * (data.random(n * r) < prob).astype(int) - 1
    grid = [(j, l) for j in range(k) for l in PENALTIES]
    obs = np.zeros(n * r, dtype=int)

    def buy(i):
        if obs[i]:
            raise AssertionError("duplicate purchase")
        obs[i] = truth[i]
        return obs[i]

    def positions(ob):
        return (ob[:, None] * r + np.arange(r)).ravel()

    folds = np.array_split(plan.permutation(n), 5)
    union = np.concatenate([a[:16] for a in folds])
    final = positions(plan.choice(union, 64, replace=False))
    # The pilot is a prefix of the final sample, all inside the training union.
    priority = final.reshape(-1, r)[:, 0] // r
    pilot = run_pilot(
        [x.reshape(n, r, -1) for x in X], priority, buy, g=g, rng=np.random.default_rng([seed, 45])
    )
    train = positions(union)
    for i in train:
        if not obs[i]:
            buy(i)
    logits = np.empty((len(grid), r * n))
    parts = []
    for test in folds:
        a, b = positions(np.setdiff1d(union, test)), positions(test)
        for idx, (j, lam) in enumerate(grid):
            beta, _ = fit_ridge(X[j][a], obs[a], lam, accuracy=1.0e-7)
            logits[idx, b] = X[j][b] @ beta
        parts.append((b, logits[:, b]))
    f = fixed_rows(parts, obs)

    def predict(*_):
        paid = obs != 0
        weights = softmax(-np.logaddexp(0, -logits[:, paid] * obs[paid]).sum(1))
        return np.clip(weights @ np.tanh(0.5 * logits[:, f.positions]), -0.995, 0.995)

    m = predict()
    predicted = f.predictions(m)
    a = int(predicted.argmin())
    checks = (len(m) // 8, len(m) // 2) if reviews else None
    out = choose_fixed(
        f.intercepts,
        f.coefficients,
        m,
        lambda i: buy(f.positions[i]),
        g=g,
        delta=delta,
        rng=clocks,
        review_at=checks,
        update=predict,
        fit_error=2.5e-5,
    )
    assert np.all(obs[final])
    j, lam = grid[out.choice]
    fit_ridge(X[j][final], obs[final], lam, accuracy=1.0e-7)
    # The independent full-table evaluation starts here.
    scores = f.predictions(truth[f.positions])
    first = out.attempts[0]
    sampled = [
        dict(
            object=int(f.positions[i] // r) + 1,
            attribute=int(f.positions[i] % r) + 1,
            prediction=float((1 + m[i]) / 2),
            answer=int((1 + s) // 2),
        )
        for i, s in out.purchases
    ]
    return dict(
        seed=seed,
        combinations=len(grid),
        attributes=r,
        pool=n,
        training=len(train),
        pilot_in_training=len(pilot.purchases),
        pilot_penalties=[PENALTIES[i] for i in pilot.recommendations],
        nominee=grid[a],
        nominees=[grid[i] for i in out.nominees],
        chosen=(j, lam),
        additional=len(out.purchases),
        final_extra=0,
        total=int(np.count_nonzero(obs)),
        fallback=out.completed,
        g=g,
        delta=delta,
        excess=float(scores[out.choice] - scores.min()),
        first_passes=list(first.closed_at),
        queries=sampled,
    )


def population_example(seed=42):
    """One small outward-rounded comparison with a known test panel."""
    from .population import signed_design_bound, pair_rows

    rng, audit_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    grid = [(j, p) for j in range(2) for p in (0.25, 1.0)]
    x = rng.choice([-1.0, 1.0], size=(48, 1, 1))
    z = [x, x * rng.choice([-1.0, 1.0], size=x.shape, p=[0.2, 0.8])]
    y = x[:, 0, 0].astype(int) * rng.choice([-1, 1], size=48, p=[0.1, 0.9])
    # 12 paid test answers and 4 pilot objects, including the final 4.
    index = np.full((36, 1), -1, dtype=int)
    index[4:, 0] = np.arange(32)
    fill = z[0][:36, :, 0].copy()
    fill[:4, 0] = y[:4]
    test_y = (1 + y[36:]) / 2

    def side(pair, sign):
        j, p = pair
        return signed_design_bound(
            z[j][:36],
            fill,
            index,
            z[j][36:, 0],
            test_y,
            p,
            sign,
            n=4,
            draws=96,
            gamma=0.006,
            rng=rng,
        )

    # This toy example fixes the proposal before independent design sampling.
    c, weights = pair_rows(side(grid[0], 1), [side(pair, -1) for pair in grid[1:]])
    result = audit_population(
        fill[4:, 0],
        np.full(32, 0.1),
        c,
        weights,
        8,
        lambda i: y[4 + i],
        g=0.25,
        delta=0.05,
        design_levels=(0.006, 0.006),
        fallback_level=0.001,
        rng=audit_rng,
    )
    return dict(
        combinations=4,
        proposed=grid[0],
        test=12,
        initial_training=4,
        extra_purchases=len(result.positions),
        total=16 + len(result.positions),
        decision=grid[0] if result.passed else None,
        audit_status=result.status,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, choices=[2, 3], default=2)
    p.add_argument("--g", type=float, default=0.05)
    p.add_argument("--review", action="store_true")
    p.add_argument("--population", action="store_true")
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    if args.population:
        if args.review or args.g != 0.05 or args.k != 2:
            p.error("the population example fixes its own four combinations and tolerance")
        trace = population_example(args.seed)
    else:
        trace = example(args.seed, k=args.k, g=args.g, reviews=args.review)
    if args.trace:
        args.trace.parent.mkdir(exist_ok=True, parents=True)
        args.trace.write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in trace.items() if k != "queries"}, indent=2))


if __name__ == "__main__":
    main()
