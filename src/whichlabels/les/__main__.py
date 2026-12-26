"""A self-contained run of both LES procedures on one simulated table."""

from argparse import ArgumentParser
import numpy as np
from . import select
from .simulation import synthetic


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--g", type=float, default=0.005)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--rep", type=int, default=0)
    args = p.parse_args()
    c, w, m, y, training = synthetic(args.rep)
    logits = -2 * len(y) * w
    decisions = []
    for adaptive in (False, True):

        def read(i):
            return int(y[i] > 0)

        choice = select(
            logits,
            read,
            (m + 1) / 2,
            training=training,
            g=args.g,
            delta=args.delta,
            adaptive=adaptive,
            panel_size=np.inf,
            seed=args.rep,
        )
        decisions.append(choice)
    # Open all validation answers for retrospective reporting only.
    loss = c + w @ y
    print(f"33 fitted rules | {training} training labels | {len(y)} validation trials")
    for label, out in zip(("Fixed", "Adaptive"), decisions):
        print(
            f"{label}: model {out.choice}, {len(out.reviews)} reviews, "
            f"{out.total} labels total, v={out.tolerance:.6f}, "
            f"validation excess={loss[out.choice]-loss.min():.6f}"
        )


if __name__ == "__main__":
    main()
