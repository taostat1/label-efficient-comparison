"""Recompute the signed-score and task-weight calculations, then check all cells."""

from pathlib import Path
import pandas as pd
from check_order import order, sets
from check_shift import rectangle, direction


def verify(name, actual):
    expected = pd.read_csv(Path(__file__).with_name("expected") / (name + ".csv"))
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_exact=False,
        rtol=1.0e-7,
        atol=1.0e-10,
    )
    print(f"{name}: {len(actual)} rows checked")


if __name__ == "__main__":
    verify("paired_bounds", pd.DataFrame([order(plan, d) for plan, d in sets()]))
    verify("rectangle", rectangle())
    verify("direction", direction())
