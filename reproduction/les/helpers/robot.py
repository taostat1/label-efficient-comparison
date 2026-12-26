"""ViFailback measurements and task splits."""

import views as v
import hashlib, numpy as np
from functools import lru_cache
from numpy.random import default_rng


@lru_cache(maxsize=1)
def groups():
    group = np.arange(len(v.TASK))
    for fn in ("state.npy", "vision.npy"):
        a = np.load(v.ROBOT / fn, mmap_mode="r")
        seen = {}
        for i, x in enumerate(a):
            key = hashlib.sha256(x.tobytes()).digest()
            if key in seen:
                j = seen[key]
                assert v.TASK[i] == v.TASK[j]
                group[group == group[i]] = group[j]
            else:
                seen[key] = i
    assert len(np.unique(group)) == 5119
    return group, {
        t: [np.flatnonzero(group == g) for g in np.unique(group[v.TASK == t])]
        for t in np.unique(v.TASK)
    }
