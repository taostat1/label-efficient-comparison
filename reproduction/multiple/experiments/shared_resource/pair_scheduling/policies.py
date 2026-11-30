"""Decisions and sampling requests based only on public or purchased data."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


MODES = ("original", "no_elimination", "dominance", "selection_dominance",
         "soft_same", "soft_selection", "bracket", "nominate")


def edge(i, j):
    return (i, j) if i < j else (j, i)


@dataclass
class Request:
    pairs: tuple = ()
    choice: int | None = None
    fallback: bool = False


class Policy:
    def __init__(self, mode, upper, g, alpha):
        if mode not in (*MODES,"first_batch","focus_g","all_g"):
            raise ValueError(mode)
        k = len(upper)
        self.mode, self.g, self.k = mode, g, k
        self.alpha2 = alpha / (k * (k - 1) // 2)
        if mode in ("selection_dominance", "soft_selection", "first_batch", "focus_g", "all_g"):
            self.alpha2 = min(2 * alpha / (k - 1), np.nextafter(1., 0.))
        if mode == "nominate":
            self.alpha2 = min(2 * alpha, np.nextafter(1., 0.))
        self.margin = 0. if mode in ("dominance", "selection_dominance", "soft_selection", "first_batch") else g
        self.active = list(range(k))
        self.reference = min(self.active, key=lambda i: (max(upper[i]), sum(upper[i]), i))
        self.gone = []
        self.initial = True
        self.joint_first_batch = mode in ("first_batch","focus_g")
        self.depth = (k - 1).bit_length()
        self.level = 1
        self.round = [(i, 0.) for i in range(k)]
        self.winners = {}

    def next(self, upper, guess, remaining):
        if self.initial:
            self.initial = False
            public = [i for i in self.active if max(upper[i]) <= self.g]
            if public:
                return Request(choice=min(public))
        if self.mode == "bracket":
            return self.bracket(upper, remaining)
        if self.mode == "nominate":
            i = self.reference
            rivals = [j for j in self.active if j != i and upper[i,j] > self.g]
            if not rivals:
                return Request(choice=i)
            if any(-upper[j,i] > self.g for j in rivals):
                return Request(fallback=True)
            pairs = tuple(edge(i,j) for j in rivals if edge(i,j) in remaining)
            return Request(pairs=pairs, fallback=not pairs)

        if self.mode != "no_elimination":
            lost = [i for i in self.active if any(-upper[j,i] > self.margin for j in self.active)]
            self.gone.extend(lost)
            self.active = [i for i in self.active if i not in lost]
        good = [i for i in self.active if all(upper[i,j] <= self.g for j in self.active)]
        if good:
            return Request(choice=min(good))
        if self.joint_first_batch:
            self.joint_first_batch = False
            pairs = tuple(e for e in combinations(self.active,2) if e in remaining)
            return Request(pairs=pairs, fallback=not pairs)
        if self.mode in ("soft_same", "soft_selection", "first_batch","focus_g"):
            ranked = sorted(self.active, key=lambda i: (
                max(guess[i,j] for j in self.active), max(upper[i,j] for j in self.active), i))
            for i in ranked:
                pairs = tuple(edge(i,j) for j in self.active
                              if upper[i,j] > self.g and edge(i,j) in remaining)
                if pairs:
                    return Request(pairs=pairs)
            return Request(fallback=True)
        pairs = tuple(e for e in combinations(self.active, 2) if e in remaining)
        return Request(pairs=pairs, fallback=not pairs)

    def bracket(self, upper, remaining):
        # A subtree representative carries an upper bound on regret in that subtree.
        while len(self.round) > 1:
            waiting = []
            for p in range(0, len(self.round), 2):
                if p in self.winners:
                    continue
                i, ri = self.round[p]
                if p + 1 == len(self.round):
                    self.winners[p] = (i, ri)
                    continue
                j, rj = self.round[p+1]
                new_i = max(ri, np.nextafter(upper[i,j]+rj, np.inf))
                new_j = max(rj, np.nextafter(upper[j,i]+ri, np.inf))
                radius, chosen = min((new_i,i), (new_j,j))
                if radius <= self.g * self.level / self.depth:
                    self.winners[p] = (chosen, radius)
                elif edge(i,j) in remaining:
                    waiting.append(edge(i,j))
                else:
                    return Request(fallback=True)
            if waiting:
                return Request(pairs=tuple(waiting))
            self.round = [self.winners[p] for p in sorted(self.winners)]
            self.winners = {}
            self.level += 1
        return Request(choice=self.round[0][0])
