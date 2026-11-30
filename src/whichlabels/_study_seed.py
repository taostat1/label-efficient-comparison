"""Deterministic random streams for the manuscript experiments."""

import hashlib
import struct

import numpy as np


ROOT_SEED = 42


def study_seed(name, *indices):
    """Return the integer seed for a named stream and integer replicate indices."""
    namespace = struct.unpack("<4I", hashlib.blake2s(name.encode("ascii"), digest_size=16).digest())
    sequence = np.random.SeedSequence(ROOT_SEED, spawn_key=(*namespace, *indices))
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def protocol_rng(stream_id):
    """Give each numbered stream in the experimental protocols a new realization."""
    if isinstance(stream_id, (list, tuple, np.ndarray)):
        stream_id = np.random.SeedSequence(stream_id)
    if isinstance(stream_id, np.random.SeedSequence):
        keys = stream_id.generate_state(4).tolist()
        return np.random.default_rng(study_seed("registered-sequence", *keys))
    stream_id = int(stream_id)
    return np.random.default_rng(study_seed("registered-protocol", stream_id & 0xffffffff, stream_id >> 32))
