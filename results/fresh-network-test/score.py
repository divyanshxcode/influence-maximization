"""Paired, time-respecting diffusion along recorded contacts.

Each initially selected person counts once, even when absent from the future
window. Each later event is one potential transmission. All contacts sharing
a timestamp observe the state at the start of that timestamp.
"""
import numpy as np


def score(events, seed_sets, undirected, p=0.1, trials=256, seed=42):
    """Return one integer reach vector per method, using identical random worlds."""
    if not 0 <= p <= 1 or trials < 1:
        raise ValueError("p must be in [0, 1] and trials must be positive")
    rows = np.asarray(events)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("events must have columns source, destination and timestamp")
    if rows.size and not np.issubdtype(rows.dtype, np.integer):
        raise TypeError("events must contain integer identifiers and timestamps")

    # Use a canonical event order so reordering the input has no effect.
    src, dst, times = rows.T
    if undirected:
        src, dst = np.minimum(src, dst), np.maximum(src, dst)
    order = np.lexsort((dst, src, times))
    rows = np.column_stack((src[order], dst[order], times[order])).tolist()

    # Each Python integer is a bitset of trials. The same live-contact mask
    # serves all methods, and both directions of a face-to-face encounter.
    rng = np.random.default_rng(seed)
    contacts = []
    for offset in range(0, len(rows), 1024):
        size = min(1024, len(rows) - offset)
        live = rng.random((size, trials)) < p
        packed = np.packbits(live, axis=1, bitorder="little")
        contacts.extend(int.from_bytes(row.tobytes(), "little") for row in packed)

    all_trials = (1 << trials) - 1
    byte_count = (trials + 7) // 8
    results = {}
    for method, seeds in seed_sets.items():
        reached = {int(node): all_trials for node in seeds}
        pending = {}
        previous_time = None
        for (source, target, timestamp), live in zip(rows, contacts):
            if timestamp != previous_time:
                reached.update(pending)
                pending.clear()
                previous_time = timestamp
            forward = reached.get(source, 0) & live
            if forward:
                pending[target] = pending.get(target, reached.get(target, 0)) | forward
            if undirected:
                reverse = reached.get(target, 0) & live
                if reverse:
                    pending[source] = pending.get(source, reached.get(source, 0)) | reverse
        reached.update(pending)

        packed = b"".join(bits.to_bytes(byte_count, "little") for bits in reached.values())
        by_node = np.frombuffer(packed, dtype=np.uint8).reshape(len(reached), byte_count)
        counts = np.unpackbits(by_node, axis=1, count=trials, bitorder="little").sum(axis=0)
        results[method] = counts.astype(np.int64)
    return results


def self_test():
    rows = np.array([[2, 3, 1], [1, 2, 1], [3, 4, 2]], dtype=int)
    seeds = {"A": [1, 99], "B": [1, 99], "C": [2], "empty": []}
    no_transmission = score(rows, seeds, False, p=0, trials=13)
    assert all(np.all(no_transmission[k] == len(v)) for k, v in seeds.items())
    certain = score(rows, seeds, False, p=1, trials=13)
    assert np.all(certain["A"] == 3) and np.all(certain["C"] == 3)
    assert np.all(certain["empty"] == 0)
    paired = score(rows, seeds, False, trials=13)
    assert np.array_equal(paired["A"], paired["B"])
    reordered = score(rows[::-1], seeds, False, trials=13)
    assert all(np.array_equal(paired[k], reordered[k]) for k in seeds)
    one_contact = np.array([[1, 2, 1]])
    symmetric = score(one_contact, {"one": [1], "two": [2]}, True, p=.4, trials=256)
    assert np.array_equal(symmetric["one"], symmetric["two"])
    assert set(symmetric["one"]) == {1, 2}
    directed = score(one_contact, {"two": [2]}, False, p=1)
    assert np.all(directed["two"] == 1)
    empty = score(np.empty((0, 3), dtype=int), {"a": [100, 100]}, False, trials=3)
    assert empty["a"].tolist() == [1, 1, 1]

    # Check bit packing and timestamp handling against a literal scalar simulator.
    events = np.array([[1, 2, 1], [2, 3, 1], [2, 3, 2], [3, 4, 3], [1, 4, 4]])
    trials = 37
    for undirected in (True, False):
        actual = score(events, {"a": [1, 9]}, undirected, p=.61, trials=trials)["a"]
        draws = np.random.default_rng(42).random((len(events), trials))
        expected = []
        for trial in range(trials):
            active = {1, 9}
            for timestamp in np.unique(events[:, 2]):
                new = set()
                for i in np.flatnonzero(events[:, 2] == timestamp):
                    u, v, _ = events[i]
                    if draws[i, trial] < .61:
                        if u in active:
                            new.add(v)
                        if undirected and v in active:
                            new.add(u)
                active.update(new)
            expected.append(len(active))
        assert actual.tolist() == expected


if __name__ == "__main__":
    self_test()
    print("All temporal scoring checks passed.")
