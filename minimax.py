"""Fixed-band minimax regret under a single coordinate edit, Python 3.10+.

Each row of scores is one possible wording for every candidate. The first
row need not be the current wording. The current scores also belong to the
uncertainty set. Exactly half the candidates must be selected.

Use integer ratios of binary64 inputs to avoid round-off in threshold tests.
No training data or reply values enter this function.
"""
from math import isfinite


def solve(scores, current, tie_keys=None):
    """Return (selected zero-based indices, worst score shortfall).

    scores has shape (number of variants, 2*w), current has length 2*w.
    Lower, unique tie keys win. The default is the input order.
    """
    x = tuple(map(float, current))
    size = len(x)
    rows = [x] + [tuple(map(float, row)) for row in scores]
    keys = tuple(range(size) if tie_keys is None else tie_keys)
    if size % 2 or any(len(row) != size for row in rows):
        raise ValueError("The band must have even width and rows of equal length")
    if len(keys) != size or len(set(keys)) != size:
        raise ValueError("Supply one distinct tie key per candidate")
    if any(not isfinite(v) for row in rows for v in row):
        raise ValueError("All scores must be finite")
    if not size:
        return (), 0.0

    # Only the two extreme edits of each candidate can determine regret.
    low, high = zip(*((min(column), max(column)) for column in zip(*rows)))
    scale = max(v.as_integer_ratio()[1] for row in (x, low, high) for v in row)

    def scaled(values):
        for v in values:
            a, b = v.as_integer_ratio()
            yield a * (scale // b)

    x, low, high = [tuple(scaled(row)) for row in (x, low, high)]
    w = size // 2
    order = sorted(range(size), key=lambda i: (-x[i], keys[i]))
    priority = sorted(range(size), key=keys.__getitem__)
    nominal = sum(x[i] for i in order[:w])
    omit = [0] * size
    take = [0] * size
    for rank, i in enumerate(order):
        t = x[order[w if rank < w else w - 1]]
        omit[i] = max(high[i], t) - max(x[i], t)
        take[i] = max(t - low[i], 0) - max(t - x[i], 0)

    best = None
    for tau in sorted({0, *omit, *take}):
        chosen = {i for i in order if omit[i] > tau}
        excluded = {i for i in order if take[i] > tau}
        if chosen & excluded or max(len(chosen), len(excluded)) > w:
            continue
        for i in order:
            if len(chosen) == w:
                break
            if i not in excluded:
                chosen.add(i)
        total = sum(x[i] for i in chosen)
        key = (nominal - total + tau, -total,
               tuple(keys[i] for i in priority if i in chosen))
        if best is None or key < best:
            best = key
            answer = tuple(i for i in range(size) if i in chosen)
    return answer, best[0] / scale


if __name__ == "__main__":
    print(solve([[6, 5], [0, 5], [6, 9]], [6, 5]))
