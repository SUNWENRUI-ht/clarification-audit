"""Check the published rule by enumerating sets and scenarios on small inputs."""
import itertools
import random
import unittest
from minimax import solve


def oracle(scores, current, tie):
    n = len(current)
    w = n // 2
    scenarios = [current]
    for i in range(n):
        for row in scores:
            scenarios.append(current[:i] + [row[i]] + current[i+1:])
    opt = [sum(sorted(z, reverse=True)[:w]) for z in scenarios]

    def key(chosen):
        worst = max(v - sum(z[i] for i in chosen) for v, z in zip(opt, scenarios))
        return worst, -sum(current[i] for i in chosen), tuple(sorted(tie[i] for i in chosen))

    best = min(itertools.combinations(range(n), w), key=key)
    return best, key(best)[0]


class TestBand(unittest.TestCase):
    def test_enumeration(self):
        rng = random.Random(20261218)
        for w in range(1, 6):
            n = 2 * w
            for _ in range(100):
                scores = [[rng.randrange(-8, 9) / 4 for i in range(n)] for j in range(3)]
                current = [rng.choice(scores)[i] for i in range(n)]
                tie = rng.sample(range(n), n)
                self.assertEqual(solve(scores, current, tie), oracle(scores, current, tie))

    def test_scenarios(self):
        self.assertEqual(solve([[6, 5], [0, 5], [6, 9]], [6, 5]), ((1,), 1.0))
        self.assertEqual(solve([[1, 1]], [1, 1], [3, 0]), ((1,), 0.0))
        self.assertEqual(solve([], []), ((), 0.0))
        self.assertEqual(solve([[0, 5]], [6, 5]), ((1,), 1.0))

    def test_invalid_inputs(self):
        for args in [([], [1]), ([], [1, 2], [2, 2]), ([[1]], [2, 3]), ([], [1, float('nan')])]:
            with self.assertRaises(ValueError):
                solve(*args)


if __name__ == "__main__":
    unittest.main()
