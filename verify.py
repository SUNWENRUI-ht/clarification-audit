"""Check the published aggregates with Python's standard library."""
import csv
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
SIZES = {"SGD": 1266, "DSTC2": 660, "Sim-M": 163}
SCORERS = ("ExtraTrees", "LightGBM", "Cross-encoder", "BGE ridge",
           "Direct prompt", "Gain prompt")


def require(condition, context):
    if not condition:
        raise ValueError(f"Check failed for {context}")


def read(name, extra=()):
    rows = {}
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ("dataset", "model") + extra)
            require(key not in rows, ("duplicate", key))
            rows[key] = row
    return rows


def fewer(row):
    return int(row["win_C"]) < int(row["raw_C"])


def reversal(row):
    return fewer(row) and float(row["win_L"]) > float(row["raw_L"])


def check_pair(key, row):
    for policy in ("raw", "win"):
        require(0 <= int(row[policy + "_C"]) <= 2 * int(row["n"]), key)
        loss = float(row[policy + "_L"])
        require(math.isfinite(loss) and loss >= 0, key)
    require(int(row["reversal"]) == reversal(row), (key, "reversal"))


def main():
    full = read("full")
    sampling = read("sampling", ("scheme",))
    deleted = read("deletions", ("budget",))
    require(set(full) == {(d, m) for d in SIZES for m in SCORERS}, "full grid")
    cases = {k for k, r in full.items() if reversal(r)}
    for key, row in full.items():
        check_pair(key, row)
        require(int(row["n"]) == SIZES[key[0]], key)
        for policy in ("raw", "win"):
            require(0 <= int(row[policy + "_bad"]) <= int(row[policy + "_C"]), key)
            net = float(row[policy + "_positive"]) - float(row[policy + "_L"])
            # All three displayed sums were rounded independently to nine decimals.
            require(math.isclose(net, float(row[policy + "_D"]),
                                 rel_tol=0, abs_tol=2e-9), (key, "signed sum"))

    require(set(sampling) == {k + (s,) for k in full for s in ("field", "cluster")},
            "sampling grid")
    for key, row in sampling.items():
        total, a, b, both = (int(row[k]) for k in ("draws", "fewer", "higher", "both"))
        require(total == 2000 and 0 <= a <= total and 0 <= b <= total, key)
        require(max(0, a + b - total) <= both <= min(a, b), key)
        require(math.isclose(both / total, float(row["frequency"]),
                             rel_tol=0, abs_tol=1e-9), (key, "frequency"))

    require(set(deleted) == {k + (b,) for k in cases for b in ("rate", "count")},
            "targeted deletions")
    for key, row in deleted.items():
        check_pair(key, row)
        original = full[key[:2]]
        require(int(row["n"]) + 1 == int(original["n"]) == int(row["all_rate"]), key)
        require(0 <= int(row["survive_rate"]) <= int(row["all_rate"]), key)
        if key[2] == "count":
            require(row["asked"] == original["asked"], (key, "fixed quota"))
            require(row["survive_rate"] == deleted[key[:2] + ("rate",)]["survive_rate"], key)

    stable = sum(fewer(r) for r in full.values())
    lower_net = sum(float(full[k]["win_D"]) < float(full[k]["raw_D"]) for k in cases)
    higher_start = sum(float(full[k]["win_G"]) > float(full[k]["raw_G"]) for k in cases)
    require((stable, len(cases), lower_net, higher_start) == (17, 5, 5, 3), "summary")
    print(f"Fewer changed selections: {stable}/{len(full)}")
    print(f"Greater downside in those comparisons: {len(cases)}/{stable}")
    print(f"Among reversals: {lower_net} lower signed sums, {higher_start} higher starting means")
    print("Reversals after removing the leading competitor (all three collections)")
    for rule in ("rate", "count"):
        kept = sum(reversal(deleted[k + (rule,)]) for k in cases)
        print(f"  Fixed {rule}: {kept}/{len(cases)}")
    print(f"Checked {len(sampling)} sampling summaries.")



def check_additions():
    band = read("band", ("rule",))
    full = read("full")
    require(set(band) == {k + (b,) for k in full for b in ("mean", "window", "minimax")},
            "band comparison grid")
    for key, base in full.items():
        for metric in ("G", "C", "L", "D"):
            require(float(base["win_" + metric]) == float(band[key + ("window",)][metric]),
                    (key, metric))
    for rule in ("window", "mean"):
        better = adverse = 0
        for key in full:
            a, b = band[key + ("minimax",)], band[key + (rule,)]
            require((a["scores"], a["k"], a["n"]) == (b["scores"], b["k"], b["n"]), key)
            require(float(a["R"]) <= float(b["R"]) + 1e-9, (key, "regret"))
            if float(a["R"]) < float(b["R"]) - 1e-9:
                better += 1
                adverse += int(float(a["L"]) > float(b["L"]) + 1e-9)
        print(f"Versus {rule}: lower score deficit in {better}/18, higher loss in {adverse}/{better} of these.")
    with (RESULTS / "screen.csv").open(encoding="utf-8", newline="") as f:
        counts = {r["comparison"]: (int(r["pass"]), int(r["flag"])) for r in csv.DictReader(f)}
    a, b = counts["initial_same"]
    c, d = counts["initial_uncertain"]
    total = a + b + c + d
    require(total == 536 and counts["constructed_mismatch"] == (0, 16), "screen counts")
    observed = (a + d) / total
    expected = ((a + b) * (a + c) + (c + d) * (b + d)) / total ** 2
    require(expected < 1 and observed == expected, "model agreement")
    print(f"Observed agreement {observed:.2%}, expected {expected:.2%}, kappa {(observed-expected)/(1-expected):.3f}")


if __name__ == "__main__":
    main()
    check_additions()
