"""Read the released numeric tables only. Standard library, no arguments."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import math
import statistics

ROOT = Path(__file__).resolve().parent


def read(name, n):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == n, (name, len(rows), n)
    return rows


def count(rows, key="success"):
    return sum(int(r[key]) for r in rows)


def where(rows, **filters):
    return [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]


def paired(rows):
    index = {(r["suite"], r["task"], r["start"]): r for r in rows}
    assert len(index) == len(rows)
    return index


def same(x, y):
    return all(x[k] == y[k] for k in ("input_group", "state_group"))


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for line in (ROOT / "data.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        assert name == Path(name).name and name.endswith(".csv")
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name

    roll = read("rollouts", 1344)
    for r in roll:
        assert 0 < int(r["steps"]) <= int(r["limit"])
        assert r["success"] in ("0", "1")
    std = where(roll, test="standard", retry=0)
    assert len(std) == 840
    right = paired(where(std, model="full40", condition="right"))
    assert len(right) == 120
    models = dict(full40=68, no_cka40=54, no_forward40=66, bc40=69, frame_align40=23)
    for model, expected in models.items():
        rows = where(std, model=model, condition="right")
        test = paired(rows)
        assert test.keys() == right.keys() and count(rows) == expected
        assert all(same(v, test[k]) for k, v in right.items())
        parts = {s: count(where(rows, suite=s)) for s in sorted(set(r["suite"] for r in rows))}
        assert len(parts) == 4 and all(len(where(rows, suite=s)) == 30 for s in parts)
        print(model, count(rows), "/120", parts)
        if model == "bc40":
            pairs = Counter((int(r["success"]), int(test[k]["success"])) for k, r in right.items())
            assert pairs == {(1, 0): 19, (0, 1): 20, (1, 1): 49, (0, 0): 32}
    bad = paired(where(std, condition="wrong"))
    again = paired(where(roll, retry=1))
    missing = {k for k in right if not same(right[k], bad[k])}
    assert missing == again.keys() and len(missing) == 12
    assert all(same(right[k], again[k]) for k in missing)
    assert count(bad.values()) == count({**bad, **again}.values()) == 4
    empty = where(std, condition="empty")
    assert len(empty) == 120 and count(empty) == 0
    branch = [r for r in where(roll, test="branch") if 34 <= int(r["start"]) <= 43]
    for m, n in zip(models, [10, 8, 6, 7, 0]):
        g = where(branch, model=m, condition="right")
        complete = 0
        for d in range(34, 44):
            triple = where(g, start=d)
            assert len(triple) == 3 and {r["task"] for r in triple} == {"1", "7", "8"}
            assert all(same(triple[0], x) for x in triple)
            complete += count(triple) == 3
        assert complete == n
        print(m, "matched triples", complete, "/10")
    for arm, n in zip(("right", "near", "verb", "zh"), (30, 18, 3, 0)):
        rows = where(branch, model="full40", condition=arm)
        assert len(rows) == 30 and count(rows) == n
    for arm, n in zip(("mixp01", "mixp10", "mixh00", "mixh01", "mixh11", "mixh10"), (0, 10, 10, 0, 0, 10)):
        g = where(roll, model="full40", condition=arm)
        assert len(g) == 10 and count(g) == n
    sw = [r for r in where(roll, test="switch") if r["start"] != "20"]
    assert (len(sw), count(sw, "hand_returns_2cm"), count(sw, "plate_returns_2cm")) == (10, 8, 0)
    bowls = read("bowls", 160)
    for m, extra, expected in (("full40", False, (17, 2, 1)), ("bc40", False, (30, 14, 14)), ("full40", True, (2, 0, 0))):
        rows = [r for r in where(bowls, model=m) if (int(r["start"]) >= 34) == extra]
        ab = [{(r["task"], r["start"]): r for r in where(rows, target=i)} for i in [1, 2]]
        a, b = ab
        assert a.keys() == b.keys() and len(a) == (20 if extra else 30)
        assert all(same(a[k], b[k]) for k in a)
        both = sum(a[k]["success"] == b[k]["success"] == "1" for k in a)
        assert (count(a.values()), count(b.values()), both) == expected
        print(m, "bowls", expected, "of", len(a))
    timing = read("timing", 1120)
    assert count(timing, "pairs") == count(timing, "q7_lag1_exact_frames") == 188539
    assert count(timing, "q7_lag0_exact_frames") == 0
    assert len(read("original_models", 5)) == 5
    old = read("original_training", 115)
    for model in models:
        assert [int(r["step"]) for r in where(old, model=model)] == [1, *range(100, 2201, 100)]
    offline = read("offline", 1600)
    reversal = read("reversal", 5040)
    for p in read("probes", 10):
        first = int(p["first_demo"])
        rows = [r for r in where(offline, model=p["model"]) if first <= int(r["demo"]) < first + 4]
        assert len(rows) == 160 and count(rows, "windows") == 960
        assert all((int(r["shifted_task"]) - int(r["task"])) % 10 == 5 for r in rows)
        print(p["model"], first, "MAE6", *(round(statistics.mean(float(r["mae6_"+t]) for r in rows), 6) for t in ("right", "shifted")))
        q = where(reversal, model=p["model"], condition="lexical", first_demo=first)
        assert len(q) == int(p["n"]) == 180
        assert len(set((x["suite"], x["task"], x["demo"], x["tick"]) for x in q)) == int(p["unique_states"])
        neg = [x for x in q if float(x["action_cos"]) < 0]
        motor = [x for x in neg if float(x["negative_dot"]) < 0]
        assert len(neg) == int(p["opposite_action"]) and len(motor) == int(p["motor"])
        assert sum(float(x["positive_dot"]) > 0 for x in motor) == int(p["both_directions"])
        assert sum(float(x["latent_cos"]) < 0 for x in q) == int(p["latent"])
    latency = read("latency", 300)
    print("Forward ms", *(round(statistics.mean(float(r[c]) for r in latency), 3) for c in ("eager_ms", "graph_ms")))
    for r in read("tempo", 7680):
        test = (float(r["cos_fast_to_base"]) > 0.70 and float(r["cos_slow_to_base"]) > 0.70
                and float(r["norm_fast"]) > 1.03 * float(r["norm_slow"]))
        assert int(r["hit"]) == int(test)
    for r in read("synthetic", 13):
        total = sum(int(r[k]) for k in ("shape1", "color1", "rel_lr", "quadrant", "motion"))
        assert total == int(r["total_of_3840"]) and math.isclose(total/3840, float(r["average_accuracy"]))
    notes = read("aligned_status", 9)
    assert set(r["evaluation"] for r in notes) == {"not_run"}
    assert where(notes, run="A3073")[0]["confirmed_updates"] == "400"
    trace = read("aligned_steps", 4400)
    f, a = read("aligned_models", 2)
    for field in ("init_sha256", "order_sha256", "windows", "current_unique", "current_pairs", "steps", "batch", "policy_params"):
        assert f[field] == a[field]
    for run in (f, a):
        tr = where(trace, run=run["run"])
        assert [int(r["step"]) for r in tr] == list(range(1, 2201))
        assert float(tr[-1]["cumulative_s"]) == float(run["training_s"])
        assert int(run["total_pairs"]) == int(run["current_pairs"]) + int(run["aux_pairs"])
        assert sum(int(run["stride_"+s]) for s in ("2","5","8")) == int(run["windows"]) == 281600
    print("Aligned F/A training time ratio", round(float(f["training_s"])/float(a["training_s"]), 5))
    print("PASS - published tables only. No aligned rollout scores.")


if __name__ == "__main__":
    verify()
