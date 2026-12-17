"""Recalculate the accompanying measurements offline. Standard library only."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(name):
    return json.loads((ROOT / name).read_bytes())


def check(test, why):
    if not test:
        raise ValueError(why)


def near(value, expected, tolerance=1e-7):
    check(math.isclose(float(value), float(expected), abs_tol=tolerance, rel_tol=tolerance),
          f"{value} != {expected}")


def group(data, *fields):
    result = defaultdict(list)
    for r in data:
        result[tuple(r[k] for k in fields)].append(r)
    return result


def digest(path):
    # Git may use CRLF on checkout. All released text has canonical LF.
    raw = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def manifest():
    lines = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        signature, name = line.split("  ", 1)
        check((ROOT / name).resolve().is_relative_to(ROOT), "outside release")
        check(digest(name) == signature, f"hash mismatch: {name}")
    check(len(lines) > 2, "empty manifest")
    print(f"{len(lines)} files verified (SHA-256, LF).")



def verify():
    manifest()
    cases = {r["case"]: r for r in rows("cases.csv")}
    obs = group(rows("observations.csv"), "case")
    contacts = group(rows("contacts.csv"), "case")
    check(len(cases) == len(obs) == len(contacts) == 23, "case ids")
    for name, record in cases.items():
        steps = obs[name,]
        check([int(r["step"]) for r in steps] == list(range(int(record["n"]))), name)
        ticks = [int(c["tick"]) for c in contacts[name,]]
        check(ticks == sorted(set(ticks)) and ticks[-1] <= int(record["physics_steps"]), name)
        for t in contacts[name,]:
            check(all(0 <= int(v or 0) <= 15 for k, v in t.items() if "mask" in k), name)
    for tag, n, success in [("stress", 12, 4), ("handover", 8, 0), ("repeat", 1, 0), ("clear_only", 2, 1)]:
        g = [r for r in cases.values() if r["source_group"] == tag]
        check((len(g), sum(int(r["success"]) for r in g)) == (n, success), tag)
        print(f"{tag}: original environment score {success}/{n}")
    a, b, control = [obs[n,] for n in ("branch_a", "branch_b", "branch_a_repeat")]
    check(cases["branch_a"]["cmd_signature"] == cases["branch_a_repeat"]["cmd_signature"], "repeat")
    check(all(all(u[k] == v[k] for k in u if k != "case") for u, v in zip(a, control)), "steps")
    axes = ["lx_mm", "ly_mm", "lz_mm", "rx_mm", "ry_mm", "rz_mm"]
    distances = [math.dist([float(r[k]) for k in axes], [float(t[k]) for k in axes]) / 10
                 for r, t in zip(a, b)]
    print(f"Branch pair, six-coordinate distance in cm: mean={statistics.mean(distances):.4f}, max={max(distances):.4f}")
    for key in ("branch_a", "branch_b"):
        r = cases[key]
        near(r["green_start_x_m"], r["green_end_x_m"])
        check(abs(float(r["red_start_x_m"]) - float(r["red_end_x_m"])) > .2, key)
    roller = [obs["grab_roller_" + k,] for k in ("forward", "reverse", "clear_only")]
    check(all(len({r[i]["command_digest"] for r in roller}) == 1 for i in range(35)), "roller switching")
    frames = rows("video_color_measurements.csv")
    check(len(frames) == 107 * 2 * 2 * 3, "video")
    for k, g in group(frames, "panel", "channel", "threshold").items():
        check([int(r["frame"]) for r in g] == list(range(107)), k)
        if k[2] == "65":
            print("Panel", k[0], ("red", "green")[int(k[1])], "centroid x (px)",
                  [round(int(r["sum_x"]) / int(r["pixels"]), 2) for r in (g[0], g[-1])])

    elements = group(rows("output_differences.csv"), "case", "step", "condition")
    probes = rows("interventions.csv")
    check(len(probes) == len(elements) == 60, "probes")
    for r in probes:
        key = (r["case"], r["step"], r["condition"])
        g = elements[key]
        check([(int(v["chunk_step"]), int(v["channel"])) for v in g]
              == [(i, j) for i in range(8) for j in range(14)], key)
        a = [float(v["abs_change"]) for v in g]
        check(sum(x != 0 for x in a) == int(r["count_changed"]), key)
        check(sum(x != 0 for x in a[:14]) == int(r["count_changed_first"]), key)
        near(max(a), r["absolute_max"])
        near(statistics.mean(a), r["absolute_mean"])
        near(math.hypot(*a), r["l2"], 1e-6)
    totals = group(probes, "condition")
    for r in rows("intervention_summary.csv"):
        key = r["variant"]
        g = totals[key,]
        changed = sum(int(t["count_changed"]) for t in g)
        expected = {"zero_future_queries": 1106, "zero_visual_features": 978}.get(key, 0)
        check(len(g) == 10 and changed == int(r["changed"]) == expected, key)
        near(statistics.mean(float(t["absolute_mean"]) for t in g), r["mae"])
        print(f"{key}: {changed}/1120 changed")
    print("OK: 23 cases, 60 inference conditions and 6720 output differences.")


if __name__ == "__main__":
    verify()
