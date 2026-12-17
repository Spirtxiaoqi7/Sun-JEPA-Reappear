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
    trials = rows("trials.csv")
    groups = group(trials, "stage", "model", "split")
    check(len(trials) == 481 and len(groups) == 27, "denominator")
    flags = {(r["stage"], r["model"], r["split"], r["episode"]): r["after_hit_500"][1:]
             for r in rows("release_flags.csv")}
    seen = set()
    for key, block in groups.items():
        check(len({r["episode"] for r in block}) == len(block), key)
        for r in block:
            hit = bool(r["at_pass"])
            check(hit == bool(int(r["success"])), key)
            if hit:
                check(int(r["at_pass"]) <= int(r["steps"]), key)
            if r["strict"]:
                k = key + (r["episode"],)
                f = flags.get(k, "")
                if hit:
                    seen.add(k)
                check(len(f) == int(r["observed_extra"]) == (500 if hit else 0), k)
                check(set(f) <= {"0", "1"}, k)
                count = f[-250:].count("1")
                check(count == int(r["qualified_last250"]), k)
                check((count == 250) == bool(int(r["strict"])), k)
        passed = sum(int(r["success"]) for r in block)
        lifted = sum(bool(r["at_lift_gt3cm"]) for r in block)
        stable = sum(int(r["strict"]) for r in block) if block[0]["strict"] else "-"
        print(*key, f"passed={passed}/{len(block)} lift={lifted} hold={stable}")
    check(seen == set(flags), "missing release trace")
    for mode in ("replay", "replay_render"):
        for split, expected in (("train", 9), ("test", 10)):
            g = groups[mode, "recorded", split]
            check(sum(int(r["success"]) for r in g) == expected, mode)
            check(len(g) == 10 and all(r["at_lift_gt3cm"] for r in g), mode)
    for k, block in groups.items():
        if k[0] == "direct":
            check(all(int(r["commands"]) == 800 and not r["at_pass"]
                      and not r["at_lift_gt3cm"] for r in block), k)
        if k[0] == "scratch" and k[2] == "fresh":
            check({int(r["episode"]) for r in block} == set(range(80, 110)), k)
            check({int(r["seed"]) for r in block} == set(range(20265000, 20265030)), k)
            check(sum(int(r["success"]) for r in block) == int(k[1] == "ten_color"), k)
            check(all(int(r["strict"]) == 0 for r in block), k)
    check(sum(int(r["success"]) for r in groups["scratch", "joint", "train"]) == 3, "scratch")
    for part, n in (("w192", 2000), ("w280", 2000), ("scratch", 1800)):
        trace = rows(f"train_{part}.csv")
        check([int(r["step"]) for r in trace] == list(range(1, n + 1)), part)
        for r in trace:
            if part == "scratch":
                loss = float(r["action_mse"]) + .05 * float(r["adjacent_mse"])
                loss += .015 * float(r["sigreg"]) + .01 * float(r["gap"]) ** 2
                near(loss, r["total"], 2e-5)
            else:
                loss = float(r["task_loss"]) + .015 * float(r["sigreg_loss"])
                near(loss + .01 * float(r["capacity_gap"]) ** 2, r["loss"], 2e-5)
    print("OK: 481 grouped trials, 19 release traces, 5800 updates.")


if __name__ == "__main__":
    verify()
