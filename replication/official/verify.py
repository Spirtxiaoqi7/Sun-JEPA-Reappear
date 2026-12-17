"""Recalculate the accompanying measurements offline. Standard library only."""
import csv
import random
import sys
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



def verify_trials():
    data = rows("trials.csv")
    runs = rows("runs.csv")
    keys = "task model scope train_seed list_seed condition".split()
    by_run = group(data, *keys)
    check(len(data) == 22820 and len(by_run) == len(runs) == 230, "trial count")
    for r in runs:
        k = tuple(r[t] for t in keys)
        g = by_run[k]
        check([int(t["case"]) for t in g] == list(range(int(r["n"]))), k)
        for field in ("success", "steps"):
            check(sum(int(t[field]) for t in g) == int(r[field]), k)
        if g[0]["valid_cross"]:
            check(sum(int(t["valid_cross"]) for t in g) == int(r["crossed"]), k)
            check(all(int(t["route_ok"]) for t in g), k)
    series = group(data, "scope", "model", "condition")
    for key, g in series.items():
        passes = sum(int(t["success"]) for t in g)
        print(*key, f"{passes}/{len(g)}")

    def get(scope, model, condition="normal"):
        return sorted(series[scope, model, condition],
                      key=lambda x: (int(x["list_seed"]), int(x["case"])))

    cpu = get("cpu_check", "paired512_S_e5")
    gpu = get("subset", "paired512_S_e5")
    check(sum(r["success"] == t["success"] for r, t in zip(cpu, gpu)) == 296, "cross backend")
    trials = {(t["scope"], t["model"], t["train_seed"], t["list_seed"], t["condition"], t["case"]): t
              for t in data if t["task"] == "tworoom"}
    alt = rows("two_goals.csv")
    check(len(alt) == 2400, "alternate target")
    for r in alt:
        check(int(r["new_case"]) == (int(r["case"]) - 1) % 100, "goal shift")
        k = ("cpu_check", "paired512_S_e5") if r["model"].endswith("_cpu") else ("full", "four_task")
        t = trials[k + tuple(r[a] for a in ("train_seed", "list_seed", "condition", "case"))]
        check(r["original_pass"] == t["success"], k)
        old, new = (int(r[f]) if r[f] else math.inf for f in ("first_original", "first_new"))
        check(bool(int(t["success"])) == math.isfinite(old), k)
        check(bool(int(r["new_reached"])) == math.isfinite(new), k)
        first = "old" if old < new else "new" if new < old else "both" if math.isfinite(old) else "none"
        check(first == r["first"], k)
    for k, g in group(alt, "model", "condition").items():
        c = Counter(r["first"] for r in g if int(r["cross_disjoint"]))
        check(sum(c.values()) == (228 if k[0] == "four_task" else 76) and c["both"] == 0, k)
        print("Disjoint targets", *k, dict(c))

    effects = {(q["group"], q["unit"]): q for q in rows("paired_effects.csv")}
    clusters = [r["origin"] for r in rows("cluster_order.csv")]
    check(len(set(clusters)) == 278, "episodes")
    gain = {}
    counts = None
    for name, scope, enabled, base in [
            ("episode_3072", "held_out", "clean_sadl", "clean_zero"),
            ("subset_3072", "subset", "paired512_S_e5", "paired512_0_e5")]:
        on, off = get(scope, enabled), get(scope, base)
        check(len(on) == len(off) == 300, name)
        all_pairs, first_start, first_episode = [], {}, {}
        grouped = defaultdict(list)
        for x, y in zip(on, off):
            for f in ("list_seed", "case", "start_id", "origin"):
                check(x[f] == y[f], f"{name} pairing")
            pair = int(x["success"]), int(y["success"])
            all_pairs.append(pair)
            first_start.setdefault(x["start_id"], pair)
            first_episode.setdefault(x["origin"], pair)
            grouped[x["origin"]].append(pair[0] - pair[1])
        for unit, vals in [("raw", all_pairs), ("unique_start", first_start.values()),
                           ("first_per_episode", first_episode.values())]:
            r = effects[name, unit]
            c = Counter(vals)
            for f, u in zip(("both", "supply_only", "base_only", "neither"),
                            ((1, 1), (1, 0), (0, 1), (0, 0))):
                check(c[u] == int(r[f]), (name, f))
            check(len(vals) == int(r["n"]), unit)
            for index, field in enumerate(("supply", "base")):
                check(sum(pair[index] for pair in vals) == int(r[field]), field)
            near(100 * (c[1, 0] - c[0, 1]) / len(vals), r["delta_pp"])
        sizes = [len(grouped[k]) for k in clusters]
        check(counts in (None, sizes) and min(sizes) == 1, name)
        counts = sizes
        gain[name] = [sum(grouped[k]) for k in clusters]

    rng = random.Random(20261217)
    replicates = {k: [] for k in gain}
    for _ in range(20000):
        indices = rng.choices(range(len(clusters)), k=len(clusters))
        n = sum(map(counts.__getitem__, indices))
        for key, changes in gain.items():
            replicates[key].append(100 * sum(map(changes.__getitem__, indices)) / n)
    for k, sample in replicates.items():
        values = sorted(sample)
        for a, f in ((.025, "cluster_lo"), (.975, "cluster_hi")):
            z = (len(values) - 1) * a
            j = int(z)
            near(values[j] + (z - j) * (values[j + 1] - values[j]), effects[k, "raw"][f])
        print(k, "pp", *(round(float(effects[k, "raw"][name]), 3)
                         for name in ("delta_pp", "cluster_lo", "cluster_hi")))


def verify_updates():
    index = rows("training_index.csv")
    updates = 0
    check(len(index) == 25 and sum(int(r["complete"]) for r in index) == 24, "traces")
    for trace in index:
        name = trace["run"]
        path = f"training/{name}.csv"
        check(digest(path) == trace["trace_sha256"], name)
        log = rows(path)
        updates += len(log)
        check(len(log) == int(trace["updates"]), name)
        check(sum(int(r["batch"]) for r in log) == int(trace["actual_windows"]), name)
        if int(trace["complete"]):
            check(int(trace["windows"]) * int(trace["epochs"]) == int(trace["actual_windows"]), name)
        else:
            check((name, len(log)) == ("stopped_3072_on", 685), name)
        for i, t in enumerate(log, 1):
            check(int(t["step"]) == i, name)
            loss = float(t["task_loss"]) + float(trace["sigreg"]) * float(t["sigreg_loss"])
            loss += float(trace["lambda_s"]) * float(t["capacity_gap"]) ** 2
            near(loss, t["loss"], 2e-6)
    for k, g in group(index, "scope", "seed").items():
        if k[0] == "stopped":
            continue
        check(len(g) == 2 and {float(r["lambda_s"]) for r in g} == {0.0, .01}, k)
        for f in ("init_sha256", "order_sha256", "batch", "windows", "epochs", "sigreg"):
            check(g[0][f] == g[1][f], (k, f))
    check(updates == 22459, "total updates")
    for r in rows("probes.csv"):
        if r["step"] in {"1352", "6760", "1867"}:
            print(r["run"], "step", r["step"], "f_H", round(float(r["f_H"]), 7))
    blocks = rows("first_block_summary.csv")
    check(sum(int(r["blocks"]) for r in blocks) == 4500, "first blocks")
    check(sum(int(r["scalars"]) for r in blocks) == 58500, "action coordinates")
    check(all(r["scalars"] == r["identical"] and float(r["max_error"]) == 0 for r in blocks), "actor")
    for r in rows("visits.csv"):
        check(sum(int(r[f"visits_{i}"]) for i in range(5)) == int(r["n"]), r["group"])
        check(sum(i * int(r[f"visits_{i}"]) for i in range(5)) == int(r["visits"]), r["group"])


def verify_layers():
    data = rows("latent/layer_hashes.csv")
    d = {(r["model"], r["goal"], r["location"]): r["native_sha256"] for r in data}
    check(len(d) == len(data) == 132, "layer measurements")
    for r in data:
        check(r["native_sha256"] == r["local_sha256"] and float(r["max_abs"]) == 0, r["model"])
        check(math.prod(map(int, r["shape"].split("x"))) == int(r["n"]), r["location"])
    check(all(sum(int(r["n"]) for r in g) == 539600 for g in group(data, "model").values()), "dimension")
    patches = rows("latent/patches.csv")
    check(len(patches) == 36, "patches")
    for r in patches:
        m, a, b, layer = (r[f] for f in ("model", "receiver", "donor", "layer"))
        check(r["old_sha256"] == d[m, a, layer], m)
        check(r["replaced_sha256"] == d[m, b, layer], m)
        for t in ("intent", "mean"):
            check(r[t + "_sha256"] == d[m, b, t], (m, layer, t))
        check(int(r["changed_vs_donor"]) == 0 and int(r["changed_vs_receiver"]) == 1000, m)
    g = group(rows("latent/per_case_changes.csv"), "model", "location")
    check(len(g) == 48, "layer groups")
    for (model, layer), samples in g.items():
        check(len(samples) == 100, model)
        if layer in ("history", "H_current", "Z_current"):
            check(not any(int(r["changed"]) for r in samples), (model, layer))
        if layer == "mean":
            check(sum(int(r["changed"]) for r in samples) == 1000, model)
            print(model, "goal shift |action difference|", round(statistics.mean(float(r["mae"]) for r in samples), 6))
    translated = load("latent/translation.json")
    for g in translated["measurements"].values():
        near(g["normal"]["centered"], g["translated"]["centered"])
        for t in g.values():
            near(t["centered"] / t["total"], t["f"])
    for k, r in translated["actions"].items():
        check(r["changed"] == (1000 if k == "translate_only" else 0), k)


def verify_geometry(full):
    design = load("latent/design.json")
    n = design["n"]
    gram = {}
    blocks = group(rows("latent/centered_grams.csv"), "model", "layer", "view")
    check(len(blocks) == 24, "Gram count")
    for key, block in blocks.items():
        a = [[0.] * n for _ in range(n)]
        check(len(block) == n, key)
        for i, t in enumerate(block):
            check(int(t["case"]) == i, key)
            for j in range(i + 1):
                a[i][j] = a[j][i] = float(t[f"k{j}"])
        scale = math.sqrt(sum(x * x for row in a for x in row))
        check(max(abs(sum(row)) for row in a) < 1e-8 * scale, key)
        gram[key] = [[x / scale for x in row] for row in a]
    rng = random.Random(design["seed"])
    perm = [rng.sample(range(n), n) for _ in range(design["permutations"])]
    fields = ("layer", "first", "second", "view")
    null = group(rows("latent/cka_null.csv"), *fields)
    estimates = rows("latent/cka.csv")
    check(len(null) == len(estimates) == 60, "CKA count")
    for r in estimates:
        k = layer, x, y, view = tuple(r[t] for t in fields)
        a, b = gram[x, layer, view], gram[y, layer, view]
        score = sum(t * v for ra, rb in zip(a, b) for t, v in zip(ra, rb))
        near(score, r["matched"], 1e-10)
        values = [float(null[k][0][f"permutation_{j:03}"]) for j in range(len(perm))]
        for idx, target in zip(perm if full else perm[:1], values):
            value = sum(sum(t * rb[j] for t, j in zip(ra, idx)) for ra, rb in zip(a, map(b.__getitem__, idx)))
            near(value, target, 1e-10)
        near(statistics.mean(values), r["shuffled_mean"])
        near(sorted(values)[189], r["shuffled95"])
        check(sum(v >= score for v in values) == int(r["at_least_observed"]), k)
    print("60 paired CKA scores and 12000 null summaries; permutations reconstructed per pair:", 200 if full else 1)

    estimates = rows("latent/position_readout.csv")
    errors = group(rows("latent/readout_errors.csv"), "model", "layer")
    check(len(errors) == len(estimates) == 12, "ridge estimates")
    for r in estimates:
        key = r["model"], r["layer"]
        g = errors[key]
        check(len(g) == int(r["n"]) == 200 and len(group(g, "case")) == 100, key)
        check(all(len(x) == 2 and x[0]["fold"] == x[1]["fold"] for x in group(g, "case").values()), key)
        check(sorted(Counter(x["fold"] for x in g).values()) == [40] * 5, key)
        raw = [float(x["error_px"]) for x in g]
        controls = [[float(x[f"null_{j:02}"]) for x in g] for j in range(1, 21)]
        means = list(map(statistics.mean, controls))

        def r2(terms):
            return 1 - sum(x * x for x in terms) / design["label_sst"]

        near(statistics.mean(raw), r["mean_px"])
        near(statistics.median(raw), r["median_px"])
        near(r2(raw), r["r2"])
        check(sum(t < 8 for t in raw) == int(r["below8"]), key)
        near(statistics.mean(means), r["shuffle_mean_px"])
        near(min(means), r["shuffle_min_mean_px"])
        near(max(means), r["shuffle_max_mean_px"])
        near(statistics.mean(map(r2, controls)), r["shuffle_r2"])


if __name__ == "__main__":
    manifest()
    verify_trials()
    verify_updates()
    verify_layers()
    verify_geometry("--permutations" in sys.argv)
    print("OK: trial counts, paired effects, loss traces, layer checks, CKA and readout errors.")
