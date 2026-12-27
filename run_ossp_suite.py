"""Benchmark runner for BW-OSSP-PRISM across ALL 112 official Open Shop Scheduling benchmarks:
  - Taillard (1993): ALL 60/60 instances (tai04_04_01..tai20_20_10)
  - Brucker et al. (1997): ALL 52/52 instances (j3-per0-1..j8-per20-2)
Runs:
  Part A: Controlled equal-time 1T 4-arm ablation (112 instances x 4 arms x 2 seeds = 896 runs, N=224 paired trials)
  Part B: Deep multi-thread push across ALL 112/112 instances, independently verified via verify_ossp.py
          and persisted to results/certs/*.ossp.json
"""
import concurrent.futures
import json
import pathlib
import statistics
import subprocess
import sys
import time
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parent
EXE = ROOT / "bw_ossp_prism.exe"
MANIFEST_PATH = ROOT / "official_data" / "manifest_ossp_112_sha256.json"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"

sys.path.insert(0, str(ROOT))
import verify_ossp


def run_one_cmd(inst_file: pathlib.Path, mode: str, tlim: float, threads: int, seed: int, out_path: pathlib.Path | None = None):
    cmd = [
        str(EXE),
        "--instance", str(inst_file),
        "--mode", mode,
        "--time", f"{tlim:.4f}",
        "--threads", str(threads),
        "--seed", str(seed),
    ]
    if out_path is not None:
        cmd += ["--out", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def part_a_tlim(n: int) -> float:
    if n <= 7:
        return 0.15
    if n <= 10:
        return 0.35
    return 0.70


def part_b_cfg(suite: str, n: int):
    if suite == "taillard":
        if n <= 4:
            return (2.0, 4, [2026])
        if n <= 5:
            return (6.0, 8, [2026, 2027])
        if n <= 7:
            return (4.0, 8, [2026])
        if n <= 10:
            return (6.0, 8, [2026, 2027])
        return (12.0, 8, [2026, 2027, 2028])
    # Brucker j3..j8 (famous hard zero-slack instances!)
    if n <= 5:
        return (3.0, 4, [2026])
    if n <= 6:
        return (10.0, 8, [2026, 2027])
    return (16.0, 8, [2026, 2027, 2028])


def run_part_a(manifest: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    arms = ["lpt_list_greedy", "random_key_ls", "tabu_nopr", "prism"]
    seeds = [42, 100]
    tasks = [(e, arm, sd, part_a_tlim(e["n"])) for e in manifest["instances"] for arm in arms for sd in seeds]

    print(f"[Part A] Launching {len(tasks)} controlled 1T runs across ALL 112 OSSP instances (14 workers)...", flush=True)
    t0 = time.perf_counter()
    records = []

    def worker(arg):
        entry, arm, seed, tlim = arg
        inst_path = ROOT / entry["file"]
        out = run_one_cmd(inst_path, arm, tlim, 1, seed)
        opt = entry["opt"]
        obj = int(out["obj"])
        gap = (obj - opt) / opt * 100.0
        return {
            "instance": entry["name"],
            "suite": entry["suite"],
            "tier": entry["tier"],
            "n": entry["n"],
            "m": entry["m"],
            "arm": arm,
            "seed": seed,
            "tlim": tlim,
            "nat_lb": entry["nat_lb"],
            "opt": opt,
            "obj": obj,
            "gap_pct": round(gap, 6),
            "hit_opt": (obj <= opt),
            "beat_opt": (obj < opt),
            "sec": out["sec"],
            "tabu_iters": out["tabu_iters"],
            "moves_eval": out["moves_eval"],
            "block_shifts": out["block_shifts"],
            "pr_runs": out["pr_runs"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        for i, rec in enumerate(ex.map(worker, tasks), 1):
            records.append(rec)
            if i % 200 == 0 or i == len(tasks):
                print(f"  Part A progress: {i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    by_key = {(r["arm"], r["instance"], r["seed"]): r for r in records}
    arm_summary = {}
    for arm in arms:
        sub = [r for r in records if r["arm"] == arm]
        gaps = [r["gap_pct"] for r in sub]
        arm_summary[arm] = {
            "n_runs": len(sub),
            "mean_gap_pct": round(statistics.mean(gaps), 6),
            "median_gap_pct": round(statistics.median(gaps), 6),
            "n_hit_opt": sum(1 for r in sub if r["hit_opt"]),
            "mean_sec": round(statistics.mean(r["sec"] for r in sub), 4),
        }

    wx_summary = {}
    pairs = [(e["name"], s) for e in manifest["instances"] for s in seeds]
    for arm in arms:
        if arm == "prism":
            continue
        diffs = []
        wins = ties = losses = 0
        for nm, sd in pairs:
            rp = by_key[("prism", nm, sd)]
            rb = by_key[(arm, nm, sd)]
            diffs.append(rb["gap_pct"] - rp["gap_pct"])
            if rp["obj"] < rb["obj"]:
                wins += 1
            elif rp["obj"] == rb["obj"]:
                ties += 1
            else:
                losses += 1
        nz = [d for d in diffs if abs(d) > 1e-12]
        if nz:
            stat, pval = wilcoxon(nz, alternative="greater", zero_method="wilcox")
            stat, pval = float(stat), float(pval)
        else:
            stat, pval = 0.0, 1.0
        wx_summary[arm] = {
            "n_pairs": len(pairs),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_diff_pct": round(statistics.mean(diffs), 6),
            "wilcoxon_stat": stat,
            "p_value_one_sided": pval,
        }

    payload = {
        "suite": manifest["suite"],
        "n_runs": len(records),
        "n_pairs": len(pairs),
        "arms": arm_summary,
        "wilcoxon_vs_prism": wx_summary,
        "records": records,
    }
    out_p = RESULTS_DIR / "ossp_ablation_896.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Part A DONE] Saved {out_p} in {time.perf_counter()-t0:.1f}s")
    for arm in arms:
        a = arm_summary[arm]
        wx = wx_summary.get(arm)
        extra = f" | vs prism: {wx['wins']}W-{wx['ties']}T-{wx['losses']}L p={wx['p_value_one_sided']:.3e}" if wx else " | REF"
        print(f"  {arm:18s}: mean={a['mean_gap_pct']:.6f}% med={a['median_gap_pct']:.6f}% OPT={a['n_hit_opt']}/{a['n_runs']} t={a['mean_sec']:.4f}s{extra}")
    return payload


def run_part_b(manifest: dict):
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n[Part B] Launching deep multi-thread push across ALL 112/112 official OSSP instances...", flush=True)
    t0 = time.perf_counter()

    def worker(entry):
        inst_path = ROOT / entry["file"]
        cert_path = CERTS_DIR / f"{entry['name']}.ossp.json"
        tlim, threads, seeds = part_b_cfg(entry["suite"], entry["n"])
        best_obj = None
        tot_ti = tot_mv = tot_sh = tot_pr = 0
        tot_sec = 0.0
        for sd in seeds:
            tmp_p = CERTS_DIR / f".tmp_{entry['name']}_{sd}.ossp.json"
            out = run_one_cmd(inst_path, "prism", tlim, threads, sd, tmp_p)
            ok, msg, exact_c = verify_ossp.verify_certificate(inst_path, out)
            assert ok, f"VERIFY FAIL on {entry['name']}: {msg}"
            tot_ti += out["tabu_iters"]
            tot_mv += out["moves_eval"]
            tot_sh += out["block_shifts"]
            tot_pr += out["pr_runs"]
            tot_sec += out["sec"]
            if best_obj is None or exact_c < best_obj:
                best_obj = exact_c
                cert_path.write_text(tmp_p.read_text(encoding="utf-8"), encoding="utf-8")
            if tmp_p.exists():
                tmp_p.unlink()
            if exact_c <= entry["nat_lb"]:
                break

        persisted = json.loads(cert_path.read_text(encoding="utf-8"))
        ok, msg, exact_c = verify_ossp.verify_certificate(inst_path, persisted)
        assert ok, f"PERSISTED VERIFY FAIL on {entry['name']}: {msg}"
        opt = entry["opt"]
        gap = (exact_c - opt) / opt * 100.0
        return {
            "instance": entry["name"],
            "suite": entry["suite"],
            "tier": entry["tier"],
            "n": entry["n"],
            "m": entry["m"],
            "nat_lb": entry["nat_lb"],
            "opt": opt,
            "proved_opt": entry["proved_opt"],
            "obj": exact_c,
            "gap_pct": round(gap, 6),
            "hit_opt": (exact_c <= opt),
            "beat_opt": (exact_c < opt),
            "proved_by_nat_lb": (exact_c == entry["nat_lb"]),
            "sec": round(tot_sec, 4),
            "threads": threads,
            "tabu_iters": tot_ti,
            "moves_eval": tot_mv,
            "block_shifts": tot_sh,
            "pr_runs": tot_pr,
            "verified": True,
        }

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for i, rec in enumerate(ex.map(worker, manifest["instances"]), 1):
            records.append(rec)
            if not rec["hit_opt"] or rec["beat_opt"]:
                tag = f"BEAT({rec['obj']}<{rec['opt']})" if rec["beat_opt"] else f"+{rec['gap_pct']:.4f}%"
                print(f"  [{i:3d}/112] {rec['instance']:14s} ({rec['n']}x{rec['m']}) obj={rec['obj']:5d} opt={rec['opt']:5d} lb={rec['nat_lb']:5d} [{tag}] ({rec['sec']:.2f}s)", flush=True)
            elif i % 25 == 0 or i == 112:
                hits = sum(1 for r in records if r["hit_opt"])
                print(f"  Part B progress: {i}/112 | OPT/BKS so far: {hits}/{i} ({time.perf_counter()-t0:.1f}s)", flush=True)

    records.sort(key=lambda r: (0 if r["suite"] == "taillard" else 1, r["n"], r["instance"]))
    gaps = [r["gap_pct"] for r in records]
    n_hit = sum(1 for r in records if r["hit_opt"])
    n_beat = sum(1 for r in records if r["beat_opt"])
    n_lb_proved = sum(1 for r in records if r["proved_by_nat_lb"])

    suite_summary = {}
    for sname in ("taillard", "brucker"):
        sub = [r for r in records if r["suite"] == sname]
        suite_summary[sname] = {
            "n_instances": len(sub),
            "n_hit_opt": sum(1 for r in sub if r["hit_opt"]),
            "n_beat_opt": sum(1 for r in sub if r["beat_opt"]),
            "n_proved_by_nat_lb": sum(1 for r in sub if r["proved_by_nat_lb"]),
            "mean_gap_pct": round(statistics.mean(r["gap_pct"] for r in sub), 6),
            "max_gap_pct": round(max(r["gap_pct"] for r in sub), 6),
        }

    tier_summary = {}
    for tname in ("taillard_small_4_7", "taillard_large_10_20", "brucker_j3_j5", "brucker_j6_j8"):
        sub = [r for r in records if r["tier"] == tname]
        tier_summary[tname] = {
            "n_instances": len(sub),
            "n_hit_opt": sum(1 for r in sub if r["hit_opt"]),
            "mean_gap_pct": round(statistics.mean(r["gap_pct"] for r in sub), 6),
            "max_gap_pct": round(max(r["gap_pct"] for r in sub), 6),
        }

    payload = {
        "suite": manifest["suite"],
        "n_verified": len(records),
        "n_hit_opt": n_hit,
        "hit_opt_rate_pct": round(100.0 * n_hit / len(records), 4),
        "n_beat_opt": n_beat,
        "n_proved_by_nat_lb": n_lb_proved,
        "mean_gap_pct": round(statistics.mean(gaps), 6),
        "median_gap_pct": round(statistics.median(gaps), 6),
        "max_gap_pct": round(max(gaps), 6),
        "total_tabu_iters": sum(r["tabu_iters"] for r in records),
        "total_moves_eval": sum(r["moves_eval"] for r in records),
        "total_block_shifts": sum(r["block_shifts"] for r in records),
        "total_pr_runs": sum(r["pr_runs"] for r in records),
        "suite_summary": suite_summary,
        "tier_summary": tier_summary,
        "records": records,
    }
    out_p = RESULTS_DIR / "ossp_push_all_112.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Part B DONE] {n_hit}/112 ({payload['hit_opt_rate_pct']:.2f}%) EXACT OPT/BKS | beat={n_beat} | LB-proved={n_lb_proved} | mean_gap={payload['mean_gap_pct']:.6f}% max_gap={payload['max_gap_pct']:.6f}% ({time.perf_counter()-t0:.1f}s)")
    for k, v in suite_summary.items():
        print(f"  {k:10s}: {v['n_hit_opt']}/{v['n_instances']} OPT | beat={v['n_beat_opt']} | mean_gap={v['mean_gap_pct']:.6f}% max_gap={v['max_gap_pct']:.6f}%")
    return payload


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if "--part-b-only" not in sys.argv:
        run_part_a(manifest)
    if "--part-a-only" not in sys.argv:
        run_part_b(manifest)


if __name__ == "__main__":
    main()
