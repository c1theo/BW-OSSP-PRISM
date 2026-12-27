"""Zero-shared-code independent exact integer verifier for Open Shop Scheduling (.ossp) + .ossp.json certs.
Strictly verifies from raw n x m processing-time matrix p[j][k] and reported start-time matrix starts[j][k]:
  1. Dimensions match n x m, every start time s[j][k] is an exact non-negative integer.
  2. ZERO machine overlaps: on every machine k in 0..m-1, intervals [s[j][k], s[j][k] + p[j][k]) for all jobs j with p[j][k] > 0 are strictly disjoint.
  3. ZERO job overlaps: for every job j in 0..n-1, intervals [s[j][k], s[j][k] + p[j][k]) across all machines k with p[j][k] > 0 are strictly disjoint.
  4. Exact makespan C_max = max_{j,k} (s[j][k] + p[j][k]) == reported obj (0 integer drift).
  5. Exact makespan >= natural lower bound max(max_j sum_k p[j][k], max_k sum_j p[j][k]).
"""
import json
import pathlib
import sys


def load_ossp(path: pathlib.Path):
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n, m = map(int, lines[0].split())
    vals = []
    for ln in lines[1:]:
        vals.extend(int(t) for t in ln.split())
    if len(vals) != n * m:
        raise ValueError(f"Malformed OSSP file {path}: expected {n*m} ints, got {len(vals)}")
    p = [vals[i * m : (i + 1) * m] for i in range(n)]
    job_lb = max(sum(row) for row in p)
    mach_lb = max(sum(p[i][k] for i in range(n)) for k in range(m))
    return {"n": n, "m": m, "p": p, "nat_lb": max(job_lb, mach_lb)}


def verify_certificate(inst_path: pathlib.Path, cert: dict, inst_data=None):
    if inst_data is None:
        inst_data = load_ossp(inst_path)
    n = inst_data["n"]
    m = inst_data["m"]
    p = inst_data["p"]
    nat_lb = inst_data["nat_lb"]

    if not isinstance(cert, dict):
        return False, "Certificate must be a JSON object", -1
    if "starts" not in cert or "obj" not in cert:
        return False, "Missing required fields 'starts' or 'obj'", -1

    starts = cert["starts"]
    rep_obj = cert["obj"]
    if isinstance(rep_obj, bool) or not isinstance(rep_obj, int):
        return False, f"'obj' must be exact integer, got {type(rep_obj).__name__}", -1
    if not isinstance(starts, list) or len(starts) != n:
        return False, f"'starts' must be list of {n} rows", -1

    for j in range(n):
        row = starts[j]
        if not isinstance(row, list) or len(row) != m:
            return False, f"Row {j} of 'starts' must have length {m}", -1
        for k in range(m):
            v = row[k]
            if isinstance(v, bool) or not isinstance(v, int):
                return False, f"Non-integer start time at ({j},{k}): {v!r}", -1
            if v < 0:
                return False, f"Negative start time {v} at ({j},{k})", -1

    # Check ZERO job overlaps (each job processed on at most one machine at any instant)
    for j in range(n):
        ivs = [(starts[j][k], starts[j][k] + p[j][k], k) for k in range(m) if p[j][k] > 0]
        ivs.sort()
        for idx in range(1, len(ivs)):
            if ivs[idx][0] < ivs[idx - 1][1]:
                return (
                    False,
                    f"Job {j} overlap: mach {ivs[idx-1][2]} [{ivs[idx-1][0]},{ivs[idx-1][1]}) vs mach {ivs[idx][2]} [{ivs[idx][0]},{ivs[idx][1]})",
                    -1,
                )

    # Check ZERO machine overlaps (each machine processes at most one job at any instant)
    for k in range(m):
        ivs = [(starts[j][k], starts[j][k] + p[j][k], j) for j in range(n) if p[j][k] > 0]
        ivs.sort()
        for idx in range(1, len(ivs)):
            if ivs[idx][0] < ivs[idx - 1][1]:
                return (
                    False,
                    f"Machine {k} overlap: job {ivs[idx-1][2]} [{ivs[idx-1][0]},{ivs[idx-1][1]}) vs job {ivs[idx][2]} [{ivs[idx][0]},{ivs[idx][1]})",
                    -1,
                )

    exact_cmax = 0
    for j in range(n):
        for k in range(m):
            end_t = starts[j][k] + p[j][k]
            if end_t > exact_cmax:
                exact_cmax = end_t

    if exact_cmax < nat_lb:
        return False, f"Impossible makespan {exact_cmax} < natural LB {nat_lb}", exact_cmax
    if exact_cmax != rep_obj:
        return False, f"Objective drift: exact_cmax={exact_cmax} != reported={rep_obj}", exact_cmax
    if "n" in cert and cert["n"] != n:
        return False, f"Header n mismatch: {cert['n']} != {n}", exact_cmax
    if "m" in cert and cert["m"] != m:
        return False, f"Header m mismatch: {cert['m']} != {m}", exact_cmax

    return True, "OK", exact_cmax


def main():
    if len(sys.argv) != 3:
        print("Usage: python verify_ossp.py <instance.ossp> <cert.ossp.json>")
        raise SystemExit(2)
    inst_p = pathlib.Path(sys.argv[1])
    cert_p = pathlib.Path(sys.argv[2])
    cert = json.loads(cert_p.read_text(encoding="utf-8"))
    ok, msg, cmax = verify_certificate(inst_p, cert)
    print(json.dumps({"ok": ok, "msg": msg, "exact_cmax": cmax}))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
