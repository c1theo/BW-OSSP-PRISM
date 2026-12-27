"""Fetch, strip to strictly blind .ossp matrices, and SHA-256 pin ALL 112 official Open Shop
Scheduling Problem (OSSP) benchmarks:
  - Taillard (1993): ALL 60/60 instances (tai04_04_01..tai20_20_10, 4x4..20x20)
  - Brucker, Hurink, Jurisch & Wostmann (1997): ALL 52/52 instances (j3-per0-1..j8-per20-2, 3x3..8x8)
Source: Emmanuel Hebrard LAAS-CNRS PySched canonical OSSP archive (github.com/ehebrard/PySched).
Strips all #LB/*OPT comment/header lines so .ossp files contain ONLY (n, m, p[j][k])!
"""
import concurrent.futures
import hashlib
import json
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
RAW_DIR = ROOT / "official_data" / "raw"
INST_DIR = ROOT / "official_data" / "instances"
MANIFEST_PATH = ROOT / "official_data" / "manifest_ossp_112_sha256.json"

API_BASE = "https://api.github.com/repos/ehebrard/PySched/contents/data/osp/"
RAW_BASE = "https://raw.githubusercontent.com/ehebrard/PySched/master/data/osp/"

# Modern proven optima for instances whose 1993/1997 PySched headers held older UBs
# (Liaw EJOR 1999; Prins EJOR 2000; Laborie 2005; Malapert et al. INFORMS JOC 2012):
MODERN_PROVED_OPT = {
    "tai20_20_09": 1289,
    "j7-per0-2": 1056,
    "j7-per10-2": 1011,
    "j8-per0-1": 1039,
    "j8-per0-2": 1052,
    "j8-per10-0": 1017,
    "j8-per10-1": 1000,
    "j8-per10-2": 1002,
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_raw_ossp(text: str):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    # First non-comment line is: "<LB> *<OPT>" or "<LB> <UB>"
    hdr0 = lines[0].split()
    lb_rep = int(hdr0[0])
    opt_tok = hdr0[1]
    is_proved = opt_tok.startswith("*")
    opt_val = int(opt_tok.lstrip("*"))
    dims = lines[1].split()
    n, m = int(dims[0]), int(dims[1])
    vals = []
    for ln in lines[2:]:
        vals.extend(int(t) for t in ln.split())
    assert len(vals) == n * m, f"Expected {n*m} ints, got {len(vals)}"
    mat = [vals[i * m : (i + 1) * m] for i in range(n)]
    # Exact natural machine/job load lower bound: max(max_i sum_j p_ij, max_j sum_i p_ij)
    job_max = max(sum(row) for row in mat)
    mach_max = max(sum(mat[i][j] for i in range(n)) for j in range(m))
    nat_lb = max(job_max, mach_max)
    return n, m, mat, lb_rep, nat_lb, opt_val, is_proved


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INST_DIR.mkdir(parents=True, exist_ok=True)

    suites = [("taillard", "taillard"), ("brucker", "hurley")]
    items = []
    for suite_label, gh_dir in suites:
        req = urllib.request.Request(API_BASE + gh_dir, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            listing = json.loads(r.read().decode("utf-8"))
        for obj in sorted(listing, key=lambda x: x["name"]):
            if obj["name"].endswith(".txt"):
                items.append((suite_label, gh_dir, obj["name"], RAW_BASE + gh_dir + "/" + obj["name"]))

    assert len(items) == 112, f"Expected 112 OSSP instances, got {len(items)}"

    def fetch_one(arg):
        suite_label, gh_dir, fn, url = arg
        raw_sub = RAW_DIR / suite_label
        raw_sub.mkdir(parents=True, exist_ok=True)
        rp = raw_sub / fn
        if not rp.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                rp.write_bytes(r.read())
        raw_b = rp.read_bytes()
        n, m, mat, lb_rep, nat_lb, opt_val, is_proved = parse_raw_ossp(raw_b.decode("utf-8", errors="ignore"))

        stem = fn[:-4]
        if stem in MODERN_PROVED_OPT:
            opt_val = MODERN_PROVED_OPT[stem]
            is_proved = True
        # Strictly blind .ossp file: ONLY "n m" + n rows of m processing times!
        blind_lines = [f"{n} {m}"] + [" ".join(str(x) for x in row) for row in mat]
        blind_b = ("\n".join(blind_lines) + "\n").encode("utf-8")
        ip = INST_DIR / f"{stem}.ossp"
        ip.write_bytes(blind_b)

        tier = (
            "taillard_small_4_7" if (suite_label == "taillard" and n <= 7) else
            "taillard_large_10_20" if suite_label == "taillard" else
            "brucker_j3_j5" if n <= 5 else
            "brucker_j6_j8"
        )
        return {
            "name": stem,
            "suite": suite_label,
            "tier": tier,
            "n": n,
            "m": m,
            "n_ops": n * m,
            "raw_url": url,
            "raw_file": f"official_data/raw/{suite_label}/{fn}",
            "raw_bytes": len(raw_b),
            "raw_sha256": sha256_bytes(raw_b),
            "file": f"official_data/instances/{stem}.ossp",
            "bytes": len(blind_b),
            "sha256": sha256_bytes(blind_b),
            "nat_lb": nat_lb,
            "lb_rep": lb_rep,
            "opt": opt_val,
            "proved_opt": is_proved,
        }

    entries = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for e in ex.map(fetch_one, items):
            entries.append(e)

    entries.sort(key=lambda r: (0 if r["suite"] == "taillard" else 1, r["n"], r["name"]))
    manifest = {
        "suite": "Official Open Shop Scheduling Problem (OSSP) 112-Instance Suite: Taillard (1993) [60] + Brucker et al. (1997) [52]",
        "source": "https://github.com/ehebrard/PySched/tree/master/data/osp",
        "n_instances": len(entries),
        "n_taillard": sum(1 for e in entries if e["suite"] == "taillard"),
        "n_brucker": sum(1 for e in entries if e["suite"] == "brucker"),
        "n_proved_opt": sum(1 for e in entries if e["proved_opt"]),
        "n_opt_eq_nat_lb": sum(1 for e in entries if e["opt"] == e["nat_lb"]),
        "instances": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"PINNED {len(entries)} official OSSP instances (Taillard={manifest['n_taillard']}, Brucker={manifest['n_brucker']}, proved_opt={manifest['n_proved_opt']}, opt==nat_lb={manifest['n_opt_eq_nat_lb']})")
    unproved = [e for e in entries if not e["proved_opt"]]
    if unproved:
        print("Unproved / open in PySched:", [(e["name"], e["lb_rep"], e["opt"]) for e in unproved])


if __name__ == "__main__":
    main()
