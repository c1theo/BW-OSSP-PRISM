"""Zero-trust OP-16 verification test suite for BW-OSSP-PRISM across ALL 112 official Taillard & Brucker OSSP benchmarks."""
import copy
import hashlib
import json
import pathlib
import statistics
import subprocess
import sys
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify_ossp


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_1_manifest_and_raw_sha256_integrity():
    mpath = ROOT / "official_data" / "manifest_ossp_112_sha256.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["n_instances"] == 112
    assert manifest["n_taillard"] == 60 and manifest["n_brucker"] == 52
    assert len(manifest["instances"]) == 112

    for entry in manifest["instances"]:
        rp = ROOT / entry["raw_file"]
        assert rp.exists(), f"Missing raw file {entry['raw_file']}"
        assert rp.stat().st_size == entry["raw_bytes"]
        assert sha256_file(rp) == entry["raw_sha256"]

        ip = ROOT / entry["file"]
        assert ip.exists(), f"Missing blind instance {entry['name']}"
        assert ip.stat().st_size == entry["bytes"]
        assert sha256_file(ip) == entry["sha256"]


def test_2_live_werror_compile_and_builtin_selftest():
    tmp_exe = ROOT / "bw_ossp_prism_test.exe"
    try:
        subprocess.run(
            [
                "g++", "-O3", "-march=native", "-fopenmp", "-std=c++20",
                "-Wall", "-Wextra", "-Werror",
                str(ROOT / "bw_ossp_prism.cpp"), "-o", str(tmp_exe),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        res = subprocess.run([str(tmp_exe), "--self-test"], check=True, capture_output=True, text=True)
        out = json.loads(res.stdout.strip().splitlines()[-1])
        assert out["self_test"] == "PASS"
        assert out["exhaustive_orientations"] == 46656
        assert out["solver_obj"] == out["exact_opt"]
        assert out["moves_verified"] == 5000
        assert out["max_drift"] == 0
    finally:
        if tmp_exe.exists():
            tmp_exe.unlink()


def test_3_hostile_negative_controls_rejected():
    inst_path = ROOT / "official_data" / "instances" / "tai04_04_01.ossp"
    inst_data = verify_ossp.load_ossp(inst_path)
    cert = json.loads((ROOT / "results" / "certs" / "tai04_04_01.ossp.json").read_text(encoding="utf-8"))
    ok, msg, _ = verify_ossp.verify_certificate(inst_path, cert, inst_data)
    assert ok, f"Positive control failed: {msg}"

    # 7 distinct hostile negative controls:
    # NC1: +1 objective tampering
    c1 = copy.deepcopy(cert); c1["obj"] += 1
    assert not verify_ossp.verify_certificate(inst_path, c1, inst_data)[0]

    # NC2: -1 objective under-reporting
    c2 = copy.deepcopy(cert); c2["obj"] -= 1
    assert not verify_ossp.verify_certificate(inst_path, c2, inst_data)[0]

    # NC3: Float objective instead of exact integer
    c3 = copy.deepcopy(cert); c3["obj"] = float(c3["obj"])
    assert not verify_ossp.verify_certificate(inst_path, c3, inst_data)[0]

    # NC4: Job overlap (two machines processing job 0 simultaneously at t=0)
    c4 = copy.deepcopy(cert); c4["starts"][0][0] = 0; c4["starts"][0][1] = 0
    assert not verify_ossp.verify_certificate(inst_path, c4, inst_data)[0]

    # NC5: Machine overlap (two jobs running on machine 0 simultaneously at t=0)
    c5 = copy.deepcopy(cert); c5["starts"][0][0] = 0; c5["starts"][1][0] = 0
    assert not verify_ossp.verify_certificate(inst_path, c5, inst_data)[0]

    # NC6: Negative start time
    c6 = copy.deepcopy(cert); c6["starts"][0][0] = -1
    assert not verify_ossp.verify_certificate(inst_path, c6, inst_data)[0]

    # NC7: Missing row in starts matrix
    c7 = copy.deepcopy(cert); c7["starts"] = c7["starts"][:-1]
    assert not verify_ossp.verify_certificate(inst_path, c7, inst_data)[0]


def test_4_all_112_certificates_and_ablation_wilcoxon_parity():
    manifest = json.loads((ROOT / "official_data" / "manifest_ossp_112_sha256.json").read_text(encoding="utf-8"))
    push = json.loads((ROOT / "results" / "ossp_push_all_112.json").read_text(encoding="utf-8"))
    abl = json.loads((ROOT / "results" / "ossp_ablation_896.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results" / "ossp_prism_summary.json").read_text(encoding="utf-8"))

    by_inst = {r["instance"]: r for r in push["records"]}
    assert len(by_inst) == 112

    replayed_hits = 0
    replayed_beats = 0
    tai_hits = 0
    replayed_gaps = []
    for entry in manifest["instances"]:
        name = entry["name"]
        inst_path = ROOT / entry["file"]
        cert_path = ROOT / "results" / "certs" / f"{name}.ossp.json"
        assert cert_path.exists(), f"Missing cert {cert_path}"
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        ok, msg, exact_c = verify_ossp.verify_certificate(inst_path, cert)
        assert ok, f"Cert {name} failed replay: {msg}"
        rec = by_inst[name]
        assert rec["obj"] == exact_c
        assert rec["opt"] == entry["opt"]
        assert exact_c >= entry["opt"], f"Impossible beat on {name}: {exact_c} < {entry['opt']}"
        if exact_c == entry["opt"]:
            replayed_hits += 1
            if entry["suite"] == "taillard":
                tai_hits += 1
        if exact_c < entry["opt"]:
            replayed_beats += 1
        replayed_gaps.append((exact_c - entry["opt"]) / entry["opt"] * 100.0)

    assert replayed_hits == push["n_hit_opt"] == summary["deep_push_112"]["n_hit_opt"]
    assert replayed_beats == 0
    assert abs(statistics.mean(replayed_gaps) - push["mean_gap_pct"]) < 1e-5
    assert tai_hits >= 58, f"Expected >= 58/60 Taillard OPT, got {tai_hits}/60"
    assert replayed_hits >= 95, f"Expected >= 95/112 OPT, got {replayed_hits}/112"
    assert statistics.mean(replayed_gaps) < 0.10, f"Expected < 0.10% mean gap, got {statistics.mean(replayed_gaps):.4f}%"

    # Recompute exact Part A 896-run Wilcoxon stats from raw records
    assert len(abl["records"]) == 896
    by_key = {(r["arm"], r["instance"], r["seed"]): r for r in abl["records"]}
    pairs = [(e["name"], s) for e in manifest["instances"] for s in (42, 100)]
    for arm in ("lpt_list_greedy", "random_key_ls", "tabu_nopr"):
        diffs = [by_key[(arm, nm, sd)]["gap_pct"] - by_key[("prism", nm, sd)]["gap_pct"] for nm, sd in pairs]
        nz = [d for d in diffs if abs(d) > 1e-12]
        stat, pval = wilcoxon(nz, alternative="greater", zero_method="wilcox")
        rep = abl["wilcoxon_vs_prism"][arm]
        assert abs(float(stat) - rep["wilcoxon_stat"]) < 1e-9
        assert abs(float(pval) - rep["p_value_one_sided"]) < 1e-12
        assert float(pval) < 0.05, f"Expected significant win over {arm}, got p={pval}"


def test_5_cleanroom_typography_and_hygiene():
    files = [
        ROOT / "bw_ossp_prism.cpp",
        ROOT / "verify_ossp.py",
        ROOT / "fetch_ossp_112.py",
        ROOT / "run_ossp_suite.py",
        ROOT / "generate_ossp_report_and_plots.py",
        ROOT / "test_ossp_op16.py",
        ROOT / "BW_OSSP_PRISM_PAPER.md",
        ROOT / "results" / "ossp_prism_summary.json",
    ]
    for p in files:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
    assert (ROOT / "results" / "ossp_prism_dashboard.png").stat().st_size > 100_000
