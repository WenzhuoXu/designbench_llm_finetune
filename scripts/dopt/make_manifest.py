"""W1 ingest: data/MANIFEST.tsv (one line per downloaded file) and data/MANIFEST_SOURCES.tsv (one line per source)
from each source's _source.json and _files.tsv (fetch_sources.py).

    python3 make_manifest.py [--root /project/community/wxu2/dopt]

Licence flags: NC (non-commercial), ND (no derivatives), SA (share-alike), RESEARCH-ONLY (terms limit use to
research). Flags come from the licence identifier the publisher states plus the licence texts saved under
data/licences/<source>/ (read for this manifest on 12-02).
Per source: status under spec_v1 §10 (used / support only / excluded / evaluation only), circuit or solver
convention, measured size, and source_sha256 = sha256 of the sorted "<file sha256>  <path>" lines of its files.
"""
import argparse
import glob
import hashlib
import json
import os

FLAGS = {
    "cc-by-4.0": "",
    "cc-by-nc-sa-4.0": "NC; SA",
    "cc-by-nc-nd-4.0": "NC; ND",
    "odbl-1.0": "SA (ODbL share-alike on the database)",
    "apache-2.0": "",
    "bsd-3-clause": "",
}
NOTES = {
    "slic": ("RESEARCH-ONLY for ptm-cards/ (PTM model cards, 'free for research use'); task sets CC BY 4.0",
             "licence_name cc-by-4.0-and-ptm (card: 'other')"),
    "sky130": ("", "Apache-2.0; derived from OCB (MIT), AnalogToBi (MIT, declared in its README), AnalogGym "
                   "(BSD-3); NOTICE and LICENSES/ must travel with any redistribution"),
    "airfrans": ("SA (ODbL share-alike on the database)", "ODbL-1.0 as stated by the AirfRANS repository"),
}
STATUS = {  # spec_v1 §10 (12-02)
    "slic": "used: training cohort standard/train + hard/train as T1 problems",
    "analoggym": "used: T1 problems (14 amplifiers, 4 LDOs with AnalogGym's own benches)",
    "sky130": "used: amplifier rows only as T1 problems; LDO and non-amplifier rows out (spec §10)",
    "loadbench": "used: T1 problems on its op-amps, shared prior evaluations and witnesses",
    "rae2822": "support only: witnesses and failure prior (spec §10), no problems",
    "airfrans": "support only: condition ranges for the T2 generator (spec §10), no problems",
    "airfoil_v0": "EXCLUDED (spec §10: CC BY-NC-SA; Mach 0.4-0.9 transonic; EngiBench's own data); file kept",
    "engibench_beams2d": "evaluation only (heldout_sim); never in a training path",
    "engibench_heat2d": "evaluation only (heldout_sim); never in a training path",
}
CONVENTION = {"slic": "PTM-Spectre-syntax", "analoggym": "SKY130-ngspice", "sky130": "SKY130-ngspice",
              "loadbench": "SKY130-ngspice", "rae2822": "XFOIL", "airfrans": "XFOIL (source solver: OpenFOAM RANS)",
              "airfoil_v0": "XFOIL (source solver: EngiBench airfoil)", "engibench_beams2d": "EngiBench",
              "engibench_heat2d": "EngiBench"}
EXTRA = {
    "slic": "rows per its docs: standard 6,442/408/832/280 (train/validation/test_iid/test_ood); hard 4,352/102/436/"
            "280; diverse_goal 2,040/560 (test_iid/test_ood); nodes 5 x (408 validation + 280 test_ood); "
            "validation = first half of test_iid",
    "loadbench": "flow tested on ngspice 44.2 (Zenodo record description); 101 op-amps, 14 without a Pareto front "
                 "(their NSGA-II run never met the sizing rules)",
    "rae2822": "metadata.txt labels row 408 Cl and 409 Cd; the values are the reverse (read swapped); 8,516 of "
               "16,385 converged, 8,410 with cd > 0; one condition M 0.4, Re 6.5e6, alpha 0",
    "airfrans": "1,000 cases (489 NACA 4-digit, 511 5-digit); only geometry and condition used",
}


def shown(p, root):
    """Paths relative to the dopt root, also for metadata copied from another machine."""
    if "/dopt/" in p:
        return p.split("/dopt/", 1)[1]
    return os.path.relpath(p, root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/project/community/wxu2/dopt")
    a = ap.parse_args()
    data = os.path.join(a.root, "data")
    metas = []
    for p in sorted(glob.glob(os.path.join(data, "raw", "*", "_source.json")) +
                    glob.glob(os.path.join(data, "heldout_sim", "raw", "*", "_source.json"))):
        m = json.load(open(p))
        m["_dir"] = os.path.dirname(p)
        metas.append(m)
    rows, srows = [], []
    for m in metas:
        s = m["source"]
        lic = (m.get("licence") or "").lower()
        flag, note = NOTES.get(s, (FLAGS.get(lic, "UNKNOWN: read the licence text"), ""))
        lt = m.get("licence_texts") or []
        lt_s = ";".join(shown(x["path"], a.root) for x in lt)
        lt_h = ";".join(x["sha256"] for x in lt)
        files = [l.rstrip("\n").split("\t") for l in open(os.path.join(m["_dir"], "_files.tsv"))][1:]
        digest = hashlib.sha256("".join("%s  %s\n" % (f[3], f[0]) for f in sorted(files)).encode()).hexdigest()
        sizes = ""
        if s == "sky130":
            per = {}
            for f in files:
                cfg = f[0].split("/sky130/", 1)[1].split("/", 1)[0] if "/" in f[0].split("/sky130/", 1)[1] else "top"
                per[cfg] = per.get(cfg, 0) + int(f[2])
            sizes = "; bytes by config: " + ", ".join("%s %d (%.1f MB)" % (k, v, v / 1e6) for k, v in sorted(per.items()))
        extra = (EXTRA.get(s, "") + sizes).strip("; ")
        for f in files:
            path, url, nbytes, sha, pub, chk = f
            rows.append([s, m["family"], STATUS.get(s, ""), CONVENTION.get(s, ""), path, url,
                         m.get("revision") or m.get("doi") or "", m.get("licence") or "", flag, nbytes, sha, pub, chk,
                         lt_s, lt_h])
        srows.append([s, m["family"], STATUS.get(s, ""), CONVENTION.get(s, ""), m.get("url") or "",
                      m.get("revision") or m.get("doi") or "", m.get("licence") or "", flag, note, str(m["n_files"]),
                      str(m["bytes"]), "%.3f" % (m["bytes"] / 1e9), digest, str(m["mismatches"]), m.get("finished", ""),
                      lt_s, extra])
    hdr = ["source", "family", "status", "convention", "file", "url", "revision", "licence", "licence_flags", "bytes",
           "sha256", "publisher_checksum", "checksum_check", "licence_text", "licence_text_sha256"]
    with open(os.path.join(data, "MANIFEST.tsv"), "w") as fo:
        fo.write("\t".join(hdr) + "\n")
        for r in rows:
            fo.write("\t".join(r) + "\n")
    shdr = ["source", "family", "status", "convention", "url", "revision", "licence", "licence_flags", "licence_note",
            "n_files", "bytes", "GB", "source_sha256", "checksum_mismatches", "downloaded", "licence_text", "notes"]
    with open(os.path.join(data, "MANIFEST_SOURCES.tsv"), "w") as fo:
        fo.write("\t".join(shdr) + "\n")
        for r in srows:
            fo.write("\t".join(r) + "\n")
    for r in srows:
        print("%-18s %-11s %-34.34s %-16s %-14s %8s GB  %s" % (r[0], r[1], r[2], r[3], r[6], r[11], r[12][:16]))
    print("MANIFEST_DONE files=%d sources=%d" % (len(rows), len(srows)))


if __name__ == "__main__":
    main()
