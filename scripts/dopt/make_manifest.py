"""W1 ingest: data/MANIFEST.tsv (one line per downloaded file) and data/MANIFEST_SOURCES.tsv (one line per source)
from each source's _source.json and _files.tsv (fetch_sources.py).

    python3 make_manifest.py [--root /project/community/wxu2/dopt]

Licence flags: NC (non-commercial), ND (no derivatives), SA (share-alike), RESEARCH-ONLY (terms limit use to
research). Flags come from the licence identifier the publisher states plus the licence texts saved under
data/licences/<source>/ (read for this manifest on 12-02).
"""
import argparse
import glob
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
        lic = (m.get("licence") or "").lower()
        flag, note = NOTES.get(m["source"], (FLAGS.get(lic, "UNKNOWN: read the licence text"), ""))
        role = m["role"]
        lt = m.get("licence_texts") or []
        lt_s = ";".join(os.path.relpath(x["path"], a.root) for x in lt)
        lt_h = ";".join(x["sha256"] for x in lt)
        files = [l.rstrip("\n").split("\t") for l in open(os.path.join(m["_dir"], "_files.tsv"))][1:]
        for f in files:
            path, url, nbytes, sha, pub, chk = f
            rows.append([m["source"], m["family"], role, path, url, m.get("revision") or m.get("doi") or "",
                         m.get("licence") or "", flag, nbytes, sha, pub, chk, lt_s, lt_h])
        srows.append([m["source"], m["family"], role, m.get("url") or "", m.get("revision") or m.get("doi") or "",
                      m.get("licence") or "", flag, note, str(m["n_files"]), str(m["bytes"]),
                      "%.3f" % (m["bytes"] / 1e9), str(m["mismatches"]), m.get("finished", ""), lt_s])
    hdr = ["source", "family", "split_role", "file", "url", "revision", "licence", "licence_flags", "bytes", "sha256",
           "publisher_checksum", "checksum_check", "licence_text", "licence_text_sha256"]
    with open(os.path.join(data, "MANIFEST.tsv"), "w") as fo:
        fo.write("\t".join(hdr) + "\n")
        for r in rows:
            fo.write("\t".join(r) + "\n")
    shdr = ["source", "family", "split_role", "url", "revision", "licence", "licence_flags", "licence_note", "n_files",
            "bytes", "GB", "checksum_mismatches", "downloaded", "licence_text"]
    with open(os.path.join(data, "MANIFEST_SOURCES.tsv"), "w") as fo:
        fo.write("\t".join(shdr) + "\n")
        for r in srows:
            fo.write("\t".join(r) + "\n")
    for r in srows:
        print("%-18s %-11s %-16s %-24s %8s GB  mismatches %s" % (r[0], r[1], r[5], r[6] or "-", r[10], r[11]))
    print("MANIFEST_DONE files=%d sources=%d" % (len(rows), len(srows)))


if __name__ == "__main__":
    main()
