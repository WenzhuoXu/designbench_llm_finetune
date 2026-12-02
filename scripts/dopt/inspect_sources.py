"""Print the layout of downloaded sources (columns, row counts, one sample row per file; archive listings) so the
record builder can be written against the real schema.

    python inspect_sources.py PATH [PATH ...]     (parquet files, zip archives or directories)
"""
import json
import os
import sys
import zipfile


def short(v, n=600):
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + " ...[%d chars]" % len(s)


def parquet(p):
    import pyarrow.parquet as pq
    t = pq.read_table(p)
    print("PARQUET %s rows %d cols %d" % (p, t.num_rows, t.num_columns))
    for f in t.schema:
        print("   col %-32s %s" % (f.name, short(str(f.type), 200)))
    if t.num_rows:
        row = t.slice(0, 1).to_pylist()[0]
        for k, v in row.items():
            print("   [0] %-28s %s" % (k, short(v)))


def zipf(p, nshow=40):
    z = zipfile.ZipFile(p)
    infos = z.infolist()
    tot = sum(i.file_size for i in infos)
    print("ZIP %s members %d uncompressed %.3f GB" % (p, len(infos), tot / 1e9))
    exts = {}
    for i in infos:
        e = os.path.splitext(i.filename)[1]
        exts[e] = exts.get(e, 0) + 1
    print("   extensions", sorted(exts.items(), key=lambda x: -x[1])[:15])
    for i in infos[:nshow]:
        print("   %12d %s" % (i.file_size, i.filename))
    small = [i for i in infos if not i.is_dir() and i.file_size < 200000 and
             os.path.splitext(i.filename)[1] in (".csv", ".json", ".txt", ".md", ".yaml", ".yml", ".dat", ".py", "")]
    for i in small[:6]:
        print("   --- head of", i.filename)
        print("   " + z.read(i).decode("utf-8", "replace")[:1500].replace("\n", "\n   "))


for p in sys.argv[1:]:
    try:
        if p.endswith(".parquet"):
            parquet(p)
        elif p.endswith(".zip"):
            zipf(p)
        elif os.path.isdir(p):
            for dp, dn, fn in os.walk(p):
                for f in sorted(fn):
                    print("%10d %s" % (os.path.getsize(os.path.join(dp, f)), os.path.join(dp, f)))
    except Exception as e:
        print("ERROR", p, repr(e))
