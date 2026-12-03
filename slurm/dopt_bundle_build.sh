#!/bin/bash
# Relocatable dopt solver bundle, built on trace (glibc 2.28) for drc and Orchard.
#   bash slurm/dopt_bundle_build.sh TAG
# Output: $S/bundle/dopt_solvers_TAG/{dopt_solvers_TAG.tar.gz,SHA256SUMS,BUILD.json}
# Contents of the tarball (unpack anywhere, then run ./setup.sh once, then `source env.sh`):
#   py/        the families' dopt conda env (same conda builds), compilers dropped, plus the
#              harness client's tokenizer stack (transformers/tokenizers/jinja2 as in envs/harness);
#              packed with conda-pack, prefixes fixed by setup.sh (conda-unpack)
#   ngspice/   ngspice 44.2 (source build, KLU); rpath -> py/lib; spinit codemodel paths set by setup.sh
#   xfoil/     XFOIL 6.99 (MIT source); rpath -> py/lib
#   pdk/       sky130A (volare c6d73a35, sky130_fd_pr) with the families' dopt_tt.lib.spice
#   t1/        T1 record backends: slic/ (SLIC env, conda-pack), slic-agent/ (repo),
#              loadbench_tb/ (LOADBench testbench + reduced PDK), AnalogGym/ (clone 0a9d1390)
#   code/dopt  the dopt package at build time (hosts may point DOPT_CODE at a newer checkout)
#   bin/ngspice  wrapper setting SPICE_LIB_DIR
#   env.sh, setup.sh, BUILD.json
set -euo pipefail
trap 'echo "ABORT: line $LINENO: $BASH_COMMAND (exit $?)"' ERR
TAG=${1:?tag}
S=/trace/scratch/biosimmlab/wxu2/dopt
MM=/trace/home/wxu2/dopt/envs/bin/micromamba
CODE=/trace/home/wxu2/dopt/repo/harness
W=$S/bundle/build_$TAG
OUT=$S/bundle/dopt_solvers_$TAG
export MAMBA_ROOT_PREFIX=$S/mamba CONDA_PKGS_DIRS=$S/mamba/pkgs PIP_CACHE_DIR=$S/cache/pip XDG_CACHE_HOME=$S/cache/xdg
export OMP_NUM_THREADS=1 TMPDIR=$S/tmp
mkdir -p $TMPDIR
rm -rf $W $OUT; mkdir -p $W/stage $OUT
ST=$W/stage
echo "=== $(date -Is) $(hostname) build $TAG"

# 1. py env: the dopt env's exact conda builds, compilers/git dropped
$S/envs/dopt/bin/python - "$S/envs/dopt" "$W/py_explicit.txt" <<'EOF'
import json, glob, os, re, sys
src, out = sys.argv[1], sys.argv[2]
drop = re.compile(r"^(gcc|gxx|gfortran|binutils|sysroot|kernel-headers|libgcc-devel|libstdcxx-devel|libsanitizer|conda-gcc-specs|git)([-_].*)?$")
urls, dropped = [], []
for f in sorted(glob.glob(os.path.join(src, "conda-meta", "*.json"))):
    m = json.load(open(f))
    if drop.match(m["name"]):
        dropped.append(m["name"]); continue
    urls.append(m["url"] + ("#" + m["md5"] if m.get("md5") else ""))
open(out, "w").write("@EXPLICIT\n" + "\n".join(urls) + "\n")
print("explicit:", len(urls), "packages; dropped:", sorted(dropped))
EOF
$MM create -y -q -p $W/py --file $W/py_explicit.txt
# client stack + tools, numeric stack pinned to the dopt env's builds
pin() { $S/envs/dopt/bin/python -c "import json,glob; m=[json.load(open(f)) for f in glob.glob('$S/envs/dopt/conda-meta/$1-[0-9]*.json')][0]; print('%s==%s=%s' % (m['name'], m['version'], m['build']))"; }
$MM install -y -q -p $W/py -c conda-forge conda-pack patchelf \
  "$(pin numpy)" "$(pin scipy)" "$(pin libopenblas)" "$(pin python)" "$(pin scikit-fem)" "$(pin meshio)"
# transformers/tokenizers/jinja2 from pip at the trace harness env's versions (its pip freeze as constraints)
$S/envs/harness/bin/python -m pip freeze --exclude-editable 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+==' > $W/harness_constraints.txt
$W/py/bin/python -m pip install -q --constraint $W/harness_constraints.txt "transformers==5.25.1" "tokenizers==0.23.3" "jinja2==3.1.6"
$W/py/bin/python -c 'import importlib.metadata as m, sys; bad=[p for p in ("numpy","scipy","scikit-fem","meshio") if (m.distribution(p).read_text("INSTALLER") or "").strip()!="conda"]; sys.exit("ABORT: pip replaced %s" % bad if bad else 0)'
# the numeric stack must be the dopt env's, build for build
$S/envs/dopt/bin/python - "$S/envs/dopt" "$W/py" <<'EOF'
import json, glob, os, sys
def meta(p): return {json.load(open(f))["name"]: (json.load(open(f))["version"], json.load(open(f))["build"]) for f in glob.glob(os.path.join(p, "conda-meta", "*.json"))}
a, b = meta(sys.argv[1]), meta(sys.argv[2])
changed = {k: (a[k], b[k]) for k in a if k in b and a[k] != b[k]}
added = sorted(set(b) - set(a))
print("changed vs dopt env:", changed); print("added:", added)
key = ("python", "numpy", "scipy", "libopenblas", "libblas", "libcblas", "liblapack", "scikit-fem", "meshio",
       "libgfortran5", "libgfortran", "libstdcxx", "libgcc", "libgomp", "libx11", "matplotlib-base")
bad = {k: v for k, v in changed.items() if k in key}
if bad: sys.exit("ABORT: numeric/runtime packages differ from the dopt env: %s" % bad)
EOF
$W/py/bin/python -c 'import numpy, scipy, skfem, meshio, transformers, jinja2; print("py ok", numpy.__version__, scipy.__version__, transformers.__version__)'
$W/py/bin/conda-pack -p $W/py -o $W/py.tar --format tar --ignore-missing-files --n-threads 8 -q
mkdir -p $ST/py && tar -xf $W/py.tar -C $ST/py && rm -f $W/py.tar

# 2. ngspice + xfoil, rpath into py/lib
cp -a $S/envs/ngspice $ST/ngspice
mkdir -p $ST/xfoil/bin && cp -a /trace/home/wxu2/dopt/envs/bin/xfoil $ST/xfoil/bin/
$W/py/bin/patchelf --set-rpath '$ORIGIN/../../py/lib' $ST/ngspice/bin/ngspice
$W/py/bin/patchelf --set-rpath '$ORIGIN/../../py/lib' $ST/xfoil/bin/xfoil
SP=$ST/ngspice/share/ngspice/scripts/spinit
sed -i "s#$(readlink -f $S/envs/ngspice)#@NGSPICE_PREFIX@#g; s#$S/envs/ngspice#@NGSPICE_PREFIX@#g" $SP
grep -q '@NGSPICE_PREFIX@' $SP || { echo "ABORT: spinit prefix not found"; exit 3; }
mkdir -p $ST/bin
cat > $ST/bin/ngspice <<'EOF'
#!/bin/sh
B=$(cd "$(dirname "$0")/.." && pwd -P)
SPICE_LIB_DIR="$B/ngspice/share/ngspice" SPICE_SCRIPTS="$B/ngspice/share/ngspice/scripts" exec "$B/ngspice/bin/ngspice" "$@"
EOF
chmod +x $ST/bin/ngspice

# 3. PDK (whole sky130A from volare, 101 MB; includes dopt_tt.lib.spice)
cp -aL $S/pdk $ST/pdk

# 4. T1 record backends
mkdir -p $ST/t1
$W/py/bin/conda-pack -p /trace/scratch/biosimmlab/wxu2/dopt_bench/envs/slic -o $W/slic.tar --format tar \
  --ignore-missing-files --ignore-editable-packages --n-threads 8 -q
mkdir -p $ST/t1/slic && tar -xf $W/slic.tar -C $ST/t1/slic && rm -f $W/slic.tar
cp -aL /trace/scratch/biosimmlab/wxu2/dopt_bench/repo/slic-agent $ST/t1/slic-agent
cp -aL $S/data/loadbench_tb $ST/t1/loadbench_tb
cp -aL /trace/home/wxu2/dopt/data/src/AnalogGym $ST/t1/AnalogGym
rm -rf $ST/t1/AnalogGym/.git $ST/t1/slic-agent/.git

# 5. code snapshot
mkdir -p $ST/code && cp -a $CODE/dopt $ST/code/dopt && find $ST/code -name __pycache__ -prune -exec rm -rf {} +

# 6. env.sh / setup.sh
cat > $ST/env.sh <<'EOF'
# source me: solver paths for the dopt families (bundle root = this directory)
B=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
[ -f "$B/.unpacked" ] || echo "dopt bundle: run $B/setup.sh first" >&2
export DOPT_SOLVERS=$B DOPT_PY=$B/py/bin/python DOPT_PYTHON=$B/py/bin/python
export DOPT_NGSPICE=$B/bin/ngspice DOPT_XFOIL=$B/xfoil/bin/xfoil DOPT_PDK=$B/pdk
export DOPT_SLIC_BIN=$B/t1/slic/bin SLIC_REPO=$B/t1/slic-agent DOPT_LOADBENCH_TB=$B/t1/loadbench_tb
export DOPT_ANALOGGYM=$B/t1/AnalogGym/AnalogGym
export DOPT_CODE=${DOPT_CODE:-$B/code}
export PYTHONPATH=$DOPT_CODE${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
EOF
cat > $ST/setup.sh <<'EOF'
#!/bin/bash
# one-time fix-up after unpacking at the final location
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd -P)
for e in "$B/py" "$B/t1/slic"; do
  PATH="$e/bin:$PATH" "$e/bin/python" "$e/bin/conda-unpack" 2>/dev/null || PATH="$e/bin:$PATH" "$e/bin/conda-unpack"
done
sed -i "s#@NGSPICE_PREFIX@#$B/ngspice#g" "$B/ngspice/share/ngspice/scripts/spinit"
touch "$B/.unpacked"
echo "dopt bundle ready at $B"
EOF
chmod +x $ST/setup.sh

# 7. BUILD.json, tarball, checksums
$W/py/bin/python - "$ST" "$TAG" <<'EOF'
import json, os, platform, subprocess, sys, hashlib, time
st, tag = sys.argv[1], sys.argv[2]
def run(c):
    try: return subprocess.run(c, capture_output=True, text=True, timeout=60).stdout.strip()[:400]
    except Exception as e: return repr(e)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
b = {"tag": tag, "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(), "glibc": platform.libc_ver(),
     "ngspice": run([os.path.join(st, "ngspice/bin/ngspice"), "--version"]).splitlines()[:2],
     "xfoil_sha256": sha(os.path.join(st, "xfoil/bin/xfoil")),
     "dopt_tt_lib_sha256": sha(os.path.join(st, "pdk/sky130A/libs.tech/ngspice/dopt_tt.lib.spice")),
     "pdk": "sky130A volare c6d73a35 (sky130_fd_pr)", "analoggym": "0a9d1390",
     "slic": "slic-agent@6f26623 (slic-data@55645752), PTM, ngspice-41 in its own env"}
json.dump(b, open(os.path.join(st, "BUILD.json"), "w"), indent=1)
print(json.dumps(b))
EOF
cp $ST/BUILD.json $OUT/
tar -C $ST -czf $OUT/dopt_solvers_$TAG.tar.gz .
(cd $OUT && sha256sum dopt_solvers_$TAG.tar.gz > SHA256SUMS)
du -sh $ST $OUT/dopt_solvers_$TAG.tar.gz
echo "=== $(date -Is) built $OUT"

# 8. check records (first record per family from v2 and v3, read on trace), then a test install on trace
$W/py/bin/python - $OUT/check_records.jsonl $S/data/families/v2 $S/data/families/v3 <<'EOF'
import json, os, sys
out, dirs = sys.argv[1], sys.argv[2:]
with open(out, "w") as fo:
    for d in dirs:
        for fam in ("T1", "T2", "T3", "T4"):
            p = os.path.join(d, fam, "problems.jsonl")
            if os.path.exists(p):
                fo.write(open(p).readline())
EOF
T=$S/bundle/test_$TAG
rm -rf $T; mkdir -p $T
tar -xzf $OUT/dopt_solvers_$TAG.tar.gz -C $T
$T/setup.sh
( source $T/env.sh; cd $TMPDIR; $DOPT_PY -m dopt.solver_check $OUT/check_records.jsonl --n 2 --out $OUT/check_trace.json ) || echo "CHECK FAILED on trace"
~/bin/gbk.sh $OUT trace/scratch/dopt/bundle/dopt_solvers_$TAG keep
echo "=== $(date -Is) done"
