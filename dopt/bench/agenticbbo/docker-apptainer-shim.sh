#!/usr/bin/env bash
# docker CLI shim for AgenticBBO-Bench (lamda-bbo/agentic-bbo @ a93ba3f) on hosts
# without a Docker daemon. It implements exactly the four docker calls the
# benchmark's isolated_docker backend makes, and maps them onto apptainer:
#
#   docker info --format {{.ServerVersion}}          general_agent_engines.py:_native_isolation_backend
#   docker image inspect IMAGE                         general_agent_engines.py:_native_black_box_error
#   docker run --rm --init --name N --network none --read-only --user U:G --cap-drop ALL
#       --security-opt no-new-privileges --pids-limit 256 --memory 4g --cpus C
#       --tmpfs /tmp:... --workdir /workspace --mount type=bind,src=S,dst=D[,readonly]...
#       --env K=V... --entrypoint python3 IMAGE /opt/bbo-entry.py CMD...
#                                                      isolated_docker.py:IsolatedDockerRuntime.command
#   docker rm -f N                                     isolated_docker.py:IsolatedDockerRuntime.close
#
# Install as an executable named `docker` in a directory that precedes everything
# else on PATH for the benchmark process only (env.sh does this).
#
# Configuration (environment):
#   BBO_DOCKER_SHIM_IMAGES   file with lines "<docker tag> <sif path> <sha256>" (default: <shim dir>/images.conf)
#   BBO_DOCKER_SHIM_STATE    per-container pid/tmp records (default: ${TMPDIR:-/tmp}/bbo-docker-shim-<uid>)
#   BBO_DOCKER_SHIM_TMPROOT  where each container's private /tmp is created (default: ${TMPDIR:-/tmp})
#   BBO_DOCKER_SHIM_NET      apptainer network args (default: "--net --network none")
#   BBO_DOCKER_SHIM_NOMOUNT  apptainer --no-mount value (default: "bind-paths")
#   BBO_APPTAINER_BIN        apptainer executable (default: apptainer)
#   BBO_DOCKER_SHIM_LOG      append one JSON line per translated `run` (default: <state>/launches.jsonl)
set -euo pipefail

SHIM_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
IMAGES_CONF="${BBO_DOCKER_SHIM_IMAGES:-$SHIM_DIR/images.conf}"
STATE="${BBO_DOCKER_SHIM_STATE:-${TMPDIR:-/tmp}/bbo-docker-shim-$(id -u)}"
TMPROOT="${BBO_DOCKER_SHIM_TMPROOT:-${TMPDIR:-/tmp}}"
APPTAINER="${BBO_APPTAINER_BIN:-apptainer}"
NET_ARGS="${BBO_DOCKER_SHIM_NET---net --network none}"
NOMOUNT="${BBO_DOCKER_SHIM_NOMOUNT-bind-paths}"
LAUNCH_LOG="${BBO_DOCKER_SHIM_LOG:-$STATE/launches.jsonl}"
mkdir -p "$STATE"

die() { echo "docker-shim: $*" >&2; exit "${2:-125}"; }
image_field() { # $1=tag $2=column (2=sif, 3=sha256)
  [ -f "$IMAGES_CONF" ] || return 0
  awk -v t="$1" -v c="$2" '$1==t {print $c; exit}' "$IMAGES_CONF"
}

sub="${1:-}"; [ $# -gt 0 ] && shift
case "$sub" in
  info)
    # Only `docker info --format {{.ServerVersion}}` is used (rc 0 means "daemon available").
    v="$("$APPTAINER" --version 2>/dev/null | awk '{print $NF}')" || true
    [ -n "$v" ] || die "apptainer not available" 1
    echo "apptainer-shim-$v"
    exit 0
    ;;
  image)
    [ "${1:-}" = "inspect" ] && [ -n "${2:-}" ] || die "unsupported: docker image $*" 1
    sif="$(image_field "$2" 2)"; sha="$(image_field "$2" 3)"
    if [ -z "$sif" ] || [ ! -f "$sif" ]; then
      echo "Error: No such image: $2" >&2; exit 1
    fi
    printf '[{"Id":"sha256:%s","RepoTags":["%s"],"Driver":"apptainer-sif","Sif":"%s"}]\n' "$sha" "$2" "$sif"
    exit 0
    ;;
  rm)
    names=()
    for a in "$@"; do case "$a" in -f|--force) ;; -*) ;; *) names+=("$a") ;; esac; done
    for n in "${names[@]}"; do
      rec="$STATE/$n.rec"
      [ -f "$rec" ] || continue
      pid="$(sed -n 's/^pid=//p' "$rec")"; tmp="$(sed -n 's/^tmp=//p' "$rec")"
      if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        for _ in 1 2 3 4 5; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
      fi
      case "$tmp" in "$TMPROOT"/bbo-ctmp-*) rm -rf -- "$tmp" ;; esac
      rm -f -- "$rec"
    done
    exit 0
    ;;
  run) ;;
  *) die "unsupported docker subcommand: ${sub:-<none>} $*" 1 ;;
esac

# ---- docker run -> apptainer exec ------------------------------------------------
name=""; workdir=""; entry=""; image=""; network=""
binds=(); envs=(); ignored=()
while [ $# -gt 0 ]; do
  case "$1" in
    --rm|--init|--read-only) shift ;;                      # apptainer exec is ephemeral; --containall gives a shim init (PID ns); SIF is read-only
    --name) name="$2"; shift 2 ;;
    --network) network="$2"; shift 2 ;;
    --user) shift 2 ;;                                     # apptainer always runs as the invoking uid:gid (= the value docker is given)
    --cap-drop|--security-opt|--pids-limit|--memory|--cpus) ignored+=("$1=$2"); shift 2 ;;
    --tmpfs) shift 2 ;;                                    # replaced by a private host directory bound at /tmp (see below)
    --workdir) workdir="$2"; shift 2 ;;
    --mount)
      spec="$2"; shift 2
      src=""; dst=""; ro=""
      IFS=',' read -r -a kv <<< "$spec"
      for item in "${kv[@]}"; do
        case "$item" in
          type=bind) ;;
          src=*|source=*) src="${item#*=}" ;;
          dst=*|destination=*|target=*) dst="${item#*=}" ;;
          readonly|ro|readonly=true|ro=true) ro=":ro" ;;
          *) die "unsupported --mount item: $item" ;;
        esac
      done
      [ -n "$src" ] && [ -n "$dst" ] || die "incomplete --mount: $spec"
      case "$src$dst" in *:*) die "':' in bind path is not representable: $spec" ;; esac
      binds+=("$src" "$dst" "$ro")
      ;;
    --env) envs+=("$2"); shift 2 ;;
    --entrypoint) entry="$2"; shift 2 ;;
    -*) die "unsupported docker run option: $1" ;;
    *) image="$1"; shift; break ;;
  esac
done
[ -n "$image" ] || die "no image given"
[ "$network" = "none" ] || die "only --network none is supported (got '${network:-<unset>}')"
sif="$(image_field "$image" 2)"
[ -n "$sif" ] && [ -f "$sif" ] || die "no SIF registered for image $image in $IMAGES_CONF"

ctmp="$(mktemp -d "$TMPROOT/bbo-ctmp-XXXXXXXX")"
chmod 700 "$ctmp"

# Environment: --containall implies --cleanenv; APPTAINERENV_* is the documented way
# to pass variables into a clean environment. HOME must be set with --home.
home_dst=""
for kvp in "${envs[@]}"; do
  k="${kvp%%=*}"; v="${kvp#*=}"
  [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || die "bad env name: $k"
  if [ "$k" = "HOME" ]; then home_dst="$v"; continue; fi
  export "APPTAINERENV_$k=$v"
done

aargs=(exec --containall)
[ -n "$NOMOUNT" ] && aargs+=(--no-mount "$NOMOUNT")
# shellcheck disable=SC2206
[ -n "$NET_ARGS" ] && aargs+=($NET_ARGS)
aargs+=(--bind "$ctmp:/tmp")
i=0
while [ $i -lt ${#binds[@]} ]; do
  aargs+=(--bind "${binds[$i]}:${binds[$((i+1))]}${binds[$((i+2))]}")
  i=$((i+3))
done
if [ -n "$home_dst" ]; then
  # Map HOME onto the host directory that the bind list already places there.
  home_src=""; best=0; i=0
  while [ $i -lt ${#binds[@]} ]; do
    d="${binds[$((i+1))]}"
    if [ "$home_dst" = "$d" ] || [[ "$home_dst" == "$d"/* ]]; then
      if [ ${#d} -gt $best ]; then best=${#d}; home_src="${binds[$i]}${home_dst#"$d"}"; fi
    fi
    i=$((i+3))
  done
  if [ -n "$home_src" ]; then mkdir -p "$home_src"; aargs+=(--home "$home_src:$home_dst")
  else aargs+=(--no-home); export "APPTAINERENV_HOME_REQUESTED=$home_dst"; fi
else
  aargs+=(--no-home)
fi
[ -n "$workdir" ] && aargs+=(--pwd "$workdir")
aargs+=("$sif")
[ -n "$entry" ] && aargs+=("$entry")
aargs+=("$@")

if [ -n "$name" ]; then
  printf 'pid=%s\ntmp=%s\nsif=%s\n' "$$" "$ctmp" "$sif" > "$STATE/$name.rec"
fi
python3 - "$LAUNCH_LOG" "$name" "$image" "$sif" "${ignored[*]:-}" "${APPTAINER}" "${aargs[@]}" <<'PY' 2>/dev/null || true
import json, sys, time
log, name, image, sif, ignored, apptainer, *argv = sys.argv[1:]
with open(log, "a") as h:
    h.write(json.dumps({"t": time.time(), "name": name, "image": image, "sif": sif,
                        "docker_flags_not_enforced": ignored.split(), "argv": [apptainer, *argv]}) + "\n")
PY
exec "$APPTAINER" "${aargs[@]}"
