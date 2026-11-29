#!/usr/bin/env bash
# Login-node preflight in plain bash: run it before the Python environment exists.
#
#   bash scripts/preflight.sh [--profile cluster/profile.local.yaml] [options]
#
# One PASS / WARN / FAIL line per check and a summary; exit status 1 when any check FAILs. It needs no
# GPU. `ftax preflight` runs the same checks from Python (same names and wording).
#
# Settings come from --profile (needs python3 with PyYAML) or from the options below; an option given
# after --profile overrides the profile.
#
#   --account NAME                      Slurm account
#   --partition NAME[:TYPE[:GPUS[:MAXTIME]]]   a partition to check, repeatable
#   --default-partition                 the first --partition is the default (implied when only one is given)
#   --gres-style STYLE                  gpu_type_count (default), gpu_count or gpus_per_node_flag
#   --module NAME                       environment module to load, repeatable, in order
#   --venv PATH                         virtualenv to activate
#   --container-runtime apptainer|enroot, --container-image PATH_OR_URI
#   --dir LABEL=PATH                    project, scratch, trace or cache directory, repeatable
#   --min-free-gb N                     warn below this much free space (default 20)
#   --compute-internet yes|no|unknown   whether compute nodes have internet (default unknown)
#   --model REPO_ID                     a Hugging Face model that must be cached, repeatable
#   --create                            create missing directories
#
# Environment: FTAX_PYTHON (default python3), FTAX_BASH_FLAGS (default -lc; the login shell is what
# defines `module` on most clusters).
set -uo pipefail

PY="${FTAX_PYTHON:-python3}"
BASH_FLAGS="${FTAX_BASH_FLAGS:--lc}"
account=""
gres_style="gpu_type_count"
venv=""
container_runtime=""
container_image=""
min_free_gb=20
compute_internet="unknown"
create=0
default_set=0
partitions=()
modules=()
models=()
declare -A dirs=()
n_pass=0
n_warn=0
n_fail=0

emit() { # STATUS NAME MESSAGE [FIX]
  printf '%-4s  %s: %s\n' "$1" "$2" "$3"
  if [ "$1" != PASS ] && [ -n "${4:-}" ]; then printf '      -> %s\n' "$4"; fi
  case "$1" in
    PASS) n_pass=$((n_pass + 1)) ;;
    WARN) n_warn=$((n_warn + 1)) ;;
    FAIL) n_fail=$((n_fail + 1)) ;;
  esac
}

usage() { sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; }

# ---- read the profile through python3 + PyYAML, as NUL-separated options -----------------------------------
profile_args() {
  "$PY" - "$1" <<'PYEOF'
import sys
try:
    import yaml
except ImportError:
    sys.stderr.write("PyYAML is not available: pass the options instead of --profile\n")
    sys.exit(3)
d = yaml.safe_load(open(sys.argv[1])) or {}
out = []
def opt(name, value):
    if value is not None and value != "":
        out.extend([name, str(value)])
s, sw, p = d.get("slurm") or {}, d.get("software") or {}, d.get("paths") or {}
opt("--account", s.get("account"))
opt("--gres-style", s.get("gres_style"))
parts = s.get("partitions") or []
default = s.get("default_partition")
parts = sorted(parts, key=lambda x: x.get("name") != default)  # the default partition first
if default and any(x.get("name") == default for x in parts):
    out.append("--default-partition")
for x in parts:
    spec = ":".join(str(x.get(k) or "") for k in ("name", "gpu_type", "gpus_per_node", "max_time"))
    opt("--partition", spec.rstrip(":"))
for m in sw.get("modules") or []:
    opt("--module", m)
opt("--venv", sw.get("venv_path"))
c = sw.get("container") or {}
opt("--container-runtime", c.get("runtime"))
opt("--container-image", c.get("image"))
for label, key in (("project", "project_dir"), ("scratch", "scratch_dir"), ("trace", "trace_dir"), ("cache", "cache_dir")):
    if p.get(key):
        opt("--dir", f"{label}={p[key]}")
opt("--min-free-gb", p.get("min_free_gb"))
ci = p.get("compute_internet")
opt("--compute-internet", {True: "yes", False: "no"}.get(ci, "unknown"))
sys.stdout.write("\0".join(out) + ("\0" if out else ""))
PYEOF
}

args=("$@")
i=0
while [ $i -lt ${#args[@]} ]; do
  if [ "${args[$i]}" = "--profile" ]; then
    file="${args[$((i + 1))]:-}"
    if [ ! -f "$file" ]; then
      echo "profile $file not found" >&2
      exit 2
    fi
    mapfile -d '' -t from_profile < <(profile_args "$file")
    if [ ${#from_profile[@]} -eq 0 ] && ! "$PY" -c 'import yaml' 2>/dev/null; then exit 2; fi
    rest=("${args[@]:0:i}" "${args[@]:$((i + 2))}")
    args=("${from_profile[@]}" "${rest[@]}")
    break
  fi
  i=$((i + 1))
done

set -- "${args[@]}"
while [ $# -gt 0 ]; do
  case "$1" in
    -h | --help) usage; exit 0 ;;
    --account) account="${2:?--account needs a value}"; shift 2 ;;
    --partition) partitions+=("${2:?--partition needs a value}"); shift 2 ;;
    --default-partition) default_set=1; shift ;;
    --gres-style) gres_style="${2:?}"; shift 2 ;;
    --module) modules+=("${2:?}"); shift 2 ;;
    --venv) venv="${2:?}"; shift 2 ;;
    --container-runtime) container_runtime="${2:?}"; shift 2 ;;
    --container-image) container_image="${2:?}"; shift 2 ;;
    --dir)
      label="${2:?}"
      case "$label" in
        project=* | scratch=* | trace=* | cache=*) dirs["${label%%=*}"]="${label#*=}" ;;
        *) echo "--dir expects project=, scratch=, trace= or cache=PATH" >&2; exit 2 ;;
      esac
      shift 2 ;;
    --min-free-gb) min_free_gb="${2:?}"; shift 2 ;;
    --compute-internet) compute_internet="${2:?}"; shift 2 ;;
    --model) models+=("${2:?}"); shift 2 ;;
    --create) create=1; shift ;;
    --profile) shift 2 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

# ---- helpers -----------------------------------------------------------------------------------------------------
slurm_seconds() { # Slurm time -> seconds
  local t="$1" days=0 h=0 m=0 s=0
  if [[ "$t" == *-* ]]; then days="${t%%-*}"; t="${t#*-}"; IFS=: read -r h m s <<<"$t"
  else
    local n
    n=$(tr -cd ':' <<<"$t" | wc -c)
    case "$n" in
      0) m="$t" ;;
      1) IFS=: read -r m s <<<"$t" ;;
      *) IFS=: read -r h m s <<<"$t" ;;
    esac
  fi
  echo $((10#${days:-0} * 86400 + 10#${h:-0} * 3600 + 10#${m:-0} * 60 + 10#${s:-0}))
}

nearest_existing() {
  local p="$1"
  while [ ! -e "$p" ] && [ "$p" != "/" ] && [ "$p" != "." ]; do p="$(dirname "$p")"; done
  echo "$p"
}

free_gb() { # path -> free GiB with one decimal, empty if unknown
  df -Pk "$(nearest_existing "$1")" 2>/dev/null | awk 'NR==2 {printf "%.1f", $4 / 1048576}'
}

# ---- 1. profile facts --------------------------------------------------------------------------------------------
unknown=()
[ -z "$account" ] && unknown+=("slurm.account")
[ ${#partitions[@]} -eq 0 ] && unknown+=("slurm.partitions")
[ ${#modules[@]} -eq 0 ] && [ -z "$venv" ] && [ -z "$container_image" ] && unknown+=("software (modules, venv or container)")
for k in project scratch trace cache; do [ -z "${dirs[$k]:-}" ] && unknown+=("paths.${k}_dir"); done
[ "$compute_internet" = unknown ] && unknown+=("paths.compute_internet")
if [ ${#unknown[@]} -eq 0 ]; then
  emit PASS profile "every fact the checks need is stated"
else
  list=$(printf '%s, ' "${unknown[@]}")
  emit WARN profile "${#unknown[@]} fact(s) unknown, so some checks are skipped: ${list%, }" \
    "pass the options or fill in cluster/profile.local.yaml"
fi

# ---- 2. Slurm ------------------------------------------------------------------------------------------------------
sinfo_out=""
slurm_ok=0
if ! sinfo_out=$(sinfo -h -o "%P|%a|%l|%D|%G" 2>&1); then
  emit FAIL slurm "sinfo failed: ${sinfo_out:-no output}" "run this on a login node with Slurm on the PATH"
  sinfo_out=""
elif ! { squeue -h -o %i --me >/dev/null 2>&1 || squeue -h -o %i -u "${USER:-$(id -un)}" >/dev/null 2>&1; }; then
  emit FAIL slurm "squeue failed" "the Slurm controller may be down"
else
  n_parts=$(printf '%s\n' "$sinfo_out" | awk -F'|' 'NF == 5 {sub(/\*$/, "", $1); seen[$1] = 1} END {print length(seen)}')
  emit PASS slurm "sinfo and squeue respond ($n_parts partitions)"
  slurm_ok=1
fi

if [ $slurm_ok -eq 1 ]; then
  # account
  if [ -z "$account" ]; then
    emit WARN account "no account in the profile; skipped" "set slurm.account"
  elif ! accts=$(sacctmgr -n -P show assoc "user=${USER:-$(id -un)}" format=account 2>&1); then
    emit WARN account "cannot verify '$account': sacctmgr failed (${accts:-no output})" \
      "some sites block sacctmgr; ask your administrator"
  elif printf '%s\n' "$accts" | tr -d ' ' | grep -qx -- "$account"; then
    emit PASS account "'$account' is one of your accounts"
  else
    have=$(printf '%s\n' "$accts" | tr -d ' ' | sort -u | paste -sd, - | sed 's/,/, /g')
    emit FAIL account "'$account' is not among your accounts (${have:-none})" "set slurm.account to one of them"
  fi

  # partitions
  gpu_summary() { # gres text -> "a100x4, h100x2"
    printf '%s\n' "$1" | tr ',' '\n' | sed -n 's/^gpu:\(\([^:()]*\):\)\{0,1\}\([0-9][0-9]*\).*/\2 \3/p' |
      awk '{t = ($1 == "" || NF == 1) ? "untyped" : $1; n = (NF == 1) ? $1 : $2; if (n > m[t]) m[t] = n} END {for (t in m) print t "x" m[t]}' |
      sort | paste -sd, - | sed 's/,/, /g'
  }
  gpu_max() { # gres text, type -> max count (0 if absent)
    printf '%s\n' "$1" | tr ',' '\n' | sed -n "s/^gpu:$2:\([0-9][0-9]*\).*/\1/p" | sort -n | tail -1 | grep . || echo 0
  }
  if [ ${#partitions[@]} -eq 0 ]; then
    emit WARN partition "no partitions in the profile; skipped" "set slurm.partitions"
  fi
  for spec in "${partitions[@]}"; do
    IFS=: read -r pname ptype pgpus pmax <<<"$spec"
    rows=$(printf '%s\n' "$sinfo_out" | awk -F'|' -v n="$pname" 'NF == 5 {p = $1; sub(/\*$/, "", p); if (p == n) print}')
    if [ -z "$rows" ]; then
      avail=$(printf '%s\n' "$sinfo_out" | awk -F'|' 'NF == 5 {sub(/\*$/, "", $1); print $1}' | sort -u | paste -sd, - | sed 's/,/, /g')
      emit FAIL "partition:$pname" "not listed by sinfo (available: ${avail:-none})" "fix slurm.partitions[].name"
      continue
    fi
    gres=$(printf '%s\n' "$rows" | awk -F'|' '{print $5}' | paste -sd, -)
    summary=$(gpu_summary "$gres")
    if printf '%s\n' "$rows" | awk -F'|' '$2 == "up" {f = 1} END {exit !f}'; then
      emit PASS "partition:$pname" "up; ${summary:-no GPUs}"
    else
      emit WARN "partition:$pname" "state is not 'up' (jobs queue but will not start)" "pick another partition"
    fi
    if [ -n "${ptype:-}" ]; then
      have=$(gpu_max "$gres" "$ptype")
      if [ "$have" -eq 0 ]; then
        emit FAIL "gpu-type:$pname" "'$ptype' is not a GPU type of the partition (${summary:-no GPUs})" \
          "fix gpu_type, or use gres_style: gpu_count if the cluster has untyped GPUs"
      elif [ -n "${pgpus:-}" ] && [ "$pgpus" -gt "$have" ]; then
        emit FAIL "gpu-count:$pname" "profile says $pgpus GPUs per node, sinfo shows $have" "fix gpus_per_node"
      fi
    fi
    if [ -n "${pmax:-}" ]; then
      limit=$(printf '%s\n' "$rows" | head -1 | awk -F'|' '{print $3}')
      if [ "$limit" != infinite ] && [ "$limit" != UNLIMITED ] && [ "$(slurm_seconds "$pmax")" != "$(slurm_seconds "$limit")" ]; then
        emit WARN "time-limit:$pname" "profile says $pmax, sinfo says $limit" "fix max_time"
      fi
    fi
  done

  # the GPU request of the one-GPU job on the default partition
  if [ ${#partitions[@]} -eq 1 ] || { [ ${#partitions[@]} -gt 1 ] && [ "$default_set" -eq 1 ]; }; then
    IFS=: read -r dname dtype _ _ <<<"${partitions[0]}"
    case "$gres_style" in
      gpus_per_node_flag) request="--gpus-per-node=${dtype:+$dtype:}1" ;;
      gpu_count) request="--gres=gpu:1" ;;
      *) if [ -n "${dtype:-}" ]; then request="--gres=gpu:$dtype:1"; else request="--gres=gpu:1"; fi ;;
    esac
    rows=$(printf '%s\n' "$sinfo_out" | awk -F'|' -v n="$dname" 'NF == 5 {p = $1; sub(/\*$/, "", p); if (p == n) print}')
    gres=$(printf '%s\n' "$rows" | awk -F'|' '{print $5}' | paste -sd, -)
    if [ -z "$rows" ]; then
      emit FAIL gres "partition '$dname' is not listed by sinfo" "fix default_partition"
    elif [ "$gres_style" != gpu_count ] && [ -n "${dtype:-}" ] && [ "$(gpu_max "$gres" "$dtype")" -eq 0 ]; then
      emit FAIL gres "$request is not valid on '$dname': it offers $(gpu_summary "$gres")" "fix gpu_type or gres_style"
    elif [ -z "$(gpu_summary "$gres")" ]; then
      emit FAIL gres "$request: '$dname' has no GPUs" "pick a GPU partition"
    else
      emit PASS gres "$request is valid on '$dname'"
    fi
  else
    emit WARN gres "no default partition; cannot check the GPU request" "set default_partition"
  fi
fi

# ---- 3. software ---------------------------------------------------------------------------------------------------
if [ ${#modules[@]} -eq 0 ] && [ -z "$venv" ] && [ -z "$container_image" ]; then
  emit WARN software "no modules, container or virtualenv in the profile" "set software.kind"
fi
script=""
for m in "${modules[@]}"; do
  script="${script:+$script && }module load $m"
  if out=$(bash "$BASH_FLAGS" "$script" 2>&1); then
    emit PASS "module:$m" "loads"
  else
    emit FAIL "module:$m" "'module load $m' failed: $(printf '%s\n' "$out" | tail -1)" "check 'module avail'"
    break
  fi
done
if [ -n "$venv" ]; then
  if [ ! -e "$venv/bin/activate" ]; then
    emit FAIL venv "$venv/bin/activate does not exist" "create the virtualenv (uv sync) or fix venv_path"
  elif out=$(bash -c "source '$venv/bin/activate' && python -c 'import sys'" 2>&1); then
    emit PASS venv "activates and runs python"
  else
    emit FAIL venv "activation failed: $out" "recreate the virtualenv"
  fi
fi
if [ -n "$container_runtime" ]; then
  if command -v "$container_runtime" >/dev/null 2>&1; then
    emit PASS container "$container_runtime found"
  else
    emit FAIL container "$container_runtime is not on the PATH" "load its module or install $container_runtime"
  fi
  case "$container_image" in
    /*) if [ -e "$container_image" ]; then emit PASS container-image "$container_image"
        else emit FAIL container-image "$container_image does not exist" "build or copy the image"; fi ;;
    "") ;;
    *) emit WARN container-image "$container_image is a registry reference; not checked here" ;;
  esac
fi

# ---- 4. directories --------------------------------------------------------------------------------------------------
for label in project scratch trace cache; do
  path="${dirs[$label]:-}"
  if [ -z "$path" ]; then
    emit WARN "dir:$label" "not set in the profile; skipped" "set paths.${label}_dir"
    continue
  fi
  if [ -d "$path" ]; then
    note="exists"
  elif [ -e "$path" ]; then
    emit FAIL "dir:$label" "$path exists but is not a directory" "remove it or change the path"
    continue
  elif [ -w "$(nearest_existing "$path")" ]; then
    if [ $create -eq 1 ]; then mkdir -p "$path" && note="created"; else note="does not exist yet but can be created (run with --create)"; fi
  else
    emit FAIL "dir:$label" "$path does not exist and cannot be created (no write access)" "fix the path or the permissions"
    continue
  fi
  free=$(free_gb "$path")
  if [ -z "$free" ]; then
    emit WARN "dir:$label" "$path $note; free space unknown"
  elif awk -v f="$free" -v m="$min_free_gb" 'BEGIN {exit !(f < m)}'; then
    emit WARN "dir:$label" "$path $note; only $free GiB free (limit $min_free_gb GiB)" "free some space or use another file system"
  else
    emit PASS "dir:$label" "$path $note; $free GiB free"
  fi
done

# ---- 5. python, frag-tax, torch ----------------------------------------------------------------------------------------
if pyv=$("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>&1); then
  if "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    emit PASS python "Python $pyv"
  else
    emit FAIL python "Python $pyv" "frag-tax needs Python 3.11 or newer"
  fi
  for pair in "frag_tax:frag-tax:uv sync --extra gpu --extra solver" "torch:torch:install PyTorch in this environment (uv sync --extra gpu)"; do
    IFS=: read -r mod label how <<<"$pair"
    if ver=$("$PY" -c "import $mod; print(getattr($mod, '__version__', 'unknown version'))" 2>&1); then
      emit PASS "$label" "imports ($ver)"
    else
      emit FAIL "$label" "cannot import: $(printf '%s\n' "$ver" | tail -1)" "$how"
    fi
  done
else
  emit FAIL python "$PY does not run: $pyv" "load a Python module or activate the virtualenv"
fi

# ---- 6. cached models (compute nodes without internet) ---------------------------------------------------------------------
if [ "$compute_internet" = yes ]; then
  emit PASS cache "compute nodes have internet; nothing has to be cached beforehand"
elif [ -z "${dirs[cache]:-}" ]; then
  emit WARN cache "paths.cache_dir is not set, so cached models cannot be checked" "set paths.cache_dir"
else
  note=""
  [ "$compute_internet" = unknown ] && note=" (internet on compute nodes is unknown: treated as none)"
  if [ ${#models[@]} -eq 0 ]; then emit WARN cache "no model names found in the workload configs"; fi
  for repo in "${models[@]}"; do
    folder="models--${repo//\//--}"
    if compgen -G "${dirs[cache]}/hub/$folder/snapshots/*/config.json" >/dev/null; then
      emit PASS "cache:$repo" "cached$note"
    else
      emit FAIL "cache:$repo" "not in ${dirs[cache]}$note" "run 'ftax prefetch' on the login node"
    fi
  done
fi

echo
echo "SUMMARY: $n_pass PASS, $n_warn WARN, $n_fail FAIL"
if [ "$n_fail" -gt 0 ]; then
  echo "NOT READY: fix the FAIL lines above and run again."
  exit 1
fi
echo "READY: no FAIL lines."
