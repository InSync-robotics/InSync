#!/bin/bash
# Apply (or check) the patches this code needs.
#   patches/apply.sh --venv <train venv> [--check]   verl-0.9.1.patch + vllm-0.28.0.patch into the venv's site-packages
#                                                    (verl 0.9.0 or 0.9.1 and vLLM 0.28.0; any other version is refused)
#   patches/apply.sh --eb <EmbodiedBench> [--check]  embodiedbench.patch onto a checkout of EB_COMMIT, and
#                                                    configs/plan_schema.json generated from that checkout
# --check changes nothing and exits 1 unless everything is in place. Reinstalling verl or vllm reverts their patches:
# re-run after it.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
EB_COMMIT=9be4e980e9cd6bcb38373cd4aab7c32724bdd401
usage() { sed -n '2,8p' "$0"; exit 2; }
VENV=""; EB=""; CHECK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --venv) [ $# -ge 2 ] || usage; VENV=$2; shift ;;
    --eb) [ $# -ge 2 ] || usage; EB=$2; shift ;;
    --check) CHECK=1 ;;
    *) usage ;;
  esac
  shift
done
[ -n "$VENV$EB" ] || usage
status=0

one() {  # <name> <check-applied cmd> <check-applicable cmd> <apply cmd>
  if eval "$2" > /dev/null 2>&1; then echo "$1: applied"
  elif [ $CHECK = 1 ]; then echo "$1: NOT applied"; status=1
  elif eval "$3" > /dev/null 2>&1 && eval "$4" > /dev/null; then echo "$1: applied now"
  else
    echo "$1: does not apply (the files differ from the supported release, or carry another revision of this patch:" \
         "reinstall the package and re-run)"
    status=1
  fi
}

need_version() {  # <package> <accepted version>...: stop unless the venv has one of them (a local suffix such as +cu130 is fine)
  local pkg=$1 have v; shift
  have=$("$VENV/bin/python" -c "import importlib.metadata as m; print(m.version('$pkg'))" 2> /dev/null) || have=none
  for v in "$@"; do
    case "$have" in "$v"|"$v"+*) return 0 ;; esac
  done
  echo "$pkg $have in $VENV: these patches are for $pkg $(echo "$*" | sed 's/ / or /g')"
  exit 1
}

if [ -n "$VENV" ]; then
  [ -x "$VENV/bin/python" ] || { echo "$VENV/bin/python not found"; exit 2; }
  SP=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || exit 2
  need_version verl 0.9.0 0.9.1     # verl-0.9.1.patch applies to both
  need_version vllm 0.28.0
  for p in verl-0.9.1 vllm-0.28.0; do
    f=$HERE/$p.patch
    one "$p" "patch -d '$SP' -p1 -R --dry-run -s -f < '$f'" "patch -d '$SP' -p1 --dry-run -s -f < '$f'" \
        "patch -d '$SP' -p1 -s -f --no-backup-if-mismatch < '$f'"
  done
fi

if [ -n "$EB" ]; then
  f=$HERE/embodiedbench.patch
  have=$(git -C "$EB" rev-parse HEAD 2> /dev/null) || { echo "$EB is not a git checkout"; exit 1; }
  [ "$have" = "$EB_COMMIT" ] || { echo "EmbodiedBench must be at $EB_COMMIT (HEAD of $EB is $have)"; exit 1; }

  # embodiedbench.patch has no context lines, so it is applied only to the exact files of EB_COMMIT. Its index lines
  # carry each file's blob id before and after the patch; compare them with the checkout.
  eb_state() {  # prints "<state> <path>" per patched file: pristine, patched or other
    awk '/^diff --git a\//{p=substr($3,3)} /^index /{split($2,h,"[.][.]"); print p, h[1], h[2]}' "$f" |
    while read -r path pre post; do
      cur=$(git -C "$EB" hash-object -- "$path" 2> /dev/null) || cur=missing
      case "$cur" in "$pre") echo "pristine $path" ;; "$post") echo "patched $path" ;; *) echo "other $path" ;; esac
    done
  }
  st=$(eb_state)
  if [ -z "$st" ]; then echo "embodiedbench: no file entries in $f"; status=1
  elif ! echo "$st" | grep -qv '^patched '; then echo "embodiedbench: applied"
  elif [ $CHECK = 1 ]; then echo "embodiedbench: NOT applied"; status=1
  elif ! echo "$st" | grep -qv '^pristine '; then
    if git -C "$EB" apply --unidiff-zero --whitespace=nowarn "$f" && ! eb_state | grep -qv '^patched '; then
      echo "embodiedbench: applied now"
    else
      echo "embodiedbench: the patch failed"; status=1
    fi
  else
    echo "embodiedbench: cannot patch. All five files must be the ones of $EB_COMMIT (pristine); found:"
    echo "$st" | sed 's/^/  /'
    echo "'other' is a file with local edits or with another revision of this patch. To drop those changes, restore"
    echo "the five files and re-run:"
    echo "  git -C $EB checkout -- $(echo "$st" | cut -d' ' -f2 | tr '\n' ' ')"
    status=1
  fi

  # configs/plan_schema.json (the JSON grammar of RL rollouts) is EmbodiedBench's plan schema; it is generated from
  # the checkout instead of being shipped with this repository.
  g=embodiedbench/planner/planner_config/generation_guide.py
  out=$(cd "$HERE/.." && pwd)/configs/plan_schema.json
  tmp=$(mktemp)
  if [ "$(git -C "$EB" hash-object -- "$g" 2> /dev/null)" != "$(git -C "$EB" rev-parse "$EB_COMMIT:$g" 2> /dev/null)" ]; then
    echo "plan_schema: $EB/$g is not the file of $EB_COMMIT"; status=1
  elif ! "${PYTHON:-python3}" -c 'import json, runpy, sys
sys.stdout.write(json.dumps(runpy.run_path(sys.argv[1])["vlm_generation_guide"], indent=1))' "$EB/$g" > "$tmp"; then
    echo "plan_schema: could not read vlm_generation_guide from $EB/$g"; status=1
  elif [ -f "$out" ] && cmp -s "$tmp" "$out"; then echo "plan_schema: present"
  elif [ $CHECK = 1 ]; then echo "plan_schema: NOT generated ($out is missing or differs)"; status=1
  else mkdir -p "$(dirname "$out")" && cp "$tmp" "$out" && echo "plan_schema: written to $out" || status=1
  fi
  rm -f "$tmp"
fi
exit $status
