#!/usr/bin/env bash
# Apply (or --check) the third-party patches. Each target is optional; patches already applied are skipped.
#   bash apply.sh [--check] [--verl-python <trainer venv python>] [--robolab <RoboLab checkout>] [--volo <VoLoAgent checkout>]
# verl/ and vllm/ patch the trainer venv's site-packages (verl 0.9.0 and vLLM 0.28.0, any other version is refused; a
# reinstall reverts them);
# robolab/ patches RoboLab v0.3.0, volo/ patches VoLoAgent b4e6230.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CHECK=0; PY=""; ROBOLAB=""; VOLO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1 ;;
    --verl-python) PY=$2; shift ;;
    --robolab) ROBOLAB=$2; shift ;;
    --volo) VOLO=$2; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac; shift
done
bad=0
one() {  # <patch> <dir the a/ b/ paths are relative to>
  local p=$1 d=$2 n; n=$(basename "$(dirname "$p")")/$(basename "$p")
  if patch -p1 -R --dry-run -s -f -d "$d" < "$p" > /dev/null 2>&1; then echo "applied   $n"
  elif ! patch -p1 --dry-run -s -f -d "$d" < "$p" > /dev/null 2>&1; then echo "CONFLICT  $n ($d)"; bad=1
  elif [ "$CHECK" = 1 ]; then echo "MISSING   $n"; bad=1
  else patch -p1 -s -f -d "$d" < "$p" && echo "patched   $n"; fi
}
need_version() {  # <package> <version>: stop unless the trainer venv has it (a local suffix such as +cu130 is fine)
  local have; have=$("$PY" -c "import importlib.metadata as m; print(m.version('$1'))" 2> /dev/null) || have=none
  case "$have" in "$2"|"$2"+*) ;; *) echo "$1 $have in $PY: these patches are for $1 $2"; exit 1 ;; esac
}
if [ -n "$PY" ]; then
  need_version verl 0.9.0; need_version vllm 0.28.0
  SP=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  for p in "$HERE"/verl/*.patch "$HERE"/vllm/*.patch; do one "$p" "$SP"; done
fi
[ -z "$ROBOLAB" ] || for p in "$HERE"/robolab/*.patch; do one "$p" "$ROBOLAB"; done
[ -z "$VOLO" ] || for p in "$HERE"/volo/*.patch; do one "$p" "$VOLO"; done
exit $bad
