# Sourced by setup_mlx.sh and job.sbatch: find a WORKING Apptainer/Singularity and set APPT.
#
# On Great Lakes /usr/local/bin/singularity is a stub that only prints "Singularity is now
# only available via the modules system" and exits 0, so being on PATH, or exiting 0, proves
# nothing. Load the module first; accept a command only if it reports a version.
#   find_container_tool || { echo "..."; exit 1; }
#   container_runs SIF   # true only if the container really ran a command

_container_version_ok() {  # CMD
  "$1" --version 2>&1 | grep -qiE '(apptainer|singularity)[^ ]* version|^[0-9]+\.[0-9]+'
}

find_container_tool() {
  APPT=""
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash /etc/profile.d/modules.sh; do
      # shellcheck disable=SC1090
      [ -f "$f" ] && { set +u; . "$f"; set -u; break; }
    done
  fi
  if type module >/dev/null 2>&1; then
    set +u   # Lmod's scripts use unset variables
    module load apptainer >/dev/null 2>&1 || module load singularity >/dev/null 2>&1 || true
    set -u
  fi
  local c
  for c in apptainer singularity; do
    c=$(command -v "$c" 2>/dev/null) || continue
    if _container_version_ok "$c"; then APPT="$c"; return 0; fi
    echo "  ignoring $c: it does not report a version ($("$c" --version 2>&1 | tr -s '\n' ' ' | cut -c1-100))" >&2
  done
  return 1
}

container_runs() {  # SIF
  [ -f "$1" ] && [ "$("$APPT" exec "$1" echo container-ok 2>&1 | tail -1)" = container-ok ]
}
