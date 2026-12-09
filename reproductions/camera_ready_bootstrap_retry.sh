#!/usr/bin/env bash
# Bootstrap phase of camera_ready_final_tables.sh, retried.
#
# The queue reached this phase on 2026-12-07 06:24 and stopped at the preflight: 13.0 TB free
# against the 13.2 TB that bootstrap.sh asks for. ~/.hevm/tmp held 515 GB of leftover trace
# files (vfhe_relin/rescale/trace_*.bin) from the 5-7 Dec runs; they were deleted on 7 Dec
# (user's go-ahead) before this script was queued, which leaves about 13.5 TB.
#
# This waits for the profiled Cascudo run (tmux cascudo_prof2) to exit, because both rebuild
# build/ for a different chain, and then does exactly what the queue's bootstrap phase does:
# delete every key store under ~/.hevm (gated on ALLOW_BOOTSTRAP, as there) and run
# bootstrap.sh with WIPE=1.
source "$HOME/hecate-env.sh"
set -uo pipefail
HECATE="${HECATE:-$HOME/v-hecate-compiler}"; export HECATE
cd "$HECATE" || exit 1
MAIN="${MAIN:-$HECATE/results/camera_ready_20261204_235511}"
SUM="$MAIN/SUMMARY.txt"; DRV="$MAIN/driver.log"
say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$DRV"; }

[ -e "$MAIN/ALLOW_BOOTSTRAP" ] || { say "bootstrap retry: no $MAIN/ALLOW_BOOTSTRAP, not starting"; exit 1; }

# The Cascudo chain writes its exit line after the 8-GPU and the 1-GPU run (or after a failure).
cascudo_done() {
  awk '/final_cascudo_prof: restart with hecate-env.sh/{f=1; next}
       f && /final_cascudo_prof: exit/{ok=1} END{exit !ok}' "$DRV"
}
say "bootstrap retry: waiting for the profiled Cascudo run"
until cascudo_done || ! tmux has-session -t cascudo_prof2 2>/dev/null; do sleep 30; done

say "bootstrap: deleting every key store under ~/.hevm"
rm -rf "$HOME"/.hevm/vfhe-crs-plan-*
# keep the record of the 06:24 preflight failure
for x in final_bootstrap final_bootstrap.term; do
  [ -e "$MAIN/$x" ] && mv "$MAIN/$x" "$MAIN/${x/final_bootstrap/final_bootstrap.preflight_failed_20261207}"
done

say "=== final_bootstrap: start (retry)"
t0=$(date +%s)
env WIPE=1 OUT="$MAIN/final_bootstrap" bash reproductions/bootstrap.sh > "$MAIN/final_bootstrap.term" 2>&1; rc=$?
say "=== final_bootstrap: exit $rc after $(( ($(date +%s) - t0) / 60 )) min"
{ echo; echo "################ final_bootstrap, retry  (exit $rc, commit $(git rev-parse --short HEAD), $(date '+%F %T'))"
  tail -60 "$MAIN/final_bootstrap.term"; } >> "$SUM"
exit $rc
