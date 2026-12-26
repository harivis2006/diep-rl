#!/usr/bin/env bash
# Runs on the training instance: stops the machine once no training or evaluation has run for a while,
# so a forgotten or crashed job cannot keep billing. A shutdown from inside stops the instance (the
# disk is kept); it does not terminate it.
#
#   tools/idle_stop.sh install    run the check every 5 minutes from cron (safe to repeat)
#   tools/idle_stop.sh check      one check
#
# Idle = no python process running a script from python/ since the last boot or for DIEP_IDLE_MIN minutes
# (default 30). `touch ~/keep-on` postpones it: the file counts as activity at its own timestamp.
set -euo pipefail
LIMIT=${DIEP_IDLE_MIN:-30}
STAMP=$HOME/.diep-last-active
case "${1:-check}" in
  install)
    line="*/5 * * * * $(cd "$(dirname "$0")" && pwd)/idle_stop.sh check >> $HOME/idle_stop.log 2>&1"
    { crontab -l 2>/dev/null | grep -v idle_stop.sh || true; echo "$line"; } | crontab -
    crontab -l | grep idle_stop.sh ;;
  check)
    if pgrep -f 'python[0-9.]* .*python/[a-z_]+\.py' >/dev/null; then touch "$STAMP"; exit 0; fi
    now=$(date +%s)
    last=$(date -d "$(uptime -s)" +%s)
    for f in "$STAMP" "$HOME/keep-on"; do
      [ -f "$f" ] && t=$(stat -c %Y "$f") && [ "$t" -gt "$last" ] && last=$t
    done
    if [ $((now - last)) -ge $((LIMIT * 60)) ]; then
      echo "$(date -Is) idle for $(((now - last) / 60)) min: stopping"
      sudo shutdown -h now
    fi ;;
  *) echo "usage: $0 install|check" >&2; exit 2 ;;
esac
