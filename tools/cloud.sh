#!/usr/bin/env bash
# Manage the AWS training instance (the one tagged Name=diep-rl-train).
#
#   tools/cloud.sh status     state, type and address
#   tools/cloud.sh up         start it and point the `diep-rl` SSH host at its new address
#   tools/cloud.sh down       stop it (the disk and everything on it is kept; only the disk is billed)
#   tools/cloud.sh ssh [cmd]  open a shell, or run a command, on it
#   tools/cloud.sh app        start the monitor there and open it here at http://localhost:8001
#   tools/cloud.sh update     pull the latest code there and rebuild the simulator
#   tools/cloud.sh pull       copy its runs/ into runs/ here (so the local monitor and viewer can use them)
#   tools/cloud.sh allow-me   let this machine's current IP address connect over SSH
#
# Needs an AWS CLI profile (default: diep-rl) and an SSH host entry named diep-rl in ~/.ssh/config.
set -euo pipefail
PROFILE=${DIEP_AWS_PROFILE:-diep-rl}
HOST=${DIEP_SSH_HOST:-diep-rl}
PY=/opt/pytorch/bin/python
aws_() { aws --profile "$PROFILE" "$@"; }
field() { aws_ ec2 describe-instances --filters Name=tag:Name,Values=diep-rl-train Name=instance-state-name,Values=pending,running,stopping,stopped \
          --query "Reservations[0].Instances[0].$1" --output text; }
cd "$(dirname "$0")/.."

case "${1:-status}" in
  status) echo "$(field InstanceId)  $(field InstanceType)  $(field State.Name)  $(field PublicIpAddress)" ;;
  up)
    id=$(field InstanceId)
    aws_ ec2 start-instances --instance-ids "$id" --query 'StartingInstances[0].CurrentState.Name' --output text
    aws_ ec2 wait instance-running --instance-ids "$id"
    ip=$(field PublicIpAddress)
    # rewrite the HostName line of the diep-rl block in ~/.ssh/config
    awk -v host="$HOST" -v ip="$ip" '$1=="Host"{inblk=($2==host)} inblk&&$1=="HostName"{$0="  HostName " ip} {print}' ~/.ssh/config > ~/.ssh/config.tmp && mv ~/.ssh/config.tmp ~/.ssh/config
    chmod 600 ~/.ssh/config
    for _ in $(seq 1 20); do ssh -o StrictHostKeyChecking=accept-new "$HOST" true 2>/dev/null && break; sleep 5; done
    echo "running at $ip" ;;
  down) aws_ ec2 stop-instances --instance-ids "$(field InstanceId)" --query 'StoppingInstances[0].CurrentState.Name' --output text ;;
  ssh) shift; ssh "$HOST" "$@" ;;
  update) ssh "$HOST" "cd diep-rl && git pull -q && make build/libdiep.so && git log --oneline | head -1" ;;
  app)
    # start the monitor there unless something already listens on its port
    ssh "$HOST" "cd diep-rl && (ss -ltn | grep -q ':8000 ' || (PYTHONPATH=python:. nohup $PY -m app --port 8000 > app.log 2>&1 &)) && sleep 3"
    echo "monitor for the instance: http://localhost:8001  (Ctrl-C closes the tunnel; the app and any training keep running)"
    ssh -N -L 8001:localhost:8000 "$HOST" ;;
  pull) rsync -az --info=stats1 --exclude .trash "$HOST":diep-rl/runs/ runs/ ;;
  allow-me)
    ip=$(curl -s https://checkip.amazonaws.com)
    sg=$(field 'SecurityGroups[0].GroupId')
    aws_ ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$ip/32" --query Return --output text ;;
  *) sed -n 2,13p "$0" ;;
esac
