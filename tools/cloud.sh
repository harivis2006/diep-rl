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
#   tools/cloud.sh run 'cmd'  run a shell command there as ubuntu, in ~/diep-rl, through AWS Systems
#                             Manager (no SSH; works from Claude Code cloud threads). Prints its output.
#                             Long jobs: start them with nohup ... & and poll their files.
#
# Needs an AWS CLI profile (default: diep-rl; in a cloud thread the AWS_* environment variables are used
# when that profile does not exist). ssh/app/pull/allow-me also need an SSH host entry named diep-rl.
# One-time setup for `run`: tools/aws_cloud_access.sh (admin profile).
set -euo pipefail
PROFILE=${DIEP_AWS_PROFILE:-diep-rl}
HOST=${DIEP_SSH_HOST:-diep-rl}
PY=/opt/pytorch/bin/python
if aws configure list-profiles 2>/dev/null | grep -qx "$PROFILE"; then
  aws_() { aws --profile "$PROFILE" --region us-east-1 "$@"; }
else
  aws_() { aws --region us-east-1 "$@"; }   # credentials from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
fi
have_ssh() { grep -q "^Host $HOST\$" ~/.ssh/config 2>/dev/null; }
ssm_run() {   # ssm_run <timeout seconds> <command>; runs as ubuntu in ~/diep-rl
  local id cmd cid st
  id=$(field InstanceId)
  # sent as a base64 script file: passing the text through `sudo -i` would mangle its $ and quotes
  cmd=$(python3 -c 'import base64,json,sys; b=base64.b64encode(("cd ~/diep-rl || exit 1\n"+sys.argv[1]+"\n").encode()).decode(); print(json.dumps({"commands":["f=$(mktemp); echo "+b+" | base64 -d > $f; chmod 644 $f; sudo -iu ubuntu bash -l $f; s=$?; rm -f $f; exit $s"],"executionTimeout":[sys.argv[2]]}))' "$2" "$1")
  cid=$(aws_ ssm send-command --instance-ids "$id" --document-name AWS-RunShellScript --parameters "$cmd" \
        --timeout-seconds 60 --query Command.CommandId --output text)
  while :; do
    sleep 3
    st=$(aws_ ssm get-command-invocation --command-id "$cid" --instance-id "$id" --query Status --output text 2>/dev/null || echo Pending)
    case "$st" in Pending|InProgress|Delayed) ;; *) break ;; esac
  done
  aws_ ssm get-command-invocation --command-id "$cid" --instance-id "$id" --query StandardOutputContent --output text
  aws_ ssm get-command-invocation --command-id "$cid" --instance-id "$id" --query StandardErrorContent --output text >&2
  [ "$st" = Success ]
}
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
    if ! have_ssh; then   # cloud thread: wait for the SSM agent instead of SSH
      for _ in $(seq 1 40); do
        [ "$(aws_ ssm describe-instance-information --filters Key=InstanceIds,Values="$id" --query 'InstanceInformationList[0].PingStatus' --output text 2>/dev/null)" = Online ] && break
        sleep 6
      done
      echo "running at $ip (reach it with: tools/cloud.sh run 'cmd')"; exit 0
    fi
    # rewrite the HostName line of the diep-rl block in ~/.ssh/config
    awk -v host="$HOST" -v ip="$ip" '$1=="Host"{inblk=($2==host)} inblk&&$1=="HostName"{$0="  HostName " ip} {print}' ~/.ssh/config > ~/.ssh/config.tmp && mv ~/.ssh/config.tmp ~/.ssh/config
    chmod 600 ~/.ssh/config
    for _ in $(seq 1 20); do ssh -o StrictHostKeyChecking=accept-new "$HOST" true 2>/dev/null && break; sleep 5; done
    echo "running at $ip" ;;
  down) aws_ ec2 stop-instances --instance-ids "$(field InstanceId)" --query 'StoppingInstances[0].CurrentState.Name' --output text ;;
  ssh) shift; ssh "$HOST" "$@" ;;
  update)
    if have_ssh; then ssh "$HOST" "cd diep-rl && git pull -q && make build/libdiep.so && git log --oneline | head -1"
    else ssm_run 900 "git pull -q && make build/libdiep.so && git log --oneline | head -1"; fi ;;
  run) shift; ssm_run "${DIEP_RUN_TIMEOUT:-3600}" "$*" ;;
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
  *) sed -n 2,20p "$0" ;;
esac
