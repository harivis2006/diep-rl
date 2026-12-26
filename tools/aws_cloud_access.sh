#!/usr/bin/env bash
# One-time AWS setup so Claude Code cloud threads (which cannot SSH) can drive the
# training instance through AWS Systems Manager Run Command.
#
#   tools/aws_cloud_access.sh            run with an admin profile (default: default)
#
# It changes, in us-east-1 of the personal account:
#   1. an instance role `diep-rl-ssm` (AmazonSSMManagedInstanceCore) attached to diep-rl-train,
#      so the SSM agent on the instance can register;
#   2. a policy `diep-rl-ssm-control` attached to the limited `diep-rl` IAM user: run shell
#      commands only on instances tagged Project=diep-rl, and read their results.
# Safe to re-run. Undo: detach/delete the policy, disassociate and delete the role/profile.
set -euo pipefail
ADMIN=${DIEP_ADMIN_PROFILE:-default}
REGION=us-east-1
a() { aws --profile "$ADMIN" --region "$REGION" "$@"; }
acct=$(a sts get-caller-identity --query Account --output text)
iid=$(a ec2 describe-instances --filters Name=tag:Name,Values=diep-rl-train Name=instance-state-name,Values=pending,running,stopping,stopped \
      --query 'Reservations[0].Instances[0].InstanceId' --output text)
echo "account ...${acct: -4}, instance $iid"

# 1. instance role
if ! a iam get-role --role-name diep-rl-ssm >/dev/null 2>&1; then
  a iam create-role --role-name diep-rl-ssm --tags Key=Project,Value=diep-rl --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  a iam attach-role-policy --role-name diep-rl-ssm --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
fi
if ! a iam get-instance-profile --instance-profile-name diep-rl-ssm >/dev/null 2>&1; then
  a iam create-instance-profile --instance-profile-name diep-rl-ssm >/dev/null
  a iam add-role-to-instance-profile --instance-profile-name diep-rl-ssm --role-name diep-rl-ssm
  sleep 10   # instance profiles take a moment to become usable
fi
cur=$(a ec2 describe-iam-instance-profile-associations --filters Name=instance-id,Values="$iid" \
      --query 'IamInstanceProfileAssociations[0].IamInstanceProfile.Arn' --output text)
if [ "$cur" = "None" ]; then
  a ec2 associate-iam-instance-profile --instance-id "$iid" --iam-instance-profile Name=diep-rl-ssm >/dev/null
fi
echo "instance role: attached"

# 2. permission for the limited user to run commands on tagged instances only
doc=$(cat <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"ssm:SendCommand",
  "Resource":"arn:aws:ec2:$REGION:$acct:instance/*",
  "Condition":{"StringEquals":{"ssm:resourceTag/Project":"diep-rl"}}},
 {"Effect":"Allow","Action":"ssm:SendCommand",
  "Resource":"arn:aws:ssm:$REGION::document/AWS-RunShellScript"},
 {"Effect":"Allow","Action":["ssm:GetCommandInvocation","ssm:ListCommandInvocations","ssm:ListCommands",
  "ssm:CancelCommand","ssm:DescribeInstanceInformation"],"Resource":"*",
  "Condition":{"StringEquals":{"aws:RequestedRegion":"$REGION"}}}]}
EOF
)
arn="arn:aws:iam::$acct:policy/diep-rl-ssm-control"
if a iam get-policy --policy-arn "$arn" >/dev/null 2>&1; then
  for v in $(a iam list-policy-versions --policy-arn "$arn" --query 'Versions[?!IsDefaultVersion].VersionId' --output text); do
    a iam delete-policy-version --policy-arn "$arn" --version-id "$v"
  done
  a iam create-policy-version --policy-arn "$arn" --policy-document "$doc" --set-as-default >/dev/null
else
  a iam create-policy --policy-name diep-rl-ssm-control --policy-document "$doc" --tags Key=Project,Value=diep-rl >/dev/null
fi
a iam attach-user-policy --user-name diep-rl --policy-arn "$arn"
echo "user diep-rl: may run commands on Project=diep-rl instances"
echo "done. Start the instance (tools/cloud.sh up) and check: tools/cloud.sh run 'nvidia-smi -L'"
