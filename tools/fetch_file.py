"""Copy one file (a few MB at most) from the training instance into this checkout through Systems Manager.

    python tools/fetch_file.py models/X.pt [local path]

For cloud threads, which have neither SSH nor a bucket shared with the instance: reads the file in
base64 pieces that fit a command's output limit and checks the SHA-256 of the result. Needs boto3.
"""
import base64
import hashlib
import shlex
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

PIECE = 17000                    # bytes per command: 24,000 characters of output is the limit
cfg = Config(region_name="us-east-1", retries=dict(max_attempts=12, mode="adaptive"))
ec2, ssm = boto3.client("ec2", config=cfg), boto3.client("ssm", config=cfg)
iid = ec2.describe_instances(Filters=[dict(Name="tag:Name", Values=["diep-rl-train"]),
                                      dict(Name="instance-state-name", Values=["running"])]
                             )["Reservations"][0]["Instances"][0]["InstanceId"]


def run(cmd):
    cid = ssm.send_command(InstanceIds=[iid], DocumentName="AWS-RunShellScript",
                           Parameters=dict(commands=[cmd]))["Command"]["CommandId"]
    while True:
        time.sleep(1.5)
        try:
            r = ssm.get_command_invocation(CommandId=cid, InstanceId=iid)
        except ssm.exceptions.InvocationDoesNotExist:
            continue
        if r["Status"] not in ("Pending", "InProgress", "Delayed"):
            if r["Status"] != "Success":
                raise RuntimeError(r["StandardErrorContent"])
            return r["StandardOutputContent"]


src, dst = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
path = shlex.quote(f"/home/ubuntu/diep-rl/{src}")
size, sha = run(f"stat -c %s {path}; sha256sum {path} | cut -c1-64").split()
n = -(-int(size) // PIECE)
with ThreadPoolExecutor(8) as ex:
    parts = list(ex.map(lambda k: base64.b64decode(run(f"tail -c +{k * PIECE + 1} {path} | head -c {PIECE} | base64 -w0")), range(n)))
data = b"".join(parts)
if hashlib.sha256(data).hexdigest() != sha:
    raise SystemExit("checksum mismatch; nothing written")
with open(dst, "wb") as f:
    f.write(data)
print(f"{dst}: {len(data):,} bytes, sha256 {sha}")
