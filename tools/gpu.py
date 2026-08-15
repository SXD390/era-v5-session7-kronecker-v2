"""GPU run pipeline. Everything up to the point where money starts is rehearsable.

The constraint this is built around: GPU billing must not pay for setup. So the bundle is
staged to S3 BEFORE any instance exists, the instance pulls it in-region, and the box does
nothing but compute.

    python tools/gpu.py preflight     # read-only: quota, price, AMI, subnet. Free.
    python tools/gpu.py bundle        # build the tarball locally. Free.
    python tools/gpu.py prepare       # S3 bucket + IAM role + upload. Cents.
    python tools/gpu.py launch        # SPENDS MONEY. Requires --yes.
    python tools/gpu.py status
    python tools/gpu.py collect
    python tools/gpu.py terminate

Four arms run one-per-GPU via CUDA_VISIBLE_DEVICES. That is deliberate and it is the whole
reason a 4-GPU box is the right shape here: the arms are genuinely independent processes,
so there is no gradient synchronisation anywhere. Session 6 left `n_ranks=4` as an
accounting fiction because its single model needed DDP that was never wired; this run
sidesteps that entirely rather than inheriting it.
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
from kron import spec  # noqa: E402

ACCOUNT = None
BUCKET_PREFIX = "era-v5-s7-kron"
ROLE = "era-v5-s7-gpu-role"
PROFILE_NAME = "era-v5-s7-gpu-profile"
BUNDLE = "/tmp/era_v5_s7_code.tar"
TAG = "era-v5-s7-kron"


def aws(*args, json_out=True, check=True):
    cmd = ["aws", *args, "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION]
    if json_out:
        cmd += ["--output", "json"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stderr}")
    if not json_out:
        return r.stdout.strip()
    return json.loads(r.stdout) if r.stdout.strip() else None


def account_id():
    global ACCOUNT
    if ACCOUNT is None:
        ACCOUNT = aws("sts", "get-caller-identity")["Account"]
    return ACCOUNT


def bucket_name():
    return f"{BUCKET_PREFIX}-{account_id()}"


def latest_ami():
    """Look it up at launch. A pinned AMI id goes stale and fails at the worst moment."""
    imgs = aws("ec2", "describe-images", "--owners", "amazon",
               "--filters",
               "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch*Ubuntu 22.04*",
               "Name=state,Values=available")["Images"]
    return sorted(imgs, key=lambda i: i["CreationDate"])[-1]


def spot_prices(itype=None):
    h = aws("ec2", "describe-spot-price-history", "--instance-types",
            itype or spec.GPU_INSTANCE,
            "--product-descriptions", "Linux/UNIX", "--max-items", "20")
    best = {}
    for r in h["SpotPriceHistory"]:
        az = r["AvailabilityZone"]
        best[az] = min(best.get(az, 9e9), float(r["SpotPrice"]))
    return dict(sorted(best.items(), key=lambda kv: kv[1]))


# ------------------------------------------------------------------ preflight
def cmd_preflight(args):
    print(f"account   {account_id()}  region {spec.AWS_REGION}  profile {spec.AWS_PROFILE}")
    od = aws("service-quotas", "get-service-quota", "--service-code", "ec2",
             "--quota-code", "L-DB2E81BA")["Quota"]["Value"]
    sp = aws("service-quotas", "get-service-quota", "--service-code", "ec2",
             "--quota-code", "L-3819A6DF")["Quota"]["Value"]
    need = 48
    print(f"quota     on-demand G vCPU {od:.0f} | spot G vCPU {sp:.0f} | "
          f"{spec.GPU_INSTANCE} needs {need} -> "
          f"{'SPOT OK' if sp >= need else 'SPOT TOO SMALL'}")
    prices = spot_prices()
    for az, p in list(prices.items())[:4]:
        print(f"spot      {az}  ${p:.4f}/hr" + ("   <- cheapest" if az == list(prices)[0] else ""))
    cheapest_az, cheapest = list(prices.items())[0]
    print(f"estimate  {spec.GPU_MAX_HOURS}h x ${cheapest:.4f} = "
          f"${spec.GPU_MAX_HOURS * cheapest:.2f}")
    ami = latest_ami()
    print(f"ami       {ami['ImageId']}  {ami['Name']}")
    subs = aws("ec2", "describe-subnets", "--filters",
               "Name=default-for-az,Values=true")["Subnets"]
    sub = [s for s in subs if s["AvailabilityZone"] == cheapest_az]
    print(f"subnet    {sub[0]['SubnetId'] if sub else 'NONE'} in {cheapest_az}")
    print(f"bundle    {'built ' + _hsize(os.path.getsize(BUNDLE)) if os.path.exists(BUNDLE) else 'NOT BUILT -- run: gpu.py bundle'}")
    b = bucket_name()
    exists = subprocess.run(["aws", "s3api", "head-bucket", "--bucket", b,
                             "--profile", spec.AWS_PROFILE],
                            capture_output=True).returncode == 0
    print(f"bucket    s3://{b}  {'EXISTS' if exists else 'not created yet'}")
    print(f"\nmodel     {spec.GPU_MODEL}")
    print(f"arms      {spec.GPU_ARMS}  (one per GPU, no DDP)")


def _hsize(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"


# ------------------------------------------------------------------ bundle
def cmd_bundle(args):
    """Code only, and deliberately uncompressed.

    The packed lanes are 728 MB of uint16 token ids: gzip buys almost nothing on them and
    costs minutes of full-core CPU. They go to S3 with `s3 sync` instead, which is I/O.
    Only the code -- a few hundred KB -- is tarred.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    items = [
        (os.path.join(root, "src"), "Session_7/assignment/src"),
        (os.path.join(root, "tools"), "Session_7/assignment/tools"),
        (os.path.join(spec.S5_SRC, "model.py"), "Session_5/assignment/src/model.py"),
        (os.path.join(spec.S5_SRC, "train.py"), "Session_5/assignment/src/train.py"),
        (spec.TOKENIZER, "Session_5/assignment/data/tokenizer/tokenizer.json"),
        (spec.PACKED_INDEX, "Session_5/assignment/data/packed/index.json"),
    ]
    with tarfile.open(BUNDLE, "w") as tf:
        for src, arc in items:
            if os.path.exists(src):
                tf.add(src, arcname=arc,
                       filter=lambda t: None if "__pycache__" in t.name or
                       t.name.endswith(".pyc") else t)
            else:
                print(f"  MISSING {src}")
    data = sum(os.path.getsize(os.path.join(spec.PACKED, f))
               for f in os.listdir(spec.PACKED)
               if f.endswith((".bin", ".mask")))
    print(f"code bundle {_hsize(os.path.getsize(BUNDLE))} -> {BUNDLE}")
    print(f"packed data {_hsize(data)} will be s3-synced separately (not compressed)")


# ------------------------------------------------------------------ user-data
def user_data(bucket, tokens, arms, shard=0, nshards=1):
    r = spec.AWS_REGION
    sh = f"--shard {shard} --nshards {nshards}"
    return f"""#!/bin/bash
set -x
# Hard backstop. A hung spot box is cheap per hour and ruinous per week.
shutdown -h +{spec.SELF_TERMINATE_MINUTES}
exec > /var/log/era-v5-s7.log 2>&1
mkdir -p /work && cd /work
export ERA_V5_ROOT=/work
aws s3 cp s3://{bucket}/code.tar . --region {r}
tar xf code.tar
mkdir -p Session_5/assignment/data/packed
aws s3 sync s3://{bucket}/packed Session_5/assignment/data/packed --region {r}

# Find a python that actually has torch+CUDA. The DLAMI's env path moves between
# releases, and we look the AMI up at launch rather than pinning one -- so probe for it
# instead of assuming. Guessing wrong here burns the whole run on a shell error.
PY=""
for c in /opt/pytorch/bin/python /usr/bin/python3 python3 \
         /opt/conda/envs/pytorch/bin/python /opt/conda/bin/python; do
  if $c -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  echo "NO PYTHON WITH CUDA TORCH FOUND" | tee /work/bootstrap_FAILED.txt
  for c in /opt/pytorch/bin/python /usr/bin/python3 /opt/conda/bin/python; do
    echo "--- $c" >> /work/bootstrap_FAILED.txt
    $c -c "import torch;print(torch.__version__, torch.cuda.is_available())" \
       >> /work/bootstrap_FAILED.txt 2>&1
  done
  aws s3 cp /work/bootstrap_FAILED.txt s3://{bucket}/artifacts/ --region {r}
  aws s3 cp /var/log/era-v5-s7.log s3://{bucket}/artifacts/ --region {r}
  shutdown -h now
fi
echo "using $PY"
$PY -m pip install -q tokenizers 2>&1 | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv

# Gates before the long run, cheapest failure first. Session 6 was bitten by an fp32
# tensor leaking into a bf16 SDPA call: invisible on CPU, fatal on GPU. Fail in five
# minutes, not ninety.
$PY Session_7/assignment/tools/gpu_gates.py --device cuda 2>&1 | tee /work/gates.txt
aws s3 cp /work/gates.txt s3://{bucket}/artifacts/gates_shard{shard}.txt --region {r}
if ! grep -q "ALL GATES PASS" /work/gates.txt; then
  aws s3 cp /var/log/era-v5-s7.log s3://{bucket}/artifacts/log_GATES_FAILED.txt --region {r}
  shutdown -h now
fi

sync_out () {{
  aws s3 sync Session_7/assignment/output s3://{bucket}/artifacts/shard{shard}/output --region {r}
  aws s3 cp /var/log/era-v5-s7.log s3://{bucket}/artifacts/log_shard{shard}.txt --region {r}
}}

# Stage 1: the full 8-arm factorial + noise bands at 11.6M. Cheap, so nothing is cut.
$PY Session_7/assignment/tools/run_protocol.py --stage small {sh}
sync_out

# Stage 2: the 4 headline arms at ~124M, one per GPU.
$PY Session_7/assignment/tools/run_protocol.py --stage large --large-tokens {tokens} {sh}
sync_out

if [ {shard} -eq 0 ]; then $PY Session_7/assignment/tools/analyze.py || true; sync_out; fi
shutdown -h now
"""


def user_data_round2(bucket, tokens, deadline_min, region=None):
    """Round 2: one box, four GPUs, two rungs at an identical token count.

    Differences from round 1 that matter:
      - the corpus is data_v2 (600M tokens), synced to where spec.CORPUS resolves;
      - `shutdown -h +N` is derived from the DOLLAR BUDGET at the price actually paid,
        not from a fixed constant, so the cap is enforced by the machine;
      - a spot-interruption watcher force-syncs on the two-minute warning, because this
        run is cheap enough to want spot and spot can be reclaimed mid-arm;
      - no sharding: arm A is trained once and the other three read it off local disk,
        which is the half of D32 that four separate boxes could not fix.
    """
    r = region or spec.AWS_REGION
    return f"""#!/bin/bash
set -x
shutdown -h +{deadline_min}          # HARD COST CAP: budget / $-per-hour, set at launch
exec > /var/log/era-v5-s7.log 2>&1
mkdir -p /work && cd /work
export ERA_V5_ROOT=/work
aws s3 cp s3://{bucket}/code.tar . --region {r}
tar xf code.tar
mkdir -p Session_7/assignment/data_v2/packed
aws s3 sync s3://{bucket}/packed_v2 Session_7/assignment/data_v2/packed --region {r}

PY=""
for c in /opt/pytorch/bin/python /usr/bin/python3 python3 \
         /opt/conda/envs/pytorch/bin/python /opt/conda/bin/python; do
  if $c -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  echo "NO PYTHON WITH CUDA TORCH FOUND" | tee /work/bootstrap_FAILED.txt
  aws s3 cp /work/bootstrap_FAILED.txt s3://{bucket}/artifacts/ --region {r}
  aws s3 cp /var/log/era-v5-s7.log s3://{bucket}/artifacts/ --region {r}
  shutdown -h now
fi
echo "using $PY"
$PY -m pip install -q tokenizers 2>&1 | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv

sync_out () {{
  aws s3 sync Session_7/assignment/output s3://{bucket}/artifacts/r2/output --region {r}
  aws s3 cp /var/log/era-v5-s7.log s3://{bucket}/artifacts/log_r2.txt --region {r}
}}

# Spot reclaim gives two minutes' notice. Without a watcher the box vanishes with
# whatever the 120s syncer had not yet pushed; with it, the notice triggers a sync.
( TOK=$(curl -sX PUT "http://169.254.169.254/latest/api/token" \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 21600")
  while true; do
    if curl -s -H "X-aws-ec2-metadata-token: $TOK" \
       http://169.254.169.254/latest/meta-data/spot/instance-action | grep -q action; then
      echo "SPOT INTERRUPTION NOTICE" >> /work/spot_notice.txt; cd /work && sync_out; break
    fi
    sleep 5
  done ) &
( while true; do sleep 120; cd /work && sync_out; done ) &

$PY Session_7/assignment/tools/gpu_gates.py --device cuda 2>&1 | tee /work/gates.txt
aws s3 cp /work/gates.txt s3://{bucket}/artifacts/gates_r2.txt --region {r}
if ! grep -q "ALL GATES PASS" /work/gates.txt; then
  aws s3 cp /var/log/era-v5-s7.log s3://{bucket}/artifacts/log_GATES_FAILED.txt --region {r}
  shutdown -h now
fi

# R1 first: it is the cheap rung AND the oracle-calibration gate. If arm A's confident
# decile is still not confident here, R2 cannot be read either and the run says so.
$PY Session_7/assignment/tools/run_protocol.py --stage r1 --rung-tokens {tokens}
sync_out
$PY Session_7/assignment/tools/run_protocol.py --stage r2 --rung-tokens {tokens}
sync_out
$PY Session_7/assignment/tools/analyze.py || true
sync_out
shutdown -h now
"""


# ------------------------------------------------------------------ prepare
def cmd_prepare(args):
    b = bucket_name()
    if args.dry_run:
        print(f"DRY RUN -- would create s3://{b}, role {ROLE}, upload "
              f"{_hsize(os.path.getsize(BUNDLE)) if os.path.exists(BUNDLE) else '(no bundle)'}")
        print(user_data(b, args.tokens, spec.GPU_ARMS))
        return
    subprocess.run(["aws", "s3api", "create-bucket", "--bucket", b,
                    "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION],
                   capture_output=True)
    trust = json.dumps({"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "ec2.amazonaws.com"},
        "Action": "sts:AssumeRole"}]})
    subprocess.run(["aws", "iam", "create-role", "--role-name", ROLE,
                    "--assume-role-policy-document", trust,
                    "--profile", spec.AWS_PROFILE], capture_output=True)
    subprocess.run(["aws", "iam", "attach-role-policy", "--role-name", ROLE,
                    "--policy-arn",
                    "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore",
                    "--profile", spec.AWS_PROFILE], capture_output=True)
    # S3 access scoped to this one bucket, nothing wider.
    pol = json.dumps({"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
        "Resource": [f"arn:aws:s3:::{b}", f"arn:aws:s3:::{b}/*"]}]})
    subprocess.run(["aws", "iam", "put-role-policy", "--role-name", ROLE,
                    "--policy-name", "bucket-only", "--policy-document", pol,
                    "--profile", spec.AWS_PROFILE], capture_output=True)
    subprocess.run(["aws", "iam", "create-instance-profile", "--instance-profile-name",
                    PROFILE_NAME, "--profile", spec.AWS_PROFILE], capture_output=True)
    subprocess.run(["aws", "iam", "add-role-to-instance-profile",
                    "--instance-profile-name", PROFILE_NAME, "--role-name", ROLE,
                    "--profile", spec.AWS_PROFILE], capture_output=True)
    print(f"uploading code -> s3://{b}/code.tar")
    subprocess.run(["aws", "s3", "cp", BUNDLE, f"s3://{b}/code.tar",
                    "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION],
                   check=True)
    key = "packed_v2" if spec.CORPUS == spec.PACKED_V2 else "packed"
    size = sum(os.path.getsize(os.path.join(spec.CORPUS, f))
               for f in os.listdir(spec.CORPUS))
    print(f"syncing corpus {spec.CORPUS} -> s3://{b}/{key}  "
          f"({_hsize(size)}, no compression)")
    subprocess.run(["aws", "s3", "sync", spec.CORPUS, f"s3://{b}/{key}",
                    "--exclude", "*", "--include", "*.bin", "--include", "*.mask",
                    "--include", "index.json",
                    "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION],
                   check=True)
    print("prepare done. Nothing is running; only S3 storage is being billed (~$0.02/mo).")


# ------------------------------------------------------------------ launch
def cmd_launch(args):
    if not args.yes:
        print("launch SPENDS MONEY. Re-run with --yes once you want to start.")
        return
    b = bucket_name()
    itype = args.instance_type or spec.GPU_INSTANCE
    prices = spot_prices(itype)
    ami = latest_ami()
    subs = {s["AvailabilityZone"]: s["SubnetId"] for s in
            aws("ec2", "describe-subnets", "--filters",
                "Name=default-for-az,Values=true")["Subnets"]}
    import base64
    market = json.dumps({"MarketType": "spot",
                         "SpotOptions": {"SpotInstanceType": "one-time"}})

    # Walk the AZs cheapest-first. Spot capacity in any single AZ is not guaranteed, and
    # a hard failure on the cheapest one is not a reason to give up on a run -- but it IS
    # a reason to keep the order by price, so a fallback never silently costs 70% more.
    launched = []
    n = getattr(args, "count", 1) or 1
    for shard in range(n):
      ud = user_data(b, args.tokens, spec.GPU_ARMS, shard=shard, nshards=n)
      got = None
      for az, price in prices.items():
        if az not in subs:
            continue
        try:
            r = aws("ec2", "run-instances", "--image-id", ami["ImageId"],
                    "--instance-type", itype, "--subnet-id", subs[az],
                    "--iam-instance-profile", f"Name={PROFILE_NAME}",
                    *([] if args.on_demand else ["--instance-market-options", market]),
                    "--instance-initiated-shutdown-behavior", "terminate",
                    "--block-device-mappings",
                    json.dumps([{"DeviceName": "/dev/sda1",
                                 "Ebs": {"VolumeSize": 300, "VolumeType": "gp3",
                                         "DeleteOnTermination": True}}]),
                    "--user-data", base64.b64encode(ud.encode()).decode(),
                    "--tag-specifications",
                    f"ResourceType=instance,Tags=[{{Key=Name,Value={TAG}}}]",
                    "--count", "1")
            got = (r["Instances"][0]["InstanceId"], az, price)
            break
        except RuntimeError as e:
            if "InsufficientInstanceCapacity" in str(e):
                continue
            raise
      if got is None:
        print(f"  shard {shard}: no capacity for {itype} in any AZ")
        continue
      launched.append((shard, *got))
      print(f"  shard {shard}/{n}: {got[0]}  {itype}  {got[1]}  ${got[2]:.4f}/hr")
    if not launched:
        mode = "on-demand" if args.on_demand else "spot"
        print(f"no {mode} capacity for {itype} in any AZ.")
        return
    iid = launched[0][1]
    print(f"launched {len(launched)}/{n} instances")
    print(f"  ssm:  aws ssm start-session --target {iid} "
          f"--profile {spec.AWS_PROFILE} --region {spec.AWS_REGION}")
    print(f"  log:  tail -f /var/log/era-v5-s7.log")
    print(f"  self-terminates after {spec.SELF_TERMINATE_MINUTES} min regardless")


def cmd_status(args):
    r = aws("ec2", "describe-instances", "--filters",
            f"Name=tag:Name,Values={TAG}",
            "Name=instance-state-name,Values=pending,running,shutting-down,stopping")
    inst = [i for res in r["Reservations"] for i in res["Instances"]]
    if not inst:
        print("no live instances tagged " + TAG)
        return
    for i in inst:
        print(f"{i['InstanceId']}  {i['State']['Name']}  {i['InstanceType']}  "
              f"launched {i['LaunchTime']}")


def cmd_collect(args):
    """Pull one run's artifacts. --prefix keeps rounds apart.

    Round 1's four shards and round 2's single box both live under artifacts/. A bare
    sync pulls 4.8 GB of round-1 checkpoints that are already on disk, and drops
    small_/large_ checkpoints into the same tree as r1_/r2_ ones -- which the analyzer
    would then happily adjudicate together, producing one file containing two rounds'
    verdicts with nothing saying so.
    """
    b = bucket_name()
    pre = (args.prefix or "").strip("/")
    dest = os.path.join(spec.OUTPUT, f"gpu_{pre}" if pre else "gpu")
    src = f"s3://{b}/artifacts/{pre}" if pre else f"s3://{b}/artifacts"
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["aws", "s3", "sync", src, dest,
                    "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION],
                   check=True)
    print(f"collected {src} -> {dest}")


def cmd_terminate(args):
    """Refuses to destroy a box whose results are not already safe.

    The root volumes are DeleteOnTermination, so terminating an instance whose output has
    not reached S3 destroys the run irrecoverably and silently. The check is cheap and the
    mistake is not, so the default is to refuse and explain; --force is there for when the
    boxes are genuinely empty.
    """
    r = aws("ec2", "describe-instances", "--filters",
            f"Name=tag:Name,Values={TAG}",
            "Name=instance-state-name,Values=pending,running")
    ids = [i["InstanceId"] for res in r["Reservations"] for i in res["Instances"]]
    if not ids:
        print("nothing to terminate")
        return

    b = bucket_name()
    out = subprocess.run(["aws", "s3", "ls", f"s3://{b}/artifacts/", "--recursive",
                          "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION],
                         capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines() if "/output/" in l and l.endswith(".json")]
    shards = {l.split("artifacts/")[1].split("/")[0] for l in lines}
    local = os.path.join(spec.OUTPUT, "gpu")
    local_n = sum(len(f) for _, _, f in os.walk(local)) if os.path.isdir(local) else 0

    print(f"instances: {len(ids)}")
    print(f"s3 artifacts: {len(lines)} json across shards {sorted(shards) or '(none)'}")
    print(f"local copy:  {local_n} files under {local}")

    if not args.force and (len(shards) < len(ids) or local_n == 0):
        print("\nREFUSING to terminate. Root volumes are DeleteOnTermination, so this "
              "would destroy anything not already saved.")
        if len(shards) < len(ids):
            print(f"  - only {len(shards)} of {len(ids)} shards have results in S3")
        if local_n == 0:
            print("  - nothing pulled locally yet; run: python tools/gpu.py collect")
        print("\nFix the above, or pass --force if you really mean it.")
        return

    aws("ec2", "terminate-instances", "--instance-ids", *ids)
    print(f"terminating {ids}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect").add_argument(
        "--prefix", default=None,
        help="artifacts/<prefix> only, e.g. r2 -- keeps rounds separate")
    for name in ("preflight", "bundle", "status"):
        sub.add_parser(name)
    p = sub.add_parser("terminate")
    p.add_argument("--force", action="store_true",
                   help="destroy even if results are not confirmed saved")
    p = sub.add_parser("prepare"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tokens", type=int, default=390_000_000)
    p = sub.add_parser("launch"); p.add_argument("--yes", action="store_true")
    p.add_argument("--tokens", type=int, default=390_000_000)
    p.add_argument("--instance-type", default=None)
    p.add_argument("--on-demand", action="store_true")
    p.add_argument("--count", type=int, default=1)
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
