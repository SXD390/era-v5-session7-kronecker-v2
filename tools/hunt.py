"""Acquire exactly ONE multi-GPU box, across regions, under a hard dollar cap.

Round 1 wanted a g5.12xlarge and could not get one: spot was gone in all five us-east-1
AZs, placement scores were 1 in three other regions, and on-demand was exhausted for every
4-GPU type tried. It fell back to four single-GPU boxes, which worked but made each shard
retrain its own copy of the oracle arm (D32). Round 2 wants one box so the oracle is
trained once and read off local disk -- so this hunts rather than falls back.

Two commands:

  probe   free. Live on-demand price, live spot price per AZ, spot placement score and
          quota headroom for every (region, type). Nothing is launched.
  hunt    spends money. Walks the ranked plan with exponential backoff until ONE instance
          is running, then stops. Never launches a second.

THE DOLLAR CAP IS ENFORCED ON THE BOX, NOT ESTIMATED HERE. The budget is converted into a
wall-clock deadline at the price actually being paid and baked into user-data as
`shutdown -h +N` before the instance ever boots. A hung job, a wedged dataloader or an
unattended operator cannot spend past it, because the box stops itself. Estimates in the
probe table are for choosing; the deadline is what binds.

Spot is priced with a margin because a spot price is not a promise -- the deadline is
computed from `spot * SPOT_MARGIN` so a mid-run price rise cannot quietly overrun the cap.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from kron import spec  # noqa: E402

TAG = "era-v5-s7-kron"
PROFILE_NAME = "era-v5-s7-gpu-profile"
SPOT_MARGIN = 1.25          # spot price can move under us; the deadline must not
SETUP_HOURS = 0.25          # boot + code + corpus sync + deps + gates, measured in round 1
EBS_GB = 200

# Four-GPU boxes in the families named for this run. gpu_mem is per card.
CANDIDATES = [
    dict(itype="g5.12xlarge",  gpus=4, chip="A10G", gpu_mem=24, vcpu=48),
    dict(itype="g6e.12xlarge", gpus=4, chip="L40S", gpu_mem=48, vcpu=48),
    dict(itype="g5.24xlarge",  gpus=4, chip="A10G", gpu_mem=24, vcpu=96),
    dict(itype="g6e.24xlarge", gpus=4, chip="L40S", gpu_mem=48, vcpu=96),
]
REGIONS = ["us-east-1", "us-west-2", "us-east-2", "eu-west-1"]
LOCATION = {"us-east-1": "US East (N. Virginia)", "us-east-2": "US East (Ohio)",
            "us-west-2": "US West (Oregon)", "eu-west-1": "EU (Ireland)"}
# Running On-Demand G and VT instances / All G and VT Spot Instance Requests.
QUOTA_OD, QUOTA_SPOT = "L-DB2E81BA", "L-3819A6DF"

# Measured on A10G in round 1: 116k tok/s at 11.6M trunk, 17k at 110.1M, fitted exponent
# 0.853. L40S has no measured point here, so it is NOT given a speedup factor -- an
# unmeasured 2x would be exactly the kind of assumption this workspace keeps retracting.
THROUGHPUT_REF = (11.6e6, 116_000.0)
THROUGHPUT_EXP = 0.853


def tok_per_s(trunk):
    p0, t0 = THROUGHPUT_REF
    return t0 * (trunk / p0) ** -THROUGHPUT_EXP


def aws(region, *args, json_out=True, check=True, timeout=90):
    cmd = ["aws", *args, "--profile", spec.AWS_PROFILE]
    if region:
        cmd += ["--region", region]
    if json_out:
        cmd += ["--output", "json"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:6])}...\n{r.stderr.strip()[:400]}")
    if not json_out:
        return r.stdout.strip()
    return json.loads(r.stdout) if r.stdout.strip() else None


_OD_CACHE = {}


def on_demand_price(itype, region):
    """Live from the Pricing API. If it cannot be read we return None and the candidate is
    dropped rather than priced from memory -- a guessed price under a hard cap is how you
    bust the cap."""
    key = (itype, region)
    if key in _OD_CACHE:
        return _OD_CACHE[key]
    try:
        d = aws("us-east-1", "pricing", "get-products", "--service-code", "AmazonEC2",
                "--filters",
                f"Type=TERM_MATCH,Field=instanceType,Value={itype}",
                f"Type=TERM_MATCH,Field=location,Value={LOCATION[region]}",
                "Type=TERM_MATCH,Field=operatingSystem,Value=Linux",
                "Type=TERM_MATCH,Field=tenancy,Value=Shared",
                "Type=TERM_MATCH,Field=capacitystatus,Value=Used",
                "Type=TERM_MATCH,Field=preInstalledSw,Value=NA",
                "--max-items", "1")
        p = json.loads(d["PriceList"][0])
        for term in p["terms"]["OnDemand"].values():
            for dim in term["priceDimensions"].values():
                v = float(dim["pricePerUnit"]["USD"])
                _OD_CACHE[key] = v
                return v
    except Exception:
        pass
    _OD_CACHE[key] = None
    return None


def spot_best(itype, region):
    try:
        h = aws(region, "ec2", "describe-spot-price-history", "--instance-types", itype,
                "--product-descriptions", "Linux/UNIX", "--max-items", "40")
    except Exception:
        return None, None
    best = {}
    for r in h.get("SpotPriceHistory", []):
        az = r["AvailabilityZone"]
        best[az] = min(best.get(az, 9e9), float(r["SpotPrice"]))
    if not best:
        return None, None
    az = min(best, key=best.get)
    return az, best[az]


def placement_score(itype, region):
    """AWS's own 1-10 read on whether spot capacity exists. Round 1's fallback regions all
    scored 1, which is what a hunt should learn before paying to find out."""
    try:
        d = aws(None, "ec2", "get-spot-placement-scores", "--instance-types", itype,
                "--target-capacity", "1", "--single-availability-zone",
                "--region-names", region, "--region", "us-east-1")
        s = d.get("SpotPlacementScores", [])
        return max((x["Score"] for x in s), default=None)
    except Exception:
        return None


def quota(region, code):
    try:
        d = aws(region, "service-quotas", "get-service-quota",
                "--service-code", "ec2", "--quota-code", code)
        return int(d["Quota"]["Value"])
    except Exception:
        return None


def survey(budget, want_spot=True):
    rows = []
    for region in REGIONS:
        q_od, q_sp = quota(region, QUOTA_OD), quota(region, QUOTA_SPOT)
        for c in CANDIDATES:
            od = on_demand_price(c["itype"], region)
            az, sp = spot_best(c["itype"], region) if want_spot else (None, None)
            score = placement_score(c["itype"], region) if want_spot else None
            for market, price, where in (("on-demand", od, None), ("spot", sp, az)):
                if price is None:
                    continue
                cap = q_od if market == "on-demand" else q_sp
                if cap is not None and cap < c["vcpu"]:
                    continue                      # quota cannot hold this instance
                eff = price * (SPOT_MARGIN if market == "spot" else 1.0)
                rows.append(dict(region=region, az=where, market=market, price=price,
                                 effective=eff, score=score, quota=cap,
                                 hours=budget / eff, **c))
    rows.sort(key=lambda r: (r["effective"], r["itype"]))
    return rows


def plan_waves(hourly, budget, rungs=("R1", "R2")):
    """Split the affordable GPU hours between the two rungs at EQUAL token counts.

    Equal tokens is the point of round 2: both rungs read the same stream so the only
    difference between them is parameter count. Round 1 moved scale and token budget
    together and could attribute its result to neither, so buying a bigger R2 by shrinking
    R1 would reintroduce exactly the confound this run exists to remove.
    """
    train_h = budget / hourly - SETUP_HOURS
    if train_h <= 0:
        return None
    ladder = [("R1", "local"), ("R2", "mid")]
    per_token_s = sum(1.0 / tok_per_s(spec.SCALES[s].trunk_params) for _, s in ladder)
    tokens = int(train_h * 3600 / per_token_s)
    out = []
    for name, scale in ladder:
        trunk = spec.SCALES[scale].trunk_params
        h = tokens / tok_per_s(trunk) / 3600
        out.append(dict(rung=name, scale=scale, trunk=trunk, tokens=tokens,
                        tok_per_param=round(tokens / trunk, 1),
                        hours=round(h, 2), cost=round(h * hourly, 2)))
    return dict(hourly=hourly, budget=budget, setup_hours=SETUP_HOURS,
                train_hours=round(train_h, 2), tokens_per_arm=tokens,
                deadline_minutes=int(budget / hourly * 60), waves=out)


def cmd_probe(args):
    rows = survey(args.budget, want_spot=not args.on_demand_only)
    if not rows:
        print("no viable (region, type, market) found")
        return
    print(f"\n{'region':11}{'type':15}{'mkt':11}{'$/hr':>8}{'eff':>8}{'score':>6}"
          f"{'quota':>7}{'hrs@$' + str(args.budget):>10}")
    for r in rows:
        print(f"{r['region']:11}{r['itype']:15}{r['market']:11}{r['price']:>8.3f}"
              f"{r['effective']:>8.3f}{str(r['score'] or '-'):>6}{str(r['quota'] or '-'):>7}"
              f"{r['hours']:>10.2f}")
    best = rows[0]
    print(f"\ncheapest viable: {best['itype']} {best['market']} in {best['region']} "
          f"@ ${best['price']:.3f}/hr ({best['chip']} x{best['gpus']})")
    plan = plan_waves(best["effective"], args.budget)
    if not plan:
        print("budget does not cover setup; raise it or pick a cheaper option")
        return
    print(f"\nwhat ${args.budget} buys there: {plan['train_hours']}h of training after "
          f"{SETUP_HOURS}h setup, self-terminate at +{plan['deadline_minutes']}m")
    print(f"{'rung':6}{'trunk':>9}{'tokens':>13}{'tok/param':>11}{'hours':>8}{'cost':>8}")
    for w in plan["waves"]:
        print(f"{w['rung']:6}{w['trunk']/1e6:>8.1f}M{w['tokens']:>13,}"
              f"{w['tok_per_param']:>11.1f}{w['hours']:>8.2f}{w['cost']:>8.2f}")
    print(f"\n  4 arms per rung (A/D/E/Dt), one per GPU, in parallel -- the wall clock is "
          f"the slowest arm, not the sum.")
    print(f"  round 1 for comparison: 2.0 tok/param at 11.6M, 0.33 at 124M.")
    os.makedirs(spec.OUTPUT, exist_ok=True)
    p = os.path.join(spec.OUTPUT, "hunt_probe.json")
    json.dump(dict(surveyed=rows, chosen=best, plan=plan), open(p, "w"), indent=2)
    print(f"\nwrote {p}   (nothing launched, $0 spent)")


def running(region):
    d = aws(region, "ec2", "describe-instances", "--filters",
            f"Name=tag:Name,Values={TAG}",
            "Name=instance-state-name,Values=pending,running")
    return [i for r in d["Reservations"] for i in r["Instances"]]


def any_running():
    out = []
    for region in REGIONS:
        try:
            for i in running(region):
                out.append((region, i["InstanceId"], i["InstanceType"]))
        except Exception:
            pass
    return out


def cmd_hunt(args):
    if not args.yes:
        print("hunt SPENDS MONEY. Re-run with --yes.")
        return
    live = any_running()
    if live:
        print(f"refusing: {len(live)} tagged instance(s) already running: {live}")
        return 1

    rows = survey(args.budget, want_spot=not args.on_demand_only)
    if args.instance_type:
        rows = [r for r in rows if r["itype"] == args.instance_type] or rows
    print(f"plan: {len(rows)} (region, type, market) options, cheapest first")

    from gpu import bucket_name, user_data_round2 as user_data
    bucket = bucket_name()

    delay = args.initial_delay
    for attempt in range(1, args.max_attempts + 1):
        for r in rows:
            eff, region, itype = r["effective"], r["region"], r["itype"]
            plan = plan_waves(eff, args.budget)
            if not plan:
                continue
            try:
                got = try_launch(r, bucket, plan, user_data, args)
            except RuntimeError as e:
                msg = str(e)
                if any(k in msg for k in ("InsufficientInstanceCapacity", "Unsupported",
                                          "InstanceLimitExceeded", "SpotMaxPriceTooLow",
                                          "MaxSpotInstanceCountExceeded")):
                    print(f"  [{attempt}] {region:11} {itype:15} {r['market']:10} "
                          f"no capacity")
                    continue
                raise
            if got:
                print(f"\nACQUIRED {got} -- {itype} {r['market']} in {region} "
                      f"@ ${r['price']:.3f}/hr")
                print(f"  hard deadline: shutdown -h +{plan['deadline_minutes']}m "
                      f"(caps spend at ${args.budget:.2f})")
                print(f"  tokens/arm: {plan['tokens_per_arm']:,}")
                print(f"  ssm: aws ssm start-session --target {got} "
                      f"--profile {spec.AWS_PROFILE} --region {region}")
                json.dump(dict(instance=got, region=region, plan=plan, option=r),
                          open(os.path.join(spec.OUTPUT, "hunt_result.json"), "w"),
                          indent=2)
                return 0
        sleep = min(delay, args.max_delay) * (0.5 + random.random())
        print(f"  [{attempt}/{args.max_attempts}] nothing anywhere; "
              f"retrying in {sleep:.0f}s")
        time.sleep(sleep)
        delay = min(delay * 2, args.max_delay)
    print("exhausted attempts without acquiring capacity")
    return 1


def try_launch(r, bucket, plan, user_data_fn, args):
    """One run-instances attempt. Returns instance id or raises with the AWS error."""
    import base64
    region, itype = r["region"], r["itype"]
    imgs = aws(region, "ec2", "describe-images", "--owners", "amazon", "--filters",
               "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch*Ubuntu 22.04*",
               "Name=state,Values=available")["Images"]
    if not imgs:
        raise RuntimeError(f"Unsupported: no DLAMI in {region}")
    ami = sorted(imgs, key=lambda i: i["CreationDate"])[-1]["ImageId"]
    subs = {s["AvailabilityZone"]: s["SubnetId"] for s in
            aws(region, "ec2", "describe-subnets", "--filters",
                "Name=default-for-az,Values=true")["Subnets"]}
    azs = [r["az"]] if r["az"] in subs else sorted(subs)

    # The deadline is a first-class argument, not a post-hoc string replacement on the
    # script -- the cost cap must not depend on a substring still being there.
    ud = user_data_fn(bucket, plan["tokens_per_arm"], plan["deadline_minutes"],
                      region=spec.AWS_REGION)

    market = json.dumps({"MarketType": "spot",
                         "SpotOptions": {"SpotInstanceType": "one-time"}})
    last = None
    for az in azs:
        try:
            res = aws(region, "ec2", "run-instances", "--image-id", ami,
                      "--instance-type", itype, "--subnet-id", subs[az],
                      "--iam-instance-profile", f"Name={PROFILE_NAME}",
                      *([] if r["market"] == "on-demand"
                        else ["--instance-market-options", market]),
                      "--instance-initiated-shutdown-behavior", "terminate",
                      "--block-device-mappings",
                      json.dumps([{"DeviceName": "/dev/sda1",
                                   "Ebs": {"VolumeSize": EBS_GB, "VolumeType": "gp3",
                                           "DeleteOnTermination": True}}]),
                      "--user-data", base64.b64encode(ud.encode()).decode(),
                      "--tag-specifications",
                      f"ResourceType=instance,Tags=[{{Key=Name,Value={TAG}}}]",
                      "--count", "1", timeout=120)
            return res["Instances"][0]["InstanceId"]
        except RuntimeError as e:
            last = e
            continue
    if last:
        raise last
    return None


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("probe", "hunt"):
        p = sub.add_parser(name)
        p.add_argument("--budget", type=float, default=15.0,
                       help="hard USD cap; becomes the on-box shutdown deadline")
        p.add_argument("--on-demand-only", action="store_true")
        p.add_argument("--instance-type", default=None)
        if name == "hunt":
            p.add_argument("--yes", action="store_true")
            p.add_argument("--max-attempts", type=int, default=60)
            p.add_argument("--initial-delay", type=float, default=20)
            p.add_argument("--max-delay", type=float, default=180)
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return (cmd_probe if args.cmd == "probe" else cmd_hunt)(args) or 0


if __name__ == "__main__":
    sys.exit(main())
