"""One compact status line per box, plus run-level totals. Used by the 5-minute watch.

Reads the local dashboard's aggregate endpoint rather than re-polling the boxes, so the
watch and the dashboard can never disagree about what is happening.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kron import spec  # noqa: E402

DASH = os.environ.get("DASH", "http://127.0.0.1:8088/api/all")
BUCKET = "era-v5-s7-kron-862411605323"


def billed_hours():
    """Cumulative box-hours across EVERY tagged instance, including terminated ones.

    Multiplying elapsed-wall-clock by the number of LIVE boxes is wrong in the one
    direction that matters: as boxes finish and terminate, reported spend goes DOWN.
    Money already spent does not un-spend itself. Sum each instance's own lifetime
    instead, using its transition time once it has stopped.
    """
    import datetime
    try:
        out = subprocess.run(
            ["aws", "ec2", "describe-instances", "--filters",
             "Name=tag:Name,Values=era-v5-s7-kron",
             "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION,
             "--query", "Reservations[].Instances[].[InstanceId,LaunchTime,State.Name,"
                        "StateTransitionReason,InstanceType]",
             "--output", "json"], capture_output=True, text=True, timeout=40)
        rows = json.loads(out.stdout or "[]")
    except Exception:
        return 0.0, 0
    now = datetime.datetime.now(datetime.timezone.utc)
    total, n = 0.0, 0
    for iid, launch, state, reason, itype in rows:
        t0 = datetime.datetime.fromisoformat(launch.replace("Z", "+00:00"))
        t1 = now
        if state in ("terminated", "shutting-down", "stopped") and "(" in (reason or ""):
            try:
                t1 = datetime.datetime.fromisoformat(
                    reason.split("(")[1].rstrip(")").replace(" GMT", "+00:00"))
            except Exception:
                pass
        h = max(0.0, (t1 - t0).total_seconds() / 3600)
        # EC2 on-demand bills per second with a 60s minimum.
        total += max(h, 1 / 60)
        n += 1
    return total, n


def s3_state():
    try:
        out = subprocess.run(
            ["aws", "s3", "ls", f"s3://{BUCKET}/artifacts/", "--recursive",
             "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION],
            capture_output=True, text=True, timeout=40).stdout
        js = [l for l in out.splitlines() if l.strip().endswith(".json")]
        ck = [l for l in out.splitlines() if "/ckpt/" in l]
        by = sum(int(l.split()[2]) for l in out.splitlines() if len(l.split()) > 3)
        return len(js), len(ck), by
    except Exception:
        return -1, -1, 0


def main():
    print(f"[{time.strftime('%H:%M:%S')}] ", end="")
    try:
        with urllib.request.urlopen(DASH, timeout=15) as r:
            d = json.load(r)
    except Exception as e:
        print(f"dashboard unreachable: {e}")
        return
    boxes = d.get("boxes", [])
    live = [b for b in boxes if b.get("ok")]
    alljobs = [j for b in boxes for j in b.get("jobs", [])]
    done = [j for j in alljobs if j.get("done")]
    running = [j for j in alljobs if not j.get("done") and j.get("age_s", 999) < 120]
    el = d.get("elapsed_h", 0)
    box_h, n_ever = billed_hours()
    spend = box_h * d.get("hourly", 1.006)
    njs, ncks, nby = s3_state()
    print(f"{len(live)}/{n_ever} live | {len(done)} done, {len(running)} running | "
          f"{el:.2f}h wall, {box_h:.2f} box-h | ${spend:.2f} cumulative | "
          f"s3: {njs} json, {ncks} ckpt, {nby/2**30:.2f} GB")
    for b in sorted(boxes, key=lambda x: str(x.get("shard"))):
        if not b.get("ok"):
            print(f"    shard{b.get('shard')}  UNREACHABLE  {b.get('error','')[:50]}")
            continue
        g = (b.get("gpus") or [{}])[0]
        act = sorted([j for j in b.get("jobs", []) if j.get("age_s", 999) < 120],
                     key=lambda j: j.get("age_s", 999))
        a = act[0] if act else {}
        stage = "large" if str(a.get("job", "")).startswith("large") else "small"
        print(f"    shard{b.get('shard')}  {g.get('util_pct',0):.0f}% "
              f"{g.get('temp_c',0):.0f}C  {b.get('minutes_to_selfterminate')}m left  "
              f"{a.get('job','idle'):<12} {a.get('pct','-')}% "
              f"loss={a.get('loss','-')} {a.get('tok_s',0)/1000:.0f}k tok/s [{stage}]")


if __name__ == "__main__":
    main()
