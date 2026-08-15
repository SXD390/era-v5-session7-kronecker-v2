"""Snapshot live GPU telemetry into output/telemetry.json so the README can cite it.

The README is generated and may not hand-type a number (D19), so a claim about how the
GPU is actually behaving needs an artifact behind it just like a loss does.

Two classes of number here, kept separate on purpose:

  measured   -- what nvidia-smi and the training logs report. Reproduced verbatim.
  derived    -- MFU and a bandwidth floor, computed from the measured tok/s and the model
                shape. The bandwidth figure is a LOWER BOUND: it counts only the logits
                tensor's forward write, softmax read and gradient traffic, and ignores
                weights, activations and optimizer state. Calling it "achieved bandwidth"
                would overstate what was established.

Settling whether this workload is bandwidth-limited needs a profiler measuring achieved
GB/s. nvidia-smi's utilization.memory is a duty cycle -- percent of time the memory
interface was busy -- not a fraction of peak bandwidth, and conflating the two is exactly
the kind of denominator error this course keeps tripping over.
"""
import json
import os
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kron import spec  # noqa: E402

AGENT_PORT = 8777


def instances():
    out = subprocess.run(
        ["aws", "ec2", "describe-instances", "--filters",
         "Name=tag:Name,Values=era-v5-s7-kron",
         "Name=instance-state-name,Values=running",
         "--profile", spec.AWS_PROFILE, "--region", spec.AWS_REGION,
         "--query", "Reservations[].Instances[].PublicIpAddress",
         "--output", "json"], capture_output=True, text=True, timeout=30)
    return json.loads(out.stdout or "[]")


def poll(ip):
    try:
        with urllib.request.urlopen(f"http://{ip}:{AGENT_PORT}/stats", timeout=8) as r:
            return json.load(r)
    except Exception:
        return None


def derive(job, model, batch):
    """MFU and a logits-traffic floor from measured tok/s. All arithmetic, no guessing."""
    tps = job.get("tok_s")
    if not tps:
        return {}
    V, P, C = model.vocab_size, spec.POS_DIM, spec.BYTE_CLASSES
    n_params = _params(model, job.get("arm", "A"))
    flops = 6 * n_params * tps
    prec = spec.TRAINING_PRECISION
    mfu = 100 * flops / (spec.A10G_PEAK_TFLOPS[prec] * 1e12)
    mfu_all = {k: round(100 * flops / (v * 1e12), 2)
               for k, v in spec.A10G_PEAK_TFLOPS.items()}

    tok_per_step = batch * model.seq_len
    steps_s = tps / tok_per_step
    vocab_logits = tok_per_step * V * 4
    grid_logits = tok_per_step * P * C * 4
    # forward write + softmax read + gradient write, i.e. 3 passes over the tensor.
    floor_gbs = 3 * vocab_logits * steps_s / 1e9
    return dict(
        tok_s=tps, mfu_pct=round(mfu, 2), precision=prec,
        tflop_s=round(flops / 1e12, 2), mfu_pct_by_precision=mfu_all,
        steps_per_s=round(steps_s, 2),
        vocab_logits_gb=round(vocab_logits / 2 ** 30, 3),
        grid_logits_gb=round(grid_logits / 2 ** 30, 3),
        logit_ratio=round(V / (P * C), 3),
        bandwidth_floor_gbs=round(floor_gbs, 1),
        bandwidth_floor_pct_of_peak=round(100 * floor_gbs / spec.A10G_PEAK_BW_GBS, 1),
        static_state_gb=round(n_params * spec.BYTES_PER_PARAM_ADAMW / 2 ** 30, 3),
        n_params=n_params)


def _params(model, arm_key):
    from kron.heads import head_param_count
    arm = spec.ARMS_BY_KEY.get(arm_key, spec.ARMS_BY_KEY["A"])
    d, V, L = model.d_model, model.vocab_size, model.n_layer
    h = max(64, int(round(8 * d / 3 / 64)) * 64)
    trunk = L * (4 * d * d + 3 * d * h)
    inp = d * V if arm.input_path == "bpe" else spec.CHAR_DIM * spec.POS_DIM * d
    out = head_param_count(arm.output_head, d, V, tied=arm.tied)
    return trunk + inp + out


def main():
    ips = instances()
    boxes = [b for b in ThreadPoolExecutor(8).map(poll, ips) if b]
    if not boxes:
        print("no agents reachable; telemetry not written")
        return
    rows = []
    for b in boxes:
        g = (b.get("gpus") or [{}])[0]
        act = [j for j in b.get("jobs", []) if j.get("age_s", 999) < 120]
        for j in act:
            model = spec.GPU_MODEL if j.get("scale") == "gpu" else spec.LOCAL_MODEL
            batch = 8 if j.get("scale") == "gpu" else 32
            rows.append(dict(
                shard=b.get("shard"), job=j.get("job"), arm=j.get("arm"),
                scale=j.get("scale"), batch=batch,
                measured=dict(gpu_util_pct=g.get("util_pct"),
                              mem_used_mb=g.get("mem_used_mb"),
                              mem_total_mb=g.get("mem_total_mb"),
                              temp_c=g.get("temp_c"), power_w=g.get("power_w"),
                              gpu_name=g.get("name")),
                derived=derive(j, model, batch)))
    rep = dict(
        note=("gpu_util_pct is a duty cycle -- percent of sample time with at least one "
              "kernel resident. It is NOT the fraction of math units in use, and a high "
              "value is consistent with low MFU. bandwidth_floor_gbs counts only logits "
              "traffic and is a lower bound, not achieved bandwidth."),
        peak_tflops_bf16=spec.A10G_PEAK_TFLOPS_BF16,
        peak_bw_gbs=spec.A10G_PEAK_BW_GBS,
        rows=rows)
    p = os.path.join(spec.OUTPUT, "telemetry.json")
    with open(p, "w") as f:
        json.dump(rep, f, indent=2, sort_keys=True)
    print(f"wrote {p}  ({len(rows)} active jobs across {len(boxes)} boxes)")
    for r in rows:
        d = r["derived"]
        print(f"  shard{r['shard']} {r['job']:<12} util={r['measured']['gpu_util_pct']}% "
              f"mfu={d.get('mfu_pct')}% bw_floor={d.get('bandwidth_floor_pct_of_peak')}% "
              f"logits {d.get('vocab_logits_gb')}GB vs grid {d.get('grid_logits_gb')}GB "
              f"({d.get('logit_ratio')}x)")


if __name__ == "__main__":
    main()
