"""Read-only stats agent. One per box, stdlib only, must not disturb the training.

Serves GET /stats as JSON. Everything it reports is scraped from things the run already
writes -- nvidia-smi, the per-job training logs, the output directory -- so the agent
adds no instrumentation to the training path and cannot slow it down or change a result.

Deliberately read-only: no endpoint mutates anything, so the worst a stray request can do
is cost a few milliseconds of nvidia-smi.
"""
import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(os.environ.get("AGENT_PORT", "8777"))
ROOT = os.environ.get("WORK_ROOT", "/work/Session_7/assignment")
LOGS = os.path.join(ROOT, "output", "logs")
OUTPUT = os.path.join(ROOT, "output")
SHARD = os.environ.get("SHARD", "?")
# Set per-run from the dollar budget, not from a constant: round 2's deadline is derived
# from the price actually paid, so a hardcoded 150 makes the dashboard lie about how much
# time is left. Stays a plain env read -- this module is deliberately stdlib-only so it
# cannot fail to start because something in the training package failed to import.
SELF_TERMINATE_MIN = float(os.environ.get("AGENT_DEADLINE_MIN", "150"))
BOOT = time.time() - float(open("/proc/uptime").read().split()[0])

# "  [A]   182/183 tok=  1.50M loss=   6.4694 gn=  0.189    44875 tok/s"
STEP = re.compile(
    r"\[(?P<arm>\w+?)(?P<tag>s\d+)?\]\s+(?P<step>\d+)/(?P<total>\d+)\s+"
    r"tok=\s*(?P<tok>[\d.]+)M\s+loss=\s*(?P<loss>[-\d.]+)\s+gn=\s*(?P<gn>[-\d.]+)\s+"
    r"(?P<tps>\d+)\s+tok/s")


def _gpu_procs():
    """Map GPU index -> the arm running on it, via compute-apps PIDs and /proc cmdline.

    Per-GPU memory is only meaningful once you know which arm owns the card -- arm A
    carries a vocabulary-sized logits tensor and the byte-head arms do not, and that
    difference is the whole point of the experiment. An unlabelled "8.9 GB" says nothing.
    """
    out = {}
    try:
        rows = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        # pid -> index, via the per-GPU process list
        idx = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5).stdout.split()
        for i in idx:
            pids = subprocess.run(
                ["nvidia-smi", "-i", i, "--query-compute-apps=pid",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5).stdout.split()
            for pid in pids:
                try:
                    cl = open(f"/proc/{pid}/cmdline", "rb").read().decode(
                        "utf-8", "replace").split("\x00")
                    job = cl[cl.index("--out") + 1] if "--out" in cl else None
                except Exception:
                    job = None
                out[int(i)] = dict(pid=int(pid), job=job)
    except Exception:
        pass
    return out


def gpus():
    q = ("name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
         "power.draw,power.limit")
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception as e:
        return [{"error": str(e)}]
    procs = _gpu_procs()
    rows = []
    for gi, line in enumerate(out.splitlines()):
        f = [x.strip() for x in line.split(",")]
        if len(f) < 7:
            continue
        def num(x):
            try:
                return float(x)
            except ValueError:
                return None
        pr = procs.get(gi, {})
        rows.append(dict(index=gi, name=f[0], util_pct=num(f[1]), mem_used_mb=num(f[2]),
                         mem_total_mb=num(f[3]), temp_c=num(f[4]),
                         power_w=num(f[5]), power_limit_w=num(f[6]),
                         job=pr.get("job"), pid=pr.get("pid")))
    return rows


def tail(path, n=6000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "replace")
    except Exception:
        return ""


def jobs():
    out = []
    if not os.path.isdir(LOGS):
        return out
    for fn in sorted(os.listdir(LOGS)):
        if not fn.endswith(".log"):
            continue
        p = os.path.join(LOGS, fn)
        txt = tail(p)
        ms = list(STEP.finditer(txt))
        st = os.stat(p)
        rec = dict(job=fn[:-4], mtime=st.st_mtime,
                   age_s=round(time.time() - st.st_mtime, 1),
                   scale={"large": "gpu", "r2": "mid"}.get(
                       fn.split("_")[0], "local"))
        if ms:
            m = ms[-1]
            rec.update(arm=m["arm"], step=int(m["step"]), total=int(m["total"]),
                       tokens_m=float(m["tok"]), loss=float(m["loss"]),
                       grad_norm=float(m["gn"]), tok_s=int(m["tps"]),
                       pct=round(100 * int(m["step"]) / max(1, int(m["total"])), 1))
            # short loss history for a sparkline, thinned to keep the payload small
            hist = [(int(x["step"]), float(x["loss"])) for x in ms]
            rec["loss_hist"] = hist[-40:]
        # a finished job has written its json
        rec["done"] = os.path.exists(os.path.join(OUTPUT, f"{fn[:-4]}.json"))
        out.append(rec)
    return out


def artifacts():
    if not os.path.isdir(OUTPUT):
        return []
    return sorted(f for f in os.listdir(OUTPUT) if f.endswith(".json"))


def gates():
    p = "/work/gates.txt"
    if not os.path.exists(p):
        return None
    t = tail(p, 4000)
    return dict(pass_="ALL GATES PASS" in t,
                lines=[l for l in t.splitlines() if l.startswith("[")][-6:])


def _stage_of(js):
    """Report the stage actually running. Round 1 named them small/large, round 2 r1/r2;
    a hardcoded guess shows the wrong rung on the dashboard for the whole run."""
    live = [j for j in js if j.get("age_s", 1e9) < 180]
    return (sorted(live, key=lambda j: j["age_s"])[0]["job"].split("_")[0]
            if live else (js[-1]["job"].split("_")[0] if js else "idle"))


def stats():
    up = time.time() - BOOT
    return dict(
        shard=SHARD, ts=time.time(),
        uptime_s=round(up), minutes_to_selfterminate=round(SELF_TERMINATE_MIN - up / 60),
        gpus=gpus(), jobs=jobs(), artifacts=artifacts(), gates=gates(),
        stage=_stage_of(jobs()))


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] not in ("/stats", "/"):
            self.send_response(404); self.end_headers(); return
        try:
            body = json.dumps(stats()).encode()
            code = 200
        except Exception as e:
            body = json.dumps({"error": str(e), "shard": SHARD}).encode()
            code = 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass          # keep the box's stdout clean; the training log is what matters


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", PORT), H).serve_forever()
