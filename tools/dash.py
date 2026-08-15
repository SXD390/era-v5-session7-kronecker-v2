"""Unified localhost dashboard over the per-box stats agents.

    python tools/dash.py            # -> http://127.0.0.1:8088

Binds to 127.0.0.1 only. Discovers running instances from EC2 tags on a timer, so boxes
that self-terminate drop off the board and relaunched ones appear without a restart.
Polls every agent concurrently with a short timeout -- one wedged box must not stall the
page.

Read-only throughout: it reads EC2 tags and GETs /stats. Nothing here can change a
training run, which is the point of watching it this way rather than by SSH.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))
from kron import spec  # noqa: E402

PORT = int(os.environ.get("DASH_PORT", "8088"))
AGENT_PORT = 8777
# The box is wherever the hunt found capacity, which is not necessarily spec.AWS_REGION.
# Round 1 hardcoded us-east-1 and would silently discover nothing.
REGION = os.environ.get("DASH_REGION", spec.AWS_REGION)
TAG = "era-v5-s7-kron"
# Read from the hunt result, which records what was ACTUALLY paid, rather than a
# default left over from round 1's g5.xlarge. A stale rate here makes the spend KPI
# quietly wrong -- it understated a $2.872/hr g5.12xlarge spot box by 2.85x.
def _hourly():
    env = os.environ.get("HOURLY_PER_BOX")
    if env:
        return float(env)
    try:
        r = json.load(open(os.path.join(spec.OUTPUT, "hunt_result.json")))
        return float(r["option"]["price"])
    except Exception:
        return 1.006
HOURLY_PER_BOX = _hourly()
REFRESH = 5

_state = {"boxes": [], "instances": [], "ts": 0, "err": None}
_lock = threading.Lock()


def discover():
    try:
        out = subprocess.run(
            ["aws", "ec2", "describe-instances",
             "--filters", f"Name=tag:Name,Values={TAG}",
             "Name=instance-state-name,Values=running",
             "--profile", spec.AWS_PROFILE, "--region", REGION,
             "--query", "Reservations[].Instances[].[InstanceId,PublicIpAddress,LaunchTime]",
             "--output", "json"], capture_output=True, text=True, timeout=25)
        rows = json.loads(out.stdout or "[]")
        return [dict(id=r[0], ip=r[1], launched=r[2]) for r in rows if r[1]]
    except Exception as e:
        with _lock:
            _state["err"] = f"discover: {e}"
        return []


def poll_one(inst):
    try:
        with urllib.request.urlopen(
                f"http://{inst['ip']}:{AGENT_PORT}/stats", timeout=6) as r:
            d = json.load(r)
        d["instance"] = inst["id"]
        d["ip"] = inst["ip"]
        d["launched"] = inst["launched"]
        d["ok"] = True
        return d
    except Exception as e:
        return dict(instance=inst["id"], ip=inst["ip"], launched=inst["launched"],
                    ok=False, error=str(e), shard="?", gpus=[], jobs=[], artifacts=[])


def loop():
    last_disc = 0
    insts = []
    while True:
        if time.time() - last_disc > 45:
            insts = discover()
            last_disc = time.time()
        boxes = list(ThreadPoolExecutor(8).map(poll_one, insts)) if insts else []
        boxes.sort(key=lambda b: str(b.get("shard")))
        with _lock:
            _state.update(boxes=boxes, instances=insts, ts=time.time())
        time.sleep(REFRESH)


PAGE = r"""<!doctype html><meta charset="utf-8">
<title>S7 training — live</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0e0d0a;--pan:#17160f;--ink:#f2eee2;--dim:#8f887a;--line:#2b2920;
 --ok:#77c48f;--warn:#dfb35c;--bad:#e2807a;--acc:#e08a4c;
 --mono:ui-monospace,SFMono-Regular,Menlo,monospace}
@media(prefers-color-scheme:light){:root{--bg:#faf8f4;--pan:#fff;--ink:#17150f;
 --dim:#6d6658;--line:#e5e0d4;--ok:#2f7a4e;--warn:#8a6a1f;--bad:#a83a33;--acc:#b4531f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
 font:14px/1.5 var(--mono)}
.wrap{max-width:1180px;margin:0 auto;padding:22px 18px 60px}
header{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:18px}
h1{font-size:19px;margin:0;letter-spacing:.02em}
.dot{width:8px;height:8px;border-radius:99px;background:var(--ok);display:inline-block}
.muted{color:var(--dim)}
.top{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
 margin-bottom:18px}
.kpi{background:var(--pan);border:1px solid var(--line);border-radius:9px;padding:12px 13px}
.kpi .k{font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim)}
.kpi .v{font-size:22px;font-weight:600;margin-top:5px;letter-spacing:-.01em}
.boxes{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(270px,1fr))}
.box{background:var(--pan);border:1px solid var(--line);border-radius:10px;padding:14px}
.box.off{opacity:.5}
.bh{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.bh b{font-size:15px}
.meter{height:6px;background:var(--line);border-radius:99px;overflow:hidden;margin:5px 0 9px}
.meter i{display:block;height:100%;background:var(--acc)}
.row{display:flex;justify-content:space-between;font-size:12px;padding:2px 0}
.job{border-top:1px solid var(--line);margin-top:9px;padding-top:9px}
.job .n{font-size:12px;display:flex;justify-content:space-between}
.spark{display:block;margin-top:5px}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}
th,td{text-align:right;padding:5px 7px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-size:10px;text-transform:uppercase;letter-spacing:.08em}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.scroll{overflow-x:auto}
h2{font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);
 margin:26px 0 6px}
</style>
<div class="wrap">
<header><span class="dot" id="dot"></span><h1>Session 7 — Kronecker V2 training</h1>
<span class="muted" id="clock"></span></header>
<div class="top" id="kpis"></div>
<div class="boxes" id="boxes"></div>
<h2>All jobs</h2><div class="scroll"><table id="jobs"></table></div>
</div>
<script>
const $=id=>document.getElementById(id);
const f=(x,d=0)=>x==null?'—':Number(x).toFixed(d);
function spark(h,w=210,ht=26){
  if(!h||h.length<2)return '';
  const v=h.map(p=>p[1]),mn=Math.min(...v),mx=Math.max(...v),r=(mx-mn)||1;
  const pts=h.map((p,i)=>`${i/(h.length-1)*w},${ht-(p[1]-mn)/r*ht}`).join(' ');
  return `<svg class="spark" width="${w}" height="${ht}" viewBox="0 0 ${w} ${ht}">
   <polyline fill="none" stroke="var(--acc)" stroke-width="1.5" points="${pts}"/></svg>`;
}
async function tick(){
  let d; try{ d=await (await fetch('/api/all')).json(); }catch(e){ return; }
  const B=d.boxes||[];
  const live=B.filter(b=>b.ok);
  const gpu=live.flatMap(b=>b.gpus||[]);
  const tps=live.flatMap(b=>b.jobs||[]).filter(j=>j.age_s<90).reduce((a,j)=>a+(j.tok_s||0),0);
  const done=B.flatMap(b=>b.jobs||[]).filter(j=>j.done).length;
  const tot=B.flatMap(b=>b.jobs||[]).length;
  const el=d.elapsed_h||0;
  $('kpis').innerHTML=[
   ['boxes live',`${live.length}/${B.length}`],
   ['aggregate',`${(tps/1000).toFixed(1)}k tok/s`],
   ['gpu resident',`${f(gpu.reduce((a,g)=>a+(g.util_pct||0),0)/(gpu.length||1))}%`],
   ['hottest',`${f(Math.max(0,...gpu.map(g=>g.temp_c||0)))}°C`],
   ['vram reserved',`${(gpu.reduce((a,g)=>a+(g.mem_used_mb||0),0)/1024).toFixed(1)} / ${(gpu.reduce((a,g)=>a+(g.mem_total_mb||0),0)/1024).toFixed(0)} GB`],
   ['jobs done',`${done}/${tot}`],
   ['elapsed',`${f(el,2)} h`],
   ['spend',`$${f(el*d.hourly*B.length,2)}`],
  ].map(([k,v])=>`<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
  $('clock').textContent=new Date(d.ts*1000).toLocaleTimeString()+
    (d.err?'  ⚠ '+d.err:'');
  $('dot').style.background=live.length?'var(--ok)':'var(--bad)';

  $('boxes').innerHTML=B.map(b=>{
    if(!b.ok)return `<div class="box off"><div class="bh"><b>shard ${b.shard}</b>
      <span class="bad">unreachable</span></div>
      <div class="muted" style="font-size:11px">${b.ip}<br>${(b.error||'').slice(0,60)}</div></div>`;
    const g=(b.gpus||[])[0]||{};
    const act=(b.jobs||[]).filter(j=>j.age_s<90).sort((x,y)=>x.age_s-y.age_s)[0];
    const mem=g.mem_total_mb?100*g.mem_used_mb/g.mem_total_mb:0;
    const tt=b.minutes_to_selfterminate;
    return `<div class="box"><div class="bh"><b>shard ${b.shard}</b>
     <span class="${tt<20?'bad':tt<40?'warn':'muted'}">${tt}m left</span></div>
     ${(b.gpus||[]).map((x,i)=>{
       const mp = x.mem_total_mb ? 100*x.mem_used_mb/x.mem_total_mb : 0;
       const who = x.job ? x.job : (x.util_pct>5 ? '—' : 'idle');
       return `<div class="row"><span class="muted">gpu${i} <b>${who}</b></span>
       <span>${f(x.util_pct)}% · ${f(x.temp_c)}°C · ${f(x.power_w)}W</span></div>
     <div class="meter"><i style="width:${f(x.util_pct)}%"></i></div>
     <div class="row"><span class="muted" title="nvidia-smi memory.used is PyTorch's
       reserved pool, not live tensors">reserved</span>
       <span>${f(x.mem_used_mb/1024,1)} / ${f(x.mem_total_mb/1024,1)} GB
       (${f(mp)}%)</span></div>
     <div class="meter"><i style="width:${mp}%;background:var(--dim)"></i></div>`;}).join('')}
     ${act?`<div class="job"><div class="n"><b>${act.job}</b>
       <span>${f(act.pct,1)}%</span></div>
       <div class="row"><span class="muted">loss ${f(act.loss,4)}</span>
         <span>${(act.tok_s/1000).toFixed(1)}k tok/s</span></div>
       <div class="row"><span class="muted">step ${act.step}/${act.total}</span>
         <span class="muted">gn ${f(act.grad_norm,3)}</span></div>
       ${spark(act.loss_hist)}</div>`
      :`<div class="job muted">idle · ${(b.artifacts||[]).length} artifacts</div>`}
     </div>`;}).join('');

  const rows=B.flatMap(b=>(b.jobs||[]).map(j=>({...j,shard:b.shard})))
    .sort((a,b)=>a.job.localeCompare(b.job));
  $('jobs').innerHTML=`<thead><tr><th>job</th><th>shard</th><th>step</th><th>tokens</th>
   <th>loss</th><th>grad</th><th>tok/s</th><th>age</th><th>state</th></tr></thead><tbody>`+
   rows.map(j=>`<tr><td>${j.job}</td><td>${j.shard}</td>
    <td>${j.step??'—'}/${j.total??'—'}</td><td>${f(j.tokens_m,1)}M</td>
    <td>${f(j.loss,4)}</td><td>${f(j.grad_norm,3)}</td>
    <td>${j.tok_s?(j.tok_s/1000).toFixed(1)+'k':'—'}</td>
    <td>${f(j.age_s,0)}s</td>
    <td class="${j.done?'ok':j.age_s<90?'warn':'muted'}">
      ${j.done?'done':j.age_s<90?'running':'stale'}</td></tr>`).join('')+'</tbody>';
}
tick(); setInterval(tick, 3000);
</script>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/all":
            with _lock:
                s = dict(_state)
            launched = [b.get("launched") for b in s["boxes"] if b.get("launched")]
            el = 0.0
            if launched:
                import datetime
                t0 = min(datetime.datetime.fromisoformat(x.replace("Z", "+00:00"))
                         for x in launched)
                el = (datetime.datetime.now(datetime.timezone.utc) - t0
                      ).total_seconds() / 3600
            body = json.dumps(dict(s, elapsed_h=el, hourly=HOURLY_PER_BOX)).encode()
            ct = "application/json"
        elif p == "/":
            body, ct = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start()
    print(f"dashboard  ->  http://127.0.0.1:{PORT}")
    print(f"polling agents on :{AGENT_PORT}, discovering instances tagged {TAG}")
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()
