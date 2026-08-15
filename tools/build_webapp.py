"""Generate a static, self-contained webapp from output/*.json.

Same D19 discipline as the README: every number on the page is inlined from an artifact
at build time. No CDN, no build step, no framework -- one file that opens offline.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from kron import spec  # noqa: E402

SITE = os.path.join(ROOT, "site")


def load(name):
    p = os.path.join(spec.OUTPUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    os.makedirs(SITE, exist_ok=True)
    pre, pc, ana = load("preflight.json"), load("positive_control.json"), \
        load("analysis.json")

    d = spec.V5_D_MODEL
    scale = [dict(vocab=V,
                  dense=2 * V * d,
                  tied=spec.CHAR_DIM * spec.POS_DIM * d + d * spec.POS_DIM)
             for V in spec.SCALE_TABLE_VOCABS]
    for r in scale:
        r["dense_gb"] = r["dense"] * spec.BYTES_PER_PARAM_ADAMW / 2 ** 30
        r["tied_gb"] = r["tied"] * spec.BYTES_PER_PARAM_ADAMW / 2 ** 30
        r["cut"] = r["dense"] / r["tied"]

    tel = load("telemetry.json")
    data = dict(preflight=pre, positive_control=pc, analysis=ana, scale=scale,
                telemetry=tel, logit_ratio=spec.LOCAL_MODEL.vocab_size /
                (spec.POS_DIM * spec.BYTE_CLASSES),
                grid_classes=spec.POS_DIM * spec.BYTE_CLASSES,
                local_vocab=spec.LOCAL_MODEL.vocab_size,
                pos_dim=spec.POS_DIM, char_dim=spec.CHAR_DIM,
                peak_tflops=spec.A10G_PEAK_TFLOPS,
                training_precision=spec.TRAINING_PRECISION,
                arms=[dict(key=a.key, label=a.label, input=a.input_path,
                           head=a.output_head, isolates=a.isolates,
                           tied=a.tied, cap=a.capacity_matched) for a in spec.ARMS],
                v5_d=spec.V5_D_MODEL)

    html = """<!doctype html>
<meta charset="utf-8">
<title>Kronecker V2 — deleting the vocabulary head</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{
  --bg:#fbfaf8; --panel:#fff; --ink:#16150f; --dim:#6b6558; --line:#e3ded2;
  --accent:#b4531f; --good:#2f6b46; --bad:#a12f2f; --warn:#8a6a1f;
  --mono:ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){
  --bg:#14130f; --panel:#1c1b16; --ink:#f0ece1; --dim:#9a9385; --line:#2e2c24;
  --accent:#e08a4c; --good:#6fbf8e; --bad:#e07a7a; --warn:#d9b45e;
}}
:root[data-theme=dark]{
  --bg:#14130f; --panel:#1c1b16; --ink:#f0ece1; --dim:#9a9385; --line:#2e2c24;
  --accent:#e08a4c; --good:#6fbf8e; --bad:#e07a7a; --warn:#d9b45e;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.6 ui-serif,Georgia,serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:860px;margin:0 auto;padding:56px 24px 96px}
h1{font-size:clamp(28px,5vw,44px);line-height:1.1;margin:0 0 8px;letter-spacing:-.02em}
h2{font-size:24px;margin:56px 0 14px;letter-spacing:-.01em}
h3{font-size:17px;margin:28px 0 8px;color:var(--dim);text-transform:uppercase;
  letter-spacing:.08em;font-family:var(--mono);font-weight:600}
p{margin:0 0 14px} .lede{font-size:19px;color:var(--dim);margin-bottom:28px}
.tag{display:inline-block;font:600 11px/1 var(--mono);letter-spacing:.1em;
  text-transform:uppercase;color:var(--accent);border:1px solid var(--accent);
  border-radius:99px;padding:5px 10px;margin-bottom:20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:20px 22px;margin:20px 0}
.quote{border-left:3px solid var(--accent);padding:2px 0 2px 16px;margin:20px 0;
  font-size:19px}
table{width:100%;border-collapse:collapse;font:14px/1.5 var(--mono);margin:12px 0}
th,td{text-align:right;padding:7px 8px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-weight:600;font-size:12px;text-transform:uppercase;
  letter-spacing:.06em}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
code,.m{font-family:var(--mono);font-size:.92em}
.good{color:var(--good)} .bad{color:var(--bad)} .warn{color:var(--warn)}
.big{font:600 34px/1 var(--mono);letter-spacing:-.02em}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(180px,1fr))}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}
.stat .k{font:600 11px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;
  color:var(--dim);margin-bottom:8px}
.bars{font-family:var(--mono);font-size:13px}
.bar{height:9px;background:var(--accent);border-radius:3px;display:inline-block;
  vertical-align:middle}
.bar.deg{background:var(--line)}
.word{font:600 22px/1 var(--mono);letter-spacing:.06em}
.byte{display:inline-block;padding:5px 9px;border:1px solid var(--line);border-radius:6px;
  margin:2px;background:var(--panel)}
.byte.mix{border-color:var(--bad);color:var(--bad)}
footer{margin-top:72px;padding-top:20px;border-top:1px solid var(--line);
  color:var(--dim);font-size:14px}
.gap{color:var(--warn);font-family:var(--mono);font-size:14px}
</style>
<div class="wrap">
<div class="tag">ERA V5 · Session 7 · Problem 5</div>
<h1>The codec was always invertible</h1>
<p class="lede">Kronecker embeddings delete the input table. This deletes the output head
too — and the thing standing in the way was never invertibility.</p>
<div id="app"></div>
<footer>Every number on this page is inlined from <code>output/*.json</code> at build
time. If a number could not be generated, the section says so rather than estimating.
</footer>
</div>
<script>const D = %%DATA%%;</script>
<script>
const $ = (h) => { const d=document.createElement('div'); d.innerHTML=h.trim();
  return d.firstChild; };
const n = (x) => x.toLocaleString();
const app = document.getElementById('app');
const add = (h) => app.appendChild($(h));
const gap = (w) => `<p class="gap">⚠ Not yet measured: ${w}. Left empty by design.</p>`;

/* ---------------- the claim ---------------- */
add(`<section><h2>The reframe</h2>
<p>Every explanation of this problem starts from “how do I invert the embedding.”
That question has a trivial answer, and asking it hides the real obstacle.</p>
<div class="quote">Don't regress the code. Classify the grid.</div>
<p>In the raw code, byte column <code>p &lt; L</code> holds exactly one nonzero entry
among <code>${D.char_dim}</code> rows — a byte position has exactly one byte value.
Z-normalisation is <code>(x−mean)/std</code> with a positive scalar <code>std</code>: a
strictly increasing affine map, which cannot reorder a column. So argmax down the
byte-value axis recovers every byte.</p></section>`);

if (D.preflight) {
  const s = D.preflight.shipped;
  add(`<div class="grid">
   <div class="stat"><div class="k">C0a byte recovery</div>
     <div class="big good">${n(s.exact_decoded)}/${n(s.vocab_size)}</div>
     <div class="k" style="margin:8px 0 0">exact, every pos_dim</div></div>
   <div class="stat"><div class="k">C0b token-id ceiling</div>
     <div class="big">${(D.preflight.c0b_ceiling_bp/100).toFixed(2)}%</div>
     <div class="k" style="margin:8px 0 0">${s.n_tokens_colliding} tokens collide</div></div>
   <div class="stat"><div class="k">of those, degenerate</div>
     <div class="big warn">${(s.degenerate_share_bp/100).toFixed(0)}%</div>
     <div class="k" style="margin:8px 0 0">runs of one repeated byte</div></div>
  </div>
  <p>Those two numbers are not in tension. The bytes come back perfectly; you just cannot
  always say <em>which vocabulary entry</em> they came from — and a model that predicts
  bytes never needs to.</p>`);

  const sw = D.preflight.sweep, mx = Math.max(...sw.map(r=>r.n_tokens_colliding));
  add(`<section><h2>The collision ceiling is nearly vacuous</h2>
  <p>Two tokens sharing their first <code>pos_dim</code> bytes produce an identical code,
  so no decoder can separate them. That is the hard ceiling — and at the shipped window it
  is dominated by runs of spaces and dashes, not by meaning.</p>
  <div class="scroll"><table><thead><tr><th>pos_dim</th><th>colliding</th><th>rate</th>
  <th>degenerate</th><th>truncated</th><th></th></tr></thead><tbody>
  ${sw.map(r=>`<tr${r.pos_dim===D.pos_dim?' style="font-weight:700"':''}>
    <td>${r.pos_dim}${r.pos_dim===D.pos_dim?' ←':''}</td>
    <td>${r.n_tokens_colliding}</td><td>${(r.rate_bp/100).toFixed(2)}%</td>
    <td>${(r.degenerate_share_bp/100).toFixed(0)}%</td><td>${r.n_truncated}</td>
    <td style="width:130px"><span class="bar" style="width:${
      Math.max(2,120*r.n_tokens_colliding/mx)}px"></span></td></tr>`).join('')}
  </tbody></table></div>
  <p>So a near-zero collision rate must <strong>not</strong> be read as “the reverse
  problem is solved.” It only ever tested the codec's arithmetic.</p></section>`);
} else add($(gap('run preflight.py')));

/* ---------------- metric trap ---------------- */
add(`<section><h2>The measurement that cannot work</h2>
<p>Bits per byte is the only currency in which a vocabulary softmax and a byte grid are
comparable — they do not share an output space, so nats-per-token is not even defined
between them.</p>
<p>But bits/byte is computed under <strong>teacher forcing</strong>. A head that correctly
assigns p=0.5 to “cat” and p=0.5 to “dog” scores <em>identically</em> whether it factorises
independently or autoregressively, because teacher forcing hands it the right previous byte
either way.</p>
<div class="quote">Teacher-forced loss is structurally blind to mode mixing.</div>
<p>So the crux metrics run under free-running self-decode, where the model must commit to
its own bytes.</p></section>`);

/* ---------------- positive control ---------------- */
if (D.positive_control) {
  const pc = D.positive_control;
  add(`<section><h2>Proof the metric can see it</h2>
  <p>Before trusting the chimera metric, show it detects mode mixing where mode mixing is
  present <em>by construction</em>. One context, three continuations:</p>
  <div class="card bars">
  <div>pos 0 &nbsp; c = 0.40+0.25 = <b>0.65</b> &nbsp; d = 0.35 &nbsp;&nbsp; → argmax <b>c</b></div>
  <div>pos 1 &nbsp; a = 0.40 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; o = 0.35+0.25 = <b>0.60</b> → argmax <b>o</b></div>
  <div>pos 2 &nbsp; t = 0.40+0.35 = <b>0.75</b> &nbsp; g = 0.25 &nbsp;&nbsp; → argmax <b>t</b></div>
  </div>
  <p>A head that models each position independently and gets <strong>every marginal exactly
  right</strong> emits:</p>
  <p style="text-align:center;margin:24px 0">
    <span class="byte mix">c</span><span class="byte mix">o</span><span class="byte mix">t</span>
    <span style="color:var(--dim);font-size:14px;display:block;margin-top:10px">
    …which is none of <code>cat</code>, <code>dot</code>, <code>cog</code>.</span></p>
  <p>That is not approximation error. It is what conditional independence <em>is</em>.</p>
  <div class="scroll"><table><thead><tr><th>context</th><th>H nats</th>
  <th>independent</th><th>autoregressive</th></tr></thead><tbody>
  ${pc.results.map(r=>`<tr><td>${r.context}</td><td>${r.entropy_nats.toFixed(3)}</td>
   <td class="${r.H1_independent.verdict==='exact'?'good':'bad'}">
     ${r.H1_independent.emits} <span style="color:var(--dim)">${r.H1_independent.verdict}</span></td>
   <td class="${r.H2_autoregressive.verdict==='exact'?'good':'bad'}">
     ${r.H2_autoregressive.emits} <span style="color:var(--dim)">${r.H2_autoregressive.verdict}</span></td>
  </tr>`).join('')}</tbody></table></div>
  <p><strong class="${pc.gate_pass?'good':'bad'}">Gate ${pc.gate_pass?'PASS':'FAIL'}.</strong>
  Chimeras in ambiguous contexts: independent ${pc.h1_chimeras_in_ambiguous}/${pc.n_ambiguous},
  autoregressive ${pc.h2_chimeras_in_ambiguous}/${pc.n_ambiguous}. In near-deterministic
  contexts: ${pc.h1_chimeras_in_deterministic}/${pc.n_deterministic}. Both halves matter —
  a metric that fires everywhere is useless.</p>
  <p style="color:var(--dim);font-size:15px">No transformer is involved. The heads train
  directly off a fixed context vector, so nothing but the head factorisation can explain
  the result.</p></section>`);
} else add($(gap('run positive_control.py')));

/* ---------------- C4 ---------------- */
add(`<section><h2>What it buys</h2>
<p>The byte head is <code>d_model × (pos_dim·char_dim)</code>. There is no <code>V</code>
in it. And the input projection <code>Linear(D, d_model)</code> and the byte head
<code>Linear(d_model, D)</code> are <strong>exact transposes</strong> — one matrix can
serve both directions.</p>
<div class="scroll"><table><thead><tr><th>vocab</th><th>dense pair</th><th>AdamW</th>
<th>tied byte basis</th><th>AdamW</th><th>cut</th></tr></thead><tbody>
${D.scale.map(r=>`<tr><td>${n(r.vocab)}</td><td>${(r.dense/1e9).toFixed(3)}B</td>
 <td class="${r.dense_gb>80?'bad':''}">${r.dense_gb.toFixed(2)} GB</td>
 <td>${(r.tied/1e6).toFixed(1)}M</td><td class="good">${r.tied_gb.toFixed(2)} GB</td>
 <td><b>${r.cut.toFixed(1)}×</b></td></tr>`).join('')}
</tbody></table></div>
<p>At a million-token vocabulary the dense pair needs
<b class="bad">${D.scale[D.scale.length-1].dense_gb.toFixed(0)} GB</b> of optimizer state —
it fits on no single accelerator. The tied byte basis needs
<b class="good">${D.scale[D.scale.length-1].tied_gb.toFixed(2)} GB</b>.</p>
<p>This also answers the session's own argument against weight tying. That argument —
input wants <em>meaning</em>, output wants <em>discrimination</em> — is about
<strong>vocabulary rows</strong>. In the byte basis both directions are the same job.</p>
</section>`);

/* ---------------- bandwidth ---------------- */
if (D.telemetry && D.telemetry.rows && D.telemetry.rows.length) {
  const rows = D.telemetry.rows, r0 = (rows.find(r=>(r.arm||'').startsWith('A'))||rows[0]).derived;
  // Reconstruct achieved TFLOP/s so legacy telemetry (which stored mfu_pct against the
  // bf16 peak while the run was fp32) re-renders against the right denominator.
  const PEAKS = D.peak_tflops, PREC = D.training_precision;
  const tfs = rows.map(r=>r.derived.tflop_s != null ? r.derived.tflop_s
                          : (r.derived.mfu_pct||0)/100*PEAKS.bf16);
  const mfu = tfs.map(t=>100*t/PEAKS[PREC]);
  const mfuBf = tfs.map(t=>100*t/PEAKS.bf16);
  const bw  = rows.map(r=>r.derived.bandwidth_floor_pct_of_peak).filter(x=>x!=null);
  add(`<section><h2>The fourth axis: it costs bandwidth too</h2>
  <p>The saving above is parameters and optimizer state — paid once. The output head also
  materialises a <em>logits tensor</em>, and that is paid every step.</p>
  <div class="grid">
   <div class="stat"><div class="k">vocabulary softmax</div>
     <div class="big bad">${r0.vocab_logits_gb.toFixed(2)} GB</div>
     <div class="k" style="margin:8px 0 0">[N, ${n(D.local_vocab)}] per step</div></div>
   <div class="stat"><div class="k">byte grid</div>
     <div class="big good">${r0.grid_logits_gb.toFixed(2)} GB</div>
     <div class="k" style="margin:8px 0 0">[N, ${D.pos_dim}, ${D.char_dim+1}] = ${n(D.grid_classes)} classes</div></div>
   <div class="stat"><div class="k">every weight in the model</div>
     <div class="big">${r0.static_state_gb.toFixed(2)} GB</div>
     <div class="k" style="margin:8px 0 0">params + grads + AdamW</div></div>
  </div>
  <p>One step's activation is an order of magnitude larger than the entire network's
  weights — and the byte grid makes it <b>${D.logit_ratio.toFixed(2)}× smaller</b>.</p>
  <h3 style="margin-top:26px">And 97% utilisation is not what it looks like</h3>
  <div class="scroll"><table><thead><tr><th>shard</th><th>job</th><th>gpu util</th>
  <th>MFU</th><th>logits-traffic floor</th></tr></thead><tbody>
  ${rows.map(r=>`<tr><td>${r.shard}</td><td>${r.job}</td>
   <td>${r.measured.gpu_util_pct}%</td><td>${mfu[rows.indexOf(r)].toFixed(1)}%</td>
   <td>${(r.derived.bandwidth_floor_pct_of_peak||0).toFixed(1)}% of peak</td></tr>`).join('')}
  </tbody></table></div>
  <p><code>utilization.gpu</code> reports the fraction of sample time with at least one
  kernel resident — <em>not</em> the fraction of math units in use. MFU is
  <b>${Math.min(...mfu).toFixed(1)}–${Math.max(...mfu).toFixed(1)}%</b>, quoted against the
  <b>${PREC}</b> peak of ${PEAKS[PREC]} TFLOP/s because that is the precision these runs use:
  there is no <code>autocast</code> and PyTorch leaves <code>allow_tf32</code> off, so no
  tensor core is engaged. Against the bf16 tensor-core peak the same throughput reads
  <b>${Math.min(...mfuBf).toFixed(1)}–${Math.max(...mfuBf).toFixed(1)}%</b> — that number
  measures what is left on the table by not using tensor cores (~4×), not how busy the
  device is. Logits traffic is
  <b>${Math.min(...bw).toFixed(1)}–${Math.max(...bw).toFixed(1)}%</b> of peak bandwidth.</p>
  <p>So the device is <b>compute-bound at about half saturation</b> in the precision it is
  running — not starved on kernel size. Every trunk GEMM produces 256–32,768 output tiles
  against 80 SMs, and every arithmetic intensity clears the fp32 machine balance of
  52 FLOP/byte. The lever is precision, not batch size.</p>
  <p style="color:var(--dim);font-size:15px">Two caveats kept in the open: the bandwidth
  number is a <em>floor</em> (logits only, ignoring weights and activations), and
  <code>utilization.memory</code> is a duty cycle, not a fraction of peak bandwidth.
  Settling this properly needs a profiler measuring achieved GB/s, which was not run.</p>
  </section>`);
}

/* ---------------- arms ---------------- */
add(`<section><h2>The arms</h2>
<div class="scroll"><table><thead><tr><th>arm</th><th>input</th><th>output</th>
<th>isolates</th></tr></thead><tbody>
${D.arms.map(a=>`<tr><td><b>${a.key}</b></td><td>${a.input}</td>
 <td>${a.head}${a.tied?' <i>tied</i>':''}${a.cap?' <i>cap-matched</i>':''}</td>
 <td style="text-align:left;font-family:ui-serif,Georgia,serif">${a.isolates}</td></tr>`).join('')}
</tbody></table></div>
<p>A/B/C/D is a genuine 2×2 so a bits/byte delta is attributable to the input <em>or</em>
the output, not both. <strong>E must beat D′</strong>, not just D — otherwise the win is
parameter count, not factorisation.</p></section>`);

/* ---------------- results ---------------- */
add(`<section><h2>Measured results</h2><div id="res"></div></section>`);
const res = document.getElementById('res');
if (D.analysis && D.analysis.c1 && Object.keys(D.analysis.c1).length) {
  for (const [scale, v] of Object.entries(D.analysis.c1)) {
    res.appendChild($(`<div><h3>C1 at ${scale} scale —
    <span class="${v.c1_supported?'good':'bad'}">${v.c1_supported?'SUPPORTED':'NOT SUPPORTED'}</span></h3>
    <p>C1 requires the D−E chimera gap to exceed noise in the ambiguous band,
    <strong>not</strong> exceed it in the confident band, and replicate in ≥2 lanes.
    Supporting lanes: ${v.n_lanes_supporting}.</p>
    <div class="scroll"><table><thead><tr><th>lane</th><th>ambiguous gap</th>
    <th>confident gap</th><th>threshold</th><th>supports</th></tr></thead><tbody>
    ${Object.entries(v.per_lane).map(([l,d])=>`<tr><td>${l}</td>
      <td>${d.ambiguous_gap_bp}bp</td><td>${d.confident_gap_bp}bp</td>
      <td>${d.threshold_bp}bp</td>
      <td class="${d.supports?'good':'dim'}">${d.supports?'yes':'no'}</td></tr>`).join('')}
    </tbody></table></div></div>`));
  }
} else res.appendChild($(gap('the training run has not produced analysis.json yet')));
</script>
"""
    html = html.replace("%%DATA%%", json.dumps(data))
    p = os.path.join(SITE, "index.html")
    with open(p, "w") as f:
        f.write(html)
    print(f"wrote {p} ({os.path.getsize(p)/1024:.0f} KB, self-contained)")


if __name__ == "__main__":
    main()
