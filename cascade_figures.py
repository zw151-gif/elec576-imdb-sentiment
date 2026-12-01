"""Render the report chart and text from the measured CPU routing runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
(root/'paper/figures').mkdir(parents=True,exist_ok=True)
rows = json.loads((root/'results/cascade.json').read_text())
lstm, base = rows[:2]
gates = [r for r in rows if r['policy']=='uncertainty']
controls = [r for r in rows if r['policy']=='random']
mid = gates[1]
joint = json.loads((root/'results/analysis.json').read_text())['pairs']['lstm_base']
null = []
for gate in gates:
    # Under uniform routing only these three outcome categories can affect accuracy.
    counts = [joint['right_only'], joint['left_only'], joint['both_correct']+joint['both_wrong']]
    draws = np.random.default_rng(576).multivariate_hypergeometric(counts,gate['routed'],size=10000)
    acc = lstm['accuracy'] + (draws[:,0]-draws[:,1])/gate['total']
    low, high = np.percentile(acc, [2.5,97.5])
    null.append(dict(budget=gate['nominal_budget'], low=float(low), high=float(high),
                     expected=lstm['accuracy']+gate['routed']/gate['total']*(base['accuracy']-lstm['accuracy']),
                     trials=len(acc), at_least_gate=int(np.sum(acc>=gate['accuracy']))))
(root/'results/random_routing_null.json').write_text(json.dumps(null,indent=2))
fig, ax = plt.subplots(figsize=(4.5, 2.55))
for name, series, style in [('Confidence routing',gates,'o-'),('Random routing',controls,'s--')]:
    ax.plot([100*r['routed']/r['total'] for r in series],
            [100*r['accuracy'] for r in series],style,label=name)
ax.fill_between([100*r['routed']/r['total'] for r in gates], [100*r['low'] for r in null],
                [100*r['high'] for r in null],alpha=.15,color='#cc762e',label='Random 95% range')
for row, label, color in [(base,'Always BERT-base','#604473'),(lstm,'Always BiLSTM','#5b615f')]:
    ax.axhline(100*row['accuracy'],lw=1,color=color,ls=':')
    ax.text(49,100*row['accuracy']+.08,label,ha='right',fontsize=7,color=color)
ax.set(xlabel='Test reviews routed to BERT-base (%)',ylabel='Test accuracy (%)',ylim=(83.55,88.65))
ax.legend(fontsize=7,loc='upper left',frameon=False)
ax.grid(axis='y',alpha=.15)
fig.tight_layout()
fig.savefig(root/'paper/figures/cascade.pdf')
fig.savefig(root/'paper/figures/cascade.png',dpi=200)
parts=[r"""\section{Routing uncertain reviews to BERT}
We evaluated an exploratory policy after examining the original test results. Every request first runs the BiLSTM. If its positive probability lies sufficiently close to 0.5, BERT-base makes the final decision. We fixed nominal call budgets of 10, 25 and 50 percent and chose the corresponding margin quantiles on the 2,500 validation reviews. Test labels played no role in routing. Each control sends exactly the same number of randomly selected test reviews to BERT (seed 576).
\plotfig{cascade}{Confidence versus random routing at identical numbers of BERT calls. Shading covers the middle 95 percent of 10,000 random allocations at each budget. Dotted lines show standalone accuracy.}{f:cascade}
\begin{table}[t]\centering\caption{Routing on all 25,000 test reviews. Mean and p95 are end-to-end milliseconds on the same 1,000 sampled single requests in this run.}\label{t:cascade}
\begin{tabular}{lrrrr}\hline
Policy & BERT calls & Acc. (\%) & Mean & p95 \\\hline"""]
for r in rows:
    label={'base':'Always BERT','lstm':'Always LSTM','uncertainty':'Confidence','random':'Random'}[r['policy']]
    calls=r.get('routed',25000 if r['policy']=='base' else 0)
    parts.append(f"{label} & {calls:,} & {100*r['accuracy']:.2f} & {r['mean_ms']:.1f} & {r['p95_ms']:.1f} "+r"\\")
parts.append(r"\hline\end{tabular}\end{table}")
parts.append(f"At the nominal 25 percent budget, confidence routing corrected {mid['corrected']:,} BiLSTM mistakes and reversed {mid['lost']:,} correct decisions. The net accuracy gain over BiLSTM was {100*(mid['accuracy']-lstm['accuracy']):.2f} points (paired 95 percent bootstrap interval {100*mid['gain_ci'][0]:.2f} to {100*mid['gain_ci'][1]:.2f}). Mean latency fell {100*(1-mid['mean_ms']/base['mean_ms']):.1f} percent relative to always using BERT. Requests that escalate pay for both models. Both checkpoints must remain available, so call savings do not imply smaller memory requirements.")
half = json.loads((root/'results/half_vs_base.json').read_text())
parts.append(f"At the largest budget the cascade classified {half['additional_correct']} more reviews correctly than always-BERT. The paired accuracy difference was {half['delta_points']:.3f} points (95 percent interval {half['ci_points'][0]:.3f} to {half['ci_points'][1]:.3f}). The interval includes zero. At the middle budget, the p95 remained above always-BERT despite the reduction in mean latency. A tight tail-latency target therefore favors the standalone recurrent model.")
parts.append("Timing used four CPU threads, resident models and batch size one. The input order was identical across policies, with raw text in memory. Timing includes cleaning, tokenization, model execution and routing. Accuracy uses archived per-review predictions after numerical replay checks. Latency is a single-host observation, and the random control is one seeded allocation. These post-hoc results warrant validation on fresh reviews before deployment.")
(root/'paper/cascade.tex').write_text('\n\n'.join(parts))
fig, ax = plt.subplots(figsize=(5.4,2.4))
for r in [lstm,*gates,base]:
    lab = {'lstm':'BiLSTM','base':'BERT-base'}.get(r['policy'])
    if lab is None:
        lab = f"{100*r['nominal_budget']:.0f}% budget"
    ax.scatter(r['mean_ms'],100*r['accuracy'],s=32,c='#126562')
    ax.annotate(lab,(r['mean_ms'],100*r['accuracy']),xytext=(2,7),textcoords='offset points',
                ha='right' if r==base else 'left',fontsize=9)
ax.set(xlabel='Mean time per review (ms)',ylabel='Accuracy (%)',ylim=(83.4,89.1))
ax.grid(alpha=.18)
fig.tight_layout()
fig.savefig(root/'paper/figures/deployment.png',dpi=160)
audit = json.loads((root/'results/split_audit.json').read_text())
sens = json.loads((root/'results/duplicate_sensitivity.json').read_text())
with (root/'paper/cascade.tex').open('a') as f:
    f.write("\n\n"+r"\subsection{Sensitivity to repeated reviews}"+"\n")
    f.write(f"Normalized-text hashes identified {audit['shared_text_hashes']['fit_test']} distinct strings shared by fitting and test, and {audit['shared_text_hashes']['validation_test']} shared by validation and test. After excluding all strings seen in either training partition and keeping one test review per remaining string, {sens['n']:,} reviews remained. The BiLSTM, quarter-budget cascade and BERT-base achieved {100*sens['accuracy']['lstm']:.2f}, {100*sens['accuracy']['gate_0.25']:.2f} and {100*sens['accuracy']['base']:.2f} percent accuracy respectively. This check preserves the original thresholds. It detects exact normalized matches only.")
    f.write("\n\n"+r"\subsection{Independent review protocol}"+"\n")
    f.write("We prepared a stratified review set with 20 cases correct only for the BiLSTM, 20 correct only for BERT-base and 20 missed by both. Each review was assigned to two of four readers using anonymous IDs. Readers first judge the full review, record its sentiment, select a primary difficulty and quote the evidence. They then mark whether that evidence survives each input window. The packets omit model predictions and IMDb ratings. Human agreement and category frequencies await completed independent annotations.")
