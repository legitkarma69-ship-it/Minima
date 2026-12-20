"""Offline experiment charts and a short plain-text result for the Win32 client."""
import html
import statistics


def bars(title, values, signed=False):
    if not values:
        return ""
    limit=max(abs(v) for _,v in values) or 1
    rows=[]
    for label,v in values:
        width=abs(v)/limit*(50 if signed else 100)
        start=(50-width if v<0 else 50) if signed else 0
        color="#db945b" if signed and v>0 else "#349b92"
        rows.append(f'<div class="row"><span>{html.escape(str(label))}</span>'
                    f'<div class="rail"><i style="left:{start}%;width:{width}%;background:{color}"></i></div>'
                    f'<b>{v:.6g}</b></div>')
    return '<section><h2>'+html.escape(title)+'</h2>'+''.join(rows)+'</section>'


def write(folder, screen, verified=None):
    result=verified or screen
    evidence=result.get("confirmation",{})
    pairs=result.get("confirmation_pairs",[])
    kind=screen.get("experiment",screen.get("mode"))
    units="BPB" if "rows" in screen else "nats per target"
    title={"rate-search":"Fine-tuning rates","curriculum":"Curriculum order","confirm":"Six-hour benchmark",
           "verify":"Pretraining verification"}.get(kind,"Pretraining screen")
    status="Screen only | No paired decision"
    body=[]
    if pairs:
        status=(f'{evidence["preferred"].capitalize()} | {evidence["wins"]}/{len(pairs)} candidate wins'
                f' | p={evidence["two_sided_sign_p"]:.4g} | mean {evidence["mean_delta"]:+.5g} {units}')
        body.append(f'<p>Candidate <b>{html.escape(str(result["candidate"]))}</b> compared with control '
                    f'<b>{html.escape(str(result["control"]))}</b>. Negative differences favor the candidate.</p>')
        body.append(bars("Candidate minus control · "+units,[(r["seed"],r["candidate_loss"]-r["control_loss"]) for r in pairs],True))
        body.append('<p>Two-sided sign test excluding ties. A preference requires p ≤ 0.05, a mean difference above 0.001 in magnitude and agreement on direction. Fewer than six non-tied pairs cannot pass. The result applies to this dataset.</p>')
    elif evidence.get("preferred")=="same setting":
        status="Screen selected the control | No extra trials"
    if kind=="rate-search":
        body.append(bars("Screen · mean validation loss by rate",[(r["rate"],r["mean_loss"]) for r in screen["results"]]))
    if kind=="curriculum":
        body.append(bars("Initial validation loss by update order",[(r["order"],r["validation_after"]) for r in screen["results"]]))
    if "rows" in screen:
        if kind!="confirm":
            body.append(bars("Mean bits per byte · lower is better",list(screen["mean_bpb"].items())))
        rows=result["rows"]
        rates=[(f'{r["arm"]} / {r["seed"]}',r["targets_per_second"]) for r in rows]
        body.append(bars("Targets per second · configuration / seed",rates))
        if kind=="confirm":
            trend=rows[0]["sustained"]
            status=f'Completed | {rates[0][1]:.0f} targets/s'
            if "change_percent" in trend:
                status+=f' | {trend["change_percent"]:+.1f}% late vs early'
                if trend["slowdown_warning"]:
                    status+=" | Slowdown"
            else:
                status+=" | Too few intervals for trend"
            body.append(bars("Throughput by interval · ending step",trend["interval_rates"]))
        body.append(bars("Mean phase duration · seconds",[(k,statistics.mean(r["phase_seconds"][k] for r in rows))
                         for k in rows[0]["phase_seconds"]]))
    else:
        body.append(bars("Targets per second · paired trials including startup",
            [(f'{r["seed"]} / {arm}',r["targets"]/r[arm+"_seconds"]) for r in pairs for arm in ("control","candidate")
             if r[arm+"_seconds"]>0]))
    page="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ProjectMinima trials</title><style>
body{max-width:920px;margin:4vh auto;padding:0 4%;background:#101b29;color:#e7eef8;font:16px/1.5 system-ui}
h1{margin:0}h2{font-size:18px}header{color:#95e4d9;font-weight:600;padding:12px 0}
section{background:#192939;padding:1em 1.3em;border-radius:12px;margin:20px 0}
.row{display:grid;grid-template-columns:minmax(85px,24%) 1fr 100px;gap:12px;align-items:center;font-variant-numeric:tabular-nums;margin:7px 0}
.rail{background:#293c50;position:relative;height:14px}i{position:absolute;height:100%}b{text-align:right}
span{overflow-wrap:anywhere}p{color:#bfcede}</style>"""
    (folder/"charts.html").write_text(page+f'<h1>{title}</h1><header>{html.escape(status)}</header>'+''.join(body),encoding="utf8")
    (folder/"decision.txt").write_text(status,encoding="ascii")
    print(status,flush=True)
