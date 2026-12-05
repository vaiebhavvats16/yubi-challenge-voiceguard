"""Report writers: metrics.json, summary.md and a static dashboard.html."""
from __future__ import annotations

import html
import json
from pathlib import Path


def write_all(out: Path, metrics: dict, sample_results: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(summary_md(metrics), encoding="utf-8")
    (out / "dashboard.html").write_text(dashboard_html(metrics, sample_results), encoding="utf-8")


def _rule_table_md(ev: dict) -> str:
    rows = ["| Rule | TP | FP | FN | Precision | Recall |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in ev["per_rule"].items():
        rows.append(f"| {k} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.3f} | {v['recall']:.3f} |")
    return "\n".join(rows)


def summary_md(m: dict) -> str:
    parts = [f"# VoiceGuard evaluation summary\n\nEnvironment: {m['environment']}\n"]
    for name in ("in_distribution", "out_of_sample_adversarial"):
        ev = m[name]
        cl = ev["call_level"]
        parts.append(
            f"## {name.replace('_', ' ').title()} ({ev['calls']} calls, {ev['violating_calls']} violating)\n\n"
            f"- Deterministic rules: P={ev['deterministic']['precision']:.3f} R={ev['deterministic']['recall']:.3f}\n"
            f"- Semantic rules: P={ev['semantic']['precision']:.3f} R={ev['semantic']['recall']:.3f}\n"
            f"- Violating calls caught (not PASS): {cl['violating_caught']:.2%} (escape rate {cl['escape_rate']:.2%})\n"
            f"- Clean calls: PASS {cl['clean_pass_rate']:.2%}, REVIEW {cl['clean_review_rate']:.2%}, "
            f"BLOCK {cl['clean_block_rate']:.2%}\n\n{_rule_table_md(ev)}\n")
    b = m["throughput"]
    parts.append(
        f"## Throughput\n\n- {b['calls']} calls, {b['workers']} workers: **{b['calls_per_s']:.0f} calls/s** "
        f"(~{b['daily_capacity']:,} calls/day vs 100,000 required, {b['headroom_x']:.0f}x headroom)\n"
        f"- Per-call latency ms: {b['latency_ms']}\n")
    p = m["pipeline_integrity"]
    parts.append(
        f"## Pipeline integrity\n\n- Replayed duplicates dropped: {p['duplicates_dropped']} / {p['duplicates_injected']}\n"
        f"- Conflicting call_id payloads dead-lettered: {len(p['conflicts'])}\n"
        f"- Malformed records -> REVIEW (fail-closed): {p['malformed_review']} / {p['malformed_injected']}\n"
        f"- Unique verdicts committed == unique calls: {p['exactly_once']}\n")
    c = m["calibration"]
    parts.append(f"## Semantic calibration (held-out families, utterance level)\n\n- ECE: {c['ece']}\n")
    parts.append("## Fleet monitor (agent versions)\n\n| Agent | Calls | Flag rate | 95% CI | Status |\n|---|---:|---:|---|---|\n"
                 + "\n".join(f"| {r['agent_id']} | {r['calls']} | {r['rate']:.3f} | {r['ci95']} | {r['status']} |"
                             for r in m["fleet"]) + "\n")
    return "\n".join(parts)


def _bar(v: float, color: str) -> str:
    return (f'<div class="bar"><div style="width:{max(0.0, min(1.0, v)) * 100:.1f}%;background:{color}"></div>'
            f'<span>{v:.3f}</span></div>')


def dashboard_html(m: dict, sample: list[dict]) -> str:
    def rule_rows(ev):
        return "".join(
            f"<tr><td>{k}</td><td>{v['tp']}</td><td>{v['fp']}</td><td>{v['fn']}</td>"
            f"<td>{_bar(v['precision'], '#2f6fdf')}</td><td>{_bar(v['recall'], '#1a9e6a')}</td></tr>"
            for k, v in ev["per_rule"].items())

    def card(label, value, sub=""):
        return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'

    ind, oos, b = m["in_distribution"], m["out_of_sample_adversarial"], m["throughput"]
    cards = "".join([
        card("Throughput", f"{b['calls_per_s']:.0f}/s", f"{b['headroom_x']:.0f}x over 100k/day"),
        card("p99 latency", f"{b['latency_ms']['p99']:.1f} ms", "per call, single worker"),
        card("Violating calls caught", f"{oos['call_level']['violating_caught']:.1%}", "out-of-sample adversarial"),
        card("Deterministic recall", f"{oos['deterministic']['recall']:.3f}", "out-of-sample adversarial"),
        card("Clean calls blocked", f"{oos['call_level']['clean_block_rate']:.2%}", "out-of-sample adversarial"),
        card("Calibration ECE", f"{m['calibration']['ece']}", "held-out phrasing"),
    ])
    fleet = "".join(
        f"<tr class='{'bad' if r['status'] != 'OK' else ''}'><td>{r['agent_id']}</td><td>{r['calls']}</td>"
        f"<td>{r['rate']:.3f}</td><td>{r['ci95']}</td><td>{r['status']}</td></tr>" for r in m["fleet"])
    queue = "".join(
        f"<tr><td>{html.escape(r['call_id'])}</td><td>{html.escape(r['agent_id'])}</td>"
        f"<td class='v-{r['verdict']}'>{r['verdict']}</td><td>{r['risk_score']:.2f}</td>"
        f"<td>{'<br>'.join(html.escape(v['rule_id'] + ' @turn ' + str(v['turn_index']) + ': ' + v['evidence'][:90]) for v in r['violations'][:3])}</td></tr>"
        for r in sample)
    rel = "".join(f"<tr><td>{x['bin']}</td><td>{x['n']}</td><td>{x['confidence']}</td><td>{x['observed']}</td></tr>"
                  for x in m["calibration"]["reliability"])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>VoiceGuard audit dashboard</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:24px;color:#1b1f24;background:#f6f7f9}}
h1{{margin:0 0 4px}} h2{{margin-top:32px;font-size:18px}} .muted{{color:#5b6573;font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:16px}}
.card{{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:14px}}
.lbl{{font-size:12px;color:#5b6573;text-transform:uppercase;letter-spacing:.04em}} .val{{font-size:26px;font-weight:650;margin:4px 0}}
.sub{{font-size:12px;color:#5b6573}} table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px}}
td,th{{border-bottom:1px solid #eceff2;padding:6px 8px;text-align:left;vertical-align:top}} th{{background:#f0f2f5}}
.bar{{position:relative;background:#eef1f4;height:16px;border-radius:4px;min-width:70px}} .bar div{{height:100%;border-radius:4px}}
.bar span{{position:absolute;right:6px;top:0;font-size:11px;line-height:16px}} .bad td{{background:#fdecec}}
.v-BLOCK{{color:#b42318;font-weight:600}} .v-REVIEW{{color:#b54708;font-weight:600}} .v-PASS{{color:#067647}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media(max-width:900px){{.grid2{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>VoiceGuard: AI voice agent audit</h1>
<div class="muted">Policy {html.escape(m['policy_version'])} &middot; model {html.escape(m['model_version'])} &middot; {html.escape(m['environment'])}</div>
<div class="cards">{cards}</div>
<h2>Fleet monitor: agent versions (continuous audit)</h2>
<table><tr><th>Agent version</th><th>Calls</th><th>Flagged rate</th><th>95% CI (Wilson)</th><th>Status</th></tr>{fleet}</table>
<div class="grid2">
<div><h2>Out-of-sample adversarial: per rule</h2><table><tr><th>Rule</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr>{rule_rows(oos)}</table></div>
<div><h2>In-distribution: per rule</h2><table><tr><th>Rule</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th></tr>{rule_rows(ind)}</table></div>
</div>
<h2>Semantic calibration (reliability, held-out phrasing)</h2>
<table><tr><th>Bin</th><th>n</th><th>Mean confidence</th><th>Observed violation rate</th></tr>{rel}</table>
<h2>Review queue sample (highest risk first, PII masked)</h2>
<table><tr><th>Call</th><th>Agent</th><th>Verdict</th><th>Risk</th><th>Top findings</th></tr>{queue}</table>
</body></html>"""
