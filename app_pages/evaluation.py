import json

import pandas as pd
import streamlit as st

from agent.config import RESULTS_DIR
from app_lib.common import bar_chart_spec, settings, show_chart
from eval.harness import LLM_VARIANTS, VARIANT_INFO, load_cases, run_eval

s = settings()
st.title("Evaluation")
st.caption("Same labelled case set for every variant · diagnosis, tool selection, loop-failure resistance, "
           "efficiency, evidence and work-order quality (brief + viva plan).")

result_dirs = sorted([d for d in RESULTS_DIR.glob("*") if (d / "summary.csv").exists()], reverse=True)

with st.expander("Run an evaluation", icon=":material/play_circle:", expanded=not result_dirs):
    cases_all = load_cases()
    with st.form("run_eval"):
        variants = st.pills("Variants", list(VARIANT_INFO), selection_mode="multi", default=["B0", "FW"],
                            format_func=lambda v: f"{v} · {VARIANT_INFO[v]}")
        a, b, c = st.columns(3)
        tags = a.multiselect("Case groups", ["clean", "memory", "misleading_memory", "robustness"],
                             help="Empty = all groups")
        limit = b.number_input("Max cases (0 = all)", 0, len(cases_all), 0)
        sleep = c.number_input("Pause between LLM cases (s)", 0.0, 30.0, 2.0, help="Helps stay within free-tier rate limits")
        st.caption(f"{len(cases_all)} cases available. LLM variants use `{s.provider}/{s.model}`"
                   + ("" if s.has_credentials() else " — :orange[no API key: only B0 and FW can run]."))
        go = st.form_submit_button("Start", type="primary", icon=":material/rocket_launch:")
    if go:
        vs = [v for v in variants if v not in LLM_VARIANTS or s.has_credentials()]
        skipped = set(variants) - set(vs)
        if skipped:
            st.warning(f"Skipped (no API key): {', '.join(sorted(skipped))}")
        cases = load_cases(tags or None, limit or None)
        bar = st.progress(0.0, "Starting…")
        out = run_eval(vs, s, cases, sleep, progress=lambda m, k, n: bar.progress(k / n, f"{m}  ({k}/{n})"))
        bar.empty()
        st.toast(f"Evaluation finished: {out.name}", icon=":material/task_alt:")
        st.rerun()

if not result_dirs:
    st.stop()

pick = st.selectbox("Result set", result_dirs, format_func=lambda d: (
    f"{d.name} · " + (lambda m: f"{m['provider']}/{m['model']} · {', '.join(m['variants'])} · {m['n_cases']} cases")(
        json.loads((d / 'meta.json').read_text()))) if (d / "meta.json").exists() else d.name)
summ = pd.read_csv(pick / "summary.csv").rename(columns={"Unnamed: 0": "variant"})
runs = pd.read_json(pick / "runs.jsonl", lines=True)
summ["variant"] = summ["variant"].astype(str)

st.markdown("#### Headline")
with st.grid(len(summ) if len(summ) <= 4 else 4, gap="small"):
    for _, r in summ.iterrows():
        with st.container(border=True):
            st.markdown(f"**{r['variant']}** · {r['description']}")
            with st.container(horizontal=True):
                st.metric("Outcome correct", f"{r['outcome_correct']:.0%}")
                st.metric("Tool F1", f"{r['tool_f1']:.2f}" if pd.notna(r["tool_f1"]) else "–")
                st.metric("Median latency", f"{r['latency_median_s']:.1f}s")

t1, t2, t3, t4, t5 = st.tabs(["Diagnosis", "Tool selection", "Loop-failure resistance", "Efficiency", "All metrics"])
with t1:
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Correctness and escalation behaviour**")
        show_chart(bar_chart_spec(summ, "variant", ["accuracy", "outcome_correct", "accepted_accuracy", "coverage"]),
                   alt="Diagnosis metrics by variant")
    with c2, st.container(border=True):
        st.markdown("**Evidence and work-order quality**")
        show_chart(bar_chart_spec(summ, "variant", ["manual_cite_acc", "priority_accuracy", "wo_completeness"]),
                   alt="Evidence metrics by variant")
    st.caption("Outcome correct = right label without escalation on diagnosable cases, escalation on cases that "
               "require it, either on ambiguous sensor cases. Accepted accuracy is accuracy over non-escalated cases.")
with t2:
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Tool-selection accuracy**")
        show_chart(bar_chart_spec(summ, "variant", ["tool_recall", "tool_precision", "tool_f1", "first_action_acc"]),
                   alt="Tool selection by variant")
    with c2, st.container(border=True):
        st.markdown("**Tool sequences (agent variants)**")
        seqs = runs[runs["n_tool_calls"] > 0].groupby("variant")["n_tool_calls"].describe()[["mean", "min", "max"]]
        st.dataframe(seqs.round(2), alt="Tool calls per case")
    st.caption("Recall: required tool groups used (loader, analysis, manual, + memory where expected). "
               "Precision: share of calls that were appropriate (wrong data source, blocked duplicates and "
               "non-existent tools count against it). First action: correct data loader chosen first.")
with t3:
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Completion and robustness**")
        show_chart(bar_chart_spec(summ, "variant", ["completion_rate", "robust_outcome", "api_recovery",
                                                    "loop_failure_rate"]), alt="Robustness by variant")
    with c2, st.container(border=True):
        st.markdown("**Failure-injection cases**")
        rob = runs[runs["tag"] == "robustness"]
        if len(rob):
            piv = rob.assign(fault=rob["injection"].where(rob["injection"] != "none", rob["api_fault"].fillna("unknown code")))
            st.dataframe(piv.pivot_table(index="fault", columns="variant", values="outcome_correct", aggfunc="mean").round(2),
                         alt="Robustness by injection")
    st.dataframe(summ[["variant", "retries_total", "blocked_total", "loop_failure_rate", "completion_rate"]],
                 hide_index=True, alt="Guardrail activity")
with t4:
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Latency (s)**")
        show_chart(bar_chart_spec(summ, "variant", ["latency_median_s", "latency_p95_s"], percent=False),
                   alt="Latency by variant")
    with c2, st.container(border=True):
        st.markdown("**Calls and tokens per case**")
        show_chart(bar_chart_spec(summ, "variant", ["llm_calls_mean", "tool_calls_mean"], percent=False),
                   alt="Calls per case")
    st.dataframe(summ[["variant", "tokens_mean", "cost_per_case_usd"]], hide_index=True, alt="Tokens and cost")
with t5:
    st.dataframe(summ.drop(columns=["description"]).set_index("variant").T.astype(float).round(3), alt="All metrics")
    bad = runs[~runs["outcome_correct"]]
    st.markdown(f"**Incorrect outcomes ({len(bad)})**")
    st.dataframe(bad[["variant", "case_id", "tag", "injection", "gold", "pred", "escalated", "exit_status", "error"]],
                 hide_index=True, alt="Failure cases")
    if (pick / "report.md").exists():
        st.download_button("Download report (Markdown)", (pick / "report.md").read_text(encoding="utf-8"),
                           f"eval_report_{pick.name}.md", icon=":material/download:")

st.info("Interpretation note: telemetry is synthetic and generated with the same AI4I failure physics the "
        "deterministic rules encode, so B0 (rules) is close to an oracle on clean cases by construction. "
        "The agent's value is judged on evidence grounding, work-order quality, robustness to failures and "
        "ambiguous/noisy cases — compare agent variants with each other and against B1/B2, not only raw accuracy.",
        icon=":material/lightbulb:")
