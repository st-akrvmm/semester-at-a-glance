"""Semester at a Glance: AMS 1910, Group 2.
Run with: streamlit run app.py
Snapshot date is fixed at 2 November 2026 (the data has no scores after it)."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R, DK, GR, LG, PK = "#D61230", "#2C2C2C", "#8A8A8A", "#EDEDED", "#F4C7CE"
SNAP = pd.Timestamp("2026-11-02")
DATA = Path(__file__).parent / "data"
SC = ["a1_score", "q1_score", "a2_score", "midterm_score", "participation_score"]
SC_LAB = ["Assignment 1", "Quiz 1", "Assignment 2", "Midterm", "Participation"]
SC_CAT = ["Assignment", "Quiz", "Assignment", "Midterm", "Participation"]
SC_AID = ["A1", "Q1", "A2", "MID", "PART"]
SHORT = {"MATH1101": "Calculus I", "MATH1120": "Linear Algebra", "MATH1130": "Discrete Math",
         "MATH1140": "Prob. and Stats", "MATH1150": "Math Modeling"}
MIN_GROUP = 10

st.set_page_config(page_title="Semester at a Glance", page_icon="📊", layout="wide")
st.markdown(f"""<style>
[data-testid=stSidebar]{{background:{DK}}}
[data-testid=stSidebar] *{{color:#E6E6E6}}
.stApp{{background:#F6F6F6}}
.kpi{{background:#fff;border:1px solid #DDD;border-radius:10px;padding:12px 14px;height:100%}}
.kpi .l{{color:{GR};font-size:.78rem}} .kpi .v{{font-size:1.6rem;font-weight:700;color:{DK}}}
.kpi .n{{color:{GR};font-size:.75rem}} .red{{color:{R}!important}}
.tag{{border-radius:6px;padding:1px 8px;font-size:.75rem;font-weight:600;color:#fff}}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    d = pd.read_csv(DATA / "student_course_snapshot.csv")
    s = pd.read_csv(DATA / "assessment_schedule.csv", parse_dates=["due_date"])
    return d, s


d, sched = load()
courses = sorted(d.course_id.unique())
stats = d.groupby("course_id").current_standing_pct.agg(
    n="count", median="median", mean="mean", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75))
cls_avg = d.groupby("course_id")[SC].mean()


@st.cache_data
def fit_model():
    """Multiple linear regression: standing ~ admission + study hours + attendance + course.
    Split by STUDENT (60 test students, seed 1910) so a student's rows never sit in both sets."""
    X = d[["admission_score_pct", "weekly_study_hours", "attendance_pct"]].copy()
    for c in courses[1:]:
        X[c] = (d.course_id == c).astype(float)
    A = np.c_[np.ones(len(X)), X.values]
    y = d.current_standing_pct.values
    test = set(np.random.default_rng(1910).choice(d.student_id.unique(), 60, replace=False))
    m = d.student_id.isin(test).values
    b = np.linalg.lstsq(A[~m], y[~m], rcond=None)[0]
    pred = A @ b
    r2 = lambda mk: 1 - ((y[mk] - pred[mk]) ** 2).sum() / ((y[mk] - y[mk].mean()) ** 2).sum()
    rmse = np.sqrt(((y[m] - pred[m]) ** 2).mean())
    return pred, dict(coef=dict(zip(["const"] + list(X.columns), b)), r2_test=r2(m), r2_train=r2(~m), rmse=rmse)


pred_all, model = fit_model()
d["expected"] = pred_all


def kpi(col, label, value, note="", red=False):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v {"red" if red else ""}">{value}</div>'
                 f'<div class="n">{note}</div></div>', unsafe_allow_html=True)


def tag(text, color):
    return f'<span class="tag" style="background:{color}">{text}</span>'


def bar_chart(labels, vals, marks=None, mark_name="Class median", title=None, h=300, color=R):
    fig = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker_color=color,
                           text=[f"{v:.1f}" for v in vals], textposition="outside", name="Value"))
    if marks is not None:
        fig.add_trace(go.Scatter(y=labels, x=marks, mode="markers", name=mark_name,
                                 marker=dict(symbol="line-ns-open", size=22, color=DK, line=dict(width=3, color=DK))))
    fig.update_xaxes(range=[0, 108], title="Percent (0 to 100)")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=h, margin=dict(l=0, r=10, t=30, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      title=title, legend=dict(orientation="h", y=-0.25), showlegend=marks is not None)
    return fig


def student_rows(sid):
    return d[d.student_id == sid].set_index("course_id").loc[courses]


def overall(me):
    return (me.current_standing_pct * me.credits).sum() / me.credits.sum()


def flags(me):
    gap = stats["median"] - me.current_standing_pct
    below = gap > 0
    attn = (gap > 5) & (me.attendance_pct < 80)
    return below, attn, gap


def weekly_load():
    p = sched[sched.status == "pending"].copy()
    p["wk"] = p.due_date.dt.to_period("W-SUN").dt.start_time
    return p.groupby("wk").weight_pct.sum()


def window(days):
    end = SNAP + pd.Timedelta(days=days)
    return sched[(sched.status == "pending") & (sched.due_date >= SNAP) & (sched.due_date <= end)].sort_values("due_date")


def load_tag(days, pts):
    if days == 14 and pts >= 100: return tag("Heavy: 100+ pts", R)
    if days == 7 and pts >= 50: return tag("Heavy: 50+ pts", "#E69500")
    return ""


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## Semester at a Glance")
    role = st.selectbox("View as (demo control)", ["Student", "Instructor", "Faculty"])
    st.caption("Demo control only. A real deployment would tie the view to the logged-in user.")
    if role == "Student":
        sid = st.selectbox("Student", sorted(d.student_id.unique()), index=13)
        page = st.radio("Page", ["Overview", "My Courses", "Grades", "Schedule", "Compare"])
    elif role == "Instructor":
        page = "Instructor"
    else:
        page = "Faculty"
    st.markdown("---")
    st.caption(f"Snapshot date: {SNAP:%d %B %Y}")
    st.caption("Synthetic data, 300 students x 5 courses. Nothing here is an official grade.")

# ------------------------------------------------------------------ student pages
if role == "Student":
    me = student_rows(sid)
    below, attn, gap = flags(me)
    tot = overall(me)

    if page == "Overview":
        st.title("Overview")
        st.caption(f"Student {sid} | Snapshot: {SNAP:%d %B %Y} | Standing is based on graded work only")
        w7, w14 = window(7), window(14)
        c = st.columns(4)
        kpi(c[0], "Overall standing", f"{tot:.1f}%", "credit-weighted, graded work only")
        kpi(c[1], "Graded so far", f"{me.graded_weight_pct.mean():.0f}%", "of the syllabus weight")
        kpi(c[2], "Due in 7 days", f"{len(w7)} items", f"{w7.weight_pct.sum()} points across courses")
        kpi(c[3], "Needs attention", f"{int(attn.sum())} courses", f"{int(below.sum())} below class median", red=attn.sum() > 0)
        st.write("")
        cc = st.columns(5)
        for col, cid in zip(cc, courses):
            low = below[cid]
            kpi(col, f"{cid} | {SHORT[cid]}", f"{me.current_standing_pct[cid]:.1f}%",
                f"class median {stats['median'][cid]:.1f}", red=low)
        st.caption("Courses in red are below the class median. Open My Courses for the detail.")
        l, r = st.columns(2)
        with l:
            st.subheader("Standing per course (| = class median)")
            st.plotly_chart(bar_chart([f"{c[-4:]} {SHORT[c]}" for c in courses], list(me.current_standing_pct),
                                      list(stats["median"])), width="stretch")
        with r:
            st.subheader("Coming up (next 14 days)")
            pts = w14.weight_pct.sum()
            st.markdown(load_tag(14, pts) + f" **{len(w14)} items, {pts} points** in 14 days", unsafe_allow_html=True)
            st.dataframe(w14.assign(Due=w14.due_date.dt.strftime("%a %d %b"), Course=w14.course_id.str[-4:] + " " + w14.assessment_name,
                                    Weight=w14.weight_pct.astype(str) + "%")[["Due", "Course", "Weight"]],
                         hide_index=True, width="stretch")
        st.subheader("Needs attention")
        rows = []
        for cid in courses:
            if attn[cid]:
                rows.append(f"**{SHORT[cid]}**: {gap[cid]:.1f} points under the class median and attendance {me.attendance_pct[cid]:.0f}% (under 80%).")
            elif below[cid]:
                rows.append(f"{SHORT[cid]}: {gap[cid]:.1f} points under the class median, attendance {me.attendance_pct[cid]:.0f}%. Watch, not flagged.")
        st.markdown("\n\n".join(rows) if rows else "No course is below the class median.")
        st.caption("Rule: flagged = more than 5 points under the course median AND attendance under 80%. Low standing alone may only mean a hard course.")

    elif page == "My Courses":
        cid = st.radio("Course", courses, horizontal=True, format_func=lambda c: f"{c} {SHORT[c]}")
        row = me.loc[cid]
        st.title(f"My Courses: {SHORT[cid]}")
        gw = row.graded_weight_pct
        E = row.current_standing_pct * gw / 100
        left = 100 - gw
        c = st.columns(3)
        kpi(c[0], "Current standing", f"{row.current_standing_pct:.1f}%", f"class median {stats['median'][cid]:.1f}", red=below[cid])
        kpi(c[1], "Graded coverage", f"{gw:.0f}%", "5 of 9 assessments" if gw == 45 else "some scores blank (excused)")
        kpi(c[2], "Still to come", f"{left:.0f}%", "4 pending assessments")
        l, r = st.columns(2)
        with l:
            vals = [row[k] for k in SC]
            st.plotly_chart(bar_chart([f"{lab}" if pd.notna(v) else f"{lab} (not graded)" for lab, v in zip(SC_LAB, vals)],
                                      [0 if pd.isna(v) else v for v in vals], list(cls_avg.loc[cid]), "Class average",
                                      "Score by type of work (| = class average)"), width="stretch")
            gaps = [(lab, v - cls_avg.loc[cid][k]) for lab, v, k in zip(SC_LAB, vals, SC) if pd.notna(v)]
            worst = min(gaps, key=lambda g: g[1])
            st.caption(f"Biggest gap to the class average: {worst[0]} ({worst[1]:+.1f} points).")
        with r:
            ok = [(a, row[k]) for a, k in zip(["A1", "Q1", "A2", "Mid"], SC[:4]) if pd.notna(row[k])]
            if len(ok) >= 3:
                f = go.Figure(go.Scatter(x=[a for a, _ in ok], y=[v for _, v in ok], mode="lines+markers+text",
                                         text=[f"{v:.0f}" for _, v in ok], textposition="top center", line=dict(color=R)))
                f.update_yaxes(range=[0, 100], title="Score (%)"); f.update_xaxes(title="Assessment, in order")
                f.update_layout(height=300, title="Graded history (in order)", margin=dict(l=0, r=10, t=40, b=0), plot_bgcolor="white", paper_bgcolor="white")
                st.plotly_chart(f, width="stretch")
                slope = np.polyfit(range(len(ok)), [v for _, v in ok], 1)[0]
                st.caption(f"Trend: {'improving' if slope > 1 else 'declining' if slope < -1 else 'steady'} ({slope:+.1f} points per assessment).")
            else:
                st.info("Trend appears once 3 assessments are graded.")
        st.subheader("Score needed (calculator)")
        target = st.slider("Target final grade", 40, 100, 70)
        need = (target - E) / (left / 100)
        a, b = st.columns(2)
        with a:
            if need > 100:
                st.markdown(f"### <span class='red'>Not reachable</span>", unsafe_allow_html=True)
                st.caption(f"Would need {need:.0f}% on the remaining {left:.0f}%.")
            else:
                st.markdown(f"### <span class='red'>{max(need, 0):.0f}%</span> needed on the remaining {left:.0f}%", unsafe_allow_html=True)
            st.caption(f"({target} - {E:.1f}) / {left / 100:.2f}. Simulation, not a grade.")
        with b:
            st.markdown("**Projected final (what-if)**")
            hold = row.current_standing_pct
            scen = {"Hold pace": hold, "+5 points": min(hold + 5, 100), "-5 points": max(hold - 5, 0)}
            custom = st.slider("Custom average on the rest", 0, 100, int(round(hold)))
            scen["Custom"] = custom
            st.table(pd.DataFrame({"Assumed average on rest": [f"{v:.1f}%" for v in scen.values()],
                                   "Projected final": [f"{E + left / 100 * v:.1f}%" for v in scen.values()]}, index=list(scen)))
            st.caption("Projected final = points earned + weight left x assumed average. A simulation, not a prediction.")
        st.caption(f"Model estimate (labelled estimate, not a promise): a student with this admission score, study hours, attendance and course "
                   f"would be expected around **{row.expected:.1f}%** (R-squared {model['r2_test']:.2f} on unseen students, typical miss {model['rmse']:.1f} points).")

    elif page == "Grades":
        st.title("Grades")
        f1, f2, f3, f4 = st.columns(4)
        cs = f1.multiselect("Course", courses, default=courses, format_func=lambda c: f"{c[-4:]} {SHORT[c]}")
        cats = f2.multiselect("Category", sorted(set(SC_CAT)), default=sorted(set(SC_CAT)))
        due = sched[sched.course_id == courses[0]].set_index("assessment_id").due_date
        maxd = f3.date_input("Assessments due up to", value=pd.Timestamp("2026-10-31"), min_value=pd.Timestamp("2026-10-01"), max_value=pd.Timestamp("2026-12-31"))
        sortby = f4.selectbox("Sort by", ["Course"] + SC_LAB + ["Standing"])
        keep = [(k, lab) for k, lab, cat, aid in zip(SC, SC_LAB, SC_CAT, SC_AID)
                if cat in cats and (aid == "PART" or due[aid] <= pd.Timestamp(maxd))]
        t = me.loc[cs].reset_index()
        out = pd.DataFrame({"Course": t.course_id.str[-4:] + " " + t.course_id.map(SHORT)})
        for k, lab in keep:
            out[lab] = t[k].round(1)
        out["Graded %"] = t.graded_weight_pct.astype(int).astype(str) + "%"
        out["Standing"] = t.current_standing_pct.round(1)
        out = out.sort_values(sortby, ascending=sortby == "Course") if sortby in out else out
        avg = {"Course": "Class average", "Graded %": "", "Standing": round(d.current_standing_pct.mean(), 1)}
        avg.update({lab: round(d[k].mean(), 1) for k, lab in keep})
        out = pd.concat([out, pd.DataFrame([avg])], ignore_index=True)
        st.dataframe(out.fillna("not graded"), hide_index=True, width="stretch")
        st.caption("A blank score is shown as not graded, never as zero. Pending assessments are on the Schedule page.")

    elif page == "Schedule":
        st.title("Schedule")
        days = 7 if st.radio("Window", ["7 days", "14 days"], index=1, horizontal=True) == "7 days" else 14
        wk = weekly_load()
        colors = [R if v >= 75 else PK for v in wk.values]
        f = go.Figure(go.Bar(x=wk.index.strftime("%d %b"), y=wk.values, marker_color=colors, marker_line_color=R, marker_line_width=1,
                             text=wk.values, textposition="outside"))
        f.add_hline(y=75, line_dash="dash", line_color=DK, annotation_text="crunch line (75 pts)")
        f.update_layout(height=340, title="Weight due per week (points), five courses added together", yaxis_title="Points due", xaxis_title="Week starting (Monday)",
                        margin=dict(l=0, r=10, t=40, b=0), plot_bgcolor="white", paper_bgcolor="white")
        l, r = st.columns([3, 2])
        l.plotly_chart(f, width="stretch")
        w = window(days)
        with r:
            st.subheader(f"Next {days} days")
            st.markdown(load_tag(days, w.weight_pct.sum()) + f" **{len(w)} items, {w.weight_pct.sum()} points**", unsafe_allow_html=True)
            show = w.assign(Due=w.due_date.dt.strftime("%a %d %b"), Course=w.course_id.str[-4:] + " " + w.assessment_id,
                            Weight=w.weight_pct.astype(str) + "%")[["Due", "Course", "Weight"]]
            st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Weeks are Monday to Sunday. A Sunday deadline falls in the previous week, so five finals sit inside 20 to 24 December even though the weekly bar shows 30 and 120. "
                   "Tags: amber at 50+ points in 7 days, red at 100+ in 14 days.")

    elif page == "Compare":
        st.title("Compare with the class")
        st.caption("Median and middle 50% per course. Context for one student, not a ranking.")
        f = go.Figure()
        labs = [f"{c[-4:]} {SHORT[c]}" for c in courses]
        for lab, cid in zip(labs, courses):
            if stats.n[cid] < MIN_GROUP:
                continue
            f.add_trace(go.Bar(y=[lab], x=[stats.q3[cid] - stats.q1[cid]], base=stats.q1[cid], orientation="h", marker_color=PK, showlegend=False,
                               hovertemplate=f"Q1 {stats.q1[cid]:.1f} | Q3 {stats.q3[cid]:.1f}<extra></extra>"))
        ok = [c for c in courses if stats.n[c] >= MIN_GROUP]
        f.add_trace(go.Scatter(y=[f"{c[-4:]} {SHORT[c]}" for c in ok], x=[stats["median"][c] for c in ok], mode="markers", name="Class median",
                               marker=dict(symbol="line-ns-open", size=26, color=DK, line=dict(width=3, color=DK))))
        f.add_trace(go.Scatter(y=[f"{c[-4:]} {SHORT[c]}" for c in ok], x=[me.current_standing_pct[c] for c in ok], mode="markers", name="Student",
                               marker=dict(size=13, color=R, line=dict(width=1.5, color="white"))))
        f.update_xaxes(range=[0, 100], title="Standing (%)"); f.update_yaxes(autorange="reversed")
        f.update_layout(height=420, plot_bgcolor="white", paper_bgcolor="white", barmode="overlay", margin=dict(l=0, r=10, t=10, b=0), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(f, width="stretch")
        st.caption(f"Red dot = student. Black line = class median. Pink band = middle 50% (Q1 to Q3). n = {int(stats.n.min())} per course. "
                   f"Hidden for any group under {MIN_GROUP} students.")

# ------------------------------------------------------------------ instructor
elif page == "Instructor":
    st.title("Instructor view")
    cid = st.selectbox("Course", courses, format_func=lambda c: f"{c} {SHORT[c]}")
    secs = sorted(d[d.course_id == cid].section.unique())
    sec = st.selectbox("Section", secs)
    g = d[(d.course_id == cid) & (d.section == sec)]
    st.caption("View-only | section totals only | no names, no individual grades")
    if len(g) < MIN_GROUP:
        st.warning(f"Hidden: fewer than {MIN_GROUP} students in this section.")
    else:
        c = st.columns(4)
        kpi(c[0], "Students", len(g), "in this section")
        kpi(c[1], "Section mean", f"{g.current_standing_pct.mean():.1f}%", f"course mean {stats['mean'][cid]:.1f}")
        kpi(c[2], "Median", f"{g.current_standing_pct.median():.1f}%", f"min {g.current_standing_pct.min():.1f} | max {g.current_standing_pct.max():.1f}")
        kpi(c[3], "Under 50%", f"{(g.current_standing_pct < 50).mean() * 100:.0f}%", f"SD {g.current_standing_pct.std():.1f} | attendance {g.attendance_pct.mean():.0f}%")
        l, r = st.columns(2)
        l.plotly_chart(bar_chart(SC_LAB, list(g[SC].mean()), list(cls_avg.loc[cid]), "Course average", "Average score per assessment (| = course average)"), width="stretch")
        h = go.Figure(go.Histogram(x=g.current_standing_pct, xbins=dict(start=0, end=100, size=10), marker_color=R))
        h.update_layout(height=300, title="Standing distribution (section)", xaxis_title="Standing (%)", yaxis_title="Students",
                        margin=dict(l=0, r=10, t=40, b=0), plot_bgcolor="white", paper_bgcolor="white")
        r.plotly_chart(h, width="stretch")

# ------------------------------------------------------------------ faculty
else:
    st.title("Faculty view: program totals")
    st.caption("View-only | aggregate statistics | no individual student records")
    pg = d.groupby("program").agg(students=("student_id", "nunique"), mean=("current_standing_pct", "mean"), att=("attendance_pct", "mean"))
    pg = pg[pg.students >= MIN_GROUP]
    c = st.columns(4)
    kpi(c[0], "Students", d.student_id.nunique(), f"{len(pg)} programs")
    kpi(c[1], "Mean standing", f"{d.current_standing_pct.mean():.1f}%", "all 1,500 enrollments")
    kpi(c[2], "Under 50%", f"{(d.current_standing_pct < 50).mean() * 100:.1f}%", "of enrollments")
    kpi(c[3], "Average attendance", f"{d.attendance_pct.mean():.1f}%", "across all courses")
    l, r = st.columns(2)
    l.plotly_chart(bar_chart(list(pg.index), list(pg["mean"]), title="Mean standing by program"), width="stretch")
    r.plotly_chart(bar_chart([f"{c[-4:]} {SHORT[c]}" for c in courses], list(stats["mean"]), title="Mean standing by course"), width="stretch")
    st.dataframe(pg.round(1).rename(columns={"students": "Students", "mean": "Mean standing", "att": "Mean attendance"}), width="stretch")
    st.caption("Program groups under 10 students would be hidden. Statistics (39 students) is the smallest here.")
