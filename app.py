"""
Gen AI Job Market Dashboard — 2023 vs 2024
Run: streamlit run app.py   (after running all 5 notebooks first)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json
import os

st.set_page_config(
    page_title="Gen AI Job Market 2023–2024",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── load data & model ──────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = "data/processed/combined_salaries.csv"
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

@st.cache_resource
def load_model():
    paths = ["models/salary_predictor.pkl", "models/label_encoders.pkl", "models/model_metadata.json"]
    if not all(os.path.exists(p) for p in paths):
        return None, None, None
    model    = joblib.load(paths[0])
    encoders = joblib.load(paths[1])
    with open(paths[2]) as f:
        meta = json.load(f)
    return model, encoders, meta

df                  = load_data()
model, encoders, meta = load_model()

# ── sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🤖 GenAI Job Market")
st.sidebar.caption("2023–2024 Analysis")
st.sidebar.divider()

page = st.sidebar.radio("", ["📊 Market Overview", "💰 Salary Explorer", "🔮 Salary Predictor"])

if df is not None:
    st.sidebar.divider()
    st.sidebar.metric("Records analyzed", f"{len(df):,}")
    st.sidebar.metric("Avg salary",        f"${df['salary_in_usd'].mean():,.0f}")
    st.sidebar.metric("Roles tracked",     df["role_category"].nunique())

if meta:
    st.sidebar.divider()
    st.sidebar.metric("Model R²",  f"{meta['test_r2']:.3f}")
    st.sidebar.metric("Avg error", f"±${meta['test_mae']:,.0f}")

if df is None:
    st.error("No data found — run the notebooks first (01 → 05).")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — MARKET OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Market Overview":
    st.title("Gen AI Job Market — 2023 vs 2024")
    st.caption("Post-ChatGPT salary trends, role emergence, and skills reshaping the AI/ML job market.")

    # kpis
    c1, c2, c3, c4 = st.columns(4)
    years = sorted(df["work_year"].unique())
    c1.metric("Total records",   f"{len(df):,}")
    c2.metric("Median salary",   f"${df['salary_in_usd'].median():,.0f}")
    c3.metric("Most common role", df["role_category"].value_counts().index[0])
    c4.metric("Remote share",    f"{(df['work_models']=='Remote').mean()*100:.1f}%")

    st.divider()

    # role distribution + yoy count
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Role Distribution")
        rc = df["role_category"].value_counts().reset_index()
        rc.columns = ["role", "count"]
        fig = px.bar(rc, x="count", y="role", orientation="h",
                     color="count", color_continuous_scale="Blues",
                     labels={"count": "Records", "role": ""}, height=370)
        fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("2023 vs 2024 — Role Count Change")
        yoy = df.groupby(["work_year", "role_category"]).size().reset_index(name="count")
        color_map = {years[0]: "#90CAF9", years[-1]: "#EF5350"} if len(years) >= 2 else {}
        fig = px.bar(yoy, x="count", y="role_category", color="work_year",
                     barmode="group", orientation="h",
                     color_discrete_map=color_map,
                     labels={"count": "Records", "role_category": "", "work_year": "Year"},
                     height=370)
        fig.update_layout(margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # salary by role + work model split
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Median Salary by Role")
        sal = df.groupby("role_category")["salary_in_usd"].median().sort_values().reset_index()
        sal.columns = ["role", "salary"]
        fig = px.bar(sal, x="salary", y="role", orientation="h",
                     color="salary", color_continuous_scale="RdYlGn",
                     labels={"salary": "Median Salary (USD)", "role": ""}, height=370)
        fig.update_xaxes(tickprefix="$", tickformat=",.0f")
        fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Remote / Hybrid / Onsite Split")
        wm = df["work_models"].value_counts().reset_index()
        wm.columns = ["model", "count"]
        fig = px.pie(wm, values="count", names="model",
                     color_discrete_sequence=px.colors.qualitative.Set2,
                     hole=0.4, height=370)
        fig.update_layout(margin=dict(l=0, r=0, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # experience salary + top countries
    col5, col6 = st.columns(2)
    exp_order = ["Entry-level", "Mid-level", "Senior-level", "Executive-level"]

    with col5:
        st.subheader("Salary by Experience Level")
        exp_sal = (df[df["experience_level"].isin(exp_order)]
                   .groupby("experience_level")["salary_in_usd"]
                   .median().reindex(exp_order).dropna().reset_index())
        exp_sal.columns = ["level", "salary"]
        fig = px.bar(exp_sal, x="level", y="salary", color="salary",
                     color_continuous_scale="Blues",
                     labels={"salary": "Median Salary (USD)", "level": ""}, height=340)
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col6:
        st.subheader("Top Paying Countries")
        c_sal = (df.groupby("company_location")["salary_in_usd"]
                 .agg(["median", "count"]).reset_index())
        c_sal.columns = ["country", "salary", "count"]
        c_sal = c_sal[c_sal["count"] >= 10].sort_values("salary", ascending=False).head(10)
        fig = px.bar(c_sal, x="country", y="salary", color="salary",
                     color_continuous_scale="Greens",
                     labels={"salary": "Median Salary (USD)", "country": ""}, height=340)
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # key insights
    st.divider()
    top_role   = df.groupby("role_category")["salary_in_usd"].median().idxmax()
    top_sal    = df.groupby("role_category")["salary_in_usd"].median().max()
    r_med = df[df["work_models"] == "Remote"]["salary_in_usd"].median() if "Remote" in df["work_models"].values else None
    o_med = df[df["work_models"] == "Onsite"]["salary_in_usd"].median() if "Onsite" in df["work_models"].values else None

    i1, i2, i3 = st.columns(3)
    i1.info(f"**Top paying role**\n\n{top_role} — **${top_sal:,.0f}** median")
    if r_med and o_med:
        i2.success(f"**Remote premium**\n\nRemote pays **${r_med - o_med:,.0f}** more than onsite")
    if "Entry-level" in df["experience_level"].values and "Senior-level" in df["experience_level"].values:
        entry  = df[df["experience_level"] == "Entry-level"]["salary_in_usd"].median()
        senior = df[df["experience_level"] == "Senior-level"]["salary_in_usd"].median()
        i3.warning(f"**Experience multiplier**\n\nSenior earns **{senior/entry:.1f}x** more than entry-level")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — SALARY EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💰 Salary Explorer":
    st.title("Salary Explorer")
    st.caption("Filter the dataset interactively to explore salary ranges.")

    c1, c2, c3, c4 = st.columns(4)
    role_sel = c1.selectbox("Role",         ["All"] + sorted(df["role_category"].dropna().unique().tolist()))
    exp_sel  = c2.selectbox("Experience",   ["All"] + ["Entry-level", "Mid-level", "Senior-level", "Executive-level"])
    size_sel = c3.selectbox("Company size", ["All"] + sorted(df["company_size"].dropna().unique().tolist()))
    wm_sel   = c4.selectbox("Work model",   ["All"] + sorted(df["work_models"].dropna().unique().tolist()))

    filtered = df.copy()
    if role_sel != "All": filtered = filtered[filtered["role_category"]  == role_sel]
    if exp_sel  != "All": filtered = filtered[filtered["experience_level"] == exp_sel]
    if size_sel != "All": filtered = filtered[filtered["company_size"]   == size_sel]
    if wm_sel   != "All": filtered = filtered[filtered["work_models"]    == wm_sel]

    st.divider()

    if len(filtered) == 0:
        st.warning("No records match — try widening the filters.")
        st.stop()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Matching records", f"{len(filtered):,}")
    m2.metric("Median salary",    f"${filtered['salary_in_usd'].median():,.0f}")
    m3.metric("Mean salary",      f"${filtered['salary_in_usd'].mean():,.0f}")
    m4.metric("Min",              f"${filtered['salary_in_usd'].min():,.0f}")
    m5.metric("Max",              f"${filtered['salary_in_usd'].max():,.0f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Salary Distribution")
        fig = px.histogram(filtered, x="salary_in_usd", nbins=40,
                           color_discrete_sequence=["#2196F3"],
                           labels={"salary_in_usd": "Salary (USD)"}, height=360)
        fig.add_vline(x=filtered["salary_in_usd"].median(), line_dash="dash",
                      line_color="red", annotation_text="Median")
        fig.update_xaxes(tickprefix="$", tickformat=",.0f")
        fig.update_layout(margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("By Experience Level")
        exp_order = ["Entry-level", "Mid-level", "Senior-level", "Executive-level"]
        df_e = filtered[filtered["experience_level"].isin(exp_order)]
        if len(df_e) > 5:
            fig = px.box(df_e, x="experience_level", y="salary_in_usd",
                         category_orders={"experience_level": exp_order},
                         color="experience_level",
                         color_discrete_sequence=px.colors.sequential.Blues[2:],
                         labels={"salary_in_usd": "Salary (USD)", "experience_level": ""}, height=360)
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=5, b=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data for experience breakdown with current filters.")

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("By Work Model")
        wm_order = ["Remote", "Hybrid", "Onsite"]
        df_w = filtered[filtered["work_models"].isin(wm_order)]
        if len(df_w) > 5:
            wm_sal = df_w.groupby("work_models")["salary_in_usd"].median().reindex(wm_order).dropna().reset_index()
            wm_sal.columns = ["model", "salary"]
            fig = px.bar(wm_sal, x="model", y="salary", color="model",
                         color_discrete_map={"Remote": "#4CAF50", "Hybrid": "#FF9800", "Onsite": "#2196F3"},
                         labels={"salary": "Median Salary (USD)", "model": ""}, height=330)
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            fig.update_layout(showlegend=False, margin=dict(l=0, r=10, t=5, b=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data for work model breakdown.")

    with col4:
        st.subheader("Year-over-Year")
        yoy = filtered.groupby("work_year")["salary_in_usd"].median().reset_index()
        yoy.columns = ["year", "median"]
        fig = px.line(yoy, x="year", y="median", markers=True,
                      labels={"median": "Median Salary (USD)", "year": "Year"}, height=330)
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig.update_layout(margin=dict(l=0, r=10, t=5, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Raw data (top 100 by salary)"):
        cols_show = ["work_year", "job_title", "role_category", "experience_level",
                     "company_size", "work_models", "company_location", "salary_in_usd"]
        st.dataframe(filtered[cols_show].sort_values("salary_in_usd", ascending=False).head(100),
                     use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — SALARY PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Salary Predictor":
    st.title("Salary Predictor")
    st.caption("Enter your profile — the Random Forest model estimates what you should earn.")

    if model is None:
        st.error("Model not found — run notebook 05 first.")
        st.stop()

    st.info(f"Random Forest · R² = **{meta['test_r2']:.3f}** · avg error ±**${meta['test_mae']:,.0f}**")
    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        role_opts = meta["label_maps"]["role_category"]
        sel_role  = st.selectbox("Role", role_opts,
                                  index=role_opts.index("ML Engineer") if "ML Engineer" in role_opts else 0)

        exp_opts  = [e for e in ["Entry-level", "Mid-level", "Senior-level", "Executive-level"]
                     if e in meta["label_maps"]["experience_level"]]
        sel_exp   = st.selectbox("Experience level", exp_opts, index=min(1, len(exp_opts)-1))

    with c2:
        size_opts = [s for s in ["Small", "Medium", "Large"] if s in meta["label_maps"]["company_size"]]
        sel_size  = st.selectbox("Company size", size_opts, index=min(1, len(size_opts)-1))

        wm_opts   = [w for w in ["Remote", "Hybrid", "Onsite"] if w in meta["label_maps"]["work_models"]]
        sel_wm    = st.selectbox("Work model", wm_opts)

    is_us = st.checkbox("US-based company", value=True,
                         help="US companies typically pay 2–3x more than non-US for the same role")

    st.divider()

    if st.button("Predict my salary", type="primary", use_container_width=True):
        try:
            row = {f + "_enc": encoders[f].transform([v])[0]
                   for f, v in zip(meta["categorical_features"],
                                   [sel_role, sel_exp, sel_size, sel_wm])}
            row["is_us"] = int(is_us)
            pred = model.predict(pd.DataFrame([row])[meta["feature_cols"]])[0]

            st.success(f"### Predicted Annual Salary: **${pred:,.0f}**")

            mae = meta["test_mae"]
            r1, r2_, r3 = st.columns(3)
            r1.metric("Conservative", f"${max(0, pred - mae):,.0f}")
            r2_.metric("Prediction",  f"${pred:,.0f}")
            r3.metric("Optimistic",   f"${pred + mae:,.0f}")
            st.caption(f"Range = ±${mae:,.0f} (model MAE on held-out test data)")

            # show where prediction falls in real data
            st.divider()
            similar = df[(df["role_category"] == sel_role) & (df["experience_level"] == sel_exp)]
            if len(similar) >= 5:
                m1, m2, m3 = st.columns(3)
                m1.metric("Actual median (dataset)", f"${similar['salary_in_usd'].median():,.0f}",
                           delta=f"${pred - similar['salary_in_usd'].median():+,.0f}")
                m2.metric("Actual mean",   f"${similar['salary_in_usd'].mean():,.0f}")
                m3.metric("Similar records", f"{len(similar):,}")

                fig = px.histogram(similar, x="salary_in_usd", nbins=30,
                                    color_discrete_sequence=["#90CAF9"],
                                    title=f"{sel_role} / {sel_exp}",
                                    labels={"salary_in_usd": "Salary (USD)"})
                fig.add_vline(x=pred, line_dash="dash", line_color="red",
                               annotation_text=f"Prediction ${pred:,.0f}")
                fig.add_vline(x=similar["salary_in_usd"].median(), line_dash="dot", line_color="green",
                               annotation_text=f"Median ${similar['salary_in_usd'].median():,.0f}")
                fig.update_xaxes(tickprefix="$", tickformat=",.0f")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough matching records for a comparison histogram.")

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    with st.expander("What factors matter most?"):
        if hasattr(model, "feature_importances_"):
            labels = {
                "role_category_enc":    "Role Category",
                "experience_level_enc": "Experience Level",
                "company_size_enc":     "Company Size",
                "work_models_enc":      "Work Model",
                "is_us":                "US-based Company"
            }
            imp = pd.DataFrame({"feature": meta["feature_cols"], "importance": model.feature_importances_})
            imp["label"] = imp["feature"].map(labels).fillna(imp["feature"])
            imp = imp.sort_values("importance")
            fig = px.bar(imp, x="importance", y="label", orientation="h",
                         color="importance", color_continuous_scale="RdYlGn",
                         labels={"importance": "Importance", "label": ""}, height=280)
            fig.update_xaxes(tickformat=".1%")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
