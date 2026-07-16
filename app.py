"""
Iris Flower Classification Dashboard
--------------------------------------
An interactive Streamlit app that explores the classic Iris dataset,
trains & compares multiple classification algorithms, and lets the
user make live predictions using the best performing model.

Run with:  streamlit run app.py
"""

import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Light styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #5b6b58;
        margin-bottom: 0rem;
    }
    .sub-title {
        color: #8a8f87;
        font-size: 1.05rem;
        margin-top: 0rem;
    }
    div[data-testid="stMetric"] {
        background: #f2f0ea;
        border: 1px solid #e1ddd2;
        border-radius: 12px;
        padding: 12px 16px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SPECIES_COLORS = {
    "setosa": "#8a9a5b",
    "versicolor": "#c17a5c",
    "virginica": "#6b8a94",
}
SPECIES_EMOJI = {"setosa": "🌿", "versicolor": "🍂", "virginica": "🌾"}


# --------------------------------------------------------------------------
# Data loading (cached)
# --------------------------------------------------------------------------
@st.cache_data
def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )
    feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    return df, feature_cols, list(iris.target_names)


df, FEATURES, TARGET_NAMES = load_data()


# --------------------------------------------------------------------------
# Model training (cached) - trains every model once and caches results
# --------------------------------------------------------------------------
@st.cache_resource
def train_all_models(test_size, random_state):
    X = df[FEATURES].values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model_defs = {
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=500),
    }

    results = {}
    for name, model in model_defs.items():
        uses_scaled = name in ("K-Nearest Neighbors", "Support Vector Machine", "Logistic Regression")
        Xtr = X_train_s if uses_scaled else X_train
        Xte = X_test_s if uses_scaled else X_test

        t0 = time.time()
        model.fit(Xtr, y_train)
        train_time = time.time() - t0

        y_pred = model.predict(Xte)
        cv_scores = cross_val_score(
            model, scaler.transform(X) if uses_scaled else X, y, cv=5
        )

        results[name] = {
            "model": model,
            "uses_scaled": uses_scaled,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="macro"),
            "recall": recall_score(y_test, y_pred, average="macro"),
            "f1": f1_score(y_test, y_pred, average="macro"),
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_test": y_test,
            "train_time": train_time,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    return results, scaler, best_name, (X_train, X_test, y_train, y_test)


# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
st.sidebar.title("🌿 Iris Dashboard")
st.sidebar.markdown("Configure the experiment, then explore each tab.")

test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random seed", 0, 999, 42, 1)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Dataset:** 150 samples · 4 features · 3 species
    **Features:** sepal length/width, petal length/width (cm)
    """
)
st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit · Scikit-Learn · Plotly")

results, scaler, best_name, split_data = train_all_models(test_size, random_state)

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown('<p class="main-title">🌿 Iris Flower Classification</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Explore the data, compare ML algorithms, and predict species live.</p>',
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Samples", len(df))
c2.metric("Features", len(FEATURES))
c3.metric("Species", df["species"].nunique())
c4.metric("Best Model", best_name, f"{results[best_name]['accuracy']*100:.1f}% acc")

st.markdown("")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Data Explorer", "🔍 Visual Analysis", "🤖 Model Comparison", "🔮 Live Prediction"]
)

# ==========================================================================
# TAB 1 - DATA EXPLORER
# ==========================================================================
with tab1:
    st.subheader("Dataset Preview")
    left, right = st.columns([2, 1])

    with left:
        species_filter = st.multiselect(
            "Filter by species", TARGET_NAMES, default=TARGET_NAMES
        )
        filtered = df[df["species"].isin(species_filter)]
        st.dataframe(
            filtered[FEATURES + ["species"]].reset_index(drop=True),
            use_container_width=True,
            height=360,
        )
        st.caption(f"Showing {len(filtered)} of {len(df)} rows")

    with right:
        st.markdown("**Species distribution**")
        counts = df["species"].value_counts().reset_index()
        counts.columns = ["species", "count"]
        fig = px.pie(
            counts,
            names="species",
            values="count",
            color="species",
            color_discrete_map=SPECIES_COLORS,
            hole=0.5,
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Summary statistics**")
        st.dataframe(df[FEATURES].describe().round(2), use_container_width=True)

# ==========================================================================
# TAB 2 - VISUAL ANALYSIS
# ==========================================================================
with tab2:
    st.subheader("Interactive Visual Analysis")

    row1c1, row1c2 = st.columns(2)

    with row1c1:
        st.markdown("**Feature relationship (choose axes)**")
        fx = st.selectbox("X-axis", FEATURES, index=2, key="fx")
        fy = st.selectbox("Y-axis", FEATURES, index=3, key="fy")
        fig = px.scatter(
            df, x=fx, y=fy, color="species",
            color_discrete_map=SPECIES_COLORS,
            symbol="species", size_max=10,
            marginal_x="box", marginal_y="box",
        )
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    with row1c2:
        st.markdown("**Distribution by feature**")
        feat = st.selectbox("Feature", FEATURES, index=2, key="dist_feat")
        fig = px.violin(
            df, x="species", y=feat, color="species",
            color_discrete_map=SPECIES_COLORS,
            box=True, points="all",
        )
        fig.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    row2c1, row2c2 = st.columns(2)

    with row2c1:
        st.markdown("**Correlation heatmap**")
        corr = df[FEATURES].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale=[[0, "#c17a5c"], [0.5, "#f2f0ea"], [1, "#6b8a94"]],
            zmin=-1, zmax=1, aspect="auto",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with row2c2:
        st.markdown("**Parallel coordinates**")
        pc_df = df.copy()
        pc_df["species_code"] = pc_df["target"]
        fig = px.parallel_coordinates(
            pc_df, dimensions=FEATURES, color="species_code",
            color_continuous_scale=[[0, "#8a9a5b"], [0.5, "#c17a5c"], [1, "#6b8a94"]],
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**3D feature view**")
    d1, d2, d3 = st.columns(3)
    zx = d1.selectbox("X", FEATURES, index=0, key="3dx")
    zy = d2.selectbox("Y", FEATURES, index=1, key="3dy")
    zz = d3.selectbox("Z", FEATURES, index=2, key="3dz")
    fig = px.scatter_3d(
        df, x=zx, y=zy, z=zz, color="species",
        color_discrete_map=SPECIES_COLORS, opacity=0.8,
    )
    fig.update_layout(height=550, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ==========================================================================
# TAB 3 - MODEL COMPARISON
# ==========================================================================
with tab3:
    st.subheader("Algorithm Comparison")

    metrics_df = pd.DataFrame(
        {
            name: {
                "Accuracy": r["accuracy"],
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1 Score": r["f1"],
                "CV Mean (5-fold)": r["cv_mean"],
            }
            for name, r in results.items()
        }
    ).T.round(4)

    st.markdown(f"🏆 **Best model:** `{best_name}` — {results[best_name]['accuracy']*100:.2f}% test accuracy")

    fig = go.Figure()
    for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        fig.add_trace(go.Bar(name=metric, x=metrics_df.index, y=metrics_df[metric]))
    fig.update_layout(
        barmode="group", height=430, yaxis_range=[0, 1.05],
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Metrics table**")
        st.dataframe(
            metrics_df.style.background_gradient(cmap="Greens", axis=0).format("{:.3f}"),
            use_container_width=True,
        )

    with c2:
        st.markdown("**Cross-validation stability (5-fold)**")
        cv_fig = go.Figure()
        cv_fig.add_trace(
            go.Bar(
                x=list(results.keys()),
                y=[r["cv_mean"] for r in results.values()],
                error_y=dict(type="data", array=[r["cv_std"] for r in results.values()]),
                marker_color="#8a9a5b",
            )
        )
        cv_fig.update_layout(height=330, yaxis_range=[0, 1.05], yaxis_title="CV Accuracy")
        st.plotly_chart(cv_fig, use_container_width=True)

    st.markdown("---")
    st.markdown("**Confusion matrix explorer**")
    chosen_model = st.selectbox("Select a model", list(results.keys()), index=list(results.keys()).index(best_name))
    cm = results[chosen_model]["confusion_matrix"]
    cm_fig = px.imshow(
        cm, text_auto=True, x=TARGET_NAMES, y=TARGET_NAMES,
        color_continuous_scale=[[0, "#f2f0ea"], [1, "#5b6b58"]],
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    cm_fig.update_layout(height=420)
    st.plotly_chart(cm_fig, use_container_width=True)

    if chosen_model == "Decision Tree":
        st.markdown("**Decision Tree structure**")
        fig2, ax = plt.subplots(figsize=(14, 6))
        plot_tree(
            results[chosen_model]["model"],
            feature_names=FEATURES, class_names=TARGET_NAMES,
            filled=True, rounded=True, fontsize=8, ax=ax,
        )
        st.pyplot(fig2)

    if chosen_model == "Random Forest":
        st.markdown("**Feature importance**")
        importances = results[chosen_model]["model"].feature_importances_
        imp_fig = px.bar(
            x=FEATURES, y=importances, color=FEATURES,
            labels={"x": "Feature", "y": "Importance"},
        )
        imp_fig.update_layout(height=380, showlegend=False)
        st.plotly_chart(imp_fig, use_container_width=True)

# ==========================================================================
# TAB 4 - LIVE PREDICTION
# ==========================================================================
with tab4:
    st.subheader("🔮 Try the model yourself")
    st.caption(f"Predictions use the **{best_name}** model (highest test accuracy).")

    pcol1, pcol2 = st.columns([1, 1.3])

    with pcol1:
        st.markdown("**Set flower measurements**")
        sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
        sepal_width = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
        petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3, 0.1)
        petal_width = st.slider("Petal width (cm)", 0.1, 2.6, 1.3, 0.1)

        model_choice = st.selectbox(
            "Model to use for prediction", list(results.keys()),
            index=list(results.keys()).index(best_name),
        )

        st.button("🔍 Predict Species", use_container_width=True, type="primary")
        st.caption("Prediction updates live as you move the sliders — this button is just for a satisfying click.")

    with pcol2:
        input_arr = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        info = results[model_choice]
        model = info["model"]
        X_input = scaler.transform(input_arr) if info["uses_scaled"] else input_arr

        pred_class = model.predict(X_input)[0]
        pred_species = TARGET_NAMES[pred_class]

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_input)[0]
        else:
            proba = np.zeros(len(TARGET_NAMES))
            proba[pred_class] = 1.0

        st.markdown(
            f"### {SPECIES_EMOJI[pred_species]} Predicted species: **{pred_species.capitalize()}**"
        )
        st.progress(float(proba[pred_class]), text=f"Confidence: {proba[pred_class]*100:.1f}%")

        prob_fig = px.bar(
            x=TARGET_NAMES, y=proba, color=TARGET_NAMES,
            color_discrete_map=SPECIES_COLORS,
            labels={"x": "Species", "y": "Probability"},
        )
        prob_fig.update_layout(height=320, showlegend=False, yaxis_range=[0, 1])
        st.plotly_chart(prob_fig, use_container_width=True)

        st.markdown("**Where this sample sits (PCA projection)**")
        X_all = scaler.transform(df[FEATURES].values)
        pca = PCA(n_components=2, random_state=42)
        proj = pca.fit_transform(X_all)
        input_proj = pca.transform(scaler.transform(input_arr))

        pca_df = pd.DataFrame(proj, columns=["PC1", "PC2"])
        pca_df["species"] = df["species"].values

        pca_fig = px.scatter(
            pca_df, x="PC1", y="PC2", color="species",
            color_discrete_map=SPECIES_COLORS, opacity=0.6,
        )
        pca_fig.add_trace(
            go.Scatter(
                x=[input_proj[0, 0]], y=[input_proj[0, 1]],
                mode="markers", marker=dict(size=18, color="#4a4a45", symbol="star"),
                name="Your input",
            )
        )
        pca_fig.update_layout(height=380)
        st.plotly_chart(pca_fig, use_container_width=True)

st.markdown("---")
st.caption("Iris Flower Classification Dashboard · Built with Streamlit, Scikit-Learn & Plotly")
