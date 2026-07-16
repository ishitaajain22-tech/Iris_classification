# 🌸 Iris Flower Classification Dashboard

An interactive **Streamlit** dashboard that explores the classic Iris dataset,
trains and compares multiple machine learning classifiers, and lets you make
live predictions from your own sepal/petal measurements.

## Features

- **Data Explorer** — filterable data table, species distribution, summary stats
- **Visual Analysis** — interactive scatter plots, violin plots, correlation
  heatmap, parallel coordinates, and a 3D feature explorer (all powered by Plotly)
- **Model Comparison** — trains and evaluates 5 algorithms side by side:
  - K-Nearest Neighbors (KNN)
  - Decision Tree
  - Random Forest
  - Support Vector Machine (SVM)
  - Logistic Regression

  Shows accuracy, precision, recall, F1, 5-fold cross-validation, confusion
  matrices, decision tree structure, and feature importances.
- **Live Prediction** — adjust sliders for sepal/petal measurements and get an
  instant prediction with confidence scores and a PCA projection showing
  where your input falls relative to the training data.

## Project structure

```
iris_dashboard/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md                # This file
└── .streamlit/
    └── config.toml          # Theme configuration
```

## Setup & run locally

1. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**

   ```bash
   streamlit run app.py
   ```

4. Open the URL Streamlit prints (usually `http://localhost:8501`) in your browser.

## Deploying

The app is ready to deploy as-is on **Streamlit Community Cloud**:

1. Push this folder to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repo,
   and set `app.py` as the entry point.
3. Streamlit Cloud will install `requirements.txt` automatically and deploy your app.

It also works on any platform that supports Streamlit apps (Render, Railway,
Hugging Face Spaces, a Docker container, etc.) — just make sure the start
command is `streamlit run app.py`.

## Dataset

Uses the built-in `sklearn.datasets.load_iris()` dataset (150 samples, 4
features, 3 species: *setosa*, *versicolor*, *virginica*) — no external data
file needed.

## Notes on the ML pipeline

- Data is split 80/20 (configurable in the sidebar) with stratification by species.
- Models that are distance/gradient based (KNN, SVM, Logistic Regression) use
  `StandardScaler`-scaled features; tree-based models (Decision Tree, Random
  Forest) use raw features.
- Model training results are cached with `st.cache_resource`, so changing
  filters/plots doesn't retrain models — only changing the test size or
  random seed in the sidebar does.
- The "best" model is automatically selected as the one with the highest test
  accuracy, and is used by default in the Live Prediction tab (you can
  override this).
