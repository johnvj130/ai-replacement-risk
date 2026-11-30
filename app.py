import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="AI Impact on Jobs", page_icon="\*_*/", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AI_Impact_on_Jobs.csv")
TARGET = "AI_Replacement_Risk"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_models():
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=56
    )

    def make_preprocessor():
        return ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])

    models = {
        "Multiple Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=2, min_samples_split=20, min_samples_leaf=25, random_state=42
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=3, min_samples_split=20,
            min_samples_leaf=50, random_state=42, n_jobs=-1
        ),
    }

    pipelines, rows = {}, []
    for name, model in models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({
            "Model": name,
            "R2": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
        })
        pipelines[name] = pipe

    results = pd.DataFrame(rows).set_index("Model")
    return pipelines, results, num_cols, cat_cols


df = load_data()
pipelines, results, num_cols, cat_cols = train_models()
best_model = results["R2"].idxmax()

st.sidebar.title("AI Impact on Jobs")
page = st.sidebar.radio("Go to", ["Dashboard", "Prediction", "Model Comparison"])

# ---------------------------------------------------------------- Dashboard
if page == "Dashboard":
    st.title("🤖 AI Impact on Jobs Prediction")
    st.write(
        "This project predicts the **AI Replacement Risk** (a value between 0 and 1) "
        "of a job using three regression models: Multiple Linear Regression, "
        "Decision Tree and Random Forest."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{df.shape[0]:,}")
    c2.metric("Features", df.shape[1] - 1)
    c3.metric("Target", TARGET)

    st.subheader("Dataset Overview")
    st.dataframe(df.head(10), use_container_width=True)
    st.write("Summary of numerical columns")
    st.dataframe(df.describe().T, use_container_width=True)

    st.subheader("Model Performance")
    st.dataframe(results.round(4), use_container_width=True)
    st.success(f"Best performing model (highest R²): {best_model}")

# --------------------------------------------------------------- Prediction
elif page == "Prediction":
    st.title("Predict AI Replacement Risk")
    model_name = st.selectbox("Select regression model", list(pipelines.keys()))

    st.write("Enter the job details:")
    values = {}
    feature_cols = [c for c in df.columns if c != TARGET]
    left, right = st.columns(2)
    for i, col in enumerate(feature_cols):
        box = left if i % 2 == 0 else right
        if col in cat_cols:
            values[col] = box.selectbox(col.replace("_", " "), sorted(df[col].unique()))
        else:
            lo, hi = int(df[col].min()), int(df[col].max())
            values[col] = box.number_input(
                col.replace("_", " "), min_value=lo, max_value=hi,
                value=int(df[col].median()), step=1,
            )

    if st.button("Predict"):
        input_df = pd.DataFrame([values])[feature_cols]
        pred = float(pipelines[model_name].predict(input_df)[0])
        pred = min(max(pred, 0.0), 1.0)
        st.subheader("Predicted AI Replacement Risk")
        st.metric(model_name, f"{pred:.2f}  ({pred * 100:.1f}%)")
        st.progress(pred)

# --------------------------------------------------------- Model Comparison
else:
    st.title("Model Comparison")
    st.dataframe(results.round(4), use_container_width=True)
    st.success(f"Best performing model (highest R², lowest errors): {best_model}")

    st.subheader("R² Score")
    st.bar_chart(results[["R2"]])
    st.subheader("Error Metrics (lower is better)")
    st.bar_chart(results[["MAE", "RMSE"]])
    st.caption(
        "Note: the dataset has almost no relationship between the inputs and the "
        "target, so all models score close to R² = 0."
    )
