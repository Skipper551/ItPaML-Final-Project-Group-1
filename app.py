"""app.py - TEMPLATE for the final project website.

Copy this file to your repository as app.py and replace every "TODO" with your own work.
The six sections are the six parts of your 10-minute presentation - present from top to bottom.
Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from tools import load_data

st.set_page_config(page_title="Our final project", page_icon="📊")


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # train the model ONCE (classes 9+10)
def train_model(data, features, target):
    X_train, X_test, y_train, y_test = train_test_split(data[features], data[target], test_size=0.25, random_state=0)
    model = LinearRegression().fit(X_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)        # "always guess the mean"
    return model, baseline, X_test, y_test


data = get_data()
FEATURES = ["bmi", "bp"]                 # TODO: your input columns
TARGET = "disease_progress"              # TODO: the column you predict

st.title("TODO: our question as the title?")
st.caption("Final project · Introduction to Python and ML · Team: TODO first names only")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** TODO
**What we expected (our hypothesis, written in the README on TODO date):** TODO
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown("TODO: where it comes from, how you collected it, what you had to clean.")
st.write(f"{len(data)} rows, {data.shape[1]} columns")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.dataframe(data[[TARGET] + FEATURES].describe().round(2))       # mean, std, median (50%)...

column = st.selectbox("Choose a column", FEATURES)              # a chart that changes with a widget
fig, ax = plt.subplots()
ax.scatter(data[column], data[TARGET], alpha=0.5)
ax.set_xlabel(column)
ax.set_ylabel(TARGET)
ax.set_title(f"{TARGET} vs {column}")
st.pyplot(fig)

group_a = data[data["sex"] == "group A"][TARGET]                # TODO: your groups
group_b = data[data["sex"] == "group B"][TARGET]
result = stats.ttest_ind(group_a, group_b)
st.markdown(f"""
**t-test.** H₀: the mean {TARGET} is the same in both groups. p-value = **{result.pvalue:.3f}**.
TODO: what it means for YOUR question, in one plain sentence.
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
model, baseline, X_test, y_test = train_model(data, FEATURES, TARGET)
col1, col2 = st.columns(2)
col1.metric("Our model: average error (MAE)", f"{mean_absolute_error(y_test, model.predict(X_test)):.1f}")
col2.metric("Baseline: always the mean", f"{mean_absolute_error(y_test, baseline.predict(X_test)):.1f}")
st.markdown("TODO: why this model, what the error means in practice.")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.2f}")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.2f}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown("TODO: did the network beat the scikit-learn model? Is it overfitting (look at the validation line)?")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
values = {}
for feature in FEATURES:                                         # one slider per input column
    values[feature] = st.slider(feature, float(data[feature].min()), float(data[feature].max()),
                                float(data[feature].median()))
new_row = data[FEATURES].head(1).copy()                          # a table with ONE row and the right columns...
for feature in FEATURES:
    new_row[feature] = values[feature]                           # ...filled with the visitor's values
st.metric("The model predicts", f"{model.predict(new_row)[0]:.0f}")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:** TODO
- **Limitations of our model:** TODO
- **What surprised us:** TODO
- **What the AI got wrong (and how we noticed):** TODO
- **With more time we would:** TODO
""")
