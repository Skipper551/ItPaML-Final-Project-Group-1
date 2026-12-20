"""app.py - our final project website: do critics and audiences agree?

The six sections are the six parts of our 10-minute presentation - we present from top to bottom.
Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from tools import FEATURES, GENRE_PRIORITY, RAW_FILE, TARGET, load_data

st.set_page_config(page_title="Do critics and audiences agree?", page_icon="🎬")

TOP = "top-rated by audience"            # the two groups of our selection rule
BOTTOM = "bottom-rated by audience"
COLORS = {TOP: "#257de0", BOTTOM: "#f47230"}      # blue and orange: easy to tell apart, also for colour-blind people


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_data
def get_raw_data():
    return pd.read_csv(RAW_FILE)        # the raw file, only to show what we had to clean


@st.cache_resource                      # train the model ONCE (classes 9+10)
def train_model(data, features, target):
    X_train, X_test, y_train, y_test = train_test_split(data[features], data[target], test_size=0.25, random_state=0)
    model = LinearRegression().fit(X_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)        # "always guess the mean"
    return model, baseline, X_test, y_test


data = get_data()
raw = get_raw_data()
top = data[data["group"] == TOP]
bottom = data[data["group"] == BOTTOM]

st.title("🎬 Do critics and audiences agree?")
st.caption("Final project · Introduction to Python and ML · Team: Hubert, Malcolm, Paweł")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** do critics and ordinary viewers like the same films? And what makes a film popular with the audience?

**What we expected** (our hypothesis, written in the README on 19 December 2026, after collecting the data and before this analysis):
1. The films audiences rated highest get much higher critics' scores than the films audiences rated lowest - at least 20 points.
2. Critics and audiences broadly agree: a clear positive correlation (r above 0.5).
3. Sequels get lower audience scores than original films.
4. Audience scores differ between genres: horror lowest, drama highest.
5. The critics' score predicts the audience score better than length, genre or sequel status.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown(f"""
- **Selection rule:** for each of the years 2018, 2019, 2022, 2023, 2024 and 2025 (no 2020-21 because of COVID),
  the **20 highest-rated** and the **20 lowest-rated** films on IMDb with at least 50,000 votes → **{len(raw)} films**.
- **Audience score:** the IMDb rating (0-10). **Critics' score:** the Metacritic Metascore (0-100), via the OMDb API.
- **Collected** automatically with a Python script by Paweł; the sequel column was checked by hand.
""")

st.subheader("What we had to clean (tools.py → load_data)")
missing_metascore = raw["metascore"].isna().sum()
st.markdown(f"""
1. **Different scales:** IMDb is 0-10, the Metascore 0-100 → audience score = IMDb × 10, so both are 0-100.
2. **Missing critics' scores:** {missing_metascore} films have no Metascore - mostly Indian films that Metacritic does not review.
   We removed them: **{len(raw)} → {len(data)} films**. (So our data now has fewer non-Hollywood films.)
3. **Genres:** IMDb lists genres in alphabetical order ("Action, Adventure, Sci-Fi"), so the first one is not the main one.
   We gave each film one main genre with a priority list: {", ".join(GENRE_PRIORITY)}, else "Other".
4. **Sequels:** the automatic sequel lookup missed prequels and spin-offs. Paweł checked 23 doubtful films by hand
   (data/sequel_check.csv) and load_data() uses his answers: 11 of the 23 changed.
5. **Budget and box office:** text in many formats - "$150 million", "$325–400 million", "₩13.5 billion ($11.4 million)",
   "₹120 crore". We turn it into a number of US dollars ("$150 million" → 150000000, a range → its middle, the dollar figure
   in brackets if there is one). Other currencies without a dollar figure become **missing**: we do not guess exchange rates.
   **Missing budgets:** {data["budget_usd"].isna().sum()} of {len(data)} films have no budget in dollars
   ({raw["budget"].isna().sum()} films in the raw file have no budget at all). We keep these films - we just leave them out of the money chart.
""")
st.markdown("Some raw values, as collected:")
examples = ["Ratsasan", "K.G.F: Chapter 1", "Parasite", "Jurassic World: Dominion"]
st.dataframe(raw[raw["title"].isin(examples)][["title", "genre", "imdb_rating", "metascore", "budget", "box_office"]],
             hide_index=True)

st.markdown(f"**The clean table:** {len(data)} rows, {data.shape[1]} columns")
st.dataframe(data.drop(columns=[c for c in data.columns if c.startswith("genre_")]).head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.dataframe(data.groupby("group")[["audience_score", "critics_score", "length_minutes"]]
             .agg(["mean", "median", "std"]).round(1))                       # mean, median, std per group

# chart 1: the audience scores - our selection rule leaves a gap in the middle
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(top["audience_score"], bins=range(15, 90, 2), color=COLORS[TOP], label=TOP)
ax.hist(bottom["audience_score"], bins=range(15, 90, 2), color=COLORS[BOTTOM], label=BOTTOM)
ax.set_xlabel("audience score (IMDb × 10)")
ax.set_ylabel("number of films")
ax.set_title("Audience scores: two groups, no films between 61 and 71")
ax.legend()
st.pyplot(fig)

# chart 2: critics vs audience, with the line y = x (on the line = they agree exactly)
fig, ax = plt.subplots(figsize=(7, 6))
for group, part in data.groupby("group"):
    ax.scatter(part["critics_score"], part[TARGET], s=40, alpha=0.7, color=COLORS[group], label=group)
ax.plot([0, 100], [0, 100], "--", color="gray", label="y = x (perfect agreement)")
ax.set_xlim(15, 100)
ax.set_ylim(15, 100)
ax.set_xlabel("critics' score (Metascore)")
ax.set_ylabel("audience score (IMDb × 10)")
ax.set_title("Critics vs audience")
ax.legend()
st.pyplot(fig)
st.caption("Above the line: the audience liked the film more than the critics. Below: the critics liked it more.")

# chart 3: a chart that changes with a widget - the scores by genre
score = st.radio("Show the scores of", ["audience_score", "critics_score"], horizontal=True)
by_genre = data.groupby("main_genre")[score].mean().sort_values()
counts = data["main_genre"].value_counts()
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(by_genre.index, by_genre.values, color=COLORS[TOP])
for i, genre in enumerate(by_genre.index):
    ax.text(by_genre[genre] + 1, i, f"{by_genre[genre]:.0f}  (n = {counts[genre]})", va="center")
ax.set_xlim(0, 100)
ax.set_xlabel(f"mean {score} (0-100)")
ax.set_ylabel("main genre")
ax.set_title(f"Mean {score} by main genre")
st.pyplot(fig)

# chart 4: score vs length
fig, ax = plt.subplots(figsize=(8, 4))
for group, part in data.groupby("group"):
    ax.scatter(part["length_minutes"], part[TARGET], s=40, alpha=0.7, color=COLORS[group], label=group)
ax.set_xlabel("length (minutes)")
ax.set_ylabel("audience score (IMDb × 10)")
ax.set_title("Audience score vs length")
ax.legend()
st.pyplot(fig)

# chart 5: audience score vs budget (only the films with a budget in dollars)
with_budget = data.dropna(subset=["budget_usd"])
fig, ax = plt.subplots(figsize=(8, 4))
for group, part in with_budget.groupby("group"):
    ax.scatter(part["budget_usd"] / 1_000_000, part[TARGET], s=40, alpha=0.7, color=COLORS[group], label=group)
ax.set_xscale("log")                         # budgets go from $0.25 million to almost $700 million: a log scale shows them all
ax.set_xlabel("budget (million US dollars, log scale)")
ax.set_ylabel("audience score (IMDb × 10)")
ax.set_title(f"Audience score vs budget ({len(with_budget)} films with a budget in dollars)")
ax.legend()
st.pyplot(fig)
st.caption("A big budget does not buy a high audience score: the expensive films are in both groups.")

st.subheader("Statistical tests")

# test 1 (hypothesis 1): do the critics give the two groups different scores?
result = stats.ttest_ind(top["critics_score"], bottom["critics_score"], equal_var=False)   # Welch: the groups have different spreads
difference = top["critics_score"].mean() - bottom["critics_score"].mean()
st.markdown(f"""
**1. t-test: critics' score, top-rated vs bottom-rated films.**
H₀: the mean critics' score is the same in both groups.
Difference of the means = **{difference:.1f} points**, p-value = **{result.pvalue:.3g}**.
→ {"The critics clearly give the audience's favourite films higher scores" if result.pvalue < 0.05 else "We cannot say that the critics score the two groups differently"};
the difference is {"more" if difference >= 20 else "less"} than the 20 points we expected.
""")

# test 2 (hypothesis 2): correlation - for all films, and inside each group
r_all, p_all = stats.pearsonr(data["critics_score"], data[TARGET])
r_top, p_top = stats.pearsonr(top["critics_score"], top[TARGET])
r_bottom, p_bottom = stats.pearsonr(bottom["critics_score"], bottom[TARGET])
st.markdown(f"""
**2. Correlation between the critics' score and the audience score (Pearson).**
H₀: there is no linear relationship (r = 0).

| films | r | p-value |
|---|---|---|
| all {len(data)} films | **{r_all:.2f}** | {p_all:.3g} |
| only the top-rated | {r_top:.2f} | {p_top:.3g} |
| only the bottom-rated | {r_bottom:.2f} | {p_bottom:.3g} |

→ For all films together the correlation is strong. But **inside each group it is much weaker**:
most of the strong correlation comes from how we chose the films (two groups far apart), not from critics and audiences agreeing film by film.
""")

# test 3 (hypothesis 3): sequels vs original films
sequels = data[data["sequel"] == 1][TARGET]
originals = data[data["sequel"] == 0][TARGET]
result = stats.ttest_ind(sequels, originals, equal_var=False)
st.markdown(f"""
**3. t-test: audience score, sequels ({len(sequels)} films) vs original films ({len(originals)}).**
H₀: the mean audience score is the same for sequels and original films.
Means: sequels **{sequels.mean():.1f}**, originals **{originals.mean():.1f}**, p-value = **{result.pvalue:.3g}**.
→ {"Sequels and original films get different audience scores." if result.pvalue < 0.05 else "We cannot say that sequels and original films get different audience scores."}
""")

# test 4 (hypothesis 4): ANOVA - do the genres differ? ("Other" is left out: too few films, too mixed)
genre_groups = [part[TARGET] for genre, part in data.groupby("main_genre") if genre != "Other"]
result = stats.f_oneway(*genre_groups)
st.markdown(f"""
**4. ANOVA: audience score by main genre** (Animation, Action, Comedy, Drama, Horror).
H₀: the mean audience score is the same in all genres. p-value = **{result.pvalue:.3g}**.
→ {"At least one genre has a different mean audience score (see the chart above for which)." if result.pvalue < 0.05 else "We cannot say that the genres differ."}
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
model, baseline, X_test, y_test = train_model(data, FEATURES, TARGET)
model_mae = mean_absolute_error(y_test, model.predict(X_test))
baseline_mae = mean_absolute_error(y_test, baseline.predict(X_test))
col1, col2 = st.columns(2)
col1.metric("Linear regression: average error (MAE)", f"{model_mae:.1f} points")
col2.metric("Baseline: always the mean", f"{baseline_mae:.1f} points")
st.markdown(f"""
**Model:** linear regression predicting the audience score (0-100) from the critics' score, the length,
sequel yes/no and the main genre. 75% of the films for training, 25% ({len(y_test)} films) for testing.

**What the error means:** on average the prediction is **{model_mae:.1f} points** off on the 0-100 scale,
about **{model_mae / 10:.1f} points** on IMDb's 0-10 scale. The baseline is **{baseline_mae:.1f}** points off.
Not used on purpose: the group (top/bottom-rated) - it was made from the audience score, so it would be cheating.
Not used: the budget - {data["budget_usd"].isna().sum()} films have no budget in dollars, so the model would lose them.
""")

st.markdown("**Which features matter?** The coefficients: how many points the predicted audience score changes")
coefficients = pd.DataFrame({"feature": FEATURES, "coefficient": model.coef_}).round(2)
coefficients["meaning"] = ["per 1 point of critics' score", "per 1 minute longer", "if it is a sequel"] + \
                          ["if the main genre is " + f.replace("genre_", "") + " instead of Action" for f in FEATURES[3:]]
st.dataframe(coefficients, hide_index=True)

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
    beat = keras_results["keras_score"] < keras_results["sklearn_score"]
    st.markdown(f"""
**Did the network beat the linear regression?** {"Yes" if beat else "No"}: its average error is
{keras_results['keras_score']:.1f} points, the linear regression's {keras_results['sklearn_score']:.1f}.
With only about 150 films to learn from, a network has too little data - a straight line is enough here.
**Is it overfitting?** Only a little: the validation loss stops falling after about 40 epochs and creeps up slightly
in the last ~80 epochs, while the training loss keeps going down - fewer epochs (about 50) would be enough.
It is even *below* the training loss, because Dropout switches neurons off only while training.
""")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
st.markdown("Describe a film - the model predicts its audience score.")
col1, col2 = st.columns(2)
critics = col1.slider("Critics' score (Metascore)", 0, 100, int(data["critics_score"].median()))
length = col1.slider("Length (minutes)", int(data["length_minutes"].min()), int(data["length_minutes"].max()),
                     int(data["length_minutes"].median()))
genre = col2.selectbox("Main genre", ["Action", "Animation", "Comedy", "Drama", "Horror", "Other"])
sequel = col2.checkbox("It is a sequel")

new_row = pd.DataFrame([{feature: 0 for feature in FEATURES}])  # a table with ONE row and the right columns...
new_row["critics_score"] = critics                               # ...filled with the visitor's values
new_row["length_minutes"] = length
new_row["sequel"] = int(sequel)
if genre != "Action":                                            # Action is the reference genre: no column
    new_row["genre_" + genre] = 1
prediction = model.predict(new_row)[0]

THRESHOLD = 15                                                   # points on the 0-100 scale
col1, col2 = st.columns(2)
col1.metric("Predicted audience score", f"{prediction:.0f} / 100", f"IMDb ≈ {prediction / 10:.1f}", delta_color="off")
disagree = abs(prediction - critics) > THRESHOLD
col2.metric("Will critics and audience disagree?", "yes" if disagree else "no",
            f"{prediction - critics:+.0f} points vs the critics", delta_color="off")
st.caption(f"'Disagree' = the predicted audience score is more than {THRESHOLD} points away from the critics' score "
           f"(in our data the disagreement has a standard deviation of {data['disagreement'].std():.0f} points). "
           "Careful: our data has no films with an audience score between 61 and 71, so predictions there are guesses.")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown(f"""
- **Limitations of our data:** we chose the films BY their audience score (the 20 best and 20 worst per year), so we have
  two groups and no films between 61 and 71. This makes the overall correlation look strong ({r_all:.2f}), while inside
  each group it is weak ({r_top:.2f} and {r_bottom:.2f}). Only popular films are included (50,000+ votes),
  and the films without a Metascore (mostly Indian) were removed. The data was collected by a script, not by hand as the brief asks.
- **Limitations of our model:** only {len(data)} films: {len(data) - len(y_test)} to learn from and {len(y_test)} to test.
  It is a straight line fitted to two separate groups; predictions in the empty middle (61-71) are guesses. IMDb × 10 and the Metascore are
  both 0-100, but they are not measured the same way (viewers rarely give 1 or 10).
- **What surprised us:** how much the correlation drops inside each group; that Animation, not Drama, has the highest
  audience scores; that a big budget does not mean a high audience score; and that checking 23 sequels by hand
  changed our t-test result.
- **What the AI got wrong (and how we noticed):** the sequel lookup made with ChatGPT missed prequels and spin-offs
  (e.g. *The First Purge*, *Furiosa*) - we noticed when we checked the flagged films by hand. Claude first suggested
  taking the first genre listed as the main genre - but IMDb lists genres alphabetically, so almost every film became
  "Action"; we saw it when we counted the genres. Claude also first left budget out instead of converting it -
  Malcolm noticed in the code review that the brief asks for "$150 million" → 150000000.
- **With more time we would:** collect a random sample of films (not only the best and worst) to test the agreement
  properly; collect the data by hand; convert other currencies with the exchange rate of the right year;
  add a second critics' source (Rotten Tomatoes).
""")
