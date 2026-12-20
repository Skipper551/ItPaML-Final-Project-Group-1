# Do critics and audiences agree?

Final project for Introduction to Python and Machine Learning, Kozminski University.
Team: Hubert, Malcolm, Paweł.

Website: TODO (Streamlit link, once deployed)

## Our question

Do critics and ordinary viewers like the same films? And what makes a film popular with the audience?

## Our hypothesis

1. **Critics separate the audience's best and worst films.** The films audiences rated highest get much higher Metascores than the films audiences rated lowest: a difference of at least 20 points. (t-test, highest vs lowest group)
2. **Critics and audiences broadly agree.** There is a clear positive correlation between the Metascore and the IMDb rating (r above 0.5). (correlation)
3. **Sequels do worse with audiences.** Sequels get lower audience scores than original films. (t-test)
4. **Genre matters.** Audience scores differ between genres: horror lowest, drama and biography highest. (ANOVA)
5. **The critics' score predicts the audience score best.** In our model, it is a stronger predictor than length, genre or sequel status. (linear regression)

## Data

### How we chose the films
We selected the films with a fixed rule, using IMDb.

**Years:** 2018, 2019, 2022, 2023, 2024 and 2025. We left out 2020 and 2021 because COVID-19 restrictions disrupted cinema attendance and box-office results.

**A film is eligible if it:**
- is classified as a movie on IMDb,
- was released in one of the selected years,
- has at least 50,000 IMDb user votes (so that a rating is not based on a handful of votes).

**For each year we took:**
- the 20 highest-rated eligible films (IMDb audience rating), and
- the 20 lowest-rated eligible films.

Ties: the film with more IMDb votes comes first; remaining ties are broken by ascending IMDb ID.

| Year | Highest-rated | Lowest-rated | Total |
|---|---|---|---|
| 2018 | 20 | 20 | 40 |
| 2019 | 20 | 20 | 40 |
| 2022 | 20 | 20 | 40 |
| 2023 | 20 | 20 | 40 |
| 2024 | 20 | 20 | 40 |
| 2025 | 20 | 20 | 40 |
| **Total** | **120** | **120** | **240** |

**Why this rule:** it gives a wide range of audience ratings, so we can study how audience opinion relates to critics' scores, length, genre and sequel status.

### Sources

| Information | Source |
|---|---|
| Film selection, title, year, genre, length, audience rating, number of votes | IMDb |
| Critics' score (Metascore, 0-100) | Metacritic, via the OMDb API |
| Budget and box office | Wikipedia (the film's infobox, copied as shown) |
| Sequel yes/no | IMDb ID-based lookup prepared by Paweł with ChatGPT assistance, followed by a review of flagged classifications |

### How we collected it

The data was collected automatically with a Python script developed by Paweł with ChatGPT assistance (collection date: 19 Dec 2026). This differs from the brief, which asks for manual collection. The raw result is
\`data/films_all.csv\` (240 films), committed unchanged.

**Sequel classification:** Paweł prepared a predefined lookup with ChatGPT assistance, mapping each film's unique IMDb ID to its sequel classification. The lookup also included a flag for potentially ambiguous cases.

**Checked by hand:** The automatic lookup flagged 20 films as uncertain, and three additional potential prequels were identified for review. Paweł reviewed all 23 films using the following rule:
- \`yes\` = sequel, prequel or spin-off of an existing film franchise.
- \`no\` = original film, remake or reboot.

The review resulted in 11 classification changes, while 12 classifications remained unchanged. The original values, reviewed classifications and explanatory notes are recorded in \`data/sequel_check.csv\`.

**Missing data:** all 240 films stay in the raw file. Cleaning happens in `load_data()` in `tools.py`, which removes films without a Metascore
(38 films). That leaves 202 films for the analysis.

### Limitations of the selection

- We chose the films by their audience rating, the same variable we study. The data has two groups (highly rated and poorly rated) and no films rated between about 6.1 and 7.1, so moderately rated films are missing.
- The 50,000-vote threshold means only popular films are included.
- The results cannot be generalised to all films.

## How to run it

```
pip install -r requirements.txt
streamlit run app.py
```

The Keras network lives in `keras_part.ipynb` and runs on your own computer (or Google Colab), not on the website. Install TensorFlow locally with `pip install tensorflow`; it is deliberately not in `requirements.txt`.



## Who did what

| Member | Work |
|---|---|
| Hubert | |
| Malcolm | |
| Paweł | |
