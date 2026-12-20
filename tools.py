"""tools.py - our data and our helper functions.

load_data() reads the raw file data/films_all.csv (240 films, collected from IMDb,
Metacritic via OMDb and Wikipedia) and returns one clean table. app.py and
keras_part.ipynb both use it, so the website and the notebook see the same data.
"""
import math
import re

import pandas as pd

RAW_FILE = "data/films_all.csv"
SEQUEL_CHECK_FILE = "data/sequel_check.csv"     # Paweł's hand check of 23 doubtful films (separator ";")

# IMDb lists the genres of a film in ALPHABETICAL order ("Action, Adventure, Sci-Fi"),
# so the first genre is not the main one: almost every film would be "Action" or "Adventure".
# Instead we give each film ONE main genre with a fixed priority: the first genre from this
# list that the film has. Rarer, more distinctive genres come first.
GENRE_PRIORITY = ["Animation", "Horror", "Comedy", "Action", "Drama"]
GENRE_DUMMIES = ["Animation", "Horror", "Comedy", "Drama", "Other"]     # every main genre except "Action"

# The inputs of our models - the SAME list for app.py and keras_part.ipynb, so the comparison is fair.
# Not used on purpose: "group" (top-rated / bottom-rated). It was made FROM the audience score,
# so using it to predict the audience score would be cheating (information leakage).
FEATURES = ["critics_score", "length_minutes", "sequel"] + ["genre_" + genre for genre in GENRE_DUMMIES]
TARGET = "audience_score"


def main_genre(genres):
    """'Action, Comedy, Crime' -> 'Comedy' (the first genre of GENRE_PRIORITY the film has)."""
    film_genres = genres.split(", ")
    for genre in GENRE_PRIORITY:
        if genre in film_genres:
            return genre
    return "Other"                                   # e.g. documentaries, crime thrillers


def parse_usd(text):
    """A money text from Wikipedia -> a number of US dollars, or NaN if there is no dollar amount.

    "$150 million" -> 150000000        "$325–400 million" -> 362500000 (a range: we take the middle)
    "$880,000" -> 880000               "₩13.5 billion ($11.4 million)" -> 11400000 (the dollar figure in brackets)
    "$683.7 million (gross) $552.3 million (net)" -> 683700000 (two figures: we take the first one)
    "€3.5 million", "₹120 crore", empty -> NaN: no dollar amount. We do NOT convert other currencies
    ourselves, because the right exchange rate depends on the year and on who made the film.
    """
    if not isinstance(text, str):                      # an empty cell is NaN (a float), not a text
        return math.nan
    text = text.replace("USD$", "$").replace("US$", "$")
    # a "$" that is NOT part of another currency like "A$" (Australian dollar), then the number,
    # optionally "–" and a second number (a range), optionally "million" or "billion"
    match = re.search(r"(?<![A-Za-z])\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?[–−-]\s?\$?(\d[\d,]*(?:\.\d+)?))?\s*(million|billion)?", text)
    if match is None:
        return math.nan
    low = float(match.group(1).replace(",", ""))                         # "1,300" -> 1300.0
    high = float(match.group(2).replace(",", "")) if match.group(2) else low
    multiplier = {"million": 1_000_000, "billion": 1_000_000_000, None: 1}[match.group(3)]
    return (low + high) / 2 * multiplier


def load_data():
    """Read the raw data, clean it, return one clean table (a DataFrame)."""
    # 1. read the raw file, exactly as collected
    data = pd.read_csv(RAW_FILE)

    # 2. the same film twice -> keep one (we check by the IMDb ID, which is unique per film)
    data = data.drop_duplicates(subset="imdb_id")

    # 3. the critics' score must be a number; anything else (empty) becomes NaN
    data["metascore"] = pd.to_numeric(data["metascore"], errors="coerce")

    # 4. remove films without a Metascore: we cannot compare critics and audience without it.
    #    These are 38 films, mostly Indian films that Metacritic does not review (240 -> 202).
    data = data.dropna(subset=["metascore"])

    # 5. one scale for both scores: IMDb is 0-10, the Metascore is 0-100 -> IMDb x 10
    data["audience_score"] = (data["imdb_rating"] * 10).round(1)    # round: 8.4 * 10 = 84.00000000000001 in a computer
    data["critics_score"] = data["metascore"]

    # 6. how much the audience and the critics disagree on the same 0-100 scale
    #    (positive = the audience likes the film more than the critics do)
    data["disagreement"] = data["audience_score"] - data["critics_score"]

    # 7. sequel: the automatic lookup was wrong for some films (it missed prequels and spin-offs),
    #    so Paweł checked 23 doubtful films by hand. Here we replace the lookup's answer with his.
    #    Rule: yes = sequel, prequel or spin-off of a film franchise; no = original, remake or reboot.
    checked = pd.read_csv(SEQUEL_CHECK_FILE, sep=";")
    corrections = dict(zip(checked["imdb_id"], checked["sequel_checked"]))      # {"tt5814060": "yes", ...}
    data["sequel"] = data["imdb_id"].map(corrections).fillna(data["sequel"])    # no correction -> keep the old value

    #    then "yes"/"no" -> 1/0, so a model can use it
    data["sequel"] = (data["sequel"] == "yes").astype(int)

    # 8. budget and box office: text in many formats and currencies -> a number of US dollars.
    #    A missing value stays missing (NaN): we keep the film, because we do not need the money
    #    for our main question, and we do not invent a budget. Only the money chart skips these films.
    data["budget_usd"] = data["budget"].apply(parse_usd)
    data["box_office_usd"] = data["box_office"].apply(parse_usd)

    # 9. one main genre per film (see GENRE_PRIORITY above)
    data["main_genre"] = data["genre"].apply(main_genre)

    # 10. dummy variables for the main genre, so a model can use it (as pd.get_dummies in class).
    #     One column per genre with 1 = the film has this main genre. "Action" (the most common)
    #     gets no column: it is the reference genre, the other columns are compared with it.
    for genre in GENRE_DUMMIES:
        data["genre_" + genre] = (data["main_genre"] == genre).astype(int)

    # 11. readable names for the two groups of our selection rule
    data["group"] = data["category"].map({"highest": "top-rated by audience",
                                          "lowest": "bottom-rated by audience"})

    # 12. keep only the columns we use, in a readable order
    columns = ["title", "year", "group", "main_genre", "genre", "length_minutes", "sequel",
               "audience_score", "critics_score", "disagreement", "imdb_votes", "budget_usd", "box_office_usd"]
    columns += ["genre_" + genre for genre in GENRE_DUMMIES]
    return data[columns].reset_index(drop=True)
