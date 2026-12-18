"""Film sampling and CSV export for Python 3.10+.

Install with: python -m pip install pandas requests beautifulsoup4
IMDb ratings come from https://data.imdb.com/non-commercial-datasets/
and are intended for personal, non-commercial use.
"""

import gzip
import logging
import os
import pathlib
import re
import time
from datetime import date
from io import BytesIO
from typing import ClassVar
from urllib.parse import quote, unquote, urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup, SoupStrainer
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class FilmDataCollector:
    """Collect Wikipedia financials, IMDb ratings and automatic Metacritic scores.

    Call collect_all(), optionally import_metascores(path), then export_csv().
    validate_data() reports problems without deleting films. Collection errors
    and validation issues are available in errors.
    """

    BASE_URL = "https://en.wikipedia.org"
    YEAR_URL = BASE_URL + "/wiki/{year}_in_film"
    BOMBS_URL = BASE_URL + "/wiki/List_of_biggest_box-office_bombs"
    EXTRA_URL = "https://www.boxofficemojo.com/year/world/{year}/"
    RATINGS_URL = "https://datasets.imdbws.com/title.ratings.tsv.gz"
    YEARS: ClassVar[list[int]] = [2018, 2019, 2022, 2023, 2024, 2025]
    HITS_PER_YEAR = 10
    FLOPS_PER_YEAR = 10

    COLUMNS: ClassVar[list[str]] = [
        "title",
        "year",
        "genre",
        "length_minutes",
        "category",
        "budget",
        "box_office",
        "imdb_rating",
        "metascore",
        "wiki_url",
        "imdb_url",
        "metacritic_url",
        "collection_date",
        "selection_url",
        "gross_rank",
        "estimated_loss_millions",
    ]

    # Box Office Mojo links to release groups, not Wikipedia articles.
    # These are the ambiguous names and spelling differences for extra hits.
    ARTICLE_NAMES: ClassVar[dict[str, str]] = {
        "Ready Player One": "Ready Player One (film)",
        "The Grinch": "The Grinch (film)",
        "Bumblebee": "Bumblebee (film)",
        "Fast & Furious Presents: Hobbs & Shaw": "Hobbs & Shaw",
        "Ne Zha": "Ne Zha (2019 film)",
        "It: Chapter Two": "It Chapter Two",
        "Pokémon: Detective Pikachu": "Detective Pikachu (film)",
        "The Captain": "The Captain (2019 film)",
        "Moon Man": "Moon Man (2022 film)",
        "Uncharted": "Uncharted (film)",
        "Sonic the Hedgehog 2": "Sonic the Hedgehog 2 (film)",
        "Black Adam": "Black Adam (film)",
        "Elvis": "Elvis (2022 film)",
        "The Bad Guys": "The Bad Guys (film)",
        "Lighting up the Stars": "Lighting Up the Stars",
        "Bullet Train": "Bullet Train (film)",
        "The Little Mermaid": "The Little Mermaid (2023 film)",
        "Elemental": "Elemental (2023 film)",
        "Lost in the Stars": "Lost in the Stars (2022 film)",
        "Yolo": "YOLO (film)",
        "Pegasus 2": "Pegasus 2 (film)",
        "Successor": "Successor (2024 film)",
        "Twisters": "Twisters (film)",
        "It Ends with Us": "It Ends with Us (film)",
        "Mission: Impossible - The Final Reckoning": "Mission: Impossible – The Final Reckoning",
        "Dead to Rights": "Dead to Rights (film)",
        "The Housemaid": "The Housemaid (2025 film)",
        "Sinners": "Sinners (2025 film)",
    }

    def __init__(
        self,
        years: list[int],
        hits_per_year: int = HITS_PER_YEAR,
        flops_per_year: int = FLOPS_PER_YEAR,
        output_dir: str = "data/raw",
        request_delay: float = 1.0,
        *,
        imdb_ratings_path: str | None = None,
        omdb_api_key: str | None = None,
    ) -> None:
        """Configure the sample. Optionally supply a local title.ratings.tsv.gz."""
        if not years or any(y not in self.YEARS for y in years):
            raise ValueError(f"Choose one or more years from {self.YEARS}")
        if min(hits_per_year, flops_per_year, request_delay) < 0 or not (
            hits_per_year + flops_per_year
        ):
            raise ValueError("Counts and delay must be nonnegative. Select at least one film.")
        self.years = list(dict.fromkeys(years))
        self.hits_per_year = hits_per_year
        self.flops_per_year = flops_per_year
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.request_delay = request_delay
        self.imdb_ratings_path = imdb_ratings_path
        self.films = pd.DataFrame(columns=self.COLUMNS)
        self.errors = []
        self.session = requests.Session()
        self.session.headers["User-Agent"] = (
            "FilmDataCollector/1.0 (student film research; Python requests)"
        )
        retries = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        self._tables = {}
        self._details = {}
        self._urls = {}
        self.metadata = {}
        self._ratings = None
        self._omdb_key = (omdb_api_key or os.getenv("OMDB_API_KEY", "")).strip()
        self._omdb_cache = {}

    def _warn(self, source, message):
        self.errors.append({"source": source, "message": str(message)})
        logger.warning("%s: %s", source, message)

    def _download(self, url):
        time.sleep(self.request_delay)
        response = self.session.get(url, timeout=(10, 60))
        response.raise_for_status()
        return response.content

    def _table(self, url, *headers):
        """Locate a ranking table by header text and cache it across years."""
        if url not in self._tables:
            page = BeautifulSoup(
                self._download(url),
                "html.parser",
                from_encoding="utf-8",
                parse_only=SoupStrainer("table"),
            )
            for table in page.find_all("table"):
                first = table.find("tr")
                if first and all(h in first.get_text(" ", strip=True).lower() for h in headers):
                    self._tables[url] = table
                    break
            else:
                raise ValueError(f"Missing table with headers {headers} at {url}")
        return self._tables[url]

    @staticmethod
    def _text(cell):
        """Remove citations but keep the original amount, currency and range."""
        for note in cell.select("sup, style, .sortkey"):
            note.decompose()
        for br in cell.select("br"):
            br.replace_with(" ")
        return " ".join(cell.get_text().split())

    def get_top_grossing_films(self, year: int, limit: int = 10) -> pd.DataFrame:
        """Use Wikipedia first and extend its ranking only when necessary."""
        url = self.YEAR_URL.format(year=year)
        table = self._table(url, "rank", "title", "worldwide")
        rows = []
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            if len(cells) < 2 or not self._text(cells[0]).isdigit():
                continue
            link = cells[1].find("a", href=True)
            if link:
                rows.append(
                    {
                        "title": self._text(link),
                        "year": year,
                        "category": "hit",
                        "wiki_url": urljoin(url, link["href"]),
                        "selection_url": url,
                        "gross_rank": int(self._text(cells[0])),
                    }
                )
        if not rows:
            raise ValueError(f"No films found at {url}")
        rows.sort(key=lambda row: row["gross_rank"])
        if limit > len(rows):
            url = self.EXTRA_URL.format(year=year)
            try:
                table = self._table(url, "rank", "release group", "worldwide")
                last_rank = rows[-1]["gross_rank"]
                for tr in table.find_all("tr"):
                    cells = tr.find_all("td")
                    if len(cells) < 2 or not cells[0].text.strip().isdigit():
                        continue
                    rank = int(cells[0].text.strip())
                    if rank <= last_rank or rank > limit:
                        continue
                    title = self._text(cells[1])
                    article = self.ARTICLE_NAMES.get(title, title)
                    slug = quote(article.replace(" ", "_"), safe=":(),&!*'-_")
                    rows.append(
                        {
                            "title": title,
                            "year": year,
                            "category": "hit",
                            "wiki_url": f"{self.BASE_URL}/wiki/{slug}",
                            "selection_url": url,
                            "gross_rank": rank,
                        }
                    )
            except (requests.RequestException, ValueError) as exc:
                self._warn(url, exc)
        return pd.DataFrame(rows).sort_values("gross_rank").head(limit).reset_index(drop=True)

    def get_box_office_bombs(self, year: int, limit: int = 10) -> pd.DataFrame:
        """Rank nominal losses by midpoint in millions. Break ties by title."""
        table = self._table(self.BOMBS_URL, "title", "year", "estimated loss")
        headings = table.find("tr").find_all(["th", "td"])
        # The first column under 'Estimated loss' is nominal, the second adjusted.
        loss_index = next(i for i, h in enumerate(headings) if "estimated loss" in h.text.lower())
        rows = []
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            if len(cells) <= loss_index or self._text(cells[1]) != str(year):
                continue
            link = cells[0].find("a", href=True)
            raw = self._text(cells[loss_index])
            numbers = re.findall(r"\d+(?:\.\d+)?", raw.replace(",", ""))
            if not link or not numbers:
                self._warn(year, f"Check loss or article link for {self._text(cells[0])}")
                continue
            midpoint = sum(map(float, numbers)) / len(numbers)
            rows.append(
                {
                    "title": self._text(link),
                    "year": year,
                    "category": "flop",
                    "wiki_url": urljoin(self.BOMBS_URL, link["href"]),
                    "selection_url": self.BOMBS_URL,
                    "estimated_loss_millions": raw,
                    "midpoint": midpoint,
                }
            )
        columns = [
            "title",
            "year",
            "category",
            "wiki_url",
            "selection_url",
            "estimated_loss_millions",
            "midpoint",
        ]
        result = pd.DataFrame(rows, columns=columns)
        return (
            result.sort_values(["midpoint", "title"], ascending=[False, True])
            .head(limit)
            .drop(columns="midpoint")
            .reset_index(drop=True)
        )

    def select_films(self, year: int) -> pd.DataFrame:
        """Keep hits first, then unique flops, then further worldwide grossers."""
        target = self.hits_per_year + self.flops_per_year
        selected, names, urls = [], set(), set()

        def add(candidates, count):
            for film in candidates.to_dict("records"):
                if count <= 0:
                    break
                name = film["title"].casefold()
                url = unquote(film["wiki_url"]).split("#")[0]
                if name in names or url in urls:
                    continue
                names.add(name)
                urls.add(url)
                selected.append(film)
                self._urls[name, year] = film["wiki_url"]
                count -= 1

        if self.hits_per_year:
            add(self.get_top_grossing_films(year, self.hits_per_year), self.hits_per_year)
        if self.flops_per_year:
            add(self.get_box_office_bombs(year, target), self.flops_per_year)
        if len(selected) < target:
            add(self.get_top_grossing_films(year, target), target - len(selected))
        if len(selected) != target:
            self._warn(year, f"Only {len(selected)} of {target} unique films available")
        return pd.DataFrame(selected)

    @staticmethod
    def _wiki_metascore(page):
        """Use an explicit score out of 100 in a paragraph citing Metacritic."""
        links = []
        for a in page.select('a[href*="metacritic.com/movie/"]'):
            match = re.match(r"https?://(?:www\.)?metacritic\.com/movie/([^/?#]+)", a["href"])
            if match:
                links.append("https://www.metacritic.com/movie/" + match.group(1) + "/")
        if not links:
            return None, None
        for paragraph in page.find_all("p"):
            text = " ".join(paragraph.get_text(" ", strip=True).split())
            match = re.search(
                r"\bMetacritic\b[^.!?]{0,150}?\bscore of (\d{1,3})\s*(?:out of|/)\s*100\b",
                text,
                re.I,
            )
            if match and int(match[1]) <= 100:
                return int(match[1]), links[0]
        return None, links[0] if len(set(links)) == 1 else None

    def get_metascore(self, imdb_id: str) -> int | None:
        """Get a Metascore by IMDb title ID from OMDb, if configured."""
        if not self._omdb_key or not re.fullmatch(r"tt\d+", imdb_id):
            return None
        if imdb_id in self._omdb_cache:
            return self._omdb_cache[imdb_id]
        time.sleep(self.request_delay)
        try:
            response = self.session.get(
                "https://www.omdbapi.com/",
                params={"apikey": self._omdb_key, "i": imdb_id},
                timeout=(10, 30),
            )
            if response.status_code in (401, 403, 429):
                self._omdb_key = ""
                self._warn(imdb_id, "OMDb authorization or quota error. Pausing OMDb lookups.")
                return None
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError):
            # Avoid logging exception URLs containing the API key.
            self._warn(imdb_id, "OMDb request failed")
            return None
        if not isinstance(data, dict):
            return None
        if data.get("Response") == "False":
            if re.search(r"key|limit|quota", str(data.get("Error")), re.I):
                self._omdb_key = ""
                self._warn(imdb_id, "Check your OMDb key or quota.")
            return None
        if data.get("imdbID") != imdb_id:
            return None
        raw = str(data.get("Metascore", "")).strip()
        score = int(raw) if re.fullmatch(r"\d{1,3}", raw) and int(raw) <= 100 else None
        self._omdb_cache[imdb_id] = score
        return score

    def fill_metascores(self, frame: pd.DataFrame | None = None) -> int:
        """Fill only missing scores in place. Return the number filled."""
        if frame is None:
            frame = self.films
        frame["metacritic_url"] = frame["metacritic_url"].astype(object)
        count = 0
        for idx, row in frame[frame["metascore"].isna()].iterrows():
            url = row["wiki_url"]
            if pd.isna(url) or not str(url).startswith(self.BASE_URL + "/wiki/"):
                continue
            info = self._film_info(url)
            score = info.get("metascore")
            if score is None and self._omdb_key:
                match = re.search(r"/title/(tt\d+)", str(row["imdb_url"]))
                if match:
                    score = self.get_metascore(match[1])
            if score is not None:
                frame.at[idx, "metascore"] = score
                count += 1
            if pd.isna(row["metacritic_url"]) and info.get("metacritic_url"):
                frame.at[idx, "metacritic_url"] = info["metacritic_url"]
        return count

    def _film_info(self, wiki_url):
        """Read both financial fields and the IMDb link in one request."""
        if wiki_url in self._details:
            return self._details[wiki_url]

        info = {"budget": None, "box_office": None, "imdb_id": None}
        try:
            page = BeautifulSoup(self._download(wiki_url), "html.parser", from_encoding="utf-8")
        except requests.RequestException as exc:
            self._warn(wiki_url, exc)
            self._details[wiki_url] = info
            return info

        info["metascore"], info["metacritic_url"] = self._wiki_metascore(page)
        fields = {"budget": "budget", "box office": "box_office"}
        for row in page.select("table.infobox tr"):
            if row.th and row.td:
                label = self._text(row.th).casefold()
                if label in fields:
                    info[fields[label]] = self._text(row.td) or None

        # Ignore references to other films, e.g. a citation about a sequel.
        ids = set()
        for link in page.select('a[href*="imdb.com/title/"]'):
            if link.find_parent(["cite", "sup"]) or link.find_parent(class_="references"):
                continue
            match = re.fullmatch(
                r"https?://(?:www\.)?imdb\.com/title/(tt\d+)/?(?:[?#].*)?", link["href"]
            )
            if match:
                ids.add(match.group(1))
        # Map the alternative Wikipedia link to the IMDb ratings ID for Zootopia 2.
        if wiki_url.endswith("/Zootopia_2") and ids == {"tt31187839"}:
            ids = {"tt26443597"}
        if len(ids) == 1:
            info["imdb_id"] = ids.pop()
        else:
            self._warn(wiki_url, "Missing or ambiguous IMDb ID")
        self._details[wiki_url] = info
        return info

    def get_financial_data(self, wiki_url: str) -> dict:
        """Return the displayed budget and box office, with citations removed."""
        info = self._film_info(wiki_url)
        return {"budget": info["budget"], "box_office": info["box_office"]}

    def get_imdb_rating(self, title: str, year: int) -> float | None:
        """Look up a selected film by its IMDb ID in the official ratings TSV."""
        key = (title.strip().casefold(), year)
        if key not in self._urls:
            self.select_films(year)
        if key not in self._urls:
            self._warn(title, f"No selected film with this title in {year}")
            return None
        imdb_id = self._film_info(self._urls[key])["imdb_id"]
        if not imdb_id:
            return None
        if self._ratings is None:
            try:
                source = self.imdb_ratings_path or BytesIO(self._download(self.RATINGS_URL))
                self._ratings = pd.read_csv(
                    source,
                    sep="\t",
                    compression="gzip",
                    usecols=["tconst", "averageRating"],
                    index_col="tconst",
                    na_values=[r"\N"],
                )["averageRating"]
            except (OSError, EOFError, ValueError, requests.RequestException) as exc:
                self._warn(self.imdb_ratings_path or self.RATINGS_URL, exc)
                self._ratings = pd.Series(dtype=float)  # Do not retry for each film.
        rating = self._ratings.get(imdb_id)
        return float(rating) if pd.notna(rating) else None

    BASICS_URL = "https://datasets.imdbws.com/title.basics.tsv.gz"

    def fill_metadata(self, frame: pd.DataFrame) -> None:
        """Stream IMDb once per batch, keeping only the requested title IDs."""
        ids = frame["imdb_url"].astype("string").str.extract(r"/title/(tt\d+)", expand=False)
        wanted = {key.encode() for key in ids.dropna().unique() if key not in self.metadata}
        if wanted:
            try:
                with self.session.get(self.BASICS_URL, stream=True, timeout=(10, 120)) as response:
                    response.raise_for_status()
                    with gzip.GzipFile(fileobj=response.raw) as stream:
                        columns = stream.readline().decode().strip().split("\t")
                        runtime = columns.index("runtimeMinutes")
                        genre = columns.index("genres")
                        for line in stream:
                            key = line.partition(b"\t")[0]
                            if key not in wanted:
                                continue
                            fields = line.decode().rstrip("\r\n").split("\t")
                            minutes, tags = fields[runtime], fields[genre]
                            self.metadata[key.decode()] = {
                                "length_minutes": int(minutes) if minutes.isdigit() else None,
                                "genre": tags.replace(",", ", ") if tags != r"\N" else None,
                            }
                            wanted.remove(key)
                            if not wanted:
                                break
            except (OSError, EOFError, ValueError, IndexError, requests.RequestException) as exc:
                self._warn(self.BASICS_URL, exc)
        for column in ("genre", "length_minutes"):
            values = ids.map(lambda key: self.metadata.get(key, {}).get(column))
            if column in frame:
                values = values.where(values.notna(), frame[column])
            frame[column] = values.astype("Int64" if column == "length_minutes" else "string")

    def collect_year(self, year: int) -> pd.DataFrame:
        """Collect and enrich a single year."""
        result = self._collect_year(year)
        if not result.empty:
            self.fill_metadata(self.films)
            return self.films[self.films["year"] == year].reset_index(drop=True)
        return result

    def _collect_year(self, year: int) -> pd.DataFrame:
        if year not in self.years:
            raise ValueError(f"{year} is outside the configured years {self.years}")
        try:
            sample = self.select_films(year)
        except (requests.RequestException, ValueError) as exc:
            self._warn(year, exc)
            return pd.DataFrame(columns=self.COLUMNS)

        rows = []
        for film in sample.to_dict("records"):
            url = film["wiki_url"]
            film.update(self.get_financial_data(url))
            film["imdb_rating"] = self.get_imdb_rating(film["title"], year)
            imdb_id = self._film_info(url)["imdb_id"]
            film["imdb_url"] = f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else None
            film["metascore"] = film["metacritic_url"] = None
            film["collection_date"] = date.today().isoformat()
            rows.append(film)

        result = pd.DataFrame(rows, columns=self.COLUMNS)
        result["length_minutes"] = result["length_minutes"].astype("Int64")
        result["gross_rank"] = result["gross_rank"].astype("Int64")
        result["metascore"] = result["metascore"].astype("Int64")
        # Refresh automated fields without erasing manual entries for the same film.
        previous = self.films[self.films["year"] == year].set_index("wiki_url")
        if not previous.empty:
            for column in ("metascore", "metacritic_url"):
                result[column] = result["wiki_url"].map(previous[column])
        self.fill_metascores(result)
        other = self.films[self.films["year"] != year]
        self.films = result.copy() if other.empty else pd.concat([other, result], ignore_index=True)
        return result

    def collect_all(self) -> pd.DataFrame:
        """Collect every assigned year, continuing if one source is unavailable."""
        for year in self.years:
            self._collect_year(year)
        self.fill_metadata(self.films)
        return self.films

    def import_metascores(self, filepath: str) -> None:
        """Update matching rows from title,year,metascore[,metacritic_url]."""
        manual = pd.read_csv(filepath, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        required = {"title", "year", "metascore"}
        if not required.issubset(manual.columns):
            raise ValueError(f"Missing columns: {sorted(required - set(manual.columns))}")
        manual["key"] = manual["title"].str.strip().str.casefold()
        manual["year"] = manual["year"].str.strip()
        if manual.duplicated(["key", "year"]).any():
            raise ValueError("Duplicate title and year in the Metacritic file")
        titles = self.films["title"].str.strip().str.casefold()
        for row in manual.to_dict("records"):
            value = row["metascore"].strip()
            if not value:
                continue
            match = (titles == row["key"]) & (self.films["year"].astype(str) == row["year"])
            if match.sum() != 1:
                self._warn(row["title"], f"No unique match in {row['year']}")
                continue
            score = pd.to_numeric(value, errors="coerce")
            if not (0 <= score <= 100 and float(score).is_integer()):
                self._warn(row["title"], f"Invalid Metascore: {value}")
                continue
            self.films.loc[match, "metascore"] = int(score)
            url = row.get("metacritic_url", "").strip()
            if url:
                self.films.loc[match, "metacritic_url"] = url

    @staticmethod
    def _duplicates(frame):
        names = frame["title"].astype(str).str.strip().str.casefold()
        urls = frame["wiki_url"].fillna("").map(unquote)
        return frame.assign(title=names).duplicated(["title", "year"], keep=False) | (
            urls.ne("") & urls.duplicated(keep=False)
        )

    def validate_data(self) -> list[dict]:
        """Report data issues without dropping rows. Repeated checks replace old issues."""
        issues = []

        def report(source, message):
            issues.append({"stage": "validation", "source": source, "message": message})

        target = self.hits_per_year + self.flops_per_year
        for year in self.years:
            count = int((self.films["year"] == year).sum())
            if count != target:
                report(year, f"Expected {target} films, found {count}")

        duplicates = self._duplicates(self.films)
        for duplicate, (_, row) in zip(duplicates, self.films.iterrows()):
            source = f"{row['title']} ({row['year']})"
            if duplicate:
                report(source, "Duplicate film")
            if pd.isna(row["year"]) or row["year"] not in self.years:
                report(source, "Unexpected year")
            if pd.isna(row["category"]) or row["category"] not in ("hit", "flop"):
                report(source, "Invalid category")
            missing = [
                field
                for field in self.COLUMNS
                if field not in ("gross_rank", "estimated_loss_millions")
                and (pd.isna(row[field]) or not str(row[field]).strip())
            ]
            if missing:
                report(source, "Missing: " + ", ".join(missing))
            for field, maximum in (("imdb_rating", 10), ("metascore", 100)):
                if field in missing:
                    continue
                value = pd.to_numeric(row[field], errors="coerce")
                if not 0 <= value <= maximum or (field == "metascore" and value % 1):
                    report(source, f"Invalid {field}: {row[field]}")

        self.errors = [e for e in self.errors if e.get("stage") != "validation"] + issues
        return issues

    def export_csv(self) -> None:
        """Write one UTF-8 CSV per collected year. Empty cells represent missing data."""
        for year, group in self.films.groupby("year"):
            path = self.output_dir / f"films_{year}.csv"
            group.to_csv(path, index=False, encoding="utf-8")
            logger.info("Wrote %d films to %s", len(group), path)

    @staticmethod
    def combine_csv_files(
        input_dir: str = "data/raw",
        output_file: str = "data/processed/films.csv",
    ) -> pd.DataFrame:
        """Combine only films_YYYY.csv files. Reject inconsistent or duplicate rows."""
        paths = sorted(pathlib.Path(input_dir).glob("films_[0-9][0-9][0-9][0-9].csv"))
        if not paths:
            raise FileNotFoundError(f"No yearly film CSVs in {input_dir}")
        frames = []
        for path in paths:
            frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
            if set(frame.columns) != set(FilmDataCollector.COLUMNS):
                raise ValueError(f"Inconsistent columns in {path}")
            if not frame["year"].eq(int(path.stem[-4:])).all():
                raise ValueError(f"Wrong release year in {path}")
            frames.append(frame[FilmDataCollector.COLUMNS])
        combined = pd.concat(frames, ignore_index=True)
        duplicates = FilmDataCollector._duplicates(combined)
        if duplicates.any():
            raise ValueError(f"Duplicate films: {combined.loc[duplicates, 'title'].tolist()}")
        for column in ("metascore", "gross_rank"):
            combined[column] = combined[column].astype("Int64")
        output = pathlib.Path(output_file)
        output.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output, index=False, encoding="utf-8")
        return combined


if __name__ == "__main__":
    collector = FilmDataCollector(years=FilmDataCollector.YEARS)
    collector.collect_all()
    collector.export_csv()
    print(f"Saved {len(collector.films)} films in {collector.output_dir}")
    if not collector.films.empty:
        collector.combine_csv_files()
    for issue in collector.validate_data():
        print(issue["source"], issue["message"])
