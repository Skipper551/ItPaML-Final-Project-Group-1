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

TODO (#4): the selection rule agreed in #3, and why we chose it.

### Sources

TODO (#4): where each column comes from.

### How we collected it

TODO (#9): who collected which years, when, and anything that went wrong.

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
