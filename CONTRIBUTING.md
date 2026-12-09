# How we work

Our team rules for the final project. The lecturer's brief decides **what** the project must contain; this file is about **how** the three of us work together to get there.

Team: Malcolm (project manager, repository owner), Hubert, Paweł.

## 1. Dates

| When | What |
|---|---|
| 11 Dec | README has our question, hypothesis and data plan, committed **before** we collect any data (GitHub records the date) |
| 15 Dec | At least 100 films collected and in `data/` |
| **18 Dec** | **Our own deadline: everything finished.** Website live, Keras notebook runs top to bottom, `results/` uploaded |
| 19 to 20 Dec | Buffer only: test the live site in a private window, fix, rehearse. No new features |
| 20 Dec, 23:59 | Official hand-in on Blackboard: repository link and website link |
| 22 Dec | Presentation: 10 minutes, then 5 minutes of questions |

## 2. Where things happen

- **Issues** are our tasks. Every issue has one lead (the assignee), a due date in the text and a milestone. If it isn't an issue, it isn't planned.
- **The Project board** shows where everything is. Move your own card to **In Progress** when you start and to **Review** when your pull request is open. Cards move to **Done** by themselves when the issue closes.
- **Microsoft Teams** is for talking: questions, decisions, review requests. Decisions that change the plan are also written as a comment on the issue, so nobody misses them.
- If you are stuck for more than a day, say so in Teams and comment on the issue. Being stuck is fine; being silent is not.

## 3. Git workflow: one branch per issue

- Nobody commits to `main`. It is protected: changes only arrive through a reviewed pull request.
- One branch per issue, starting with its number: `4-readme-question`, `12-load-data`.
- Commit small and often, with a message that says what changed: `Convert Metascore and IMDb rating to 0-100`. Each of us needs **at least 3 commits spread over the project**; the lecturer grades the history, so do not save everything for the last night.
- When the work is done: update your branch from `main`, run `streamlit run app.py` locally, then open a pull request into `main`. Write `Closes #<issue number>` in the description so the issue closes when it merges.
- We squash-merge, and the branch is deleted automatically after merging.

## 4. Review before merge

Every pull request needs one approval from a teammate who did not write it. GitHub enforces this. The reviewer:

1. Checks out the branch and runs it (`streamlit run app.py`, and the notebook if it changed).
2. Reads every changed line and asks the author about anything unclear.
3. Approves only when it runs **and** they could explain the code themselves.
4. **The reviewer merges, not the author.**

This is also our preparation for the questions part: the lecturer will ask each of us to explain a teammate's code. Reply to review requests within 24 hours, and rotate reviewers so everyone reviews everyone.

## 5. AI tools

- AI is allowed (Claude, ChatGPT, Copilot). The rule: **you must be able to explain every line before it is merged.** "The AI wrote it" is not an answer in the questions part.
- The reviewer may ask "what does this line do?" about any line. If the author cannot answer, the pull request waits.
- Prefer the style we learned in class over clever code we cannot explain.
- When the AI gets something wrong (a wrong function, an invented column, the wrong test or loss), post it in Teams with how you noticed. We need at least one good example for the "Is our result real?" section.

## 6. Code and files

| Path | What goes there |
|---|---|
| `app.py` | The website (started from the lecturer's `app_template.py`) |
| `tools.py` | `load_data()` and our helper functions. Every cleaning step has a comment saying what it does and why |
| `keras_part.ipynb` | Part I: the Keras network. Runs on our computers or Colab, never on the website |
| `requirements.txt` | streamlit, pandas, numpy, scikit-learn, scipy, matplotlib, pillow. **Never tensorflow** |
| `data/` | The raw film data as `.csv` |
| `results/` | Made by the notebook: `keras_learning_curve.png`, `keras_results.json`, `keras_model.keras` |

- Names are lowercase and exact: `data/` is not `Data/` on the server.
- `app.py` and `keras_part.ipynb` use the same features, `test_size` and `random_state`, so the comparison is fair.
- Before merging anything that touches the notebook: Kernel, Restart and Run All must finish without errors.
- Privacy: first names only on the website. Film data only, nothing about real people beyond what is public about the films.

## 7. Definition of done

An issue is done only when:

- its pull request is reviewed and merged into `main`,
- the app still runs locally and on the live site,
- the README is updated if the work changed the data, the method or who did what,
- the lead can explain every line of it.

## 8. Presentation

- We present from the website, top to bottom, in its six sections. No slides.
- Each of us speaks for about 3 minutes; the split is decided in Sprint 3.
- At least one timed rehearsal before 20 Dec.
- 10 minutes before class, open the website and wake it up if needed. Plan B: the repository on a laptop, run locally.
