# Student Grade Predictor

Predicting a student's final letter grade before the final exam, using attendance, week-7 and week-12 marks, coursework marks and the student's perceived difficulty of the course. Four classic scikit-learn classifiers are trained and compared against a majority-class baseline.

## Dataset

`data/student_grades.csv` contains 323 anonymous records collected by the team through a survey of students. There are no personal identifiers. Each row is one student in one course.

| Column | Meaning |
|---|---|
| `COURSE NAME` | Course name as typed by the respondent (free text, inconsistent spelling; not used by the models) |
| `ATTENDANCE` | Attendance figure reported by the student (capped at 50 during cleaning) |
| `7TH` | Mark obtained by week 7 |
| `12TH` | Mark obtained by week 12 |
| `COURSEWORK` | Coursework mark |
| `HOW HARD WAS THIS COURSE` | Numeric rating of perceived course difficulty |
| `FINAL GRADE` | Target. Either a letter grade or a numeric mark |

Numeric final marks are converted to letters with the scale used in the code:

| Mark | Grade | Mark | Grade |
|---|---|---|---|
| >= 96 | A+ | >= 66 | C+ |
| >= 91 | A | >= 61 | C |
| >= 86 | A- | >= 56 | C- |
| >= 81 | B+ | >= 51 | D+ |
| >= 76 | B | >= 46 | D |
| >= 71 | B- | >= 41 | D- |
| | | < 41 | F |

## Pipeline

`src/train_and_evaluate.py` runs these steps:

1. Load the CSV and strip whitespace from column names.
2. Clean: coerce numeric columns to numbers (bad values become missing), cap `ATTENDANCE` at 50, normalize `FINAL GRADE` (case, spaces, numeric-to-letter conversion), and drop rows whose grade is missing or invalid (for example `W`, `P`). 318 of the 323 rows remain.
3. Feature engineering: add `TOTAL_SCORE` = `7TH` + `12TH` + `COURSEWORK`. The six features are `ATTENDANCE`, `7TH`, `12TH`, `COURSEWORK`, `HOW_HARD`, `TOTAL_SCORE`.
4. Preprocess: mean imputation for missing feature values, label encoding of the grade (13 classes), an 80/20 train/test split with `random_state=0`, then standard scaling fitted on the training set only.
5. Train and evaluate the models below on the held-out test set.
6. Save the figures and the results table to `docs/`.

The split is stratified only when every grade class has at least 2 samples. In this dataset the grade `D-` occurs only once, so the script prints a message and falls back to a plain random split. Split sizes: 254 train, 64 test.

## Models compared

- Majority-class baseline (`DummyClassifier`, most frequent grade)
- Decision Tree (entropy criterion, max depth 5)
- Neural Network (`MLPClassifier`, default layers, max 10000 iterations)
- Naive Bayes (`GaussianNB`)
- Random Forest (100 trees, entropy criterion)

## Results

Produced by a real run of the script (also saved in `docs/results.md`). Test set size: 64, 13 grade classes.

| Model | Test accuracy |
|---|---|
| Majority-class baseline | 14.06% |
| Decision Tree | 31.25% |
| Neural Network (MLP) | 17.19% |
| Naive Bayes | 40.62% |
| Random Forest | 20.31% |

All four models beat the majority-class baseline of 14.06%, so the features carry some signal about the final grade. Naive Bayes scored highest at 40.62%, and the Decision Tree reached 31.25%. The MLP (17.19%) is only slightly above the baseline, and the Random Forest (20.31%) is modest. These numbers should be read with caution. The task has 13 fine-grained grade classes (A+ to F) and only 64 test samples, so one extra correct prediction moves accuracy by about 1.6 percentage points and the ranking between models is not statistically reliable. Adjacent grades (for example A and A+) are hard to separate, and the confusion matrix shows many errors fall between neighbouring grades.

Confusion matrix of the best model (Naive Bayes):

![Confusion matrix](docs/confusion_matrix.png)

Decision tree (the model has depth 5; the top 3 levels are drawn for readability, and split thresholds are on standardized features):

![Decision tree](docs/decision_tree.png)

## How to run

With a virtual environment:

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/train_and_evaluate.py
```

With Docker (no local Python needed):

```bash
docker run --rm -v "$(pwd):/app" -w /app python:3.12-slim sh -c "pip install -q -r requirements.txt && python src/train_and_evaluate.py"
```

The script prints the metrics and regenerates `docs/decision_tree.png`, `docs/confusion_matrix.png` and `docs/results.md`.

## Project structure

```
student-grade-predictor/
  README.md
  LICENSE
  .gitignore
  requirements.txt
  data/student_grades.csv
  src/train_and_evaluate.py
  docs/
    decision_tree.png
    confusion_matrix.png
    results.md
```

## Limitations

- Small dataset (318 usable rows) with 13 grade classes, some with very few samples (`D-` has one).
- A single train/test split with a fixed seed and no cross-validation, so the reported accuracies are noisy.
- No hyperparameter tuning; model settings are fixed.
- The course name is not used as a feature, even though difficulty and grading differ between courses.
- Self-reported survey data, so values may contain errors or inconsistencies.

## Credits

Team project (5 students) at AASTMT, Introduction to AI course.

## License

MIT. See `LICENSE`.
