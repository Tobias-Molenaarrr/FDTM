# Predicting Student Failure

Can we predict who fails a course from background information alone,
and how much do earlier grades (G1, G2) help?

## Data
Download `student-por.csv` from the
[UCI Student Performance dataset](https://doi.org/10.24432/C5TG7T)
and put it in the same folder as the scripts.

## Run
    pip install numpy pandas matplotlib seaborn scikit-learn
    python model.py
    python extra.py

## Files
- `model.py`: main results, group check, class balance and model comparison figures
- `extra.py`: threshold and F1 spread figures

All scripts use seed 42. Tested with scikit-learn 1.9.1.
