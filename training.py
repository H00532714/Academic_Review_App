"""Rebuild the app assets with python training.py path/to/cleaned.csv."""
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
TARGET = "Performance_Category"
CLASSES = ["Poor", "Average", "Good", "Excellent"]


def train(path):
    df = pd.read_csv(path, sep=None, engine="python")
    if df.isna().any().any() or set(df[TARGET]) != set(CLASSES):
        raise ValueError("Use a complete cleaned student dataset with the four performance categories.")
    x, y = df.drop(columns=TARGET), df[TARGET]
    fields = {}
    for k in x:
        if pd.api.types.is_numeric_dtype(x[k]):
            fields[k] = {"type": "integer" if pd.api.types.is_integer_dtype(x[k]) else "real",
                         "min": float(x[k].min()), "max": float(x[k].max())}
        else:
            fields[k] = {"type": "category", "options": sorted(x[k].unique().tolist())}
    prep = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(x.select_dtypes(exclude="number")))
    ], remainder="passthrough")
    forest = make_pipeline(prep, RandomForestClassifier(
        n_estimators=100, max_depth=10, criterion="entropy", random_state=2001, n_jobs=2))
    predictions = np.empty(len(y), dtype=object)
    for train_idx, test_idx in StratifiedKFold(10, shuffle=True, random_state=2001).split(x, y):
        forest.fit(x.iloc[train_idx], y.iloc[train_idx])
        predictions[test_idx] = forest.predict(x.iloc[test_idx])
    counts = confusion_matrix(y, predictions, labels=CLASSES).tolist()
    forest.fit(x, y)
    joblib.dump(forest, ROOT / "random_forest.joblib", compress=3)
    presets = {}
    for i, category in enumerate(CLASSES):
        sample = x.loc[y == category].iloc[0].to_dict()
        sample["Student_ID"] = int(x.Student_ID.median()) + i
        presets[f"Sample {i+1}"] = sample
    meta = {"classes": CLASSES, "fields": fields, "samples": presets, "validation": counts}
    (ROOT / "student_metadata.json").write_text(json.dumps(meta, indent=2))
    summary = df.groupby(["Grade_Level", TARGET], as_index=False).agg(
        Records=("Student_ID", "size"), Exam=("Final_Exam_Score", "sum"), Homework=("Homework_Completion_Rate", "sum"),
        Attendance=("Attendance_Rate", "sum"), Study=("Study_Hours_Per_Week", "sum"))
    summary.to_csv(ROOT / "cohort.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    train(parser.parse_args().csv)
