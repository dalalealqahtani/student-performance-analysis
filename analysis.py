"""
Student performance analysis (synthetic data for training).

Reads the dataset, prints descriptive statistics, compares sections,
measures how weekly study hours relate to the final exam score, and
saves a table and a figure in the outputs/ folder.

Usage:
    python analysis.py                      # uses data/student-performance-demo.csv
    python analysis.py path/to/file.csv     # any file with the same columns
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

DEFAULT_DATA = Path("data") / "student-performance-demo.csv"
OUTPUT_DIR = Path("outputs")
NUMERIC = ["study_hours", "attendance_pct", "quiz_avg", "final_exam"]
PASS_MARK = 60


def load_data(path: Path) -> pd.DataFrame:
    """Read the CSV and check that every expected column is there."""
    df = pd.read_csv(path)
    missing = {"student_id", "section", *NUMERIC} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation, min and max of each numeric column."""
    return df[NUMERIC].agg(["mean", "std", "min", "max"]).round(2)


def by_section(df: pd.DataFrame) -> pd.DataFrame:
    """Number of students, average final score and pass rate per section."""
    grouped = df.groupby("section")["final_exam"]
    table = pd.DataFrame({
        "students": grouped.size(),
        "final_mean": grouped.mean().round(2),
        "pass_rate_%": (grouped.apply(lambda s: (s >= PASS_MARK).mean()) * 100).round(1),
    })
    return table


def study_effect(df: pd.DataFrame) -> dict:
    """Pearson correlation and a straight-line fit: final_exam = slope * study_hours + intercept."""
    x, y = df["study_hours"].to_numpy(), df["final_exam"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    return {"r": round(float(r), 3), "r2": round(float(r ** 2), 3),
            "slope": round(float(slope), 2), "intercept": round(float(intercept), 2)}


def plot_study_vs_final(df: pd.DataFrame, fit: dict, path: Path) -> None:
    """Scatter plot of study hours against the final exam, with the fitted line."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["study_hours"], df["final_exam"], s=18, alpha=0.7)
    xs = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 50)
    ax.plot(xs, fit["slope"] * xs + fit["intercept"], linewidth=2)
    ax.set_xlabel("Weekly study hours")
    ax.set_ylabel("Final exam score (out of 100)")
    ax.set_title(f"Study hours vs final exam (r = {fit['r']}, n = {len(df)})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA
    df = load_data(data_path)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"Students: {len(df)}\n")
    print("Descriptive statistics:\n", describe(df), "\n", sep="")

    sections = by_section(df)
    print("By section:\n", sections, "\n", sep="")
    sections.to_csv(OUTPUT_DIR / "summary_by_section.csv")

    fit = study_effect(df)
    print(f"Study hours vs final exam: r = {fit['r']}, R^2 = {fit['r2']}")
    print(f"Each extra weekly study hour goes with {fit['slope']} more points on the final (on average).")
    print("This is a correlation in synthetic data, not proof of cause and effect.")
    plot_study_vs_final(df, fit, OUTPUT_DIR / "study_vs_final.png")
    print(f"\nSaved: {OUTPUT_DIR / 'summary_by_section.csv'} and {OUTPUT_DIR / 'study_vs_final.png'}")


if __name__ == "__main__":
    main()
