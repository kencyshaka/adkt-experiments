
"""
Cold-start dataset visualisation pipeline for 6-line-per-student CSVs.
NO command-line arguments. Configure paths in the CONFIG section below.

Directory layout examples:
- You can point to folders that contain CSVs, or to specific CSV files.
- The script will walk each configured path and read all *.csv under it (non-recursive).

Each CSV is expected to encode multiple students, each in 6 lines:
  1) student_id
  2) length_of_submission (n)
  3) list_of_solution_id (comma-separated, len=n)
  4) list_of_question_id (comma-separated ints 0..49)
  5) list_of_pass_fail (comma-separated 0/1, len=n)
  6) list_of_errors (comma-separated; entry '0' or 'errA_errB' if multiple errors joined by '_')

Assignments are inferred from question_id:
  0–9→A1, 10–19→A2, 20–29→A3, 30–39→A4, 40–49→A5

Outputs (matplotlib only; one chart per figure; no explicit colors):
- Error Type:
  * error_long_tail.png
  * error_overlap_errors_x_questions.png
- Pass/Fail:
  * pass_fail_per_assignment.png
  * pass_fail_per_question.png
  * first_vs_overall.png
- Interactions / Coverage:
  * students_per_assignment.png
  * students_per_question.png
  * coverage_students_assignments.png (+ CSV of 1/0 coverage)
  * coverage_students_questions.png (+ CSV of 1/0 coverage)

Figures are saved for each (semester, split), for combined-by-split across semesters,
and for overall combined, under OUTPUT_ROOT.
"""

# -----------------------------
# CONFIG: EDIT THESE PATHS
# -----------------------------
# Map of semesters → splits → list of paths (folders or CSV files).
# Put your actual absolute or relative paths here.
SEMESTER_SPLITS = {
    "Fall": {
        "train": ["/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Fall/439/train_502_set.csv"],   # folder with *.csv or a single CSV path
        "val":   ["/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Fall/439/val_502_set.csv"],
        "test":  ["/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Fall/439/test_502_set.csv"],
    },
    "Spring": {
        "train": ["/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Spring/439/train_502_set.csv"],
        "val":   ["/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Spring/439/val_502_set.csv"],
        "test":  ["/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Spring/439/test_502_set.csv"],
    },
}

# Where to dump all figures
OUTPUT_ROOT = "/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/figures_cold_start"
# Limit heatmaps to top-N most active students (None = show all)
TOP_N_STUDENTS = None  # set to None to disable

# Error label mapping (key=raw error id string, value=readable name)
ERROR_MAP = {
    "0": "0", # "No error",
    "1": "1", #'ID' expected",
    "5": "2", # "Missing return statement",
    "2": "3", # "Illegal start of expression",
    "3": "4", # "Not a statement",
    "4": "5", # "Cannot find symbol: variable",
    "6": "6", # "Incompatible types",
    "11": "7", # "Reached end of file while parsing",
   
}

# -----------------------------
# No need to edit below
# -----------------------------
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from typing import List, Dict, Tuple
from pathlib import Path
ASSIGNMENT_MAP = {i: f"A{1 + (i // 10)}" for i in range(50)}
ASSIGNMENT_LIST = [f"A{i}" for i in range(1, 6)]
QUESTION_LIST = list(range(50))  # internal ids 0..49
QUESTION_DISPLAY = [q+1 for q in QUESTION_LIST]  # labels 1..50

def save_figure_all_formats(fig, out_path_base):
    """
    Save matplotlib figure in PNG, EPS, and PDF formats.
    """
    fig.savefig(str(out_path_base) + ".png", dpi=150)
    fig.savefig(str(out_path_base) + ".eps", dpi=150)
    fig.savefig(str(out_path_base) + ".pdf", dpi=150)
    plt.close(fig)

def parse_student_block(lines: List[str]) -> pd.DataFrame:
    sid = lines[0].strip()
    try:
        n = int(lines[1].strip().split(',')[0])
    except Exception:
        n = int(lines[1].strip())
    solutions = [x for x in lines[2].strip().split(',') if x != ""]
    questions = [int(x) for x in lines[3].strip().split(',') if x != ""]
    passes = [int(x) for x in lines[4].strip().split(',') if x != ""]
    error_fields = [x for x in lines[5].strip().split(',') if x != ""]

    m = min(n, len(solutions), len(questions), len(passes), len(error_fields))
    solutions = solutions[:m]; questions = questions[:m]; passes = passes[:m]; error_fields = error_fields[:m]

    rows = []
    for idx in range(m):
        qid = questions[idx]
        assignment = ASSIGNMENT_MAP.get(qid, None)
        raw = error_fields[idx]
        errs = ["0"] if raw == "" else raw.split('_')  # include "0"
        rows.append({
            "student_id": sid,
            "order_index": idx,
            "solution_id": solutions[idx],
            "question_id": qid,
            "assignment": assignment,
            "is_correct": passes[idx],
            "errors": errs
        })
    df = pd.DataFrame(rows)
   # print(df['errors'].tolist())
    return df

def load_6line_csv(csv_path: Path) -> pd.DataFrame:
    text = csv_path.read_text().strip().splitlines()
    dfs = []
    for i in range(0, len(text), 6):
        block = text[i:i+6]
        if len(block) < 6:
            continue
        df_block = parse_student_block(block)
        dfs.append(df_block)
    if not dfs:
        return pd.DataFrame(columns=["student_id","order_index","solution_id","question_id","assignment","is_correct","errors"])
    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values(["student_id","order_index"]).reset_index(drop=True)
    return df

def load_paths(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        P = Path(p)
        if P.is_dir():
            csvs = sorted(P.glob("*.csv"))
            for c in csvs:
                frames.append(load_6line_csv(c))
        elif P.is_file() and P.suffix.lower()==".csv":
            frames.append(load_6line_csv(P))
    if not frames:
        return pd.DataFrame(columns=["student_id","order_index","solution_id","question_id","assignment","is_correct","errors"])
    return pd.concat(frames, ignore_index=True)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ---------- Error plots ----------
def error_label(eid: str) -> str:
    return ERROR_MAP.get(eid, eid)

def plot_error_long_tail(df: pd.DataFrame, out_dir: Path):
    all_errors = []
    for errs in df["errors"]:
        if isinstance(errs, list):
            all_errors.extend([str(e) for e in errs if str(e) != ""])
    counter = Counter(all_errors)
    # Save CSV
    counts_df = pd.DataFrame(sorted(counter.items(), key=lambda x: x[1], reverse=True), columns=["error_id","count"])
    counts_df["label"] = counts_df["error_id"].map(error_label)
    counts_df.to_csv(out_dir / "error_long_tail_counts.csv", index=False)

    fig, ax = plt.subplots(figsize=(14, 5))
    if not counts_df.empty:
        ax.bar(range(len(counts_df)), counts_df["count"].values)
        ax.set_xticks(range(len(counts_df)))
        ax.set_xticklabels(counts_df["label"].values, rotation=90)
        ax.set_ylabel("Frequency")
        ax.set_xlabel("Error Type")
        ax.set_title("Error Type Long-Tail Distribution (including '0' = No error)")
    else:
        ax.set_title("Error Type Long-Tail Distribution (no errors found)")
    fig.tight_layout(); 
    save_figure_all_formats(fig, out_dir / "error_long_tail")

def plot_error_overlap_errors_x_questions(df: pd.DataFrame, out_dir: Path):
    error_set = sorted({str(e) for errs in df["errors"] if isinstance(errs, list) for e in errs if str(e) != ""})
    if not error_set:
        # write empty CSV and plot placeholder
        pd.DataFrame().to_csv(out_dir / "error_overlap_errors_x_questions.csv", index=False)
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.set_title("Error Occurrence: Error Types × Questions (no errors found)")
        fig.tight_layout(); save_figure_all_formats(fig, out_dir / "error_overlap_errors_x_questions")
        return

    mat = np.zeros((len(error_set), len(QUESTION_LIST)), dtype=int)
    e2i = {e:i for i,e in enumerate(error_set)}
    for _, row in df.iterrows():
        q = row["question_id"]
        if not isinstance(row["errors"], list):
            continue
        for e in row["errors"]:
            e = str(e)
            if e != "":
                mat[e2i[e], q] += 1

    # Save CSV (rows=error_id, cols=question 1..50)
    mat_df = pd.DataFrame(mat, index=[error_label(e) for e in error_set], columns=QUESTION_DISPLAY)
    mat_df.index.name = "error_label"
    mat_df.to_csv(out_dir / "error_overlap_errors_x_questions.csv")

    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(mat, aspect="auto", interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Frequency")
    ax.set_yticks(range(len(error_set)))
    ax.set_yticklabels([error_label(e) for e in error_set])
    ax.set_xticks(range(len(QUESTION_LIST)))
    ax.set_xticklabels(QUESTION_DISPLAY, rotation=90)
    ax.set_title("Error Occurrence: Error Types × Questions (1–50)")
    ax.set_xlabel("Question index (1–50)"); ax.set_ylabel("Error Type")
    fig.tight_layout(); save_figure_all_formats(fig, out_dir / "error_overlap_errors_x_questions")

def plot_error_overlap_errors_x_assignments(df: pd.DataFrame, out_dir: Path):
    error_set = sorted({str(e) for errs in df["errors"] if isinstance(errs, list) for e in errs if str(e) != ""})
    if not error_set:
        pd.DataFrame().to_csv(out_dir / "error_overlap_errors_x_assignments.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.set_title("Error Occurrence: Error Types × Assignments (no errors found)")
        fig.tight_layout(); save_figure_all_formats(fig, out_dir / "error_overlap_errors_x_assignments")
        return

    mat = np.zeros((len(error_set), len(ASSIGNMENT_LIST)), dtype=int)
    e2i = {e:i for i,e in enumerate(error_set)}
    a2i = {a:i for i,a in enumerate(ASSIGNMENT_LIST)}
    for _, row in df.iterrows():
        a = row["assignment"]
        if not isinstance(row["errors"], list):
            continue
        for e in row["errors"]:
            e = str(e)
            if e != "":
                mat[e2i[e], a2i[a]] += 1

    # Save CSV
    mat_df = pd.DataFrame(mat, index=[error_label(e) for e in error_set], columns=ASSIGNMENT_LIST)
    mat_df.index.name = "error_label"
    mat_df.to_csv(out_dir / "error_overlap_errors_x_assignments.csv")

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat, aspect="auto", interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Frequency")
    ax.set_yticks(range(len(error_set)))
    ax.set_yticklabels([error_label(e) for e in error_set])
    ax.set_xticks(range(len(ASSIGNMENT_LIST)))
    ax.set_xticklabels(ASSIGNMENT_LIST)
    ax.set_title("Error Occurrence: Error Types × Assignments (A1–A5)")
    ax.set_xlabel("Assignment"); ax.set_ylabel("Error Type")
    fig.tight_layout(); 
    save_figure_all_formats(fig, out_dir / "error_overlap_errors_x_assignments")

# ---------- Pass/Fail ----------
def plot_pass_fail_per_assignment(df: pd.DataFrame, out_dir: Path):
    grp = df.groupby("assignment")["is_correct"].agg(["sum","count"]).reindex(ASSIGNMENT_LIST)
    grp["fails"] = grp["count"] - grp["sum"]
    grp.rename(columns={"sum":"passes"}, inplace=True)
    grp.to_csv(out_dir / "pass_fail_per_assignment.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    idx = np.arange(len(grp.index))
    ax.bar(idx, grp["passes"].values, label="Pass")
    ax.bar(idx, grp["fails"].values, bottom=grp["passes"].values, label="Fail")
    ax.set_xticks(idx); ax.set_xticklabels(grp.index)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_title("Pass/Fail per Assignment (stacked)"); ax.set_ylabel("Interactions")
    ax.legend()
    fig.tight_layout(); save_figure_all_formats(fig, out_dir / "pass_fail_per_assignment")

def plot_pass_fail_per_question(df: pd.DataFrame, out_dir: Path):
    grp = df.groupby("question_id")["is_correct"].agg(["sum","count"]).reindex(QUESTION_LIST)
    grp["fails"] = grp["count"] - grp["sum"]
    grp.rename(columns={"sum":"passes"}, inplace=True)
    # Save with columns labelled 1..50
    save_df = grp.copy()
    save_df.index = QUESTION_DISPLAY
    save_df.index.name = "question_index_1based"
    save_df.to_csv(out_dir / "pass_fail_per_question.csv")

    fig, ax = plt.subplots(figsize=(16, 5))
    idx = np.arange(len(grp.index))
    ax.bar(idx, grp["passes"].values, label="Pass")
    ax.bar(idx, grp["fails"].values, bottom=grp["passes"].values, label="Fail")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_xticks(idx); ax.set_xticklabels(QUESTION_DISPLAY, rotation=90)
    ax.set_title("Pass/Fail per Question (stacked)"); ax.set_ylabel("Interactions")
    ax.legend()
    fig.tight_layout(); save_figure_all_formats(fig, out_dir / "pass_fail_per_question")

def plot_first_vs_overall(df: pd.DataFrame, out_dir: Path):
    """
    Single stacked bar (100%) comparing First vs Overall.
    """
    df_sorted = df.sort_values(["student_id","question_id","order_index"])
    first = df_sorted.groupby(["student_id","question_id"]).first().reset_index()

    first_counts = first["is_correct"].value_counts()
    overall_counts = df["is_correct"].value_counts()

    first_tot = max(1, sum(first_counts))
    overall_tot = max(1, sum(overall_counts))

    vals = [
        [first_counts.get(1,0)/first_tot, first_counts.get(0,0)/first_tot],   # First
        [overall_counts.get(1,0)/overall_tot, overall_counts.get(0,0)/overall_tot] # Overall
    ]

    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(6,5))
    categories = ["Correct","Fail"]
    labels = ["First","Overall"]
    colors = ["tab:green","tab:red"]

    idx = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for i, cat in enumerate(categories):
        ax.bar(labels, [v[i] for v in vals], bottom=bottom, label=cat, color=colors[i])
        bottom += [v[i] for v in vals]

    # annotate percentages
    for j, (corr, fail) in enumerate(vals):
        ax.text(j, corr/2, f"{corr*100:.0f}%", ha="center", va="center", color="white", fontsize=10)
        ax.text(j, corr + fail/2, f"{fail*100:.0f}%", ha="center", va="center", color="black", fontsize=10)

    ax.set_ylim(0,1); ax.set_ylabel("Share of attempts")
    ax.set_title("First vs Overall — % stacked bar")
    ax.legend()
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "first_vs_overall_singlebar")
    plt.close(fig)

def plot_first_vs_overall_by_assignment(df: pd.DataFrame, out_dir: Path):
    """
    100% stacked bars (recommended) showing share of Correct/Fail for First vs Overall, per assignment.
    Also writes first/overall counts to CSV (as before).
    """
    ASSIGNMENTS = [f"A{i}" for i in range(1, 6)]

    # compute counts
    out_records = []
    for a in ASSIGNMENTS:
        sub = df[df["assignment"] == a]
        sub_sorted = sub.sort_values(["student_id","question_id","order_index"])
        first = sub_sorted.groupby(["student_id","question_id"]).first().reset_index()

        fc = int(first["is_correct"].value_counts().get(1,0))
        ff = int(first["is_correct"].value_counts().get(0,0))
        oc = int(sub["is_correct"].value_counts().get(1,0))
        of = int(sub["is_correct"].value_counts().get(0,0))

        out_records.append({"assignment": a,
                            "first_correct": fc, "first_fail": ff,
                            "overall_correct": oc, "overall_fail": of})
    df_out = pd.DataFrame(out_records)
    df_out.to_csv(out_dir / "first_vs_overall_by_assignment.csv", index=False)

    # ----- OPTION A (recommended): 100% stacked bars for First and Overall -----
    import numpy as np
    import matplotlib.pyplot as plt

    idx = np.arange(len(ASSIGNMENTS))

    # Percentages
    first_tot = (df_out["first_correct"] + df_out["first_fail"]).replace(0, 1)
    overall_tot = (df_out["overall_correct"] + df_out["overall_fail"]).replace(0, 1)

    first_corr_pct = df_out["first_correct"] / first_tot
    first_fail_pct = df_out["first_fail"] / first_tot
    overall_corr_pct = df_out["overall_correct"] / overall_tot
    overall_fail_pct = df_out["overall_fail"] / overall_tot

    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.4
    # First attempts (left bars)
    ax.bar(idx - width/2, first_corr_pct, width, label="First Correct", color="tab:green")
    ax.bar(idx - width/2, first_fail_pct, width, bottom=first_corr_pct, label="First Fail", color="tab:red")

    # Overall attempts (right bars)
    ax.bar(idx + width/2, overall_corr_pct, width, label="Overall Correct", color="mediumseagreen")
    ax.bar(idx + width/2, overall_fail_pct, width, bottom=overall_corr_pct, label="Overall Fail", color="lightcoral")

    # Add % labels inside bars
    for i, (c, f) in enumerate(zip(first_corr_pct, first_fail_pct)):
        ax.text(i - width/2, c/2, f"{c*100:.0f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(i - width/2, c + f/2, f"{f*100:.0f}%", ha="center", va="center", color="black", fontsize=9)
    for i, (c, f) in enumerate(zip(overall_corr_pct, overall_fail_pct)):
        ax.text(i + width/2, c/2, f"{c*100:.0f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(i + width/2, c + f/2, f"{f*100:.0f}%", ha="center", va="center", color="black", fontsize=9)

    # Formatting
    ax.set_xticks(idx)
    ax.set_xticklabels(ASSIGNMENTS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of attempts")
    ax.set_title("First vs Overall by Assignment — 100% stacked (vertical)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)

    # Legend outside to the right
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "first_vs_overall_by_assignment_pct_vertical")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    # First attempts (left bars)
    ax.barh(idx - 0.2, first_corr_pct, 0.4, label="First Correct", color="tab:green")
    ax.barh(idx - 0.2, first_fail_pct, 0.4, left=first_corr_pct, label="First Fail", color="tab:red")

    # Overall attempts (right bars)
    ax.barh(idx + 0.2, overall_corr_pct, 0.4, label="Overall Correct", color="mediumseagreen")
    ax.barh(idx + 0.2, overall_fail_pct, 0.4, left=overall_corr_pct, label="Overall Fail", color="lightcoral")

    # Add labels inside bars
    for i, (c, f) in enumerate(zip(first_corr_pct, first_fail_pct)):
        ax.text(c/2, i - 0.2, f"{c*100:.0f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(c + f/2, i - 0.2, f"{f*100:.0f}%", ha="center", va="center", color="black", fontsize=9)
    for i, (c, f) in enumerate(zip(overall_corr_pct, overall_fail_pct)):
        ax.text(c/2, i + 0.2, f"{c*100:.0f}%", ha="center", va="center", color="white", fontsize=9)
        ax.text(c + f/2, i + 0.2, f"{f*100:.0f}%", ha="center", va="center", color="black", fontsize=9)

    # Formatting
    ax.set_yticks(idx)
    ax.set_yticklabels(ASSIGNMENTS)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of attempts")
    ax.set_title("First vs Overall by Assignment — 100% stacked (horizontal)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)

    # Legend moved outside to the right
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "first_vs_overall_by_assignment_pct_horizontal")
    plt.close(fig)

# ---------- Interactions / Coverage ----------
def plot_students_per_assignment(df: pd.DataFrame, out_dir: Path):
    s = df.groupby("assignment")["student_id"].nunique().reindex(ASSIGNMENT_LIST)
    s.to_csv(out_dir / "students_per_assignment.csv", header=["unique_students"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(s.index)), s.values)
    ax.set_xticks(range(len(s.index))); ax.set_xticklabels(s.index)
    ax.set_title("Number of Students per Assignment"); ax.set_ylabel("Students")
    fig.tight_layout(); save_figure_all_formats(fig, out_dir / "students_per_assignment")
    plt.close(fig)

def plot_students_per_question(df: pd.DataFrame, out_dir: Path):
    s = df.groupby("question_id")["student_id"].nunique().reindex(QUESTION_LIST)
    s.index = QUESTION_DISPLAY
    s.index.name = "question_index_1based"
    s.to_csv(out_dir / "students_per_question.csv", header=["unique_students"])
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.bar(range(len(s.index)), s.values)
    ax.set_xticks(range(len(s.index))); ax.set_xticklabels(s.index, rotation=90)
    ax.set_title("Number of Students per Question (1–50)"); ax.set_ylabel("Students")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout(); save_figure_all_formats(fig, out_dir / "students_per_question")
    plt.close(fig)

def _apply_top_n(bin_pivot: pd.DataFrame) -> pd.DataFrame:
    if TOP_N_STUDENTS is None:
        return bin_pivot
    # Keep top-N by total activity
    tmp = bin_pivot.copy()
    tmp["__sum__"] = tmp.sum(axis=1)
    tmp = tmp.sort_values("__sum__", ascending=False).drop(columns="__sum__")
    return tmp.head(TOP_N_STUDENTS)

def plot_coverage_students_assignments(df: pd.DataFrame, out_dir: Path):
    # Build counts (NOT binary) pivot: students × assignments
    pivot = (
        df.groupby(["student_id", "assignment"])
          .size()
          .reset_index(name="cnt")
          .pivot(index="student_id", columns="assignment", values="cnt")
          .reindex(columns=ASSIGNMENT_LIST)
          .fillna(0)
          .astype(int)
    )

    # Save FULL counts matrix to CSV
    save_df = pivot.copy()
    save_df.index.name = "student_id"
    save_df.to_csv(out_dir / "coverage_students_assignments_counts_full.csv")

    # Rank students by total attempts; keep top-N for heatmap
    heat_df = pivot.copy()
    heat_df["__sum__"] = heat_df.sum(axis=1)
    heat_df = heat_df.sort_values("__sum__", ascending=False).drop(columns="__sum__")
    if TOP_N_STUDENTS is not None:
        heat_df = heat_df.head(TOP_N_STUDENTS)

    # Plot frequency heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(heat_df.values, aspect="auto", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, label="Attempt count")
    ax.set_xticks(range(len(heat_df.columns)))
    ax.set_xticklabels(heat_df.columns)
    ax.set_yticks([])  # too many students to label
    title_suffix = f" — top-{TOP_N_STUDENTS}" if TOP_N_STUDENTS is not None else ""
    ax.set_title(f"Frequency Heatmap: Students × Assignments (attempt counts){title_suffix}")
    ax.set_xlabel("Assignments")
    ax.set_ylabel("Students (sorted by total attempts)")
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "coverage_students_assignments_counts")
    plt.close(fig)


def plot_coverage_students_questions(df: pd.DataFrame, out_dir: Path):
    # Build counts (NOT binary) pivot: students × questions (0..49)
    pivot = (
        df.groupby(["student_id", "question_id"])
          .size()
          .reset_index(name="cnt")
          .pivot(index="student_id", columns="question_id", values="cnt")
          .reindex(columns=QUESTION_LIST)
          .fillna(0)
          .astype(int)
    )

    # Save FULL counts matrix to CSV with 1..50 headers (for analysis/reproducibility)
    save_df = pivot.copy()
    save_df.columns = [c + 1 for c in save_df.columns]  # 1..50 labels
    save_df.index.name = "student_id"
    save_df.to_csv(out_dir / "coverage_students_questions_counts_full.csv")

    # Rank students by total attempts; keep top-N for the heatmap to remain readable
    heat_df = pivot.copy()
    heat_df["__sum__"] = heat_df.sum(axis=1)
    heat_df = heat_df.sort_values("__sum__", ascending=False).drop(columns="__sum__")
    if TOP_N_STUDENTS is not None:
        heat_df = heat_df.head(TOP_N_STUDENTS)

    # Plot frequency heatmap
    fig, ax = plt.subplots(figsize=(16, 6))
    im = ax.imshow(heat_df.values, aspect="auto", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, label="Attempt count")
    ax.set_xticks(range(len(heat_df.columns)))
    ax.set_xticklabels(QUESTION_DISPLAY, rotation=90)  # show 1..50 on x-axis
    ax.set_yticks([])  # too many students to label
    title_suffix = f" — top-{TOP_N_STUDENTS}" if TOP_N_STUDENTS is not None else ""
    ax.set_title(f"Frequency Heatmap: Students × Questions (attempt counts){title_suffix}")
    ax.set_xlabel("Question index (1–50)")
    ax.set_ylabel("Students (sorted by total attempts)")
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "coverage_students_questions_counts")
    plt.close(fig)

def plot_attempts_per_student_boxplot(df: pd.DataFrame, out_dir: Path):
    """
    Boxplot: for each assignment A1..A5, distribution of attempts per student.
    Assumes every student is included (0 if no attempts for that assignment).
    Saves the per-student-by-assignment table to CSV.
    """
    # All students
    all_students = np.sort(df["student_id"].unique())

    # Pivot: students × assignments = attempt counts
    counts = (
        df.groupby(["student_id", "assignment"])
          .size()
          .reset_index(name="attempts")
          .pivot(index="student_id", columns="assignment", values="attempts")
          .reindex(index=all_students, columns=ASSIGNMENT_LIST)  # ensure all students & A1..A5
          .fillna(0)
          .astype(int)
    )
    counts.index.name = "student_id"
    counts.to_csv(out_dir / "attempts_per_student_per_assignment.csv")

    # Build boxplot data in A1..A5 order (each column is a per-student vector)
    data = [counts[a].values for a in ASSIGNMENT_LIST]
    labels = ASSIGNMENT_LIST

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, patch_artist=True, showfliers=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Attempts per student")
    ax.set_title("Distribution of Attempts per Student by Assignment (zeros included)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "attempts_per_student_boxplot")
    plt.close(fig)

def plot_errors_per_student_boxplot(df: pd.DataFrame, out_dir: Path, top_k: int = 8):
    """
    Boxplot: per-student counts for the top-K error types (K=8 by default).
    Every student appears for every selected error; zeros padded if the student never made that error.
    Writes per-student count CSVs and a combined long-form table.
    """
    # All students
    all_students = np.sort(df["student_id"].unique())

    # Flatten error tokens (strings, include "0")
    all_errs = []
    for errs in df["errors"]:
        if isinstance(errs, list):
            all_errs.extend([str(e) for e in errs if str(e) != ""])

    from collections import Counter
    counts = Counter(all_errs)

    # Handle empty edge-case
    if not counts:
        pd.DataFrame(columns=["error_id", "label", "count"]).to_csv(out_dir / "top_errors.csv", index=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_title("Per-Student Error Distribution (no errors found)")
        fig.tight_layout()
        save_figure_all_formats(fig, out_dir / "errors_per_student_boxplot")
        plt.close(fig)
        return

    # Top-K error IDs (keep "0" if present)
    top = [eid for eid, _ in counts.most_common(top_k)]
    pd.DataFrame(
        [{"error_id": eid, "label": ERROR_MAP.get(eid, eid), "count": counts[eid]} for eid in top]
    ).to_csv(out_dir / "top_errors.csv", index=False)

    # Build per-student counts for each selected error (pad zeros for all students)
    # First aggregate raw counts per (student, error)
    per_student_err = {}
    for eid in top:
        per_student_err[eid] = Counter()

    for _, row in df.iterrows():
        sid = row["student_id"]
        if isinstance(row["errors"], list):
            for e in row["errors"]:
                e = str(e)
                if e in per_student_err:
                    per_student_err[e][sid] += 1

    # Convert to aligned numpy arrays with zero padding
    data = []
    labels = []
    long_rows = []
    for eid in top:
        c = per_student_err[eid]
        # Build vector aligned to all_students
        vec = np.array([c.get(sid, 0) for sid in all_students], dtype=int)
        data.append(vec)
        labels.append(f"{ERROR_MAP.get(eid, eid)}")
        # Save per-student counts for this error
        pd.DataFrame({"student_id": all_students, "count": vec}).to_csv(
            out_dir / f"errors_per_student_counts_err_{eid}.csv", index=False
        )
        # For combined long-form CSV
        for sid, val in zip(all_students, vec):
            long_rows.append({"error_id": eid, "error_label": ERROR_MAP.get(eid, eid), "student_id": sid, "count": val})

    pd.DataFrame(long_rows).to_csv(out_dir / "errors_per_student_counts_topK_long.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(max(10, 1.2 * len(labels)), 5))
    ax.boxplot(data, patch_artist=True, showfliers=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Error count per student")
    ax.set_title(f"Per-Student Error Distribution — Top {top_k} Error Types (zeros included)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    save_figure_all_formats(fig, out_dir / "errors_per_student_boxplot")
    plt.close(fig)

# ---------- Orchestration ----------
def run_all_plots_for_df(df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_error_long_tail(df, out_dir)
    plot_error_overlap_errors_x_questions(df, out_dir)
    plot_error_overlap_errors_x_assignments(df, out_dir)
    plot_pass_fail_per_assignment(df, out_dir)
    plot_pass_fail_per_question(df, out_dir)
    plot_first_vs_overall(df, out_dir)
    plot_first_vs_overall_by_assignment(df, out_dir)
    plot_students_per_assignment(df, out_dir)
    plot_students_per_question(df, out_dir)
    plot_coverage_students_assignments(df, out_dir)
    plot_coverage_students_questions(df, out_dir)
    plot_attempts_per_student_boxplot(df, out_dir)
    plot_errors_per_student_boxplot(df, out_dir, top_k=8)

def main():
    output_root = Path(OUTPUT_ROOT); output_root.mkdir(parents=True, exist_ok=True)

    combined_all = []
    combined_by_split: Dict[str, List[pd.DataFrame]] = {}

    for semester, splits in SEMESTER_SPLITS.items():
        for split, paths in splits.items():
            df = load_paths(paths)
            combined_all.append(df)
            combined_by_split.setdefault(split, []).append(df)
            out_dir = output_root / semester / split
            run_all_plots_for_df(df, out_dir)

    # Combined by split across semesters
    for split, list_of_dfs in combined_by_split.items():
        if list_of_dfs:
            df_split = pd.concat(list_of_dfs, ignore_index=True)
            run_all_plots_for_df(df_split, output_root / f"_combined_by_split_{split}")

    # Combined across everything
    if combined_all:
        df_all = pd.concat(combined_all, ignore_index=True)
        run_all_plots_for_df(df_all, output_root / "_combined_all")

if __name__ == "__main__":
    main()
