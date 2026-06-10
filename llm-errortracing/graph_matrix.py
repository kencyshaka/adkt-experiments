import math
import ast
import os, re
from typing import Any, List, Set
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def _parse_label_element(elem: Any, error_dic) -> Set[int]:
    """Parse a single label element into a set of integer labels.

    Supports:
      - int (e.g. 2) -> {2}
      - str of int ("2") -> {2}
      - iterable of ints/strs (list/tuple/set) -> set of ints
      - stringified list/tuple like "[1,2]" or "1,2" -> parsed into ints
      - mapping via error_dic: if a token matches a key in error_dic, use its mapped value
    """
    if elem is None:
        return set()

    def _resolve_token(tok) -> int | None:
        # Try mapping via error_dic first (match both raw and string form)
        if error_dic is not None:
            # direct key
            if tok in error_dic:
                try:
                    return int(error_dic[tok])
                except Exception:
                    pass
            # stringified key
            try:
                sk = str(tok)
                if sk in error_dic:
                    return int(error_dic[sk])
            except Exception:
                pass
        # fallback to int coercion
        try:
            a = error_dic[int(tok)]
            return int(a)
        except Exception:
            return None

    # already an int (try mapping if applicable)
    if isinstance(elem, int):
        mapped = _resolve_token(elem)
        return {mapped} if mapped is not None else {elem}

    # already an iterable of ints/strs but not string
    if isinstance(elem, (list, tuple, set)):
        out = set()
        for x in elem:
            v = _resolve_token(x)
            if v is not None:
                out.add(v)
        return out

    # string handling
    if isinstance(elem, str):
        s = elem.strip()
        # If the string is a digit sequence separated by underscores like '1_2_3'
        if re.fullmatch(r"\d+(?:_\d+)+", s):
            parts = [p for p in re.split(r"_+", s) if p != '']
            out = set()
            for p in parts:
                v = _resolve_token(p)
                if v is not None:
                    out.add(v)
            return out

        # try literal eval for forms like "[1, 2]" or "('a','b')" or simple ints
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple, set)):
                return _parse_label_element(list(parsed), error_dic=error_dic)
            if isinstance(parsed, (int, float)):
                v = _resolve_token(parsed)
                return {v} if v is not None else set()
            if isinstance(parsed, str):
                # literal eval returned a string (e.g. "'err_name'"), try resolve
                v = _resolve_token(parsed)
                return {v} if v is not None else set()
        except Exception:
            # fallback: split on common non-digit/word delimiters (commas, pipes, spaces, semicolons)
            parts = [p for p in re.split(r"[^A-Za-z0-9_]+", s) if p != '']
            out = set()
            for p in parts:
                v = _resolve_token(p)
                if v is not None:
                    out.add(v)
            return out

    # unknown types - try to coerce / map
    v = _resolve_token(elem)
    return {v} if v is not None else set()


def _normalize_input_multilabel(y: Any, error_dic) -> List[Set[int]]:
    """Convert an array-like of label elements into a list of sets of ints.

    Each returned element is the set of error ids present for that sample.
    """
    # handle None
    out = []
    if y is None:
        return out

    # If the entire input is a string (e.g. '1_2_3') treat it as a single
    # label element rather than iterating characters.
    if isinstance(y, (str, bytes)):
        return [_parse_label_element(y, error_dic=error_dic)]

    # numpy scalar types should be treated as single elements as well
    try:
        import numpy as _np
        if isinstance(y, (_np.integer, _np.floating)):
            return [_parse_label_element(y, error_dic=error_dic)]
    except Exception:
        # numpy not available or check failed -- ignore
        pass

    # try to iterate over a sequence (list/ndarray/pandas.Series)
    try:
        for elem in y:
            # guard: if elem is a string we want to parse the whole string
            # (e.g. a CSV cell '1_2_3') so _parse_label_element handles it.
            out.append(_parse_label_element(elem, error_dic=error_dic))
    except TypeError:
        # fallback for non-iterable scalars
        out.append(_parse_label_element(y, error_dic=error_dic))

    return out

def preds_to_errorid_sets(preds, threshold=0.5, preserve_outer=True):
    """
    Convert prediction containers into sets of error ids.

    Args:
        preds: same accepted shapes as preds_to_errorid_strings
        threshold: numeric threshold to consider a value as positive
        preserve_outer: if preds is nested as a single-item outer list, preserve that wrapper

    Returns:
        list of sets (or wrapped list of sets if preserve_outer True and input had outer wrapper)
    """
    import numpy as _np

    def _row_to_set(row):
        a = _np.asarray(row).astype(float).ravel()
        return {i for i, v in enumerate(a) if v >= threshold}

    # Detect single-item outer wrapper
    if isinstance(preds, (list, tuple)) and len(preds) == 1:
        inner = preds[0]
        try:
            arr = _np.asarray(inner)
            if arr.ndim == 2:
                out = [_row_to_set(r) for r in arr]
            else:
                out = [_row_to_set(r) for r in inner]
        except Exception:
            out = [_row_to_set(r) for r in inner]
        return [out] if preserve_outer else out

    arr = _np.asarray(preds)
    if arr.ndim == 2:
        return [_row_to_set(row) for row in arr]

    return [_row_to_set(r) for r in preds]    

def filter_rows_by_index_range(rows, index_range, as_sets=False):
    """
    Filter each multilabel row (iterable of 0/1 floats) to only keep indices inside `index_range`.

    Args:
        rows: iterable of rows (each row is list/array-like of numeric 0/1 values)
        index_range: a range or iterable of integer indices to keep (e.g., range_1)
        as_sets: if True, return a list of sets of kept indices per row; otherwise return
                list of same-length rows with values zeroed outside index_range.

    Returns:
        If as_sets: list of sets (one per row) with indices from index_range where row value >= 0.5
        Else: list of lists where entries outside index_range are set to 0.0 (kept indices unchanged)
    """
    idx_set = set(index_range)

    def _process_row(row):
        a = np.asarray(row).astype(float).ravel()
        if as_sets:
            return {i for i, v in enumerate(a) if i in idx_set and v >= 0.5}
        else:
            out = a.copy()
            for i in range(out.shape[0]):
                if i not in idx_set:
                    out[i] = 0.0
            return out.tolist()

    return [_process_row(r) for r in rows]

def plot_errorid_confusion_grid(y_true, y_pred, error_dic,  max_error_id=9, per_row=5,
                                figsize_per_cell=(3.5, 3.5), cmap='Blues',
                                annotate_counts=True, save_path='errorid_cms_grid.png',
                                normalize=False):
    """
    Produce a grid of binary confusion matrices for error IDs 0..max_error_id (0 is pass).

    This function supports multilabel targets and predictions. Each entry in `y_true` or
    `y_pred` may be:
      - a single int label (e.g. 0, 1, 2)
      - an iterable of ints (e.g. [1,2])
      - a stringified list (e.g. "[1, 2]") or comma-separated string

    For each error id i we compute a binary confusion matrix where the positive class
    is "contains error i".

    Args:
      y_true, y_pred: sequences of labels (see above). Lengths must match.
      max_error_id: highest error id to plot (inclusive). Labels plotted are 0..max_error_id.
      per_row: number of plots per row
      figsize_per_cell: single cell size (width, height) in inches
      cmap: seaborn colormap
      annotate_counts: show raw counts in each CM cell
      save_path: output filename
      normalize: if True normalize rows (recall-style) before plotting
    Returns:
      metrics: dict mapping error_id -> {tp, fp, fn, tn, precision_pos, recall_pos, f1_pos, support_pos}
    """
    # normalize inputs into list-of-sets for membership tests
    # y_true_sets = _normalize_input_multilabel(y_true, error_dic=error_dic)
    # y_pred_sets = _normalize_input_multilabel(y_pred, error_dic=error_dic)

    y_true_sets = y_true
    y_pred_sets = y_pred

    if len(y_true_sets) != len(y_pred_sets):
        raise ValueError('y_true and y_pred must have the same length')

    # determine which error ids to show: from 0..max_error_id inclusive
    labels = list(range(0, max_error_id + 1))
    n_tiles = len(labels)
    ncols = per_row
    nrows = math.ceil(n_tiles / ncols)
    fig_w = ncols * figsize_per_cell[0]
    fig_h = nrows * figsize_per_cell[1]

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
    axes = np.array(axes).reshape(-1)  # flatten for easy indexing
    metrics = {}

    for idx, class_label in enumerate(labels):
        ax = axes[idx]
        # binary arrays: positive if the set contains the class_label
        y_t_bin = np.array([1 if class_label in s else 0 for s in y_true_sets], dtype=int)
        y_p_bin = np.array([1 if class_label in s else 0 for s in y_pred_sets], dtype=int)

        # confusion matrix: [[tn, fp],[fn, tp]]
        tn, fp, fn, tp = confusion_matrix(y_t_bin, y_p_bin, labels=[0, 1]).ravel()
        support_pos = int(tp + fn)
        cm = np.array([[tn, fp], [fn, tp]], dtype=float)
        if normalize:
            row_sums = cm.sum(axis=1, keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                cm_plot = np.divide(cm, row_sums, where=(row_sums != 0))
        else:
            cm_plot = cm

        sns.heatmap(cm_plot, annot=False, fmt='.2f' if normalize else 'd', cbar=False,
                    cmap=cmap, xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'],
                    ax=ax, vmin=0 if not normalize else 0, vmax=1 if normalize else None)

        # annotate raw counts
        if annotate_counts:
            ax.text(0.5, 0.2, f"{int(tn)}", color='darkred', ha='center', va='center', fontsize=10)
            ax.text(1.5, 0.2, f"{int(fp)}", color='black', ha='center', va='center', fontsize=10)
            ax.text(0.5, 1.2, f"{int(fn)}", color='black', ha='center', va='center', fontsize=10)
            ax.text(1.5, 1.2, f"{int(tp)}", color='darkred', ha='center', va='center', fontsize=10)

        ax.set_title(f"Confusion Matrix - ErrorID {class_label}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        # compute precision/recall/f1 for positive class
        p, r, f1, _ = precision_recall_fscore_support(y_t_bin, y_p_bin, labels=[0, 1], zero_division=0)
        metrics[class_label] = {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision_pos": float(p[1]), "recall_pos": float(r[1]), "f1_pos": float(f1[1]),
            "support_pos": int(support_pos)
        }

    # hide remaining axes if any
    for j in range(n_tiles, nrows * ncols):
        axes[j].axis('off')

    plt.tight_layout()
    _save_plot_variants(save_path, fig=fig, dpi=150)
    plt.close(fig)
    return metrics

def build_first_overall_from_df(df, error_dic, target_col='target_errors', pred_col='error_class',
                                user_col='user_id', problem_col='problem_id', assignment_id: int = None,
                                submission_ranges: dict = None, filter_by_problem_id: bool = False):
    """Build y_true/y_pred arrays for first-attempt and overall (all attempts) from a DataFrame.

    Assumptions about df columns:
      - target_col contains 0, int, list, or stringified list of error ids (multilabel)
      - pred_col contains predicted error id(s) in same formats
      - user_col, problem_col, attempt_col identify attempt rows and ordering

    Returns: (y_true_first, y_pred_first, y_true_overall, y_pred_overall)
      - first arrays: one entry per (user, problem) using the smallest attempt_no for that pair
      - overall arrays: flatten all attempts; each attempt produces one entry
    """
    # operate on a working copy so we can filter rows without mutating caller's df
    df_work = df.copy()
    # print(df_work[26:50])
    # Build first-attempt per (user, problem)
    # sort by user, problem, attempt
    sort_cols = [user_col, problem_col]
    for c in sort_cols:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not found in DataFrame")

    # If assignment_id provided and submission_ranges mapping given (or default),
    # filter rows by a submission/attempt range. This supports selection rules like:
    # 487 -> submissions 11-20, 439 -> 1-10, etc.
    
        # optionally interpret the same low/high as a problem_id range filter
        if filter_by_problem_id:
            if assignment_id is not None:
                if submission_ranges is None:
                    submission_ranges = {
                        487: (11, 20),
                        439: (1, 10),
                        492: (21, 30),
                        494: (31, 40),
                        502: (41, 50)
                    }
                
            if assignment_id in submission_ranges:
                low, high = submission_ranges[assignment_id]
            df_work = df_work[(df_work[problem_col] >= low) & (df_work[problem_col] <= high)]
            print(f"Filtering DataFrame to problem_id range [{low}, {high}] for assignment {assignment_id}, resulting in {len(df_work)} rows")
    # Build overall lists (one entry per row) from the possibly-filtered df_work
    # print(df_work[40:70])
    true = df_work[target_col]
    pred = df_work[pred_col]
    y_true_overall = _normalize_input_multilabel(true.values, error_dic)
    y_pred_overall = _normalize_input_multilabel(pred.values, error_dic)

    # take the first row per (user, problem) from the filtered set
    first_df = df_work.groupby([user_col, problem_col], sort=False, as_index=False).first()
    # print(first_df[:20])
    y_true_first = _normalize_input_multilabel(first_df[target_col].values, error_dic)
    y_pred_first = _normalize_input_multilabel(first_df[pred_col].values, error_dic)

    return y_true_first, y_pred_first, y_true_overall, y_pred_overall


def save_metrics_csv(metrics: dict, out_path: str):
    import csv

    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error_id', 'tp', 'fp', 'fn', 'tn', 'precision_pos', 'recall_pos', 'f1_pos', 'support_pos'])
        for k in sorted(metrics.keys()):
            v = metrics[k]
            writer.writerow([k, v['tp'], v['fp'], v['fn'], v['tn'], v['precision_pos'], v['recall_pos'], v['f1_pos'], v['support_pos']])


def _save_plot_variants(save_path: str, fig=None, dpi: int = 150):
    """Save the current figure (or provided fig) into png, pdf, and eps subfolders of the save_path directory.

    For save_path='/.../base/desc_plot.png' this will write:
      /.../base/png/desc_plot.png
      /.../base/pdf/desc_plot.pdf
      /.../base/eps/desc_plot.eps
    """
    parent = os.path.dirname(save_path) or '.'
    base = os.path.splitext(os.path.basename(save_path))[0]
    # create and save into each format subfolder
    for fmt in ('png', 'pdf', 'eps'):
        outdir = os.path.join(parent, fmt)
        os.makedirs(outdir, exist_ok=True)
        outp = os.path.join(outdir, base + '.' + fmt)
        if fig is None:
            plt.savefig(outp, dpi=dpi)
        else:
            fig.savefig(outp, dpi=dpi)





def compute_priority_and_deltas(metrics_first: dict, metrics_overall: dict) -> dict:
    """
    Join first/overall metrics per error_id, compute deltas and a priority score.

    Returns a dict mapping error_id -> {
        'support_first','support_overall','support_ratio',
        'recall_first','recall_overall','delta_recall',
        'precision_first','precision_overall','delta_precision',
        'f1_first','f1_overall','delta_f1',
        'priority'
    }

    Priority heuristic used:
      priority = support_overall * (1 - f1_overall)
    (higher priority -> more examples * lower performance)
    """
    out = {}
    # compute total support across all overall/first errors for ratio calculation
    total_support_overall = sum(v.get('support_pos', 0) for v in metrics_overall.values())
    total_support_first = sum(v.get('support_pos', 0) for v in metrics_first.values())

    keys = sorted(set(list(metrics_first.keys()) + list(metrics_overall.keys())))
    raw_priorities = {}
    # compute several raw priority variants
    for k in keys:
        f = metrics_first.get(k, {})
        o = metrics_overall.get(k, {})
        sf = int(f.get('support_pos', 0))
        so = int(o.get('support_pos', 0))
        recall_f = float(f.get('recall_pos', 0.0))
        recall_o = float(o.get('recall_pos', 0.0))
        prec_f = float(f.get('precision_pos', 0.0))
        prec_o = float(o.get('precision_pos', 0.0))
        f1_f = float(f.get('f1_pos', 0.0))
        f1_o = float(o.get('f1_pos', 0.0))

        # priority variants
        pr_f1 = so * (1.0 - f1_o)                     # original: support * (1 - f1)
        pr_recall = so * (1.0 - recall_o)             # focus on missed positives
        pr_precision = so * (1.0 - prec_o)            # focus on false positives
        # delta-based emphasis: boost when first>overall (regression)
        delta_boost = max(0.0, f1_f - f1_o)
        pr_delta = pr_f1 * (1.0 + delta_boost)

        raw_priorities[k] = {
            'priority_f1': pr_f1,
            'priority_recall': pr_recall,
            'priority_precision': pr_precision,
            'priority_delta': pr_delta
        }

    # compute maxima per variant for normalization
    max_priority = max((v['priority_f1'] for v in raw_priorities.values()), default=1.0)
    max_pr_recall = max((v['priority_recall'] for v in raw_priorities.values()), default=1.0)
    max_pr_prec = max((v['priority_precision'] for v in raw_priorities.values()), default=1.0)
    max_pr_delta = max((v['priority_delta'] for v in raw_priorities.values()), default=1.0)
    # also compute max_support_overall if needed
    max_support_overall = max((int(metrics_overall.get(k, {}).get('support_pos', 0)) for k in keys), default=1)

    for k in keys:
        f = metrics_first.get(k, {})
        o = metrics_overall.get(k, {})
        sf = int(f.get('support_pos', 0))
        so = int(o.get('support_pos', 0))
        recall_f = float(f.get('recall_pos', 0.0))
        recall_o = float(o.get('recall_pos', 0.0))
        prec_f = float(f.get('precision_pos', 0.0))
        prec_o = float(o.get('precision_pos', 0.0))
        f1_f = float(f.get('f1_pos', 0.0))
        f1_o = float(o.get('f1_pos', 0.0))

        support_ratio_overall = (so / total_support_overall) if total_support_overall > 0 else 0.0
        support_ratio_first = (sf / total_support_first) if total_support_first > 0 else 0.0

        # deltas: first - overall (positive means performance dropped from first->overall)
        delta_recall = recall_f - recall_o
        delta_precision = prec_f - prec_o
        delta_f1 = f1_f - f1_o

        # collect raw priority variants
        pr_raw = raw_priorities.get(k, {
            'priority_f1': 0.0, 'priority_recall': 0.0, 'priority_precision': 0.0, 'priority_delta': 0.0
        })

        # normalized versions per variant
        pr_f1 = float(pr_raw.get('priority_f1', 0.0))
        pr_recall = float(pr_raw.get('priority_recall', 0.0))
        pr_prec = float(pr_raw.get('priority_precision', 0.0))
        pr_delta = float(pr_raw.get('priority_delta', 0.0))

        pr_f1_norm = float(pr_f1 / max_priority) if max_priority > 0 else 0.0
        pr_recall_norm = float(pr_recall / max_pr_recall) if max_pr_recall > 0 else 0.0
        pr_prec_norm = float(pr_prec / max_pr_prec) if max_pr_prec > 0 else 0.0
        pr_delta_norm = float(pr_delta / max_pr_delta) if max_pr_delta > 0 else 0.0

        out[k] = {
            'support_first': sf,
            'support_overall': so,
            'support_ratio_first': float(support_ratio_first),
            'support_ratio_overall': float(support_ratio_overall),
            'recall_first': float(recall_f),
            'recall_overall': float(recall_o),
            'delta_recall': float(delta_recall),
            'precision_first': float(prec_f),
            'precision_overall': float(prec_o),
            'delta_precision': float(delta_precision),
            'f1_first': float(f1_f),
            'f1_overall': float(f1_o),
            'delta_f1': float(delta_f1),
            # priority variants
            'priority': float(pr_f1),
            'priority_norm': float(pr_f1_norm),
            'priority_f1': float(pr_f1),
            'priority_f1_norm': float(pr_f1_norm),
            'priority_recall': float(pr_recall),
            'priority_recall_norm': float(pr_recall_norm),
            'priority_precision': float(pr_prec),
            'priority_precision_norm': float(pr_prec_norm),
            'priority_delta': float(pr_delta),
            'priority_delta_norm': float(pr_delta_norm),
            'max_support_overall': int(max_support_overall)
        }

    return out


def plot_priority_norm_bar(priority_dict: dict, out_path: str, top_n: int = 12):
    """Bar chart of normalized priority for top-N errors (priority_norm, 0..1)."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({'error_id': int(k), 'priority_norm': v.get('priority_norm', 0.0), 'support_overall': int(v.get('support_overall', 0)), 'f1_overall': v.get('f1_overall', 0.0)})
    df = _pd.DataFrame(rows).sort_values('priority_norm', ascending=False).head(top_n)
    plt.figure(figsize=(10, max(4, top_n * 0.35)))
    bars = plt.bar(df['error_id'].astype(str), df['priority_norm'], color='tab:green')
    for i, (b, s) in enumerate(zip(bars, df['support_overall'])):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.01, f"n={s}", ha='center', va='bottom', fontsize=8)
    plt.xlabel('error_id')
    plt.ylabel('priority_norm (0..1)')
    plt.title(f'Top {top_n} Error IDs by Normalized Priority')
    plt.tight_layout()
    _save_plot_variants(out_path, dpi=150)
    plt.close()


def plot_alt_priority_bars(priority_dict: dict, out_path: str, variant: str = 'priority_recall', top_n: int = 12):
    """Bar chart for an alternative priority variant (e.g., 'priority_recall' or 'priority_precision')."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({'error_id': int(k), 'priority_val': v.get(variant, 0.0), 'support_overall': int(v.get('support_overall', 0)), 'f1_overall': v.get('f1_overall', 0.0)})
    df = _pd.DataFrame(rows).sort_values('priority_val', ascending=False).head(top_n)
    plt.figure(figsize=(10, max(4, top_n * 0.35)))
    bars = plt.bar(df['error_id'].astype(str), df['priority_val'], color='tab:purple')
    for i, (b, s) in enumerate(zip(bars, df['support_overall'])):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.01, f"n={s}", ha='center', va='bottom', fontsize=8)
    plt.xlabel('error_id')
    plt.ylabel(f'{variant}')
    plt.title(f'Top {top_n} Error IDs by {variant}')
    plt.tight_layout()
    _save_plot_variants(out_path, dpi=150)
    plt.close()


def plot_priority_variant_combined(priority_dict: dict, out_path: str, variant: str = 'priority_recall', top_n: int = 12):
    """Combined chart: bars=priority variant, line=f1_overall, annotate support_overall for an arbitrary variant."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({'error_id': int(k), 'priority_val': v.get(variant, 0.0), 'f1_overall': v.get('f1_overall', 0.0), 'support_overall': int(v.get('support_overall', 0))})
    df = _pd.DataFrame(rows).sort_values('priority_val', ascending=False).head(top_n)
    fig, ax1 = plt.subplots(figsize=(10, max(4, top_n * 0.35)))
    bars = ax1.bar(df['error_id'].astype(str), df['priority_val'], color='tab:purple', alpha=0.9)
    ax1.set_xlabel('error_id')
    ax1.set_ylabel(f'{variant}', color='tab:purple')
    ax1.tick_params(axis='y', labelcolor='tab:purple')
    for i, (b, s) in enumerate(zip(bars, df['support_overall'])):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01 * max(1, b.get_height()), f"n={s}", ha='center', va='bottom', fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(df['error_id'].astype(str), df['f1_overall'], color='tab:blue', marker='o')
    ax2.set_ylabel('f1_overall', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    for i, f1 in enumerate(df['f1_overall']):
        ax2.text(i, f1, f"{f1:.3f}", color='tab:blue', fontsize=8, ha='center', va='bottom')

    plt.title(f'Top {top_n} Error IDs by {variant} (n = support_overall annotated)')
    fig.tight_layout()
    _save_plot_variants(out_path, fig=fig, dpi=150)
    plt.close(fig)


def save_priority_csv(priority_dict: dict, out_path: str):
    """Save the priority/delta table to CSV (rows sorted by descending priority)."""
    import csv
    rows = []
    for k, v in priority_dict.items():
        rows.append((int(k), v))
    # sort by priority desc
    rows.sort(key=lambda x: x[1].get('priority', 0.0), reverse=True)

    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['error_id','support_first','support_overall','support_ratio_first','support_ratio_overall',
                  'recall_first','recall_overall','delta_recall',
                  'precision_first','precision_overall','delta_precision',
                  'f1_first','f1_overall','delta_f1',
                  # priority variants
                  'priority','priority_norm',
                  'priority_f1','priority_f1_norm','priority_recall','priority_recall_norm',
                  'priority_precision','priority_precision_norm','priority_delta','priority_delta_norm',
                  'max_support_overall']
        writer.writerow(header)
        for k, v in rows:
            writer.writerow([
                k,
                v['support_first'], v['support_overall'], v.get('support_ratio_first', 0.0), v.get('support_ratio_overall', 0.0),
                v['recall_first'], v['recall_overall'], v['delta_recall'],
                v['precision_first'], v['precision_overall'], v['delta_precision'],
                v['f1_first'], v['f1_overall'], v['delta_f1'], v['priority'], v.get('priority_norm', 0.0), v.get('max_support_overall', 0)
            ])


def ensure_outdir(path: str):
    import os
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def plot_support_ratio_scatter(priority_dict: dict, out_path: str):
    """Scatter plot of support_ratio_first vs support_ratio_overall, colored by delta_f1."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({
            'error_id': int(k),
            'support_ratio_first': v.get('support_ratio_first', 0.0),
            'support_ratio_overall': v.get('support_ratio_overall', 0.0),
            'delta_f1': v.get('delta_f1', 0.0),
            'priority': v.get('priority', 0.0)
        })
    df = _pd.DataFrame(rows)
    plt.figure(figsize=(6, 6))
    sizes = (df['priority'] / (df['priority'].max() + 1e-6)) * 300 + 50
    sc = plt.scatter(df['support_ratio_first'], df['support_ratio_overall'], c=df['delta_f1'],
                     s=sizes, cmap='coolwarm', alpha=0.75, edgecolor='k', linewidth=0.5)
    plt.colorbar(sc, label='delta_f1')
    plt.xlabel('support_ratio_first')
    plt.ylabel('support_ratio_overall')
    plt.title('Support ratio: first vs overall (size ~ priority, color=delta_f1)')
    plt.grid(True)
    # annotate each point with the error id centered in the marker
    import matplotlib.patheffects as pe
    for i, row in df.iterrows():
        err = str(int(row['error_id']))
        x = row['support_ratio_first']
        y = row['support_ratio_overall']
        plt.text(x, y, err, ha='center', va='center', fontsize=8, weight='bold', color='white',
                 path_effects=[pe.withStroke(linewidth=1.5, foreground='black')])

    plt.tight_layout()
    _save_plot_variants(out_path, dpi=150)
    plt.close()


def plot_delta_f1_vs_support(priority_dict: dict, out_path: str):
    """Scatter of delta_f1 vs support_overall (log scale) colored by priority."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({
            'error_id': int(k),
            'support_overall': max(1, int(v.get('support_overall', 0))),
            'delta_f1': v.get('delta_f1', 0.0),
            'priority': v.get('priority', 0.0)
        })
    df = _pd.DataFrame(rows)
    plt.figure(figsize=(6, 4))
    sc = plt.scatter(df['support_overall'], df['delta_f1'], c=df['priority'], cmap='viridis', alpha=0.8)
    plt.xscale('log')
    plt.colorbar(sc, label='priority')
    plt.xlabel('support_overall (log scale)')
    plt.ylabel('delta_f1 (overall - first)')
    plt.title('Delta F1 vs support (higher priority -> darker)')
    plt.grid(True, which='both', ls='--', alpha=0.4)
    # annotate points with error_id
    for i, row in df.iterrows():
        plt.text(row['support_overall'], row['delta_f1'], str(int(row['error_id'])), fontsize=8,
                 ha='left', va='bottom')
    plt.tight_layout()
    _save_plot_variants(out_path, dpi=150)
    plt.close()


def plot_f1_scatter(priority_dict: dict, out_path: str):
    """Scatter plot of f1_first vs f1_overall colored by priority and annotated by error_id."""
    import pandas as _pd
    rows = []
    for k, v in priority_dict.items():
        rows.append({
            'error_id': int(k),
            'f1_first': v.get('f1_first', 0.0),
            'f1_overall': v.get('f1_overall', 0.0),
            'priority': v.get('priority', 0.0),
            'support_overall': int(v.get('support_overall', 0))
        })
    df = _pd.DataFrame(rows)
    plt.figure(figsize=(6, 6))
    sizes = (df['priority'] / (df['priority'].max() + 1e-9)) * 300 + 50
    sc = plt.scatter(df['f1_first'], df['f1_overall'], c=df['priority'], s=sizes, cmap='plasma', alpha=0.85, edgecolor='k')
    plt.colorbar(sc, label='priority')
    plt.xlabel('f1_first')
    plt.ylabel('f1_overall')
    plt.title('F1: first vs overall (size ~ priority, color=priority)')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=0.8)
    plt.grid(True, ls='--', alpha=0.4)
    # annotate points with error id
    for i, row in df.iterrows():
        plt.text(row['f1_first'], row['f1_overall'], str(int(row['error_id'])), fontsize=8,
                 ha='center', va='center', color='white',
                 path_effects=[__import__('matplotlib.patheffects').patheffects.withStroke(linewidth=1.5, foreground='black')])
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    _save_plot_variants(out_path, dpi=150)
    plt.close()


def plot_top_priority_bar(priority_dict: dict, out_path: str, top_n: int = 10):
    """Bar chart of top-N error_ids by priority with their f1_overall annotated."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({'error_id': int(k), 'priority': v.get('priority', 0.0), 'f1_overall': v.get('f1_overall', 0.0)})
    df = _pd.DataFrame(rows).sort_values('priority', ascending=False).head(top_n)
    plt.figure(figsize=(8, max(3, top_n * 0.4)))
    bars = plt.bar(df['error_id'].astype(str), df['priority'], color='tab:orange')
    for i, (b, f1) in enumerate(zip(bars, df['f1_overall'])):
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() * 0.01, f"f1={f1:.3f}", ha='center', va='bottom', fontsize=8)
    plt.xlabel('error_id')
    plt.ylabel('priority (support_overall * (1 - f1_overall))')
    plt.title(f'Top {top_n} Error IDs by Priority')
    plt.tight_layout()
    _save_plot_variants(out_path, dpi=150)
    plt.close()


def plot_priority_combined(priority_dict: dict, out_path: str, top_n: int = 12):
    """Combined chart: bars=priority, line=f1_overall, annotate support_overall."""
    import pandas as _pd

    rows = []
    for k, v in priority_dict.items():
        rows.append({'error_id': int(k), 'priority': v.get('priority', 0.0), 'f1_overall': v.get('f1_overall', 0.0), 'support_overall': int(v.get('support_overall', 0))})
    df = _pd.DataFrame(rows).sort_values('priority', ascending=False).head(top_n)
    fig, ax1 = plt.subplots(figsize=(10, max(4, top_n * 0.35)))
    bars = ax1.bar(df['error_id'].astype(str), df['priority'], color='tab:orange', alpha=0.9)
    ax1.set_xlabel('error_id')
    ax1.set_ylabel('priority (support_overall * (1 - f1_overall))', color='tab:orange')
    ax1.tick_params(axis='y', labelcolor='tab:orange')

    # annotate support_overall above bars
    for i, (b, s) in enumerate(zip(bars, df['support_overall'])):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01 * max(1, b.get_height()), f"n={s}", ha='center', va='bottom', fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(df['error_id'].astype(str), df['f1_overall'], color='tab:blue', marker='o')
    ax2.set_ylabel('f1_overall', color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    for i, f1 in enumerate(df['f1_overall']):
        ax2.text(i, f1, f"{f1:.3f}", color='tab:blue', fontsize=8, ha='center', va='bottom')

    plt.title(f'Top {top_n} Error IDs by Priority (n = support_overall annotated)')
    fig.tight_layout()
    _save_plot_variants(out_path, fig=fig, dpi=150)
    plt.close(fig)


def run_priority_diagnostics(first_csv: str, overall_csv: str, out_prefix: str):
    """Load metrics CSVs, compute deltas/priority, save updated CSV and diagnostic plots.

    Writes:
      {out_prefix}_priority.csv
      {out_prefix}_support_ratio_scatter.png
      {out_prefix}_delta_f1_vs_support.png
      {out_prefix}_top_priority.png
      {out_prefix}_priority_combined.png
    """
    import csv as _csv
    import pandas as _pd

    def _read(path):
        d = {}
        with open(path, 'r') as f:
            r = _csv.DictReader(f)
            for row in r:
                k = int(row['error_id'])
                d[k] = {
                    'tp': int(row['tp']), 'fp': int(row['fp']), 'fn': int(row['fn']), 'tn': int(row['tn']),
                    'precision_pos': float(row['precision_pos']), 'recall_pos': float(row['recall_pos']), 'f1_pos': float(row['f1_pos']), 'support_pos': int(row['support_pos'])
                }
        return d

    mf = _read(first_csv)
    mo = _read(overall_csv)
    pr = compute_priority_and_deltas(mf, mo)

    out_priority = out_prefix + '_priority.csv'
    save_priority_csv(pr, out_priority)

    plot_support_ratio_scatter(pr, out_prefix + '_support_ratio_scatter.png')
    plot_delta_f1_vs_support(pr, out_prefix + '_delta_f1_vs_support.png')
    plot_f1_scatter(pr, out_prefix + '_f1_first_vs_overall.png')
    # plot_top_priority_bar(pr, out_prefix + '_top_priority.png', top_n=12)
    plot_priority_combined(pr, out_prefix + '_priority_combined.png', top_n=12)
    plot_priority_norm_bar(pr, out_prefix + '_priority_norm_bar.png', top_n=12)
    # additional variant plots
    plot_priority_variant_combined(pr, out_prefix + '_priority_recall_combined.png', variant='priority_recall', top_n=12)
    plot_priority_variant_combined(pr, out_prefix + '_priority_precision_combined.png', variant='priority_precision', top_n=12)
    plot_priority_variant_combined(pr, out_prefix + '_priority_delta_combined.png', variant='priority_delta', top_n=12)

    return out_priority

def build_outputs_from_file(file_path: str, marker: str = 'result/general') -> tuple:
        """
        Given a full CSV path, return (base_dir, suffix, out_first_img, out_over_img, out_first_csv, out_over_csv).
        - base_dir: the directory up to and including the first path component after the marker
                    (e.g. .../result/general/Mistral_error_1/)
        - suffix: extracted suffix. Tries to capture a token between '_input_' and '_temperature' as a leading
                part of the suffix (if present), then attaches 'checkpoint-<n>_problem_<m>' if found; otherwise
                falls back to last two underscore-separated parts.
        """
        file_path = os.path.abspath(file_path)
        # find base dir up to marker + next component, otherwise use parent dir
        m = re.search(rf'(.*{re.escape(marker)}/[^/]+/)', file_path)
        if m:
            base_dir = m.group(1)
        else:
            base_dir = os.path.dirname(file_path) + os.sep

        stem = os.path.splitext(os.path.basename(file_path))[0]

        # try to capture the descriptive token between '_input_' and '_temperature'
        prefix = None
        m_pref = re.search(r'_input_(.*?)_temperature', stem)
        if m_pref:
            prefix = m_pref.group(1).strip('_')

        # try to find the common pattern like 'checkpoint-70_problem_487'
        m2 = re.search(r'(checkpoint-\d+_problem_\d+)', stem)
        if m2:
            core = m2.group(1)
            suffix = f"{prefix}_{core}" if prefix else core
        else:
            parts = stem.split('_')
            tail = '_'.join(parts[-2:]) if len(parts) >= 2 else stem
            suffix = f"{prefix}_{tail}" if prefix else tail
        
        # sanitize prefix for safe path joining (remove leading/trailing slashes)
        prefix_clean = ''
        if prefix:
            prefix_clean = prefix.strip('/\\')

        # attempt to parse assignment id from filename, e.g. '..._problem_487' -> 487
        assignment_id = None
        m_prob = re.search(r'problem_(\d+)', stem)
        if m_prob:
            try:
                assignment_id = int(m_prob.group(1))
            except Exception:
                assignment_id = None


        # build paths using os.path.join without leading slashes so base_dir is preserved
        if prefix_clean:
            out_first_img = os.path.join(base_dir, prefix_clean, f"{suffix}_first_grid.png")
            out_over_img = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_grid.png")
            out_first_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_first_metrics.csv")
            out_over_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_metrics.csv")
        else:
            out_first_img = os.path.join(base_dir, f"{suffix}_first_grid.png")
            out_over_img = os.path.join(base_dir, f"{suffix}_overall_grid.png")
            out_first_csv = os.path.join(base_dir, f"{suffix}_first_metrics.csv")
            out_over_csv = os.path.join(base_dir, f"{suffix}_overall_metrics.csv")

        return base_dir, suffix, out_first_img, out_over_img, out_first_csv, out_over_csv, assignment_id


if __name__ == '__main__':
    
    
    
    file = "LLMs-ErrorTracing/result/general/Mistral_code_4/peft-training-20251019_230548-test_prompts_isQuantized_False_isComined_True_ORPO_isBaseline_False_temperature_0.1_checkpoint-193_problem_502.csv"
    
    
    error_indices_file = "/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/Fall/439/error_indices.csv"
    error_df = pd.read_csv(error_indices_file)
    error_indices = error_df.set_index('key')['value'].to_dict()
    print('Loaded error indices mapping:', error_indices)

    # build output paths (also extracts assignment id)
    base_dir, suffix, out_first_img, out_over_img, out_first_csv, out_over_csv, assignment_id = build_outputs_from_file(file)

    df = pd.read_csv(file)
    y_tf, y_pf, y_to, y_po = build_first_overall_from_df(df, error_indices, target_col="target_errors", pred_col="error_class",
                                                        user_col="user_id", problem_col="problem_id", assignment_id=assignment_id, filter_by_problem_id=False)

    ensure_outdir(out_first_img)
    metrics_first = plot_errorid_confusion_grid(y_tf, y_pf, max_error_id=7, save_path=out_first_img, error_dic = error_indices)
    save_metrics_csv(metrics_first, out_first_csv)

    ensure_outdir(out_over_img)
    metrics_over = plot_errorid_confusion_grid(y_to, y_po, max_error_id=7, save_path=out_over_img, error_dic = error_indices)
    save_metrics_csv(metrics_over, out_over_csv)

    priority_dict = compute_priority_and_deltas(metrics_first, metrics_over)
    out_priority_csv = os.path.join(base_dir, f"{suffix}_priority_deltas.csv")
    save_priority_csv(priority_dict, out_priority_csv)
    out_prefix = out_first_csv.replace('_first_metrics.csv', '')
    out_priority = run_priority_diagnostics(out_first_csv, out_over_csv, out_prefix)
    print('Saved:', out_first_img, out_first_csv, out_over_img, out_over_csv, out_priority_csv)
# if __name__ == '__main__':
#     # small self-test demonstrating multilabel handling
#     # synthetic data: three samples
#     y_true = [0, [1, 2], '[2,3]']
#     y_pred = [[0], [2], '2']
#     # produce grid for error ids 0..3
#     metrics = plot_errorid_confusion_grid(y_true, y_pred, max_error_id=3, per_row=2,
#                                          figsize_per_cell=(3, 3), save_path='example_errorid_grid.png')
#     print('Example metrics:', metrics)