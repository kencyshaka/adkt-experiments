import math
import ast
import os, re
from typing import Any, List, Set
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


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
    save_plot_variants(save_path, fig=fig, dpi=150)
    plt.close(fig)
    return metrics


def save_metrics_csv(metrics: dict, out_path: str):
    import csv

    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error_id', 'tp', 'fp', 'fn', 'tn', 'precision_pos', 'recall_pos', 'f1_pos', 'support_pos'])
        for k in sorted(metrics.keys()):
            v = metrics[k]
            writer.writerow([k, v['tp'], v['fp'], v['fn'], v['tn'], v['precision_pos'], v['recall_pos'], v['f1_pos'], v['support_pos']])


def save_plot_variants(save_path: str, fig=None, dpi: int = 150):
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
        tp_f = int(f.get('tp', 0))
        tp_o = int(o.get('tp', 0))

        support_ratio_overall = (so / total_support_overall) if total_support_overall > 0 else 0.0
        support_ratio_first = (sf / total_support_first) if total_support_first > 0 else 0.0
        pass_rate_first = (tp_f / sf) if sf > 0 else 0.0
        pass_rate_overall = (tp_o / so) if so > 0 else 0.0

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
            'pass_rate_first': float(pass_rate_first),
            'pass_rate_overall': float(pass_rate_overall),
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
    save_plot_variants(out_path, dpi=150)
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
    save_plot_variants(out_path, dpi=150)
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
    save_plot_variants(out_path, fig=fig, dpi=150)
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
        header = ['error_id','support_first','support_overall','pass_rate_first','pass_rate_overall','support_ratio_first','support_ratio_overall',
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
                v['support_first'], v['support_overall'], v.get('pass_rate_first', 0.0), v.get('pass_rate_overall', 0.0),
                v.get('support_ratio_first', 0.0), v.get('support_ratio_overall', 0.0),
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
    save_plot_variants(out_path, dpi=150)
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
    save_plot_variants(out_path, dpi=150)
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
    save_plot_variants(out_path, dpi=150)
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
    save_plot_variants(out_path, dpi=150)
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
    save_plot_variants(out_path, fig=fig, dpi=150)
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


