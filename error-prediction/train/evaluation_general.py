import torch
import os
import sys
import numpy as np
import wandb
import matplotlib
import pandas as pd
matplotlib.use('Agg')
import matplotlib.pyplot as plt
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from sklearn.metrics import hamming_loss, accuracy_score, precision_score, recall_score, fbeta_score, f1_score, \
    multilabel_confusion_matrix, roc_auc_score
from matplotlib.backends.backend_pdf import PdfPages
from util_eval import *
from graph_matrix import *


def preds_to_errorid_strings(preds, threshold=0.5, empty_str='', preserve_outer=True):
    """
    Convert various prediction container shapes into comma-separated error-id strings.

    Args:
        preds: one of:
            - 2D array-like (n_samples x n_classes)
            - list/iterable of 1D arrays/lists (length n_samples)
            - nested like [ [array(...), array(...), ...] ] (single outer wrapper)
        threshold: numeric threshold to consider a value as positive (default 0.5)
        empty_str: string to use when no positives (default '')
        preserve_outer: if preds has a single outer wrapper (e.g. [samples]) and True,
                        return the result wrapped in a one-element list; otherwise flatten.

    Returns:
        list of strings (or wrapped list if preserve_outer True and input had outer wrapper)
    """
    import numpy as _np

    def _row_to_str(row):
        a = _np.asarray(row).astype(float).ravel()
        idx = [str(i) for i, v in enumerate(a) if v >= threshold]
        return ','.join(idx) if idx else empty_str

    # Common nested case: single-item outer list containing sequence of samples
    if isinstance(preds, (list, tuple)) and len(preds) == 1:
        inner = preds[0]
        try:
            arr = _np.asarray(inner)
            if arr.ndim == 2:
                out = [_row_to_str(r) for r in arr]
            else:
                out = [_row_to_str(r) for r in inner]
        except Exception:
            out = [_row_to_str(r) for r in inner]
        return [out] if preserve_outer else out

    # If preds is a 2D array-like, iterate rows
    arr = _np.asarray(preds)
    if arr.ndim == 2:
        return [_row_to_str(r) for r in arr]

    # Otherwise assume iterable of 1D rows
    return [_row_to_str(r) for r in preds]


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



def get_assignment_from_problem_id(problem_id):
    """Map problem ID to assignment number"""
    assignment_mapping = {
        range(0, 10): 439,
        range(10, 20): 487,
        range(20, 30): 492,
        range(30, 40): 494,
        range(40, 50): 502
    }
    
    for problem_range, assignment in assignment_mapping.items():
        if problem_id in problem_range:
            return assignment
    return None


def evaluate_first_k_attempts_per_index(all_gts, all_preds, config, n=1, max_attempts=100):
    """
    For attempt index i in 0..k-1, aggregate the i-th attempt across students (if present)
    and compute multilabel metrics, pass/fail metrics, and average error score.
    Returns a dict with per-index metrics and counts.
    """
    import numpy as np
    score_names_multilabel = [
        'Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted',
        'Precision_Weighted', 'Recall_Weighted', 'Accuracy'
    ]
    score_names_binary = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']
    # error_indices = error_df.set_index('key')['value'].to_dict()
    passfail_per_attempt = {}
    metrics_per_attempt = {}
    pass_preds_attempts = {i: [] for i in range(max_attempts)}
    pass_gts_attempts = {i: [] for i in range(max_attempts)}
    error_scores = {i: [] for i in range(max_attempts)}
    results = {i: [] for i in range(max_attempts)}
    count= 0
    below_count = 0
    none_count = {i: 0 for i in range(max_attempts)}
    good_count = {i: 0 for i in range(max_attempts)}
    for gt_arr, pred_arr in zip(all_gts, all_preds):
        gt_arr = np.asarray(gt_arr)
        pred_arr = np.asarray(pred_arr)
        rows = min(gt_arr.shape[0], pred_arr.shape[0])

        if rows < (max_attempts + n):
            below_count += 1
            
        for i in range(rows-n):
            if i < max_attempts:
                y_true_list = []
                y_pred_list = []
                for j in range(0, n):
                    y_true = gt_arr[i+j].astype(float).tolist()
                    y_pred = pred_arr[i+j].astype(float).tolist()
                    if y_true is not None and y_pred is not None:
                        good_count[i] += 1
                        y_true_list.append(y_true)
                        y_pred_list.append(y_pred)

                        pass_preds_attempts[i].extend(y_pred_list)
                        pass_gts_attempts[i].extend(y_true_list)

                        results[i].append((y_true_list, y_pred_list))

                        # calculate error score for this sample
                        if y_true[0] == 1 and y_pred[0] != 1:
                            score = -1
                        elif y_true[0] == 0 and y_pred[0] != 0:
                            score = -1
                        else:
                            gts_vector = np.array(y_true_list, dtype=np.float32).flatten()
                            pred_vector = np.array(y_pred_list, dtype=np.float32).flatten()
                            score = f1_score(gts_vector, pred_vector, average='macro', zero_division=0.0)
                        # print(y_true_list, y_pred_list, score)
                        error_scores[i].append(score)

        count += 1
        print(f"Processed student {count}, total submissions: {gt_arr.shape[0]}")
    print(f"{'-'*10}Number of students with fewer than {max_attempts + n} submissions: {below_count}")
    print(f"{'-'*10}Number of rows with None prediction: {none_count}")
    # Log none_count dictionary to wandb as a table
    none_count_table = wandb.Table(
        data=[[attempt, count] for attempt, count in none_count.items()],
        columns=["attempt_index", "none_count"]
    )
    wandb.log({f"{n}_none_count_per_attempt": none_count_table})

    good_count_table = wandb.Table(
        data=[[attempt, count] for attempt, count in good_count.items()],
        columns=["attempt_index", "good_count"]
    )
    wandb.log({f"{n}_good_count_per_attempt": good_count_table})

    range_1 = range(0, 12)
    range_2 = range(12, 21)
    range_3 = range(30, 40)
    y_pred_1 = []
    y_true_1 = []
    y_pred_2 = []
    y_true_2 = []
    y_pred_3 = []
    y_true_3 = []
    # Calculate metrics for each attempt index
    for attempt_num in range(0, max_attempts):
        error_scores[attempt_num]= np.mean(error_scores[attempt_num]) 

        # pass and fail
        preds = pass_preds_attempts[attempt_num]
        gts = pass_gts_attempts[attempt_num]
        if preds and gts:
            pass_fail_preds, pass_fail_gts = get_predictions_for_pass_fail(np.array(preds), np.array(gts))
            pf_metrics = evaluate_binary_classification(config, pass_fail_gts, pass_fail_preds, "Performance-error")
            passfail_per_attempt[attempt_num] = {name: pf_metrics[name] for name in score_names_binary}
        
        
        pairs = results[attempt_num]
        if pairs:
            y_true_list, y_pred_list = zip(*pairs)
            y_true_flat = [item for sublist in y_true_list for item in sublist]
            y_pred_flat = [item for sublist in y_pred_list for item in sublist]

            if config.graph_matrix and attempt_num in range_1:
                # return sets of active indices within range_1
                filtered_sets_true = preds_to_errorid_sets(y_true_list, threshold=0.5, preserve_outer=False)
                filtered_sets_pred = filter_rows_by_index_range(y_pred_list, range_1, as_sets=True)
                y_true_1.extend(filtered_sets_true)
                y_pred_1.extend(filtered_sets_pred)

            if config.graph_matrix and attempt_num in range_2:
                # return sets of active indices within range_2
                filtered_sets_true = preds_to_errorid_sets(y_true_list, threshold=0.5, preserve_outer=False)
                filtered_sets_pred = preds_to_errorid_sets(y_pred_list, threshold=0.5, preserve_outer=False)
                y_true_2.extend(filtered_sets_true)
                y_pred_2.extend(filtered_sets_pred)

            if config.graph_matrix and attempt_num in range_3:
                # return sets of active indices within range_3
                filtered_sets_true = preds_to_errorid_sets(y_true_list, threshold=0.5, preserve_outer=False)
                filtered_sets_pred = preds_to_errorid_sets(y_pred_list, threshold=0.5, preserve_outer=False)
                y_true_3.extend(filtered_sets_true)
                y_pred_3.extend(filtered_sets_pred)

            metrics = evaluate_multilabel_classification(config, y_true_flat, y_pred_flat)
 
            metrics_per_attempt[attempt_num] = {name: metrics[name] for name in score_names_multilabel} 
    
    # Aggregate results 
    aggregated = {}
    aggregated['metrics_per_attempt'] = metrics_per_attempt
    aggregated['pass_fail_metrics'] = passfail_per_attempt
    aggregated["error_score_avg"] = error_scores

    if config.graph_matrix and n ==1:
        error_indices = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6, 7:7}
        base_dir = "/storage/crtai-fast/crtai3/mshaka/Future_Error_Prediction/data_general/EDK_plots/"
        
        prefix_clean = f"student_range_1"
        suffix = f"range_1_cold_start"
        out_over_img = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_grid.png")
        out_over_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_1, y_pred_1, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        prefix_clean = f"student_range_2"
        suffix = f"range_2_cold_start"
        out_over_img = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_grid.png")
        out_over_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_2, y_pred_2, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        prefix_clean = f"student_range_3"
        suffix = f"range_3_cold_start"
        out_over_img = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_grid.png")
        out_over_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_3, y_pred_3, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

    return aggregated
    


def process_student_cold_start(all_preds, all_gts, config):
    """Process data for student cold start scenario"""
    if config.cold_start != 'student':
        raise ValueError("This function is only for student cold start scenario")

    # Assuming all_gts and all_preds are lists of arrays per student
    

    metrics_1 = evaluate_first_k_attempts_per_index(all_gts, all_preds, config, n=1, max_attempts=100)
    # metrics_1 = evaluate_first_k_attempts_per_index(all_gts, all_preds, config, next_n=1, k=100)

    metrics_5 = evaluate_first_k_attempts_per_index(all_gts, all_preds, config, n=5, max_attempts=100)

    metrics_10 = evaluate_first_k_attempts_per_index(all_gts, all_preds, config, n=10, max_attempts=100)

    # Calculate averages for each metric type
    metric_list = {'metrics_1': metrics_1, 'metrics_5': metrics_5, 'metrics_10': metrics_10}
    metric_names = metric_list.keys()
    for metric in metric_names:
        metrics_avg = {k: np.mean([v[k] for v in metric_list[metric]['metrics_per_attempt'].values() if v is not None]) for k in next(iter(metric_list[metric]['metrics_per_attempt'].values())).keys()}
        passfail_avg = {k: np.mean([v[k] for v in metric_list[metric]['pass_fail_metrics'].values() if v is not None]) for k in next(iter(metric_list[metric]['pass_fail_metrics'].values())).keys()}
        error_score_avg = np.mean([v for v in metric_list[metric]['error_score_avg'].values() if v is not None])

        # Log averages directly
        wandb.log({
            f"{metric}_metrics_per_attempt_avg": metrics_avg,
            f"{metric}_pass_fail_metrics_avg": passfail_avg,
            f"{metric}_error_score_avg": error_score_avg
        })

        print(f"=== Averages for {metric} ===")
        print(f"{metric}_metrics_per_attempt_avg:", metrics_avg)
        print(f"{metric}_pass_fail_metrics_avg:", passfail_avg)
        print(f"{metric}_error_score_avg:", error_score_avg)
    
    # Log to wandb as a table
    log_student_cold_start(metrics_1, "metrics_1")
    log_student_cold_start(metrics_5, "metrics_5")
    log_student_cold_start(metrics_10, "metrics_10")

def evaluate_problem_cold_start(all_preds, batch, config):
    assignment_id = config.cold_start_assignment
    print(f"{'-'*15} Cold start evaluation for problem in: {assignment_id}")
    score_names_multilabel = [
        'Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted',
        'Precision_Weighted', 'Recall_Weighted', 'Accuracy'
    ]
    score_names_binary = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']
    assignment_map = {439: (0, 9), 487: (10, 19), 492: (20, 29), 494: (30, 39), 502: (40, 49)}
    if assignment_id not in assignment_map:
        return {'error': 'Unknown assignment_id mapping'}
    start_q, end_q = assignment_map[assignment_id]
    question_ids = list(range(start_q, end_q + 1))

    if config.two_step:
        preds, gts, first_preds, first_gts = all_preds
    else:
        preds, gts, first_preds, first_gts = get_attempted_questions(all_preds, batch, config, class_label=0)

    # df_assign = df[df['assignment_id'] == assignment_id]
    # df_questions = df_assign[df_assign['problem_id'].isin(question_ids)]
    # df_first_attempt = df_questions.sort_values('grade').groupby(['user_id', 'problem_id']).first().reset_index()
    print(f"For this assignment there are total number of submissions {len(preds)} and for first attempt there are {len(first_preds)}")

    results = {}
    y_pf = []
    y_tf = []
    y_po = []
    y_to = []
    if config.graph_matrix:
        for qid in question_ids:
            # First attempt metrics
            x = preds_to_errorid_strings(first_preds[0][qid], threshold=0.5, empty_str='', preserve_outer=False)
            y = preds_to_errorid_sets(first_preds[0][qid], threshold=0.5, preserve_outer=False)
            y_pf.extend(preds_to_errorid_sets(first_preds[0][qid], threshold=0.5, preserve_outer=False))
            y_tf.extend(preds_to_errorid_sets(first_gts[0][qid], threshold=0.5, preserve_outer=False))
            # Overall metrics (all attempts)
            y_po.extend(preds_to_errorid_sets(preds[qid], threshold=0.5, preserve_outer=False))
            y_to.extend(preds_to_errorid_sets(gts[qid], threshold=0.5, preserve_outer=False))

        error_indices = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 6:6, 7:7}
        base_dir = "/storage/crtai-fast/crtai3/mshaka/Future_Error_Prediction/data_general/EDK_plots/"
        prefix_clean = f"problem_{assignment_id}"
        suffix = f"{assignment_id}_cold_start"
        out_first_img = os.path.join(base_dir, prefix_clean, f"{suffix}_first_grid.png")
        out_over_img = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_grid.png")
        out_first_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_first_metrics.csv")
        out_over_csv = os.path.join(base_dir, prefix_clean, f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_first_img)
        metrics_first = plot_errorid_confusion_grid(y_tf, y_pf, max_error_id=7, save_path=out_first_img, error_dic= error_indices)
        save_metrics_csv(metrics_first, out_first_csv)

        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_to, y_po, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        priority_dict = compute_priority_and_deltas(metrics_first, metrics_over)
        out_priority_csv = os.path.join(base_dir, f"{suffix}_priority_deltas.csv")
        save_priority_csv(priority_dict, out_priority_csv)
        out_prefix = out_first_csv.replace('_first_metrics.csv', '')
        out_priority = run_priority_diagnostics(out_first_csv, out_over_csv, out_prefix)
        print('Saved:', out_first_img, out_first_csv, out_over_img, out_over_csv, out_priority_csv)
        

    # Per-question metrics
    results['per_question'] = {}
    first_total_preds_pass = []
    first_total_gts_pass = []
    for qid in question_ids:
        # First attempt metrics
        first_attempt_preds = first_preds[0][qid]
        first_attempt_gts = first_gts[0][qid]
        metrics_first = evaluate_multilabel_classification(config, first_attempt_gts, first_attempt_preds)

        # Error score  for first attempt
        error_score_first_list = error_score(first_attempt_gts, first_attempt_preds)
        error_score_first = np.mean(error_score_first_list) if error_score_first_list else None

        # Pass/fail extraction for first attempt
        pass_fail_preds_first = first_preds[1][qid]
        pass_fail_gts_first = first_gts[1][qid]
        metrics_first_passfail = evaluate_binary_classification(config, pass_fail_gts_first, pass_fail_preds_first, "Performance-error" if pass_fail_gts_first and pass_fail_preds_first else None)

        # Overall metrics (all attempts)
        overall_preds = preds[qid]
        overall_gts = gts[qid]
        metrics_all = evaluate_multilabel_classification(config, overall_gts, overall_preds)

        # Error score for overall
        error_score_all_list = error_score(overall_gts, overall_preds)
        error_score_all = np.mean(error_score_all_list) if error_score_all_list else None

         # Pass/fail extraction for overall
        pass_fail_preds_all, pass_fail_gts_all = get_predictions_for_pass_fail(list(overall_preds), list(overall_gts)) if overall_gts and overall_preds else ([], [])
        metrics_all_passfail = evaluate_binary_classification(config, pass_fail_gts_all, pass_fail_preds_all, "Performance-error" if pass_fail_gts_all and pass_fail_preds_all else None)

        results['per_question'][qid] = {
            'first_attempt': {name: metrics_first[name] for name in score_names_multilabel} if metrics_first else None,
            'first_attempt_error_score_avg': error_score_first,
            'first_attempt_passfail': {name: metrics_first_passfail[name] for name in score_names_binary} if metrics_first_passfail else None,
            'overall': {name: metrics_all[name] for name in score_names_multilabel} if metrics_all else None,
            'overall_error_score_avg': error_score_all,
            'overall_passfail': {name: metrics_all_passfail[name] for name in score_names_binary} if metrics_all_passfail else None
        }

    # Assignment-level error score averages
    # Assignment-level error score averages using get_error_reward
    # Compute assignment-level averages for first attempt and overall metrics
    first_attempt_metrics = []
    overall_metrics = []
    first_attempt_error_scores = []
    overall_error_scores = []
    first_attempt_passfail_metrics = []
    overall_passfail_metrics = []

    for qid in question_ids:
        q_metrics = results['per_question'][qid]
        if q_metrics['first_attempt']:
            first_attempt_metrics.append(list(q_metrics['first_attempt'].values()))
        if q_metrics['overall']:
            overall_metrics.append(list(q_metrics['overall'].values()))
        if q_metrics['first_attempt_error_score_avg'] is not None:
            first_attempt_error_scores.append(q_metrics['first_attempt_error_score_avg'])
        if q_metrics['overall_error_score_avg'] is not None:
            overall_error_scores.append(q_metrics['overall_error_score_avg'])
        if q_metrics['first_attempt_passfail']:
            first_attempt_passfail_metrics.append(list(q_metrics['first_attempt_passfail'].values()))
        if q_metrics['overall_passfail']:
            overall_passfail_metrics.append(list(q_metrics['overall_passfail'].values()))
    # Calculate means if lists are not empty, keep as dicts with metric names
    if first_attempt_metrics:
        results['assignment_first_attempt'] = dict(zip(score_names_multilabel, np.mean(first_attempt_metrics, axis=0)))
    else:
        results['assignment_first_attempt'] = None
    if overall_metrics:
        results['assignment_overall'] = dict(zip(score_names_multilabel, np.mean(overall_metrics, axis=0)))
    else:
        results['assignment_overall'] = None
    if first_attempt_error_scores:
        results['assignment_first_attempt_error_score_avg'] = np.mean(first_attempt_error_scores)
    else:
        results['assignment_first_attempt_error_score_avg'] = None
    if overall_error_scores:
        results['assignment_overall_error_score_avg'] = np.mean(overall_error_scores)
    else:
        results['assignment_overall_error_score_avg'] = None
    if first_attempt_passfail_metrics:
        results['assignment_first_attempt_passfail'] = dict(zip(score_names_binary, np.mean(first_attempt_passfail_metrics, axis=0)))
    else:
        results['assignment_first_attempt_passfail'] = None
    if overall_passfail_metrics:
        results['assignment_overall_passfail'] = dict(zip(score_names_binary, np.mean(overall_passfail_metrics, axis=0)))
    else:
        results['assignment_overall_passfail'] = None
   
    return results

def process_problem_cold_start(all_preds, batch, result_path, config):
    """
    Processes and displays/logs cold start evaluation results.
    Args:
        df (pd.DataFrame): DataFrame containing predictions and ground truth.
        error_df (pd.DataFrame): DataFrame containing error mappings.
        result_path (str): Path to save results.
        configs (object): Configuration object.
        assignment_id (int): Assignment ID.
    """
    score_names_multilabel = [
        'Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted',
        'Precision_Weighted', 'Recall_Weighted', 'Accuracy'
    ]
    score_names_binary = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']
    assignment_id = config.cold_start_assignment
  
    results = evaluate_problem_cold_start(all_preds, batch, config)

    print(f"logging results for assignment {assignment_id}...")
    metrics_first_all = results['assignment_first_attempt']  # dict of metrics
    metrics_overall_all = results['assignment_overall']      # dict of metrics
    error_score_first = results['assignment_first_attempt_error_score_avg']
    error_score_overall = results['assignment_overall_error_score_avg']


    # Log assignment-level pass/fail metrics
    metrics_first_all_passfail = results.get('assignment_first_attempt_passfail')
    metrics_overall_all_passfail = results.get('assignment_overall_passfail')
    for prefix, metrics, error_score, metrics_passfail in [
        ("First", metrics_first_all, error_score_first, metrics_first_all_passfail),
        ("Overall", metrics_overall_all, error_score_overall, metrics_overall_all_passfail)
    ]:
        log_dict = {f"{assignment_id}_{prefix}_{k}": v for k, v in metrics.items() if k in score_names_multilabel}
        log_dict[f"{assignment_id}_{prefix}_error_score_avg"] = error_score
        if metrics_passfail:
            for k in score_names_binary:
                log_dict[f"{assignment_id}_{prefix}_passfail_{k}"] = metrics_passfail.get(k)
        wandb.log(log_dict)

    print_metrics_multilabel(f'[{assignment_id}] overall', metrics_overall_all)
    print_metrics_multilabel(f'[{assignment_id}] First', metrics_first_all)
    print(f"Assignment {assignment_id} - First Attempt Error Score Avg: {error_score_first}")
    print(f"Assignment {assignment_id} - Overall Error Score Avg: {error_score_overall}")

    score_names_multilabel = [
        'Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted',
        'Precision_Weighted', 'Recall_Weighted', 'Accuracy'
    ]

    columns = ["question_id", "type"] + score_names_multilabel + ["error_score_avg"]
    table_data = []
    # Per-question metrics (multilabel)
    for qid, qres in results['per_question'].items():
        if qres['first_attempt']:
            row_first = [str(qid), "first"] + [qres['first_attempt'][name] for name in score_names_multilabel] + [qres['first_attempt_error_score_avg']]
            table_data.append(row_first)
        if qres['overall']:
            row_overall = [str(qid), "overall"] + [qres['overall'][name] for name in score_names_multilabel] + [qres['overall_error_score_avg']]
            table_data.append(row_overall)
    # Assignment-level rows
    if results.get('assignment_first_attempt'):
        row_assign_first = ["assignment", "first"] + [results['assignment_first_attempt'][name] for name in score_names_multilabel] + [results['assignment_first_attempt_error_score_avg']]
        table_data.append(row_assign_first)
    if results.get('assignment_overall'):
        row_assign_overall = ["assignment", "overall"] + [results['assignment_overall'][name] for name in score_names_multilabel] + [results['assignment_overall_error_score_avg']]
        table_data.append(row_assign_overall)
    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({f"{assignment_id}_cold_start_metrics": table})

    # Per-question metrics (pass/fail)
    columns_passfail = ["question_id", "type"] + score_names_binary
    table_data_passfail = []
    for qid, qres in results['per_question'].items():
        if qres.get('first_attempt_passfail'):
            row_first_pf = [str(qid), "first"] + [qres['first_attempt_passfail'].get(name) for name in score_names_binary]
            table_data_passfail.append(row_first_pf)
        if qres.get('overall_passfail'):
            row_overall_pf = [str(qid), "overall"] + [qres['overall_passfail'].get(name) for name in score_names_binary]
            table_data_passfail.append(row_overall_pf)
    # Assignment-level rows (pass/fail)
    if results.get('assignment_first_attempt_passfail'):
        row_assign_first_pf = ["assignment", "first"] + [results['assignment_first_attempt_passfail'].get(name) for name in score_names_binary]
        table_data_passfail.append(row_assign_first_pf)
    if results.get('assignment_overall_passfail'):
        row_assign_overall_pf = ["assignment", "overall"] + [results['assignment_overall_passfail'].get(name) for name in score_names_binary]
        table_data_passfail.append(row_assign_overall_pf)
    table_pf = wandb.Table(data=table_data_passfail, columns=columns_passfail)
    wandb.log({f"{assignment_id}_cold_start_passfail_metrics": table_pf})

    # Display results
    print(f"Assignment {assignment_id} - First Attempt Error Score Avg: {results['assignment_first_attempt_error_score_avg']}")
    print(f"Assignment {assignment_id} - Overall Error Score Avg: {results['assignment_overall_error_score_avg']}")
    for row in table_data:
        print(row)

    # Plot and log confusion matrices if available
    for qid, qres in results['per_question'].items():
        for attempt_type in ['first_attempt', 'overall']:
            metrics = qres.get(attempt_type)
            if metrics and 'confusion_matrix' in metrics:
                labels = ['Negative', 'Positive']
                filename = f"{result_path}/{assignment_id}_Q{qid}_{attempt_type}_confusion_matrix.png"
                plot_confusion_matrix(metrics['confusion_matrix'], labels, filename)
                wandb.log({f"{assignment_id}_Q{qid}_{attempt_type}_confusion_matrix": wandb.Image(filename)})
    # Assignment-level confusion matrices
    for attempt_type in ['assignment_first_attempt', 'assignment_overall']:
        metrics = results.get(attempt_type)
        if metrics and 'confusion_matrix' in metrics:
            labels = ['Negative', 'Positive']
            filename = f"{result_path}/{assignment_id}_{attempt_type}_confusion_matrix.png"
            plot_confusion_matrix(metrics['confusion_matrix'], labels, filename)
            wandb.log({f"{assignment_id}_{attempt_type}_confusion_matrix": wandb.Image(filename)})
    print("Results processed and logged to wandb.")

def log_student_cold_start(aggregated, filename):
    # Metrics per attempt table
    metrics_table = wandb.Table(
        data=[[k] + list(v.values()) for k, v in aggregated['metrics_per_attempt'].items()],
        columns=["attempt"] + list(next(iter(aggregated['metrics_per_attempt'].values())).keys())
    )
    wandb.log({f"{filename}_metrics_per_attempt_table": metrics_table})

    # Pass/fail metrics table
    passfail_table = wandb.Table(
        data=[[k] + list(v.values()) for k, v in aggregated['pass_fail_metrics'].items()],
        columns=["attempt"] + list(next(iter(aggregated['pass_fail_metrics'].values())).keys())
    )
    wandb.log({f"{filename}_pass_fail_metrics_table": passfail_table})

    # Error score avg table
    error_score_table = wandb.Table(
        data=[[k, v] for k, v in aggregated['error_score_avg'].items()],
        columns=["attempt", "error_score_avg"]
    )
    wandb.log({f"{filename}_error_score_avg_table": error_score_table})


def group_data_by_assignment(preds, gts, first_preds, first_gts, config):
    """Group prediction and ground truth data by assignment"""
    assignments = [439, 487, 492, 494, 502]
    assignment_data = {}
    
    for assignment in assignments:
        assignment_data[assignment] = {
            'predictions': [],
            'ground_truth': [],
            'first_predictions': [],
            'first_ground_truth': [],
            'first_pass_fail_gts': [],
            'first_pass_fail_preds': [],
            'overall_pass_fail_preds': [],
            'overall_pass_fail_gts': []
        }
    
    # Group data by assignment
    for j in range(config.questions):
        assignment = get_assignment_from_problem_id(j)
        if assignment and assignment in assignment_data:
            if config.Prediction == "Performance" or config.oneVsAll:
                assignment_data[assignment]['predictions'].extend(preds[j])
                assignment_data[assignment]['ground_truth'].extend(gts[j])
                assignment_data[assignment]['first_predictions'].extend(first_preds[j])
                assignment_data[assignment]['first_ground_truth'].extend(first_gts[j])
            else:
                assignment_data[assignment]['predictions'].extend(preds[j])
                assignment_data[assignment]['ground_truth'].extend(gts[j])
                assignment_data[assignment]['first_predictions'].extend(first_preds[0][j])
                assignment_data[assignment]['first_ground_truth'].extend(first_gts[0][j])
                assignment_data[assignment]['first_pass_fail_gts'].extend(first_gts[1][j])
                assignment_data[assignment]['first_pass_fail_preds'].extend(first_preds[1][j])
                pass_preds, pass_gts = get_predictions_for_pass_fail(preds[j], gts[j])
                assignment_data[assignment]['overall_pass_fail_gts'].extend(pass_gts)
                assignment_data[assignment]['overall_pass_fail_preds'].extend(pass_preds)

    return assignment_data

def calculate_assignment_metrics(assignment_data, config, score_names_binary, score_names_multilabel, category):
    """Calculate metrics for each assignment"""
    assignments = [439, 487, 492, 494, 502]
    assignment_metrics = {}
    
    for assignment in assignments:
        if assignment_data[assignment]['predictions']:  # Only if we have data
            if config.Prediction == "Performance" or config.oneVsAll:
                overall_metrics = evaluate_binary_classification(
                    config, 
                    assignment_data[assignment]['ground_truth'], 
                    assignment_data[assignment]['predictions'], 
                    category
                )
                first_metrics = evaluate_binary_classification(
                    config, 
                    assignment_data[assignment]['first_ground_truth'], 
                    assignment_data[assignment]['first_predictions'], 
                    category
                )
                assignment_metrics[assignment] = {
                    'overall': extract_scores(overall_metrics, score_names_binary),
                    'first': extract_scores(first_metrics, score_names_binary)
                }
            else:
                overall_metrics = evaluate_multilabel_classification(
                    config, 
                    assignment_data[assignment]['ground_truth'], 
                    assignment_data[assignment]['predictions']
                )
                first_metrics = evaluate_multilabel_classification(
                    config, 
                    assignment_data[assignment]['first_ground_truth'], 
                    assignment_data[assignment]['first_predictions']
                )
                first_correctness_metric = evaluate_binary_classification(config, 
                                                                          assignment_data[assignment]['first_pass_fail_gts'],
                                                                          assignment_data[assignment]['first_pass_fail_preds'],
                                                                           "Performance-error")
                overall_correctness_metric = evaluate_binary_classification(config, 
                                                                          assignment_data[assignment]['overall_pass_fail_gts'],
                                                                          assignment_data[assignment]['overall_pass_fail_preds'],
                                                                           "Performance-error")
            #    overall_first_metrics_values_pass = evaluate_binary_classification(config, np.array(first_total_gts_pass),
            #                                                                np.array(first_total_preds_pass),
            #                                                                "Performance-error")
                assignment_metrics[assignment] = {
                    'overall': extract_scores(overall_metrics, score_names_multilabel),
                    'first': extract_scores(first_metrics, score_names_multilabel),
                    'first_pass': extract_scores(first_correctness_metric, score_names_binary),
                    'overall_pass': extract_scores(overall_correctness_metric, score_names_binary)
                }
                

    return assignment_metrics

def extract_scores(metrics_values, score_names):
    return [metrics_values[name] for name in score_names]

def log_assignment_metrics(assignment_metrics_list, config):
    """Log per-assignment and overall metrics to wandb"""
    if not assignment_metrics_list:
        return {}
        
    assignments = [439, 487, 492, 494, 502]
    assignment_wandb_logs = {}
    
    for assignment in assignments:
        # Collect metrics across all folds for this assignment
        assignment_overall_scores = []
        assignment_first_scores = []
        assignment_first_pass_scores = []
        assignment_overall_pass_scores = []

        for fold_metrics in assignment_metrics_list:
            if assignment in fold_metrics:
                assignment_overall_scores.append(fold_metrics[assignment]['overall'])
                assignment_first_scores.append(fold_metrics[assignment]['first'])
                assignment_first_pass_scores.append(fold_metrics[assignment]['first_pass'])
                assignment_overall_pass_scores.append(fold_metrics[assignment]['overall_pass'])

        if assignment_overall_scores:  # Only if we have data
            # Calculate mean scores for this assignment
            mean_overall = np.mean(assignment_overall_scores, axis=0)
            mean_first = np.mean(assignment_first_scores, axis=0)
            mean_first_pass = np.mean(assignment_first_pass_scores, axis=0)
            mean_overall_pass = np.mean(assignment_overall_pass_scores, axis=0)

            # Log to wandb with assignment prefix
            if config.Prediction == "Performance" or config.oneVsAll:
                assignment_wandb_logs.update({
                    f"{assignment}_Overall_F1_score": mean_overall[4],
                    f"{assignment}_First_F1_score": mean_first[4],
                    f"{assignment}_Overall_Precision": mean_overall[2],
                    f"{assignment}_First_Precision": mean_first[2],
                    f"{assignment}_Overall_Recall": mean_overall[3],
                    f"{assignment}_First_Recall": mean_first[3],
                    f"{assignment}_Overall_F1Beta": mean_overall[5],
                    f"{assignment}_First_F1Beta": mean_first[5],
                })
            else:
                assignment_wandb_logs.update({
                    f"{assignment}_Overall_F1_Weighted": mean_overall[1],
                    f"{assignment}_First_F1_Weighted": mean_first[1],
                    f"{assignment}_Overall_F1Beta_Weighted": mean_overall[2],
                    f"{assignment}_First_F1Beta_Weighted": mean_first[2],
                    f"{assignment}_Overall_Pass": mean_overall_pass[4],
                    f"{assignment}_First_Pass": mean_first_pass[4],
                    f"{assignment}_Overall_Precision_Weighted": mean_overall[3],
                    f"{assignment}_First_Precision_Weighted": mean_first[3],
                    f"{assignment}_Overall_Recall_Weighted": mean_overall[4],
                    f"{assignment}_First_Recall_Weighted": mean_first[4],
                    
                })
    
    # Calculate overall metrics (averaged across all assignments)
    if config.Prediction == "Performance" or config.oneVsAll:
        all_f1_scores = [assignment_wandb_logs.get(f"{a}_Overall_F1_score", 0) for a in assignments if f"{a}_Overall_F1_score" in assignment_wandb_logs]
        all_first_f1_scores = [assignment_wandb_logs.get(f"{a}_First_F1_score", 0) for a in assignments if f"{a}_First_F1_score" in assignment_wandb_logs]
        all_overall_pass_scores = [assignment_wandb_logs.get(f"{a}_Overall_Pass", 0) for a in assignments if f"{a}_Overall_Pass" in assignment_wandb_logs]
        all_first_pass_scores = [assignment_wandb_logs.get(f"{a}_First_Pass", 0) for a in assignments if f"{a}_First_Pass" in assignment_wandb_logs]
    else:
        all_f1_scores = [assignment_wandb_logs.get(f"{a}_Overall_F1_Weighted", 0) for a in assignments if f"{a}_Overall_F1_Weighted" in assignment_wandb_logs]
        all_first_f1_scores = [assignment_wandb_logs.get(f"{a}_First_F1_Weighted", 0) for a in assignments if f"{a}_First_F1_Weighted" in assignment_wandb_logs]
        all_f1Beta_scores = [assignment_wandb_logs.get(f"{a}_Overall_F1Beta_Weighted", 0) for a in assignments if f"{a}_Overall_F1Beta_Weighted" in assignment_wandb_logs]
        all_first_f1Beta_scores = [assignment_wandb_logs.get(f"{a}_First_F1Beta_Weighted", 0) for a in assignments if f"{a}_First_F1Beta_Weighted" in assignment_wandb_logs]
        all_overall_pass_scores = [assignment_wandb_logs.get(f"{a}_Overall_Pass", 0) for a in assignments if f"{a}_Overall_Pass" in assignment_wandb_logs]
        all_first_pass_scores = [assignment_wandb_logs.get(f"{a}_First_Pass", 0) for a in assignments if f"{a}_First_Pass" in assignment_wandb_logs]

    if all_f1_scores:
        assignment_wandb_logs.update({
            "all_Overall_F1": np.mean(all_f1_scores),
            "all_First_F1": np.mean(all_first_f1_scores),
            "all_Overall_Pass": np.mean(all_overall_pass_scores),
            "all_First_Pass": np.mean(all_first_pass_scores),
            "all_Overall_F1Beta": np.mean(all_f1Beta_scores),
            "all_First_F1Beta": np.mean(all_first_f1Beta_scores),
        })
    
    return assignment_wandb_logs

def create_assignment_table(assignment_metrics_list, config):
    """Create wandb table for per-assignment metrics"""
    if not assignment_metrics_list:
        return None
        
    assignments = [439, 487, 492, 494, 502]
    table_data = []
    
    if config.Prediction == "Performance" or config.oneVsAll:
        columns = ["Assignment", "Overall_F1", "First_F1", "Overall_Accuracy", "First_Accuracy", 
                  "Overall_Precision", "First_Precision", "Overall_Recall", "First_Recall"]
    else:
        columns = ["Assignment", "Overall_F1_Weighted", "First_F1_Weighted", "Overall_Accuracy", "First_Accuracy", 
                  "Overall_Precision_Weighted", "First_Precision_Weighted", "Overall_Recall_Weighted", "First_Recall_Weighted"]
    
    for assignment in assignments:
        assignment_overall_scores = []
        assignment_first_scores = []
        
        for fold_metrics in assignment_metrics_list:
            if assignment in fold_metrics:
                assignment_overall_scores.append(fold_metrics[assignment]['overall'])
                assignment_first_scores.append(fold_metrics[assignment]['first'])
        
        if assignment_overall_scores:
            mean_overall = np.mean(assignment_overall_scores, axis=0)
            mean_first = np.mean(assignment_first_scores, axis=0)
            
            if config.Prediction == "Performance" or config.oneVsAll:
                row_data = [assignment, mean_overall[4], mean_first[4], mean_overall[1], mean_first[1],
                           mean_overall[2], mean_first[2], mean_overall[3], mean_first[3]]
            else:
                row_data = [assignment, mean_overall[1], mean_first[1], mean_overall[5], mean_first[5],
                           mean_overall[3], mean_first[3], mean_overall[4], mean_first[4]]
            
            table_data.append(row_data)
    
    return wandb.Table(data=table_data, columns=columns)



def logging_evaluation_metrics(first_total_scores_list, scores_list, first_scores_list, performance_list, mis_classification_list,
                               confusion_matrix_list, error_score_list, first_scores_pass_list, scores_pass_list, score_per_error_list, 
                               config, ErrorID_LEN, save_result, fold, assignment_metrics_list=None):
    print("***************************************** done ******************************************")
    
    if config.task_c and not config.oneVsAll:
        prediction_metrics = []
        print(mis_classification_list)
        for i in range(len(mis_classification_list)):
            prediction_metrics.append([mis_classification_list[i][0], mis_classification_list[i][1][2], mis_classification_list[i][2], mis_classification_list[i][1][0], mis_classification_list[i][1][1]])
        print("Average values of total, all zero, swaps, correct_pass, incorrect_errors : ", np.mean(prediction_metrics, axis=0))
        mis_classification_list = prediction_metrics
    else:
        print("Average values of mis classification : ", np.mean(mis_classification_list, axis=0))

    print("Average scores of the first attempts:   ", np.mean(first_total_scores_list, axis=0))
    print("Average scores of the first attempts std:", np.std(first_total_scores_list, axis=0))
    print("Average scores of all overall attempts: ", np.mean(performance_list, axis=0))
    print("Average scores of all overall attempt std:", np.std(performance_list, axis=0))
    print("Average scores of the first pass attempts:   ", np.mean(first_scores_pass_list, axis=0))
    print("Average scores of the first pass attempts std:   ", np.std(first_scores_pass_list, axis=0))
    print("Average scores of all overall pass attempts: ", np.mean(scores_pass_list, axis=0))
    print("Average scores of all overall pass attempts std: ", np.std(scores_pass_list, axis=0))
    print("best fold is :   ", fold[0])
    print("Average Errror Score:", np.mean(error_score_list))

    # Log per-assignment metrics
    assignment_wandb_logs = {}
    if assignment_metrics_list:
        assignment_wandb_logs = log_assignment_metrics(assignment_metrics_list, config)
        
        # Print per-assignment results
        print("\n" + "="*50)
        print("PER-ASSIGNMENT RESULTS:")
        print("="*50)
        assignments = [439, 487, 492, 494, 502]
        for assignment in assignments:
            if f"{assignment}_Overall_F1_score" in assignment_wandb_logs or f"{assignment}_Overall_F1_Weighted" in assignment_wandb_logs:
                if config.Prediction == "Performance" or config.oneVsAll:
                    f1_key = f"{assignment}_Overall_F1_score"
                    acc_key = f"{assignment}_Overall_Accuracy"
                else:
                    f1_key = f"{assignment}_Overall_F1_Weighted"
                    acc_key = f"{assignment}_Overall_Accuracy"
                
                print(f"Assignment {assignment}: F1={assignment_wandb_logs.get(f1_key, 'N/A'):.3f}, Acc={assignment_wandb_logs.get(acc_key, 'N/A'):.3f}")
        
        if "all_Overall_F1_score" in assignment_wandb_logs:
            print(f"ALL ASSIGNMENTS: F1={assignment_wandb_logs['all_Overall_F1_score']:.3f}, Acc={assignment_wandb_logs['all_Overall_Accuracy']:.3f}")
        print("="*50)

    # Combine original wandb logs with assignment logs
    wandb_logs = {
        "First_F1_score": np.mean(first_total_scores_list, axis=0)[1],
        "Overall_F1_score": np.mean(performance_list, axis=0)[1],
        "First_F1Beta_score": np.mean(first_total_scores_list, axis=0)[2],
        "Overall_F1Beta_score": np.mean(performance_list, axis=0)[2],
        "First_pass_F1": np.mean(first_scores_pass_list, axis=0)[1],
        "Overall_pass_F1": np.mean(scores_pass_list, axis=0)[1],
        "avg_all_zero": np.mean(mis_classification_list, axis=0)[1],
        "avg_swap": np.mean(mis_classification_list, axis=0)[2],
        "total": np.mean(mis_classification_list, axis=0)[0],
        "Error_Score": np.mean(error_score_list),
    }
    
    # Add assignment metrics to wandb logs
    wandb_logs.update(assignment_wandb_logs)
    
    # Log all metrics at once
    wandb.log(wandb_logs)

    # calculating overall performance for all folds
    if config.Prediction == "Performance" or config.oneVsAll:
        metrics = ['hamming', 'auc', 'precision', 'recall', 'f1', 'f1Beta']
        columns = ["category", "hm", "auc", "precision", "recall", "f1", "f1Beta"]
    else:
        metrics = ['hamming', 'f1', 'f1Beta', 'precision', 'recall', 'accuracy']
        columns = ["category", "hm", "f1", "f1Beta", "recall", "precision", "acc"]

    table_data = []
    data = np.mean(first_total_scores_list, axis=0)
    table_data.append(["first", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(first_total_scores_list, axis=0)
    table_data.append(["first std", data[0], data[1], data[2], data[3], data[4], data[5]])

    data = np.mean(performance_list, axis=0)
    table_data.append(["overall", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(performance_list, axis=0)
    table_data.append(["overall std", data[0], data[1], data[2], data[3], data[4], data[5]])

    data = np.mean(first_scores_pass_list, axis=0)
    table_data.append(["first_pass", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(first_scores_pass_list, axis=0)
    table_data.append(["first_pass_std", data[0], data[1], data[2], data[3], data[4], data[5]])

    data = np.mean(scores_pass_list, axis=0)
    table_data.append(["overall_pass", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(scores_pass_list, axis=0)
    table_data.append(["overall_pass_std", data[0], data[1], data[2], data[3], data[4], data[5]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance": table})

    # Log per-assignment performance table
    if assignment_metrics_list:
        assignment_table = create_assignment_table(assignment_metrics_list, config)
        if assignment_table:
            wandb.log({"Per-Assignment Performance": assignment_table})

    # ... rest of the existing code for mis_classification table, per-problem metrics, etc. ...
    
    table_data = []
    columns_2 = ["fold", "Total", "all zero", "swap"]
    for i in range(len(mis_classification_list)):
        problem_data = ["Fold" + str(i + 1), mis_classification_list[i][0], mis_classification_list[i][1], mis_classification_list[i][2]]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns_2)
    wandb.log({"Mis_classification": table})

    # calculating overall per problem for all folds
    calculate_average_metrics(first_scores_list, columns, metrics, "Avg First per problem")
    calculate_average_metrics(scores_list, columns, metrics, "Avg Overall per problem")

    # logging the error per id performance
    if not config.oneVsAll and config.Prediction != "Performance":
        log_scores_errorIDs(score_per_error_list, "Average metrics per error")

    # plotting the confusion matrix
    performance_array = np.array(performance_list)
    max_index = np.argmax(performance_array[:, 1])

    if config.train_errors_only:
        ErrorID_LEN -= 1

    if ErrorID_LEN >= 10:
        range_value = 10
    else:
        range_value = ErrorID_LEN

    if config.Prediction == "Performance" or config.oneVsAll:
        range_value = 1

    labels_first = ['ErrorID ' + str(i) for i in range(range_value)]

    cm_filename = os.path.join(save_result, "confusion_matrices_first_part1_"
                               + str(config.data_category)
                               + '_' + str(config.loss_type)
                               + 'top_' + str(config.number_errors)
                               + '_' + str(config.task_c)
                               + 'S' + str(config.single_threshold)
                               + 'C_' + str(config.use_code)
                               + 'E_' + str(config.use_errorIDs)
                               + 'R_' + str(config.use_reference)
                               + 'P_' + str(config.use_problem)
                               + '_' + str(ErrorID_LEN)
                               + '_' + config.Prediction + ".pdf")

    confusion_matrices = confusion_matrix_list[fold[0]]
    plot_confusion_matrix(config, confusion_matrices, labels_first, cm_filename)

    if ErrorID_LEN > 11:
        cm_filename = os.path.join(save_result, "confusion_matrices_first_part2_" + str(
            config.data_category) + '_' + str(ErrorID_LEN) + '_' + config.Prediction + ".pdf")
        labels_last = ['ErrorID ' + str(i) for i in range(ErrorID_LEN - range_value, ErrorID_LEN)]
        plot_confusion_matrix(config, confusion_matrices, labels_last, cm_filename)



def calculate_assignment_confusion_matrices(assignment_data, config, category):
    """Calculate confusion matrices for each assignment"""
    assignments = [439, 487, 492, 494, 502]
    assignment_cms = {}
    
    for assignment in assignments:
        if assignment_data[assignment]['predictions']:  # Only if we have data
            if config.Prediction == "Performance" or config.oneVsAll:
                # Binary classification confusion matrix
                overall_metrics = evaluate_binary_classification(
                    config, 
                    assignment_data[assignment]['ground_truth'], 
                    assignment_data[assignment]['predictions'], 
                    category
                )
                first_metrics = evaluate_binary_classification(
                    config, 
                    assignment_data[assignment]['first_ground_truth'], 
                    assignment_data[assignment]['first_predictions'], 
                    category
                )
                assignment_cms[assignment] = {
                    'overall': overall_metrics['confusion_matrix'],
                    'first': first_metrics['confusion_matrix']
                }
            else:
                # Multilabel classification confusion matrix
                overall_metrics = evaluate_multilabel_classification(
                    config, 
                    assignment_data[assignment]['ground_truth'], 
                    assignment_data[assignment]['predictions']
                )
                first_metrics = evaluate_multilabel_classification(
                    config, 
                    assignment_data[assignment]['first_ground_truth'], 
                    assignment_data[assignment]['first_predictions']
                )
                assignment_cms[assignment] = {
                    'overall': overall_metrics['confusion_matrix'],
                    'first': first_metrics['confusion_matrix']
                }
    
    return assignment_cms        


def plot_assignment_confusion_matrices(assignment_cms_list, config, save_result, ErrorID_LEN):
    """Plot confusion matrices for each assignment"""
    assignments = [439, 487, 492, 494, 502]
    
    # Average confusion matrices across folds
    avg_assignment_cms = {}
    for assignment in assignments:
        assignment_overall_cms = []
        assignment_first_cms = []
        
        for fold_cms in assignment_cms_list:
            if assignment in fold_cms:
                assignment_overall_cms.append(fold_cms[assignment]['overall'])
                assignment_first_cms.append(fold_cms[assignment]['first'])
        
        if assignment_overall_cms:
            avg_assignment_cms[assignment] = {
                'overall': np.mean(assignment_overall_cms, axis=0),
                'first': np.mean(assignment_first_cms, axis=0)
            }
    
    # Plot confusion matrices for each assignment
    for assignment in assignments:
        if assignment in avg_assignment_cms:
            # Determine number of classes and labels
            if config.Prediction == "Performance" or config.oneVsAll:
                num_classes = 1
                labels = ['ErrorID 0']
            else:
                if config.train_errors_only:
                    num_classes = min(ErrorID_LEN - 1, 10)
                    labels = [f'ErrorID {i+1}' for i in range(num_classes)]
                else:
                    num_classes = min(ErrorID_LEN, 10)
                    labels = [f'ErrorID {i}' for i in range(num_classes)]
            
            # Plot overall confusion matrices
            cm_filename = os.path.join(save_result, f"confusion_matrices_{assignment}_overall_"
                                       + str(config.data_category)
                                       + '_' + str(config.loss_type)
                                       + 'top_' + str(config.number_errors)
                                       + '_' + str(config.task_c)
                                       + 'S' + str(config.single_threshold)
                                       + 'C_' + str(config.use_code)
                                       + 'E_' + str(config.use_errorIDs)
                                       + 'R_' + str(config.use_reference)
                                       + 'P_' + str(config.use_problem)
                                       + '_' + str(ErrorID_LEN)
                                       + '_' + config.Prediction + ".pdf")
            
            plot_confusion_matrix(config, avg_assignment_cms[assignment]['overall'], 
                                labels, cm_filename, title_prefix=f"Assignment {assignment} - Overall")
            
            # Plot first attempt confusion matrices
            cm_filename_first = os.path.join(save_result, f"confusion_matrices_{assignment}_first_"
                                             + str(config.data_category)
                                             + '_' + str(config.loss_type)
                                             + 'top_' + str(config.number_errors)
                                             + '_' + str(config.task_c)
                                             + 'S' + str(config.single_threshold)
                                             + 'C_' + str(config.use_code)
                                             + 'E_' + str(config.use_errorIDs)
                                             + 'R_' + str(config.use_reference)
                                             + 'P_' + str(config.use_problem)
                                             + '_' + str(ErrorID_LEN)
                                             + '_' + config.Prediction + ".pdf")
            
            plot_confusion_matrix(config, avg_assignment_cms[assignment]['first'], 
                                labels, cm_filename_first, title_prefix=f"Assignment {assignment} - First")
            
            print(f"Saved confusion matrices for Assignment {assignment}")


def evaluate_per_error_with_assignments(pred, ground_truth, prediction, config, batch):
    """
    Evaluate per error class with assignment-specific breakdown
    """
    # Overall evaluation (existing functionality)
    precision_per_class = []
    recall_per_class = []
    f1_per_class = []
    f1B_per_class = []
    class_size = []

    # Assignment-specific evaluation
    assignments = [439, 487, 492, 494, 502]
    assignment_metrics = {assignment: {
        'precision': [],
        'recall': [],
        'f1': [],
        'f1_beta': [],
        'class_size': []
    } for assignment in assignments}

    # Get assignment mapping for each sample
    sample_assignments = []
    for s in range(len(batch)):
        # Find which assignment this sample belongs to based on attempted questions
        if not config.two_step:
            delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
            gt = batch[s][1:, config.questions * 2 + config.MAX_QUESTION_LEN_partII
                    + config.MAX_QUESTION_LEN_partI :] 
            rows_with_ones = torch.any(gt == 1, dim=1)
            delta = delta.detach().cpu().numpy()[rows_with_ones]
        else:
            delta = batch[s]    # for two steps this is list of delta and not batch

        attempted_problems = []
        
        for i in range(delta.shape[0]):
            for j in range(config.questions):
                if delta[i, j] == 1:
                    attempted_problems.append(j)
                    break

        
        if attempted_problems:
            # Record assignment for every attempted problem in this sample
            assignments_for_sample = [get_assignment_from_problem_id(pid) for pid in attempted_problems]
            sample_assignments.extend(assignments_for_sample)
        else:
            sample_assignments.append([])

    # Calculate metrics per error class
    num_error_classes = ground_truth.shape[1] #len(ground_truth[0]) if ground_truth else 0
    
    for error_class in range(num_error_classes):
        # Overall metrics
        class_true = [ground_truth[j][error_class] for j in range(len(ground_truth))]
        class_pred = [prediction[j][error_class] for j in range(len(prediction))]

        precision = precision_score(class_true, class_pred, zero_division=0.0)
        recall = recall_score(class_true, class_pred, zero_division=0.0)
        f1 = f1_score(class_true, class_pred, zero_division=0.0)
        f1_beta = fbeta_score(class_true, class_pred, beta=0.5, zero_division=0.0)

        precision_per_class.append(precision)
        recall_per_class.append(recall)
        f1_per_class.append(f1)
        f1B_per_class.append(f1_beta)
        class_size.append(len(class_true))

        # Assignment-specific metrics
        for assignment in assignments:
            # Filter data for this assignment and error class
            assignment_true = []
            assignment_pred = []
            
            for j in range(len(ground_truth)):
                if j < len(sample_assignments) and sample_assignments[j] == assignment:
                    assignment_true.append(ground_truth[j][error_class])
                    assignment_pred.append(prediction[j][error_class])
            
            if assignment_true:  # Only calculate if we have data
                try:
                    precision_assign = precision_score(assignment_true, assignment_pred, zero_division=0.0)
                    recall_assign = recall_score(assignment_true, assignment_pred, zero_division=0.0)
                    f1_assign = f1_score(assignment_true, assignment_pred, zero_division=0.0)
                    f1_beta_assign = fbeta_score(assignment_true, assignment_pred, beta=0.5, zero_division=0.0)
                    
                    assignment_metrics[assignment]['precision'].append(precision_assign)
                    assignment_metrics[assignment]['recall'].append(recall_assign)
                    assignment_metrics[assignment]['f1'].append(f1_assign)
                    assignment_metrics[assignment]['f1_beta'].append(f1_beta_assign)
                    assignment_metrics[assignment]['class_size'].append(len(assignment_true))
                except:
                    # Handle edge cases
                    assignment_metrics[assignment]['precision'].append(0.0)
                    assignment_metrics[assignment]['recall'].append(0.0)
                    assignment_metrics[assignment]['f1'].append(0.0)
                    assignment_metrics[assignment]['f1_beta'].append(0.0)
                    assignment_metrics[assignment]['class_size'].append(0)
            else:
                assignment_metrics[assignment]['precision'].append(0.0)
                assignment_metrics[assignment]['recall'].append(0.0)
                assignment_metrics[assignment]['f1'].append(0.0)
                assignment_metrics[assignment]['f1_beta'].append(0.0)
                assignment_metrics[assignment]['class_size'].append(0)

    # Print overall results
    print("\n" + "="*60)
    print("OVERALL ERROR CLASS PERFORMANCE:")
    print("="*60)
    for i in range(len(precision_per_class)):
        print(f"Error Class {i}:")
        print(f"  Class size: {class_size[i]}")
        print(f"  Precision: {precision_per_class[i]:.3f}")
        print(f"  Recall: {recall_per_class[i]:.3f}")
        print(f"  F1-score: {f1_per_class[i]:.3f}")
        print(f"  F1-score_beta: {f1B_per_class[i]:.3f}")

    # Print assignment-specific results
    print("\n" + "="*60)
    print("ASSIGNMENT-SPECIFIC ERROR CLASS PERFORMANCE:")
    print("="*60)
    for assignment in assignments:
        if any(size > 0 for size in assignment_metrics[assignment]['class_size']):
            print(f"\nAssignment {assignment}:")
            for error_class in range(len(assignment_metrics[assignment]['precision'])):
                if assignment_metrics[assignment]['class_size'][error_class] > 0:
                    print(f"  Error Class {error_class}:")
                    print(f"    Class size: {assignment_metrics[assignment]['class_size'][error_class]}")
                    print(f"    Precision: {assignment_metrics[assignment]['precision'][error_class]:.3f}")
                    print(f"    Recall: {assignment_metrics[assignment]['recall'][error_class]:.3f}")
                    print(f"    F1-score: {assignment_metrics[assignment]['f1'][error_class]:.3f}")
                    print(f"    F1-score_beta: {assignment_metrics[assignment]['f1_beta'][error_class]:.3f}")

    return precision_per_class, recall_per_class, f1B_per_class, assignment_metrics

def log_assignment_error_metrics(assignment_error_metrics_list, config):
    """Log per-assignment error class metrics to wandb"""
    assignments = [439, 487, 492, 494, 502]
    
    # Average metrics across folds
    avg_assignment_error_metrics = {}
    for assignment in assignments:
        avg_assignment_error_metrics[assignment] = {
            'precision': [],
            'recall': [],
            'f1': [],
            'f1_beta': [],
            'class_size': []
        }
    
    # Collect and average metrics across folds
    for assignment in assignments:
        num_error_classes = len(assignment_error_metrics_list[0][assignment]['precision']) if assignment_error_metrics_list else 0
        
        for error_class in range(num_error_classes):
            precision_scores = [fold_metrics[assignment]['precision'][error_class] for fold_metrics in assignment_error_metrics_list]
            recall_scores = [fold_metrics[assignment]['recall'][error_class] for fold_metrics in assignment_error_metrics_list]
            f1_scores = [fold_metrics[assignment]['f1'][error_class] for fold_metrics in assignment_error_metrics_list]
            f1_beta_scores = [fold_metrics[assignment]['f1_beta'][error_class] for fold_metrics in assignment_error_metrics_list]
            class_sizes = [fold_metrics[assignment]['class_size'][error_class] for fold_metrics in assignment_error_metrics_list]
            
            avg_assignment_error_metrics[assignment]['precision'].append(np.mean(precision_scores))
            avg_assignment_error_metrics[assignment]['recall'].append(np.mean(recall_scores))
            avg_assignment_error_metrics[assignment]['f1'].append(np.mean(f1_scores))
            avg_assignment_error_metrics[assignment]['f1_beta'].append(np.mean(f1_beta_scores))
            avg_assignment_error_metrics[assignment]['class_size'].append(np.mean(class_sizes))
    
    # Create wandb table
    table_data = []
    columns = ["Assignment", "Error_Class", "Precision", "Recall", "F1_Score", "F1_Beta", "Class_Size"]
    
    for assignment in assignments:
        for error_class in range(len(avg_assignment_error_metrics[assignment]['precision'])):
            if avg_assignment_error_metrics[assignment]['class_size'][error_class] > 0:
                row = [
                    assignment,
                    error_class,
                    round(avg_assignment_error_metrics[assignment]['precision'][error_class], 3),
                    round(avg_assignment_error_metrics[assignment]['recall'][error_class], 3),
                    round(avg_assignment_error_metrics[assignment]['f1'][error_class], 3),
                    round(avg_assignment_error_metrics[assignment]['f1_beta'][error_class], 3),
                    int(avg_assignment_error_metrics[assignment]['class_size'][error_class])
                ]
                table_data.append(row)
    
    if table_data:
        table = wandb.Table(data=table_data, columns=columns)
        wandb.log({"Per-Assignment Error Class Performance": table})
    
    # Log individual metrics to wandb with prefixes
    wandb_logs = {}
    for assignment in assignments:
        for error_class in range(len(avg_assignment_error_metrics[assignment]['precision'])):
            if avg_assignment_error_metrics[assignment]['class_size'][error_class] > 0:
                wandb_logs.update({
                    f"{assignment}_Error{error_class}_Precision": avg_assignment_error_metrics[assignment]['precision'][error_class],
                    f"{assignment}_Error{error_class}_Recall": avg_assignment_error_metrics[assignment]['recall'][error_class],
                    f"{assignment}_Error{error_class}_F1": avg_assignment_error_metrics[assignment]['f1'][error_class],
                    f"{assignment}_Error{error_class}_F1_Beta": avg_assignment_error_metrics[assignment]['f1_beta'][error_class],
                })
    
    wandb.log(wandb_logs)
    
    return avg_assignment_error_metrics   

def error_score(ground_truth, prediction):
    scores_list = []
    for i in range(len(ground_truth)):
        # Check the condition where it is pass and predicted fail for a student
        gts_vector = np.array(ground_truth[i].tolist(), dtype=np.float32)
        pred_vector = np.array(prediction[i].tolist(), dtype=np.float32)
        
        # Extract indices where values are 1
        pred_indices = np.where(pred_vector == 1)[0].tolist()
        gts_indices = np.where(gts_vector == 1)[0].tolist()

        if gts_vector[0] == 1 and pred_vector[0] != 1:
            score = -1
        elif gts_vector[0] == 0 and pred_vector[0] != 0:
            score = -1
        else:
            score = f1_score(ground_truth[i].tolist(), prediction[i].tolist(), average='macro', zero_division=0.0)
        
        scores_list.append(score)

    return scores_list


def get_error_reward_with_assignments(config, pred, ground_truth, prediction, batch):
    """
    Calculate error reward (PM reward system) with assignment-specific breakdown
    """
    # Initialize lists to store values for DataFrame
    pred_indices_list = []
    gts_indices_list = [] 
    scores_list = []
    
    # Assignment-specific tracking
    assignments = [439, 487, 492, 494, 502]
    assignment_scores = {assignment: [] for assignment in assignments}
    
    # Get assignment mapping for each sample
    sample_assignments = []
    for s in range(len(batch)):
        # Find which assignment this sample belongs to based on attempted questions
        if not config.two_step:
            delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
            gt = batch[s][1:, config.questions * 2 + config.MAX_QUESTION_LEN_partII
                    + config.MAX_QUESTION_LEN_partI :] 
            rows_with_ones = torch.any(gt == 1, dim=1)
            delta = delta.detach().cpu().numpy()[rows_with_ones]
        else:
            delta = batch[s]  
        
        attempted_problems = []
        
        for i in range(delta.shape[0]):
            for j in range(config.questions):
                if delta[i, j] == 1:
                    attempted_problems.append(j)
                    break
        
        if attempted_problems:
            # Record assignment for every attempted problem in this sample
            assignments_for_sample = [get_assignment_from_problem_id(pid) for pid in attempted_problems]
            sample_assignments.extend(assignments_for_sample)
        else:
            sample_assignments.append([])

    for i in range(len(ground_truth)):
        # Check the condition where it is pass and predicted fail for a student
        gts_vector = np.array(ground_truth[i].tolist(), dtype=np.float32)
        pred_vector = np.array(prediction[i].tolist(), dtype=np.float32)
        
        # Extract indices where values are 1
        pred_indices = np.where(pred_vector == 1)[0].tolist()
        gts_indices = np.where(gts_vector == 1)[0].tolist()

        if gts_vector[0] == 1 and pred_vector[0] != 1:
            score = -1
        elif gts_vector[0] == 0 and pred_vector[0] != 0:
            score = -1
        else:
            score = f1_score(ground_truth[i].tolist(), prediction[i].tolist(), average='macro', zero_division=0.0)
        
        scores_list.append(score)

        pred_indices_list.append(pred_indices)
        gts_indices_list.append(gts_indices)
        
        # Add score to assignment-specific tracking
        if i < len(sample_assignments) and sample_assignments[i] is not None:
            assignment_scores[sample_assignments[i]].append(score)

    # Calculate overall and per-assignment average scores
    overall_score = np.mean(scores_list)
    assignment_avg_scores = {}
    
    for assignment in assignments:
        if assignment_scores[assignment]:  # Only if we have data
            assignment_avg_scores[assignment] = np.mean(assignment_scores[assignment])
        else:
            assignment_avg_scores[assignment] = 0.0

    # Print results
    print(f"\n{'='*60}")
    print("ERROR REWARD SCORES (PM Reward System):")
    print(f"{'='*60}")
    print(f"Overall Error Score: {overall_score:.3f}")
    print(f"Per-Assignment Error Scores:")
    for assignment in assignments:
        if assignment_scores[assignment]:
            print(f"  Assignment {assignment}: {assignment_avg_scores[assignment]:.3f} (n={len(assignment_scores[assignment])})")
        else:
            print(f"  Assignment {assignment}: No data")

    # Create DataFrame for wandb logging
    df_data = []
    for i in range(len(scores_list)):
        assignment = sample_assignments[i] if i < len(sample_assignments) else None
        df_data.append({
            "pred_vector": pred_indices_list[i],
            "gts_vector": gts_indices_list[i],
            "score": scores_list[i],
            "assignment": assignment
        })
    
    df = pd.DataFrame(df_data)
    wandb.log({"error_reward_log": wandb.Table(dataframe=df)})
    
    return overall_score, assignment_avg_scores


def log_assignment_error_scores(assignment_error_scores_list, config):
    """Log per-assignment error scores to wandb"""
    assignments = [439, 487, 492, 494, 502]
    
    # Average error scores across folds for each assignment
    avg_assignment_error_scores = {}
    for assignment in assignments:
        assignment_scores = []
        for fold_scores in assignment_error_scores_list:
            if assignment in fold_scores and fold_scores[assignment] is not None:
                assignment_scores.append(fold_scores[assignment])
        
        if assignment_scores:
            avg_assignment_error_scores[assignment] = np.mean(assignment_scores)
        else:
            avg_assignment_error_scores[assignment] = 0.0
    
    # Create wandb logs
    error_score_logs = {}
    for assignment in assignments:
        error_score_logs[f"{assignment}_Error_Score"] = avg_assignment_error_scores[assignment]
    
    # Calculate overall average across assignments
    all_assignment_scores = [score for score in avg_assignment_error_scores.values() if score != 0.0]
    if all_assignment_scores:
        error_score_logs["all_Error_Score"] = np.mean(all_assignment_scores)
    
    wandb.log(error_score_logs)
    
    # Create table for error scores
    table_data = []
    columns = ["Assignment", "Error_Score", "Description"]
    
    for assignment in assignments:
        table_data.append([
            assignment, 
            round(avg_assignment_error_scores[assignment], 3),
            "PM Reward System Score"
        ])
    
    if all_assignment_scores:
        table_data.append([
            000, 
            round(np.mean(all_assignment_scores), 3),
            "Average across all assignments"
        ])
    
    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Per-Assignment Error Scores": table})
    
    print(f"\n{'='*50}")
    print("LOGGED PER-ASSIGNMENT ERROR SCORES:")
    print(f"{'='*50}")
    for assignment in assignments:
        print(f"Assignment {assignment}: {avg_assignment_error_scores[assignment]:.3f}")
    if all_assignment_scores:
        print(f"Overall Average: {np.mean(all_assignment_scores):.3f}")
    print(f"{'='*50}")
    
    return avg_assignment_error_scores         