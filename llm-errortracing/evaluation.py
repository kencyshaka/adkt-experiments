import abc
import ast
import math
import os
import sys

import numpy as np
np.float_ = np.float64
import wandb
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import hamming_loss, accuracy_score, precision_score, recall_score, fbeta_score, f1_score, \
    multilabel_confusion_matrix, roc_auc_score, average_precision_score
from matplotlib.backends.backend_pdf import PdfPages

# --- Make sibling modules / packages importable (package dir has a hyphen) ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS_DIR,
           os.path.abspath(os.path.join(_THIS_DIR, '..')),
           os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Shared utilities (fall back to the original src util during incremental migration)
try:
    from common.util import *  # noqa: F401,F403
except ImportError:
    from util import *  # noqa: F401,F403


def _get_codebleu():
    """Lazy import of the CodeBLEU evaluator (pulls heavy NLP deps)."""
    from evaluator.CodeBLEU import calc_code_bleu
    return calc_code_bleu


def _get_graph_matrix():
    """Lazy import of graph_matrix plotting/metrics helpers (pulls seaborn)."""
    from graph_matrix import (
        save_metrics_csv, plot_errorid_confusion_grid, ensure_outdir,
        build_outputs_from_file, preds_to_errorid_sets,
    )
    return (save_metrics_csv, plot_errorid_confusion_grid, ensure_outdir,
            build_outputs_from_file, preds_to_errorid_sets)


def remove_none_values(predictions, ground_truth):
    
    filtered_predictions = []
    filtered_ground_truth = []
    none_count = 0

    for pred, gt in zip(predictions, ground_truth):
        if pred is not None:
            filtered_predictions.append(pred)
            filtered_ground_truth.append(gt)
        else:
            none_count += 1
    
    print("the list with None", none_count,"without", len(filtered_predictions),len(filtered_ground_truth))

    return filtered_predictions,filtered_ground_truth
    

def performance_granular_correctness(df, error_df, save_result, config, ass_id):
    scores = {}
    first_scores = {}
    error_indices = error_df.set_index('key')['value'].to_dict()
    print(f"[{ass_id}] the error_indices", error_indices)
    print(f"[{ass_id}] {df.head()}")
    # Dynamically get the list of unique questions
    question_list = sorted(df['problem_id'].unique())
    score_names_binary = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta',]
    
    preds_list, gts_list, first_preds_list, first_gts_list = get_attempted_question_correctness(df, error_indices, config)

    #print("preds_list",preds_list)
    #print("gts_list",gts_list)

    predictions_list = df['error_class'].tolist()
    prediction_vector = [ast.literal_eval(error)[0] for error in predictions_list]
    
    ground_truth = df['target_errors'].tolist()
    gts_vector = [0 if get_errorID_embeddings(error_indices, error, config)[0] == 0 else 1
                    for error in ground_truth
                    ]   
    #print("predictions",predictions)
    #print("ground_truth",ground_truth)

    ## calculate per question
    first_total_gts = []
    first_total_preds = []

    for j, question in enumerate(question_list):
        print("problem", question, len(preds_list[question]))

        preds, gts = remove_none_values(preds_list[question], gts_list[question])
        first_preds, first_gts = remove_none_values(first_preds_list[question], first_gts_list[question])

        metrics_values = evaluate_binary_classification(gts, preds)
        first_metrics_values = evaluate_binary_classification(first_gts, first_preds)

        print_metrics_multilabel(f'[{ass_id}] overall problem {question}', metrics_values)
        print_metrics_multilabel(f'[{ass_id}] first problem {question}', first_metrics_values)

        print_metrics_binary(' overall problem ' + str(j), metrics_values)
        print_metrics_binary(' first problem   ' + str(j), first_metrics_values)

        first_total_gts.extend(first_gts)
        first_total_preds.extend(first_preds)

    print("************ overall performance *****************")

    # the overall prediction of errors
    overall_metrics_values = evaluate_binary_classification(gts_vector, prediction_vector)
    overall_first_metrics_values = evaluate_binary_classification(first_total_gts, first_total_preds)

    print_metrics_binary('overall  :', overall_metrics_values)
    print_metrics_binary('First    :', overall_first_metrics_values)

    first_total_scores = extract_scores(overall_first_metrics_values, score_names_binary)
    overall_total_scores = extract_scores(overall_metrics_values, score_names_binary)
    
    print("**************************** Done, logging info ***********************************************************")

    wandb.log(
            {f"{ass_id}_First_ROC": first_total_scores[0],
         f"{ass_id}_First_F1": first_total_scores[3],
         f"{ass_id}_First_F1Beta": first_total_scores[4],
         f"{ass_id}_Overall_ROC": overall_total_scores[0],
         f"{ass_id}_Overall_F1": overall_total_scores[3],
         f"{ass_id}_Overall_F1Beta": overall_total_scores[4], 
        })

    # logging the overall table performance
    
      
    columns = ["category", "acc", "precision", "recall", "f1", "f1Beta"]

    table_data = []
    table_data.append(["first"] + first_total_scores)
    table_data.append(["overall"] + overall_total_scores)

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance": table})

    # logging per problem
    table_data = []
    for id in range(config.questions):
        problem_data = ["Problem_" + str(id + 1)] + first_scores[id]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Avg First per problem": table})

    for id in range(config.questions):
        problem_data = ["Problem_" + str(id + 1)] + scores[id]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Avg Overall per problem": table})
    
    print("**************************** Done ***********************************************************")


def evaluate_problem_cold_start(df: pd.DataFrame, assignment_id: int, error_indices, error_df, config):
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

    df_assign = df[df['assignment_id'] == assignment_id]
    df_questions = df_assign[df_assign['problem_id'].isin(question_ids)]
    df_first_attempt = df_questions.sort_values('grade').groupby(['user_id', 'problem_id']).first().reset_index()
    print(f"For this assignemt there are total number of submisisons {len(df_questions)} and for first attempt there are {len(df_first_attempt)}")      

    results = {}

    # Per-question metrics
    results['per_question'] = {}
    for qid in question_ids:
        # First attempt metrics
        q_df_first = df_first_attempt[df_first_attempt['problem_id'] == qid]
        y_true_first = [get_errorID_embeddings(error_indices, err, config) for err in q_df_first['target_errors']]
        y_pred_first = [get_errorID_embeddings(error_indices, err, config) for err in q_df_first['error_class']]
        y_true_first, y_pred_first = zip(*[(yt, yp) for yt, yp in zip(y_true_first, y_pred_first) if yt is not None and yp is not None]) if y_true_first and y_pred_first else ([], [])
        metrics_first = evaluate_multilabel_classification(list(y_true_first), list(y_pred_first)) if y_true_first and y_pred_first else None
        # Error score using get_error_reward
        error_score_first = None
        if not q_df_first.empty:
            error_scores = [get_error_reward(row, row['target_errors'], error_df, config) for _, row in q_df_first.iterrows()]
            error_score_first = np.mean(error_scores) if error_scores else None

        # Pass/fail extraction for first attempt
        pass_fail_preds_first, pass_fail_gts_first = get_predictions_for_pass_fail(list(y_pred_first), list(y_true_first)) if y_true_first and y_pred_first else ([], [])
        metrics_first_passfail = evaluate_binary_classification(pass_fail_gts_first, pass_fail_preds_first) if pass_fail_gts_first and pass_fail_preds_first else None

        # Overall metrics (all attempts)
        q_df_all = df_questions[df_questions['problem_id'] == qid]
        y_true_all = [get_errorID_embeddings(error_indices, err, config) for err in q_df_all['target_errors']]
        y_pred_all = [get_errorID_embeddings(error_indices, err, config) for err in q_df_all['error_class']]
        y_true_all, y_pred_all = zip(*[(yt, yp) for yt, yp in zip(y_true_all, y_pred_all) if yt is not None and yp is not None]) if y_true_all and y_pred_all else ([], [])
        metrics_all = evaluate_multilabel_classification(list(y_true_all), list(y_pred_all)) if y_true_all and y_pred_all else None
        # Error score using get_error_reward
        error_score_all = None
        if not q_df_all.empty:
            error_scores = [get_error_reward(row, row['target_errors'], error_df, config) for _, row in q_df_all.iterrows()]
            error_score_all = np.mean(error_scores) if error_scores else None

        # Pass/fail extraction for overall
        pass_fail_preds_all, pass_fail_gts_all = get_predictions_for_pass_fail(list(y_pred_all), list(y_true_all)) if y_true_all and y_pred_all else ([], [])
        metrics_all_passfail = evaluate_binary_classification(pass_fail_gts_all, pass_fail_preds_all) if pass_fail_gts_all and pass_fail_preds_all else None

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
    results['assignment_first_attempt_error_score_avg'] = None
    if not df_first_attempt.empty:
        error_scores = [get_error_reward(row, row['target_errors'], error_df, config) for _, row in df_first_attempt.iterrows()]
        results['assignment_first_attempt_error_score_avg'] = np.mean(error_scores) if error_scores else None
    results['assignment_overall_error_score_avg'] = None
    if not df_questions.empty:
        error_scores = [get_error_reward(row, row['target_errors'], error_df, config) for _, row in df_questions.iterrows()]
        results['assignment_overall_error_score_avg'] = np.mean(error_scores) if error_scores else None

    # Assignment-level metrics first attempts
    y_true_first_all = [get_errorID_embeddings(error_indices, err, config) for err in df_first_attempt['target_errors']]
    y_pred_first_all = [get_errorID_embeddings(error_indices, err, config) for err in df_first_attempt['error_class']]
    y_true_first_all, y_pred_first_all = zip(*[(yt, yp) for yt, yp in zip(y_true_first_all, y_pred_first_all) if yt is not None and yp is not None]) if y_true_first_all and y_pred_first_all else ([], [])
    metrics_first_all = evaluate_multilabel_classification(list(y_true_first_all), list(y_pred_first_all)) if y_true_first_all and y_pred_first_all else None
    results['assignment_first_attempt'] = metrics_first_all

    # pass/fail
    pass_fail_preds_first_all, pass_fail_gts_first_all = get_predictions_for_pass_fail(list(y_pred_first_all), list(y_true_first_all)) if y_true_first_all and y_pred_first_all else ([], [])
    metrics_first_all_passfail = evaluate_binary_classification(pass_fail_gts_first_all, pass_fail_preds_first_all) if pass_fail_gts_first_all and pass_fail_preds_first_all else None
    results['assignment_first_attempt_passfail'] = metrics_first_all_passfail

    # Assignment-level metrics all attempts
    y_true_all_attempts = [get_errorID_embeddings(error_indices, err, config) for err in df_questions['target_errors']]
    y_pred_all_attempts = [get_errorID_embeddings(error_indices, err, config) for err in df_questions['error_class']]
    y_true_all_attempts, y_pred_all_attempts = zip(*[(yt, yp) for yt, yp in zip(y_true_all_attempts, y_pred_all_attempts) if yt is not None and yp is not None]) if y_true_all_attempts and y_pred_all_attempts else ([], [])
    metrics_all_attempts = evaluate_multilabel_classification(list(y_true_all_attempts), list(y_pred_all_attempts)) if y_true_all_attempts and y_pred_all_attempts else None
    results['assignment_overall'] = metrics_all_attempts

    # pass/fail
    pass_fail_preds_all_attempts, pass_fail_gts_all_attempts = get_predictions_for_pass_fail(list(y_pred_all_attempts), list(y_true_all_attempts)) if y_true_all_attempts and y_pred_all_attempts else ([], [])
    metrics_all_attempts_passfail = evaluate_binary_classification(pass_fail_gts_all_attempts, pass_fail_preds_all_attempts) if pass_fail_gts_all_attempts and pass_fail_preds_all_attempts else None
    results['assignment_overall_passfail'] = metrics_all_attempts_passfail

    return results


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


def evaluate_next_n_attempts_max100(df, error_df, config, n=5, graph_matrix=False,
                                    graph_matrix_file=None, error_indices_file=None):
    # For each student, use only their first 100 submissions
    (save_metrics_csv, plot_errorid_confusion_grid, ensure_outdir,
     build_outputs_from_file, preds_to_errorid_sets) = _get_graph_matrix()
    # results = []
    score_names_multilabel = [
        'Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted',
        'Precision_Weighted', 'Recall_Weighted', 'Accuracy'
    ]
    score_names_binary = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']
    error_indices = error_df.set_index('key')['value'].to_dict()
    passfail_per_attempt = {}
    max_attempts = 100
    pass_preds_attempts = {i: [] for i in range(max_attempts)}
    pass_gts_attempts = {i: [] for i in range(max_attempts)}
    error_scores = {i: [] for i in range(max_attempts)}
    results = {i: [] for i in range(max_attempts)}
    metrics_per_attempt = {}
    count= 0
    below_count = 0
    none_count = {i: 0 for i in range(max_attempts)}
    good_count = {i: 0 for i in range(max_attempts)}
    # Group by user_id and select only the first five users for testing
    df = df.groupby('user_id')
    # df = [(user_id, group) for idx, (user_id, group) in enumerate(df) if idx < 3]
    for student_id, student_df in df:
        student_df_sorted = student_df.sort_values('grade').head(max_attempts + n)
        num_submissions = len(student_df_sorted)

        if num_submissions < (max_attempts + n):
            below_count += 1

        for i in range(num_submissions-n):
            if i < max_attempts:
                y_true_list = []
                y_pred_list = []
                for j in range(0, n):
                    row = student_df_sorted.iloc[i + j]
                    y_true = get_errorID_embeddings(error_indices, row['target_errors'], config)
                    y_pred = get_errorID_embeddings(error_indices, row['error_class'], config)
                    if y_pred is None:
                        print(f"Skipping row with None prediction: {row[['user_id', 'problem_id', 'error_class', 'target_errors']]}")
                        none_count[i] += 1
                    if y_true is not None and y_pred is not None:
                        good_count[i] += 1
                        y_true_list.append(y_true)
                        y_pred_list.append(y_pred)
                        
                        pass_preds_attempts[i].extend(y_pred_list)
                        pass_gts_attempts[i].extend(y_true_list)

                        results[i].append((y_true_list, y_pred_list))

                        # Error score using get_error_reward
                        error_score = get_error_reward(row, row['target_errors'], error_df, config)
                        error_scores[i].append(error_score)
                                              
        count += 1
        print(f"Processed student {count}, total submissions: {len(student_df)}")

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

    # Calculate metrics for each attempt index
    range_1 = range(0, 12)
    range_2 = range(12, 21)
    range_3 = range(30, 40)
    range_4 = range(10, 12)
    y_pred_1 = []
    y_true_1 = []
    y_pred_2 = []
    y_true_2 = []
    y_pred_3 = []
    y_true_3 = []
    y_pred_4 = []
    y_true_4 = []
    for attempt_num in range(0, max_attempts):
        error_scores[attempt_num]= np.mean(error_scores[attempt_num]) 
      
        # pass and fail
        preds = pass_preds_attempts[attempt_num]
        gts = pass_gts_attempts[attempt_num]
        pass_fail_preds, pass_fail_gts = get_predictions_for_pass_fail(preds, gts)
        if preds and gts:
            pf_metrics = evaluate_binary_classification(pass_fail_gts, pass_fail_preds)
            passfail_per_attempt[attempt_num] = {name: pf_metrics[name] for name in score_names_binary}

        pairs = results[attempt_num]
        if pairs:
            y_true_list, y_pred_list = zip(*pairs)
            y_true_flat = [item for sublist in y_true_list for item in sublist]
            y_pred_flat = [item for sublist in y_pred_list for item in sublist]


            filtered_y = preds_to_errorid_sets(y_true_flat)
            filtered_p = preds_to_errorid_sets(y_pred_flat)

            if config.model['graph_matrix'] and attempt_num in range_1:
                # return sets of active indices within range_1
                y_true_1.extend(filtered_y)
                y_pred_1.extend(filtered_p)

            if config.model['graph_matrix'] and attempt_num in range_2:
                # return sets of active indices within range_2
                y_true_2.extend(filtered_y)
                y_pred_2.extend(filtered_p)

            if config.model['graph_matrix'] and attempt_num in range_3:
                # return sets of active indices within range_3
                y_true_3.extend(filtered_y)
                y_pred_3.extend(filtered_p)

            if config.model['graph_matrix'] and attempt_num in range_4:
                # return sets of active indices within range_4
                y_true_4.extend(filtered_y)
                y_pred_4.extend(filtered_p)

            metrics = evaluate_multilabel_classification(y_true_flat, y_pred_flat)
            # metrics = evaluate_multilabel_classification(list(y_true_list), list(y_pred_list))
            metrics_per_attempt[attempt_num] = {name: metrics[name] for name in score_names_multilabel} 
    
    # Aggregate results 
    aggregated = {}
    aggregated['metrics_per_attempt'] = metrics_per_attempt
    aggregated['pass_fail_metrics'] = passfail_per_attempt
    aggregated["error_score_avg"] = error_scores

    if config.model['graph_matrix'] and n ==1:

        file = graph_matrix_file or config.model.get('graph_matrix_file')
        error_indices_file = error_indices_file or config.model.get('error_indices_file')
        if not file or not error_indices_file:
            raise ValueError(
                "graph_matrix output requires 'graph_matrix_file' and 'error_indices_file' "
                "(pass as arguments or set them in config.model)."
            )
        error_df = pd.read_csv(error_indices_file)
        error_indices = error_df.set_index('key')['value'].to_dict()
        print('Loaded error indices mapping:', error_indices)

        # build output paths (also extracts assignment id)
        base_dir, suffix, out_first_img, out_over_img, out_first_csv, out_over_csv, assignment_id = build_outputs_from_file(file)
        # print("the base_dir", base_dir)
        # print("the out_over_img", out_over_img)
        # print("the suffix", suffix)
        prefix_clean = f"student_range_1"
        suffix = f"range_1_cold_start"
        out_over_img = out_over_img.replace(".png", f"{suffix}_overall_grid.png")
        out_over_csv = out_over_csv.replace(".csv", f"{suffix}_overall_metrics.csv")
        print("the out_over_img", out_over_img)
        print("the out_over_csv", out_over_csv)
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_1, y_pred_1, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        prefix_clean = f"student_range_2"
        suffix = f"range_2_cold_start"
        out_over_img = out_over_img.replace(".png", f"{suffix}_overall_grid.png")
        out_over_csv = out_over_csv.replace(".csv", f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_2, y_pred_2, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        prefix_clean = f"student_range_3"
        suffix = f"range_3_cold_start"
        out_over_img = out_over_img.replace(".png", f"{suffix}_overall_grid.png")
        out_over_csv = out_over_csv.replace(".csv", f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_3, y_pred_3, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        prefix_clean = f"student_range_4"
        suffix = f"range_4_cold_start"
        out_over_img = out_over_img.replace(".png", f"{suffix}_overall_grid.png")
        out_over_csv = out_over_csv.replace(".csv", f"{suffix}_overall_metrics.csv")
        ensure_outdir(out_over_img)
        metrics_over = plot_errorid_confusion_grid(y_true_4, y_pred_4, max_error_id=7, save_path=out_over_img, error_dic= error_indices)
        save_metrics_csv(metrics_over, out_over_csv)

        return aggregated

    return aggregated


def process_student_cold_start(df, error_df, filename, config, max_attempts=100):
    """
    Evaluates cold start prediction for each student's next N attempts, regardless of question/assignment.
    Args:
        df (pd.DataFrame): DataFrame with all submissions.
        error_df (pd.DataFrame): DataFrame with error mappings.
        config (object): Configuration object.
        max_attempts (int): Number of attempts to evaluate per student.
    Returns:
        results (dict): Metrics per attempt number.
    """

    metrics_1 = evaluate_next_n_attempts_max100(df, error_df, config, n=1)
    metrics_5 = evaluate_next_n_attempts_max100(df, error_df, config, n=5)
    metrics_10 = evaluate_next_n_attempts_max100(df, error_df, config, n=10)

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



def process_problem_cold_start(df, error_df,result_path, configs, assignment_id):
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

    error_indices = error_df.set_index('key')['value'].to_dict()
    print("the error_indices",error_indices)
    results = evaluate_problem_cold_start(df, assignment_id, error_indices, error_df, configs)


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


def performance_granular_error(df, error_df, save_result, config, ass_id):
    scores = {}
    first_scores = {}
    error_indices = error_df.set_index('key')['value'].to_dict()
    print("the error_indices",error_indices)
    # Dynamically get the list of unique questions
    question_list = sorted(df['problem_id'].unique())
    score_names_multilabel = ['Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted', 'Precision_Weighted',
                              'Recall_Weighted', 'Accuracy']
    score_names_binary = ['Hamming_Loss', 'Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']

    print(df.columns)

    print("the size of df", len(df))
    print(f"[{ass_id}] {df.head()}")
#    exit()
    if config.model['with_Multi']:
        pass
    preds_list, gts_list, first_preds_list, first_gts_list = get_attempted_question(df, error_indices, config, question_list)
    predictions = df['error_class'].tolist()
    ground_truth = df['target_errors'].tolist()

    prediction_vector_list = [get_errorID_embeddings(error_indices, error, config) for error in predictions]
    gts_vector_list = [get_errorID_embeddings(error_indices, error, config) for error in ground_truth]

    ## calculate per question
    first_total_gts = []
    first_total_preds = []

    for j, question in enumerate(question_list):
        print("problem", question, len(preds_list[question]))

        preds, gts = remove_none_values(preds_list[question], gts_list[question])
        first_preds, first_gts = remove_none_values(first_preds_list[question], first_gts_list[question])

        metrics_values = evaluate_multilabel_classification(gts, preds)
        first_metrics_values = evaluate_multilabel_classification(first_gts, first_preds)

        scores[question] = extract_scores(metrics_values, score_names_multilabel)
        first_scores[question] = extract_scores(first_metrics_values, score_names_multilabel)

        print_metrics_multilabel(f'[{ass_id}] overall problem {question}', metrics_values)
        print_metrics_multilabel(f'[{ass_id}] first problem {question}', first_metrics_values)

        first_total_gts.extend(first_gts)
        first_total_preds.extend(first_preds)

    print("************ overall performance *****************")
    
    prediction_vector,gts_vector = remove_none_values(prediction_vector_list,gts_vector_list)
    #print("the overall before",len(prediction_vector_list),"after",len(prediction_vector))
    
    # the overall prediction of errors
    overall_metrics_values = evaluate_multilabel_classification(gts_vector, prediction_vector)
    overall_first_metrics_values = evaluate_multilabel_classification(first_total_gts, first_total_preds)

    print_metrics_multilabel(f'[{ass_id}] overall', overall_metrics_values)
    print_metrics_multilabel(f'[{ass_id}] First', overall_first_metrics_values)


    first_total_scores = extract_scores(overall_first_metrics_values, score_names_multilabel)
    overall_total_scores = extract_scores(overall_metrics_values, score_names_multilabel)

    precision_per_class, recall_per_class, f1_per_class = evaluate_per_error(gts_vector, prediction_vector)
    error_scores = [precision_per_class, recall_per_class, f1_per_class]

    # the overall prediction of the pass/fail bottom up approach.
    pass_fail_preds, pass_fail_gts = get_predictions_for_pass_fail(prediction_vector, gts_vector)
    first_total_preds_pass, first_total_gts_pass = get_predictions_for_pass_fail(first_total_preds, first_total_gts)

    overall_metrics_values_pass = evaluate_binary_classification(pass_fail_gts, pass_fail_preds)
    overall_first_metrics_values_pass = evaluate_binary_classification(first_total_gts_pass, first_total_preds_pass)
    first_total_scores_pass = extract_scores(overall_first_metrics_values_pass, score_names_binary)
    overall_total_scores_pass = extract_scores(overall_metrics_values_pass, score_names_binary)
    
    print_metrics_binary(f'[{ass_id}] over pass:', overall_metrics_values_pass)
    print_metrics_binary(f'[{ass_id}] First pas:', overall_first_metrics_values_pass)

    # calculating the codebleu values
     
    ground_truth_codes = df['target_code'].tolist()
    generated_codes = df['code'].tolist()
    
    if config.overview['prediction'] == 'code':
        print(f"the length of the generated codes to be evaluated with codebleu {len(generated_codes)}") 
        codebleu_score, detailed_codebleu_score = compute_code_bleu([ground_truth_codes], generated_codes)
    
    reward_df = get_reward_values(df, error_df, config)
    avg_error_score = reward_df['error_score'].mean()
    print(f"[{ass_id}] the error score list size {'*'*40}", len(reward_df['error_score']))
    print(f"[{ass_id}] average error score: {avg_error_score}")
    #print(f"[{ass_id}] {reward_df['error_score'].tolist()}")
    print(f"[{ass_id}] **************************** Done, logging info ***********************************************************")

    wandb.log(
        {f"{ass_id}_First_F1": first_total_scores[1],
         f"{ass_id}_Overall_F1": overall_total_scores[1],
         f"{ass_id}_First_F1Beta": first_total_scores[2],
         f"{ass_id}_Overall_F1Beta": overall_total_scores[2],
         f"{ass_id}_First_passF1": first_total_scores_pass[1],
         f"{ass_id}_Overall_passF1": overall_total_scores_pass[1],
         f"{ass_id}_error": reward_df['error_score'].mean(),
         })

    if config.overview['prediction'] == 'code':
        wandb.log({
            f"{ass_id}_CodeBleu": codebleu_score,
            f"{ass_id}_CodeBleu_detailed": detailed_codebleu_score,
            f"{ass_id}_Reward": reward_df['reward'].mean(),
            f"{ass_id}_syntax": reward_df['syntax'].mean(),
            f"{ass_id}_dfg":reward_df['dfg'].mean(),
            f"{ass_id}_ngram":reward_df['ngram'].mean(),
            f"{ass_id}_weighted_ngram":reward_df['weighted_gram'].mean(),
            f"{ass_id}_detailed_codebleu":detailed_codebleu_score,
        })

    # Add ass_id to table columns
    columns = [f"{ass_id}_category", "hm", "f1", "f1Beta", "recall", "precision", "acc"]

    table_data = []
    table_data.append([f"{ass_id}_first"] + first_total_scores)
    table_data.append([f"{ass_id}_overall"] + overall_total_scores)
    table_data.append([f"{ass_id}_first_pass", first_total_scores_pass[0], first_total_scores_pass[4], first_total_scores_pass[5], first_total_scores_pass[3], first_total_scores_pass[2], first_total_scores_pass[1]])
    table_data.append([f"{ass_id}_overall_pass", overall_total_scores_pass[0], overall_total_scores_pass[4], overall_total_scores_pass[5], overall_total_scores_pass[3], overall_total_scores_pass[2], overall_total_scores_pass[1]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({f"{ass_id}_Overall performance": table})

    # logging per problem
    table_data = []
    for problem_id in question_list:
        problem_data = [f"{ass_id}_Problem_{problem_id}"] + first_scores[problem_id]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({f"{ass_id}_Avg First per problem": table})

    # Repeat for overall scores per problem
    table_data = []
    for problem_id in question_list:
        problem_data = [f"{ass_id}_Problem_{problem_id}"] + scores[problem_id]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({f"{ass_id}_Avg Overall per problem": table})

    # logging per error
    error_columns = [f"{ass_id}_errorIDs", "Precision", "Recall", "F1score"]
    table_data = []
    for i in range(config.top_error_size):
        error_data = [f"{ass_id}_ErrorID_" + str(i + 1), error_scores[0][i], error_scores[1][i], error_scores[2][i]]
        table_data.append(error_data)

    table = wandb.Table(data=table_data, columns=error_columns)
    wandb.log({f"{ass_id}_Avg per error": table})

    # plotting and logging confusion matrix
    labels_first = [f"{ass_id}_ErrorID " + str(i) for i in range(config.top_error_size)]
    cm_filename = os.path.join(save_result, f"{ass_id}_confusion_matrices.pdf")
    confusion_matrix = overall_metrics_values['confusion_matrix']
    plot_confusion_matrix(confusion_matrix, labels_first, cm_filename)

    print("**************************** Done ***********************************************************")
    
    return reward_df


def get_reward_values(df, error_df, configs):
    if configs.overview['prediction'] == 'code':
        for idx, row in df.iterrows():
            _,_,_,_,error,detailed_codebleu,reward = pattern_match_reward_system(row['target_errors'], row['target_code'], row, error_df, configs)
            ngram, weighted_gram, syntax, dfg = detailed_codebleu 
            df.at[idx, 'error_score'] = error
            df.at[idx, 'syntax'] = syntax
            df.at[idx, 'dfg'] = dfg
            df.at[idx, 'ngram'] = ngram
            df.at[idx, 'weighted_gram'] = weighted_gram
            df.at[idx, 'reward'] = reward
    else:
        for idx, row in df.iterrows():
            df.at[idx, 'error_score'] = get_error_reward(row,row['target_errors'],error_df, configs)

    return df


def pattern_match_reward_system(target_errors, target_code, generated_profile, error_df, configs):
    error_score = 0
    codebleu_score = 0
    detailed_codebleu_score = []

    # error difference estimation
    if configs.reward_error:
        if generated_profile['error_class'] == '' and not configs.reward_codebleu:
            #The compile could not compile the code so we take the codebleu value instead if it codebleu value is not included in the reward value else we keep it 0.0.
            error_score, _ = get_codebleu_reward(generated_profile,target_code)
        elif generated_profile['error_class'] == '' and configs.reward_codebleu:
            error_score = 0.0
        else:
            #the code was compiled successfully
            error_score = get_error_reward(generated_profile,target_errors,error_df,configs)

    # evaluation of code similarity
    if configs.reward_codebleu:
        codebleu_score, detailed_codebleu_score = get_codebleu_reward(generated_profile,target_code)

    # combine the reward
    reward = error_score  + codebleu_score #maximum can be 2
    
    # print(f"the reward is {reward}, error:{error_score} and codebleu:{detailed_codebleu_score} \n")

    return [target_code,generated_profile['code'],target_errors,generated_profile['error_class'],error_score,detailed_codebleu_score,reward]


def get_error_reward(generated_profile,target_errors,error_df, configs):
        error_indices = error_df.set_index('key')['value'].to_dict()
        pred_vector = get_errorID_embeddings(error_indices, generated_profile['error_class'], configs)
        gts_vector = get_errorID_embeddings(error_indices, target_errors, configs)
        scores={}
                
        if pred_vector is not None:
            # Check the condition where it is pass and predicted fail for a student
            if gts_vector[0] == 1 and pred_vector[0] != 1:
                score = -1
                #print("pass_fail 1","*"*40) 
            elif gts_vector[0] == 0 and pred_vector[0] != 0:
                score = -1
                #print("pass_fail 0","-"*40)
            else:
                scores = evaluate_multilabel_classification(gts_vector,pred_vector)
                score = scores['F1_Score_Macro']
        else: # the predicted error is outside the top ten selected errors
            score = 0.44444
        #print(f"pred_vector: {pred_vector} gts_vector: {gts_vector} score: {score}")
        return score 


def get_codebleu_reward(generated_profile,target_code):
    #generated_code = generated_profile['code']
    generated_code = generated_profile['code']
    ground_truth_code = target_code

    #print(f"the actual code {ground_truth_code} \n generated code: {generated_code}")
    codebleu_score, detailed_codebleu_score = compute_code_bleu([[ground_truth_code]],[generated_code])

    return codebleu_score, detailed_codebleu_score


def plot_confusion_matrix(confusion_matrices: object, labels_first: object, filename: object) -> object:
    # Create subplots for the first subset
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    axes = axes.ravel()

    print("confusion matrx file name ", filename)

    # Plot and save the confusion matrices for the first subset
    for i in range(len(labels_first)):
        axes[i].imshow(confusion_matrices[i], interpolation='nearest', cmap=plt.cm.Blues)
        axes[i].set_title('Confusion Matrix - ' + labels_first[i])
        axes[i].set_xticks([0, 1])
        axes[i].set_yticks([0, 1])
        axes[i].set_xticklabels(['Negative', 'Positive'])
        axes[i].set_yticklabels(['Negative', 'Positive'])
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('True')
        for row in range(2):
            for col in range(2):
                text_color = 'brown' if confusion_matrices[i][row, col] > confusion_matrices[i][col, col] / 2 else 'black'
                axes[i].text(col, row, confusion_matrices[i][row, col], ha='center', va='center', color=text_color)

    plt.tight_layout()
    # Save the figure to both PNG and PDF files
    fig.savefig(filename, format='png')
    pdf_filename = filename.replace('.png', '.pdf')
    fig.savefig(pdf_filename, format='pdf')
    plt.close(fig)
    plt.clf()

def get_attempted_question_correctness(df, error_indices, config, question_list):
    # Initialize the dictionaries
    preds = {k: [] for k in question_list}
    gts = {k: [] for k in question_list}
    first_preds = {k: [] for k in question_list}
    first_gts = {k: [] for k in question_list}

    # Populate the dictionaries
    for question in question_list:
        # Extract predictions and ground truths
        prediction = df[df['problem_id'] == question]['error_class'].tolist()
        ground_truth = df[df['problem_id'] == question]['target_errors'].tolist()

        # Convert predictions using error embeddings
        preds[question] = [ast.literal_eval(error)[0] for error in prediction]
        gts[question] = [
            0 if get_errorID_embeddings(error_indices, error, config)[0] == 0 else 1
            for error in ground_truth
        ]

        # Extract first attempt predictions and ground truths
        first_prediction = df[df['problem_id'] == question].groupby('user_id').first()['error_class'].tolist()
        first_ground_truth = df[df['problem_id'] == question].groupby('user_id').first()['target_errors'].tolist()

        # Convert first attempt predictions using error embeddings
        first_preds[question] = [ast.literal_eval(error)[0] for error in first_prediction]
        first_gts[question] = [
            0 if get_errorID_embeddings(error_indices, error, config)[0] == 0 else 1
            for error in first_ground_truth
        ]

    return preds, gts, first_preds, first_gts


def get_attempted_question(df, error_indices, config,question_list):
    # Initialize the dictionaries
    preds = {k: [] for k in question_list}
    gts = {k: [] for k in question_list}
    first_preds = {k: [] for k in question_list}
    first_gts = {k: [] for k in question_list}

    for question in question_list:
        prediction = df[df['problem_id'] == question]['error_class'].tolist()
        ground_truth = df[df['problem_id'] == question]['target_errors'].tolist()

        preds[question] = [get_errorID_embeddings(error_indices, error, config) for error in prediction]
        gts[question] = [get_errorID_embeddings(error_indices, error, config) for error in ground_truth]

        first_prediction = df[df['problem_id'] == question].groupby('user_id').first()['error_class'].tolist()
        first_ground_truth = df[df['problem_id'] == question].groupby('user_id').first()['target_errors'].tolist()

        first_preds[question] = [get_errorID_embeddings(error_indices, error, config) for error in first_prediction]
        first_gts[question] = [get_errorID_embeddings(error_indices, error, config) for error in first_ground_truth]

    # tools.display_dataframe_to_user(name="Predictions and Ground Truths Data", dataframe=df)
    return preds, gts, first_preds, first_gts


def print_metrics_multilabel(prefix, metrics_values):
    output = (
        f'{prefix} hamming: {metrics_values["Hamming_Loss"]}'
        f' f1: {metrics_values["F1_Score_Weighted"]}'
        f' f1_beta: {metrics_values["F1_Score_Beta_Weighted"]}'
        f' precision: {metrics_values["Precision_Weighted"]}'
        f' recall: {metrics_values["Recall_Weighted"]}'
        f' f1_macro: {metrics_values["F1_Score_Macro"]}'
        f' f1_beta_macro: {metrics_values["F1_Score_Beta_Macro"]}'
        f' precision_macro: {metrics_values["Precision_Macro"]}'
        f' recall_macro: {metrics_values["Recall_Macro"]}'
        f' sub_acc: {metrics_values["Accuracy"]}'
    )
    print(output)


def print_metrics_binary(prefix, metrics_values):
    output = (
       # f'{prefix} hamming: {metrics_values["Hamming_Loss"]}'
        f' {prefix} f1: {metrics_values["F1_Score"]}'
        f' f1_beta: {metrics_values["F1_Score_Beta"]}'
        f' precision: {metrics_values["Precision"]}'
        f' recall: {metrics_values["Recall"]}'
        f' roc_auc: {metrics_values["Accuracy"]}'
    )
    print(output)


def extract_scores(metrics_values, score_names):
    return [metrics_values[name] for name in score_names]


def evaluate_multilabel_classification(y_true, y_pred):

    # Calculate subset accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Calculate Hamming Loss
    hamming = hamming_loss(y_true, y_pred)

    # Calculate weighted-averaged precision, recall, and F1 score
    weighted_precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)  # , zero_division=1
    weighted_recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_f1_beta = fbeta_score(y_true, y_pred, average='weighted', beta=0.5, zero_division=0)

    # Calculate macro-averaged precision, recall, and F1 score
    macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0.0)
    macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    macro_f1_beta = fbeta_score(y_true, y_pred, average='macro', beta=0.5, zero_division=0)

    # calculate multilabel_confusion_matrix
    cm = multilabel_confusion_matrix(y_true, y_pred)

    # Create a dictionary to store the results
    metrics = {
        'Hamming_Loss': hamming,
        'Precision_Macro': macro_precision,
        'Precision_Weighted': weighted_precision,
        'Recall_Macro': macro_recall,
        'Recall_Weighted': weighted_recall,
        'F1_Score_Beta_Macro': macro_f1_beta,
        'F1_Score_Macro': macro_f1,
        'F1_Score_Weighted': weighted_f1,
        'F1_Score_Beta_Weighted': weighted_f1_beta,
        'Accuracy': accuracy,
        'confusion_matrix': cm,
    }

    return metrics


def evaluate_binary_classification(y_true, y_pred):
    y_pred_thresholded = y_pred

    # Calculate AUC
    try:
       # accuracy = roc_auc_score(y_true, y_pred)
        accuracy = average_precision_score(y_true, y_pred)
    except ValueError:
        print("---------------------------- I am here  -----------------------------------")
        accuracy = 0.5

    # Calculate Hamming Loss
    hamming = hamming_loss(y_true, y_pred_thresholded)

    # Calculate weighted-averaged precision, recall, and F1 score
    precision = precision_score(y_true, y_pred_thresholded, zero_division=0.0)  # , zero_division=1
    recall = recall_score(y_true, y_pred_thresholded, zero_division=0.0)
    f1 = f1_score(y_true, y_pred_thresholded, zero_division=0.0)
    f1_beta = fbeta_score(y_true, y_pred_thresholded, zero_division=0.0, beta=0.5)

    # calculate multilabel_confusion_matrix
    cm = multilabel_confusion_matrix(y_true, y_pred_thresholded)

    # Create a dictionary to store the results
    metrics = {
        'Hamming_Loss': hamming,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1,
        'F1_Score_Beta': f1_beta,
        'Accuracy': accuracy,
        'confusion_matrix': cm,
    }

    return metrics


def evaluate_per_error(ground_truth, prediction):
    # Initialize arrays to store the results per class
    precision_per_class = []
    recall_per_class = []
    f1_per_class = []

    # Calculate precision, recall, and F1 score per class
    for i in range(len(ground_truth[0])):
        class_true = [ground_truth[j][i] for j in range(len(ground_truth))]
        class_pred = [prediction[j][i] for j in range(len(prediction))]

        precision = precision_score(class_true, class_pred, zero_division=0)
        recall = recall_score(class_true, class_pred)
        f1 = f1_score(class_true, class_pred)

        precision_per_class.append(precision)
        recall_per_class.append(recall)
        f1_per_class.append(f1)

    # Print the results per class
    for i in range(len(precision_per_class)):
        print(f"Class {i}:")
        print(f"Precision: {precision_per_class[i]:.3f}")
        print(f"Recall: {recall_per_class[i]:.3f}")
        print(f"F1-score: {f1_per_class[i]:.3f}")

    return precision_per_class, recall_per_class, f1_per_class


def get_predictions_for_pass_fail(original_pred, original_gt):
    preds = []
    gts = []
    # length = len(original_gt)

    for i in range(len(original_gt)):  # 0.0 = no errors(pass) 1.0 = committed error(s)
        if original_pred[i][0] == 1.0:
            preds.append(0.0)    # student has passed
        else:
            preds.append(1.0)    # student has failed i.e presence of errors

        if original_gt[i][0] == 1.0:
            gts.append(0.0)
        else:
            gts.append(1.0)

    return preds, gts


def compute_code_bleu(ground_truth_codes, generated_codes):
    calc_code_bleu = _get_codebleu()
    params = '0.25,0.25,0.4,0.1'
    lang = 'java'
    codebleu_score, detailed_codebleu_score = calc_code_bleu.get_codebleu(pre_references=ground_truth_codes,
                                                                          hypothesis=generated_codes, 
                                                                          lang=lang, 
                                                                          params=params)
    return codebleu_score, detailed_codebleu_score


def process_error(error):
    if isinstance(error, int):
        error = str(error)

    if isinstance(error, float) and math.isnan(error):
        error = '-1'
        print("isinstance(error, float) and math.isnan(error)")

    if error is None:
        error = '-1'
        print("the error is None")

    return error


def get_errorID_embeddings(error_indices, error, configs):
    # #To remove any unwanted error formats     
    error = process_error(error)

    if '_' in error:
        # Split the error and handle -1 separately
        error_parts = error.split('_')
        error_ids = [int(id) for id in error_parts if id != '-1']

        if not error_ids: #it means the list had something like -1_-1_-1

            print("error_ids-------with-1_-1_-1","None", error)
            # To be removed from evalaution since it predicts only errors outside the top ten(not int the training dataset)
            return None
    elif error == '-1':
        print("error------- should be -1",error)
        # To be removed from evalautaion since it predicts only errors outside the top ten(not int the training dataset)
        return None

    else:
        error_ids = [int(error)]

    # Remove duplicates and convert the error_labels to follow the names from the dictionary error_indices
    error_ids = list(set(error_ids))
    error_ids = [error_indices.get(int(id), -1) for id in error_ids]


    if -1 in error_ids:
        #error_ids = [eid for eid in error_ids if eid != -1]
        print("error_ids------------------------------------- this is not expected check agian the convertion to vector",error_ids,error)

    #print("error_ids------- vector",error_ids,error)

    # Create a vector of size 10 with 1s at the specified indices
    vector_size = configs.top_error_size
    vector = np.zeros((1, vector_size))
    vector[0, error_ids] = 1

    return vector.tolist()[0]


class Metric():
    """
    Defines a text quality metric.
    """

    def get_name(self):
        return self.name

    @abc.abstractmethod
    def compute_metric(self, texts):
        pass


class Distinct_N(Metric):

    def __init__(self, n):
        """
        Distinct n-grams metrics. This is a sequence-level diversity metric.
        See https://www.aclweb.org/anthology/N16-1014 for more details.

        Args:
            n (int): n-grams
        """

        self.n = n
        self.name = f'Distinct_{n}'

    def compute_metric(self, texts):
        return self._distinct_ngrams(texts, self.n)

    def _distinct_ngrams(self, texts, n):
        total = 0.0
        for t in texts:
            try:
                pass
                # tokens = nltk.tokenize.word_tokenize(t)
                # n_distinct = len(set(ngrams(tokens, n)))
                # total += n_distinct/ len(tokens)
            except:
                continue

        return total / len(texts)
