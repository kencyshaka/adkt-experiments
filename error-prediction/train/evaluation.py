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
from evaluation_general import *


def performance_granular(batch, pred, ground_truth, prediction, config, class_label):

    scores = {}
    first_scores = {}
    score_names_multilabel = ['Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted', 'Precision_Weighted', 'Recall_Weighted', 'Accuracy']
    score_names_binary = ['Hamming_Loss', 'Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']

    if config.Prediction == "Performance":
        preds, gts, first_preds, first_gts = get_attempted_questions_performance(pred, batch, config)
    elif config.two_step:
        preds, gts, first_preds, first_gts = pred
    else:
        preds, gts, first_preds, first_gts = get_attempted_questions(pred, batch, config, class_label)

    ## calculate per question
    first_total_gts = []
    first_total_preds = []
    first_total_preds_pass = []
    first_total_gts_pass = []
    category = config.Prediction
    for j in range(config.questions):
        print("problem", j, len(preds[j]))

        if config.Prediction == "Performance" or config.oneVsAll :
            metrics_values = evaluate_binary_classification(config, gts[j], preds[j], category)
            first_metrics_values = evaluate_binary_classification(config, first_gts[j], first_preds[j], category)
            scores[j] = extract_scores(metrics_values, score_names_binary)
            first_scores[j] = extract_scores(first_metrics_values, score_names_binary)

            print_metrics_binary(' overall problem ** ' + str(j), metrics_values)
            print_metrics_binary(' first problem  ___ ' + str(j), first_metrics_values)

            first_total_gts.extend(first_gts[j])
            first_total_preds.extend(first_preds[j])
        else:
            metrics_values = evaluate_multilabel_classification(config, gts[j], preds[j])

            if config.train_errors_only and not config.task_c:
                first_metrics_values = evaluate_multilabel_classification(config, first_gts[j], first_preds[j])
                first_total_gts.extend(first_gts[j])
                first_total_preds.extend(first_preds[j])
            else:
                first_metrics_values = evaluate_multilabel_classification(config, first_gts[0][j], first_preds[0][j])
                first_total_gts.extend(first_gts[0][j])
                first_total_preds.extend(first_preds[0][j])

            scores[j] = extract_scores(metrics_values, score_names_multilabel)
            first_scores[j] = extract_scores(first_metrics_values, score_names_multilabel)

            print_metrics_multilabel(' overall problem ' + str(j), metrics_values)
            print_metrics_multilabel(' first problem   ' + str(j), first_metrics_values)

            if not config.oneVsAll or not (config.train_errors_only and not config.task_c):
                first_total_gts_pass.extend(first_gts[1][j])
                first_total_preds_pass.extend(first_preds[1][j])

    # Group data by assignment and calculate assignment-specific metrics
    
    assignment_data = group_data_by_assignment(preds, gts, first_preds, first_gts, config)
    assignment_metrics = calculate_assignment_metrics(assignment_data, config, score_names_binary, score_names_multilabel, category)
    # Calculate assignment-specific confusion matrices
    assignment_cms = calculate_assignment_confusion_matrices(assignment_data, config, category)
            
    print("************ overall performance per fold *****************")

    if config.oneVsAll or config.Prediction == "Performance": # Binary prediction
        mis_classification = [prediction.shape[0], 0, 0]
        print("the overall predictions",prediction[:40],"0  ", np.sum(prediction==0.0), "1    ",np.sum(prediction==1.0))
        print("the overall groundtruth",ground_truth[:40],"0  ", np.sum(ground_truth == 0.0), "1    ",np.sum(ground_truth== 1.0))
        overall_metrics_values = evaluate_binary_classification(config, ground_truth, prediction, category)
        print('cm   ',overall_metrics_values['confusion_matrix'])
        overall_first_metrics_values = evaluate_binary_classification(config, first_total_gts, first_total_preds, category)
        print_metrics_binary('overall  :', overall_metrics_values)
        print_metrics_binary('First    :', overall_first_metrics_values)
        first_total_scores = extract_scores(overall_first_metrics_values, score_names_binary)
        overall_total_scores = extract_scores(overall_metrics_values, score_names_binary)

        error_scores = [0.0, 0.0, 0.0]
        first_total_scores_pass = [0., 0., 0., 0., 0., 0.]
        overall_total_scores_pass = [0., 0., 0., 0., 0., 0.]

    else: # multilabel prediction
        prediction, all_zero_count, swap_count = check_predictions(prediction, ground_truth, config)
        print("the values of total prediction, all zeros, mixed          ", prediction.shape[0], all_zero_count,swap_count)

        mis_classification = [prediction.shape[0], all_zero_count, swap_count]
        overall_metrics_values = evaluate_multilabel_classification(config, ground_truth, prediction)
        overall_first_metrics_values = evaluate_multilabel_classification(config, first_total_gts, first_total_preds)
        print_metrics_multilabel('overall  :', overall_metrics_values)
        print_metrics_multilabel('First    :', overall_first_metrics_values)
        first_total_scores = extract_scores(overall_first_metrics_values, score_names_multilabel)
        overall_total_scores = extract_scores(overall_metrics_values, score_names_multilabel)

        
        # Updated per-error evaluation with assignment breakdown
        precision_per_class, recall_per_class, f1_per_class, assignment_error_metrics = evaluate_per_error_with_assignments(pred, ground_truth, prediction, config, batch)
        scores_per_error = [precision_per_class, recall_per_class, f1_per_class]
        
        # Updated error reward calculation with assignment breakdown
        error_score, assignment_error_scores = get_error_reward_with_assignments(config, pred, ground_truth, prediction, batch)

        if config.train_errors_only and not config.task_c: # calculating the pass/fail
            first_total_scores_pass = [0., 0., 0., 0., 0., 0.]
            overall_total_scores_pass = [0., 0., 0., 0., 0., 0.]
        else:
            pass_fail_preds, pass_fail_gts = get_predictions_for_pass_fail(prediction, ground_truth)
            overall_metrics_values_pass = evaluate_binary_classification(config, pass_fail_gts, pass_fail_preds,
                                                                     "Performance-error")
            overall_first_metrics_values_pass = evaluate_binary_classification(config, np.array(first_total_gts_pass),
                                                                           np.array(first_total_preds_pass),
                                                                           "Performance-error")
            first_total_scores_pass = extract_scores(overall_first_metrics_values_pass, score_names_binary)
            overall_total_scores_pass = extract_scores(overall_metrics_values_pass, score_names_binary)
            print_metrics_binary('over pass:', overall_metrics_values_pass)
            print_metrics_binary('First pas:', overall_first_metrics_values_pass)
            
            print("PM-reward system Error Score:",error_score)
    print("the selected threshold: ", overall_metrics_values['threshold'])

    return first_total_scores, first_scores, scores, overall_total_scores, mis_classification, overall_metrics_values['confusion_matrix'], scores_per_error, first_total_scores_pass, overall_total_scores_pass, error_score, assignment_metrics, assignment_cms, assignment_error_metrics, assignment_error_scores

 
def evaluate_binary_classification(config, y_true, y_pred, category):
    threshold = get_threshold(config)

    if category == "Performance-error":
        y_pred_thresholded = y_pred
        accuracy = accuracy_score(y_true, y_pred_thresholded)

    else:
        y_pred_thresholded, threshold = threshold_nested_lists(y_pred, threshold, config)

        # Calculate AUC
        try:
            accuracy = roc_auc_score(y_true, y_pred)
        except ValueError:
            accuracy = 0.5

    if config.Prediction == "Performance": # changing 0 = pass and 1= error was committed
        y_true = np.array(y_true)
        y_true = 1 - y_true.astype(int)
        y_pred_thresholded = 1 - y_pred_thresholded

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
        'threshold': threshold,
    }

    return metrics


def evaluate_multilabel_classification(config, y_true, y_pred):
    threshold = get_threshold(config)
    #print("_________________",y_true)
    y_pred_thresholded, threshold = threshold_nested_lists(y_pred, threshold, config)

    # Calculate subset accuracy
    accuracy = accuracy_score(y_true, y_pred_thresholded)

    # Calculate Hamming Loss
    hamming = hamming_loss(y_true, y_pred_thresholded)

    # Calculate weighted-averaged precision, recall, and F1 score
    weighted_precision = precision_score(y_true, y_pred_thresholded, average='weighted', zero_division=0.0)  # , zero_division=1
    weighted_recall = recall_score(y_true, y_pred_thresholded, average='weighted', zero_division=0.0)
    weighted_f1 = f1_score(y_true, y_pred_thresholded, average='weighted', zero_division=0.0)
    weighted_f1_beta = fbeta_score(y_true, y_pred_thresholded, average='weighted', beta=0.5, zero_division=0.0)

    # Calculate macro-averaged precision, recall, and F1 score
    macro_precision = precision_score(y_true, y_pred_thresholded, average='macro', zero_division=0.0)
    macro_recall = recall_score(y_true, y_pred_thresholded, average='macro', zero_division=0.0)
    macro_f1 = f1_score(y_true, y_pred_thresholded, average='macro', zero_division=0.0)
    macro_f1_beta = fbeta_score(y_true, y_pred_thresholded, average='macro', zero_division=0.0, beta=0.5)

    # calculate multilabel_confusion_matrix
    cm = multilabel_confusion_matrix(y_true, y_pred_thresholded)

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
        'threshold': threshold,
    }

    return metrics

def get_error_reward(config,ground_truth, prediction):
    # Initialize lists to store values for DataFrame
    pred_indices_list = []
    gts_indices_list = [] 
    scores_list = []

    for i in range(len(ground_truth)):
        # Check the condition where it is pass and predicted fail for a student
        gts_vector = np.array(ground_truth[i].tolist(), dtype=np.float32)
        pred_vector = np.array(prediction[i].tolist(), dtype=np.float32)
        #print("pred_vector:",pred_vector,"gts_vector",gts_vector)
        # Extract indices where values are 1
        pred_indices = np.where(pred_vector == 1)[0].tolist()
        gts_indices = np.where(gts_vector == 1)[0].tolist()

        if gts_vector[0] == 1 and pred_vector[0] != 1:
            score = -1
            #print("pass but predicted false", "*"*30)
        elif gts_vector[0] == 0 and pred_vector[0] != 0:
            score = -1
            #print("false but predicted pass", "*"*30)
        else:
            #scores = evaluate_multilabel_classification(config,[gts_vector],[pred_vector])
            #scores = evaluate_multilabel_classification(config,ground_truth[i].tolist(),prediction[i].tolist())
            #score = scores['F1_Score_Macro']
            score = f1_score(ground_truth[i].tolist(),prediction[i].tolist(), average='macro', zero_division=0.0)
            #print(f"pred_vector: type(pred_vector) {pred_vector} gts_vector:{gts_vector} score: {score}, s:{s}, scores: {scores}")
        scores_list.append(score)
        # Append data to lists
        pred_indices_list.append(pred_indices)
        gts_indices_list.append(gts_indices)

    #print("the length", len(scores_list))
    #print("scores_list",scores_list)
    #print(np.mean(scores_list))
    # Create DataFrame
    df = pd.DataFrame({
        "pred_vector": pred_indices_list,
        "gts_vector": gts_indices_list,
        "score": scores_list
    })
    wandb.log({"error_reward_log": wandb.Table(dataframe=df)})

    return np.mean(scores_list)


def evaluate_per_error(ground_truth, prediction):
    # Initialize arrays to store the results per class
    precision_per_class = []
    recall_per_class = []
    f1_per_class = []
    f1B_per_class = []
    class_size = []

    # Calculate precision, recall, and F1 score per class
    for i in range(len(ground_truth[0])):
        class_true = [ground_truth[j][i] for j in range(len(ground_truth))]
        class_pred = [prediction[j][i] for j in range(len(prediction))]

        precision = precision_score(class_true, class_pred)
        recall = recall_score(class_true, class_pred)
        f1 = f1_score(class_true, class_pred)
        f1_beta = fbeta_score(class_true,class_pred, beta=0.5) 

        precision_per_class.append(precision)
        recall_per_class.append(recall)
        f1_per_class.append(f1)
        f1B_per_class.append(f1_beta)
        class_size.append(len(class_true))

    # Print the results per class
    for i in range(len(precision_per_class)):
        print(f"Class {i}:")
        print(f"Class size: {class_size[i]}")
        print(f"Precision: {precision_per_class[i]:.3f}")
        print(f"Recall: {recall_per_class[i]:.3f}")
        print(f"F1-score: {f1_per_class[i]:.3f}")
        print(f"F1-score_beta: {f1B_per_class[i]:.3f}")

    return precision_per_class, recall_per_class, f1B_per_class


def get_threshold(config):
    if config.general:
        return [round(config.threshold_1, 2), round(config.threshold_2, 2), round(config.threshold_3, 2), round(config.threshold_4, 2),
                     round(config.threshold_5, 2), round(config.threshold_6, 2), round(config.threshold_7, 2),
                     round(config.threshold_8, 2)]
    

    if config.single_threshold:
        threshold = round(config.threshold_1, 2)
    elif not config.single_threshold and config.train_errors_only: # erroIDss 9
        threshold = [round(config.threshold_2, 2), round(config.threshold_3, 2), round(config.threshold_4, 2),
                     round(config.threshold_5, 2), round(config.threshold_6, 2), round(config.threshold_7, 2),
                     round(config.threshold_8, 2), round(config.threshold_9, 2), round(config.threshold_10, 2)]
    elif not config.single_threshold and not config.train_errors_only: # erroIDss 10
        threshold = [round(config.threshold_1, 2),round(config.threshold_2, 2), round(config.threshold_3, 2), round(config.threshold_4, 2),
                     round(config.threshold_5, 2), round(config.threshold_6, 2), round(config.threshold_7, 2),
                     round(config.threshold_8, 2), round(config.threshold_9, 2), round(config.threshold_10, 2)]

    return threshold


def all_classes_below_threshold(pred, threshold):
    # print(pred.shape)
    if isinstance(threshold, list):
        return np.all(pred < np.array(threshold))
    else:
        return np.all(pred < threshold)


def find_dynamic_threshold(pred, initial_threshold, config):
    if all_classes_below_threshold(pred, initial_threshold):
        # If all classes are below the threshold, reduce the threshold
        if isinstance(initial_threshold, list):
            new_threshold = [t - config.threshold_step for t in initial_threshold]
            new_threshold = [t if t >= 0 else 0 for t in new_threshold]
        else:
            new_threshold = initial_threshold - config.threshold_step
            if new_threshold < 0:
                # Ensure the threshold doesn't go below 0
                new_threshold = 0

        return find_dynamic_threshold(pred, new_threshold, config)
    else:
        # Found a suitable threshold, return it
        return initial_threshold


def threshold_nested_lists(y_pred, threshold, config):
    # Initialize an empty list to store thresholded predictions
    y_pred_thresholded = []

    # Iterate through the elements in y_pred
    for pred in y_pred:
        if isinstance(pred, list):
            # If the element is a list, recursively call the function and unpack
            thresholded, threshold = threshold_nested_lists(pred, threshold, config)
        elif isinstance(pred, np.ndarray):
            if not config.dynamic:
                #print("pred in threshold",pred, threshold)
                thresholded = (pred > threshold).astype(float)
            else:
                # Find a dynamic threshold for this prediction
                dynamic_threshold = find_dynamic_threshold(pred, threshold, config)
                thresholded = (pred > dynamic_threshold).astype(float)

        else:
            if not config.dynamic:
                thresholded = (pred > threshold).astype(float)
            else:
                print("I am in the dynamics")
                dynamic_threshold = find_dynamic_threshold(pred, threshold, config)
                thresholded = (pred > dynamic_threshold).astype(float)
                threshold = dynamic_threshold
        # Resolve case where index 0 (pass) and other indices (errors) are both flagged.
        # If that happens, compare original probabilities: if prob[0] >= max(prob[1:]) keep only pass,
        # otherwise clear pass and keep the flagged error indices.
        def _resolve_pass_conflict(orig_pred, thr):
            """
            Resolve conflict when both pass (index 0) and other errors (1..) are flagged.
            Decide by comparing (prob - threshold) for index 0 vs max over indices 1..n.
            Handle scalar threshold or per-class threshold list.
            """
            try:
                probs = np.asarray(orig_pred).astype(float).ravel()
                thr_mask = np.asarray(thr).astype(float).ravel()
            except Exception:
                return thr

            if thr_mask.size > 1 and thr_mask[0] == 1 and np.any(thr_mask[1:] == 1):
                # Build threshold array matching probs shape
                t_arr = None
                if isinstance(threshold, (list, tuple, np.ndarray)):
                    t_arr = np.asarray(threshold).astype(float).ravel()
                    # If threshold list shorter than probs, broadcast scalar where missing
                    if t_arr.size != probs.size:
                        if t_arr.size == 1:
                            t_arr = np.repeat(t_arr[0], probs.size)
                        else:
                            # fallback: use scalar mean
                            t_arr = np.repeat(np.mean(t_arr), probs.size)
                else:
                    t_arr = np.repeat(float(threshold), probs.size)

                # compute deltas = prob - threshold
                deltas = probs - t_arr
                max_other_delta = np.max(deltas[1:]) if probs.size > 1 else -np.inf
                if deltas[0] >= max_other_delta:
                    out = np.zeros_like(thr_mask)
                    out[0] = 1.0
                else:
                    out = thr_mask.copy()
                    out[0] = 0.0
                return out

            return thr_mask

        # apply resolver only when we have an array-like original prediction
        try:
            resolved = _resolve_pass_conflict(pred, thresholded)
        except Exception:
            resolved = thresholded

        # Append the thresholded (possibly resolved) prediction to the result list
        y_pred_thresholded.append(resolved)

    return np.array(y_pred_thresholded), threshold


def get_attempted_questions_performance(pred, batch, config):
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}
    heatmap = False
    for s in range(pred.shape[0]):
        p, a, delta = select_student_performance(s, batch, pred, config, heatmap )

        if len(p) != (config.length - 1):
            p = p[1:]
            a = a[1:]
            delta = delta[1:]

        for i in range(len(p)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    preds[j].append(p[i])
                    gts[j].append(a[i])
                    if i == 0 or delta[
                        i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(p[i])
                        first_gts[j].append(a[i])
                    break

    return preds, gts, first_preds, first_gts


def get_attempted_questions(pred, batch, config, class_label):
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}
    first_gts_pass = {k: [] for k in range(config.questions)}
    first_preds_pass = {k: [] for k in range(config.questions)}

    if config.train_errors_only and not config.task_c:
        OE_asterick = True
    else:
        OE_asterick = False

    for s in range(pred.shape[0]):
        selected_p, selected_gt, delta = select_student_errorIDs(s, batch, pred, config, combine=False)

        if config.oneVsAll:
            selected_p = selected_p[:, class_label]
            selected_gt = selected_gt[:, class_label]
        else:
            selected_p, all_zero_count, swap_count = check_predictions(selected_p, selected_gt, config)
            if OE_asterick:
                pass_preds, pass_gts = [0,0]
            else:
                pass_preds, pass_gts = get_predictions_for_pass_fail(selected_p, selected_gt)

        for i in range(len(selected_p)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    preds[j].append(selected_p[i])
                    gts[j].append(selected_gt[i])
                    if i == 0 or delta[
                        i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(selected_p[i])
                        first_gts[j].append(selected_gt[i])
                        if not config.oneVsAll and not OE_asterick:
                            first_preds_pass[j].append(pass_preds[i])
                            first_gts_pass[j].append(pass_gts[i])
                    break
    if config.oneVsAll or OE_asterick:
        return preds, gts, first_preds, first_gts
    else:
        return preds, gts, [first_preds, first_preds_pass], [first_gts, first_gts_pass]


def select_student_performance(student, batch, pred, config, heatmap):
    s = student
    delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])

    temp = pred[s][:config.length - 1].mm(delta.T)
    index = torch.tensor([[i for i in range(config.length - 1)]],
                         dtype=torch.long)
    p = temp.gather(0, index)[0].detach().cpu().numpy()
    a = torch.div((torch.sub(batch[s][:, 0:config.questions], batch[s][:, config.questions:config.questions * 2]).sum(1) + 1), 2,
                  rounding_mode='trunc')[1:].detach().cpu().numpy()

    if not heatmap:
        for i in range(len(p)):
            if p[i] > 0:
                p = p[i:]
                a = a[i:]
                delta = delta[i:].detach().cpu().numpy()
                break
    else:

        a = torch.div((torch.sub(batch[s][:, 0:config.questions], batch[s][:, config.questions:config.questions * 2]) + 1), 2,
                      rounding_mode='trunc')[1:].detach().cpu().numpy()

        p = pred[s].detach().cpu().numpy()
        delta = delta.detach().cpu().numpy()
        for i in range(len(delta)):
            if np.sum(delta, axis=1)[i] > 0:
                p = p[i:]
                a = a[i:]
                delta = delta[i:]
                break

    if len(p) != (config.length - 1):
        p = p[1:]
        a = a[1:]
        delta = delta[1:]

    return p, a, delta


def select_student_errorIDs(student, batch, pred, config, combine):
    s = student
    delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
    # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
    gt = batch[s][1:, config.questions * 2 + config.MAX_QUESTION_LEN_partII
                  + config.MAX_QUESTION_LEN_partI :] #+ config.MAX_CODE_LEN * 3 + config.Reference_LEN

    if config.train_errors_only and config.task_c:
        # Exclude index 0, select indices 1 to 9
        rows_with_ones = torch.any(gt == 1, dim=1)
        selected_gt = gt[rows_with_ones]
        selected_gt = selected_gt[:, 1:].detach().cpu().numpy()
        selected_p = pred[s][rows_with_ones].detach().cpu().numpy()
        delta = delta.detach().cpu().numpy()[rows_with_ones]

    elif config.train_errors_only and not config.task_c:
        # Exclude index 0, select indices 1 to 9
        rows_with_ones = torch.any(gt[:, 1:10] == 1, dim=1)
        selected_gt = gt[rows_with_ones]
        selected_gt = selected_gt[:, 1:].detach().cpu().numpy()
        # Select the corresponding rows of p
        selected_p = pred[s][rows_with_ones].detach().cpu().numpy()
        delta = delta.detach().cpu().numpy()[rows_with_ones]

    else:
        rows_with_ones = torch.any(gt == 1, dim=1)
        selected_gt = gt[rows_with_ones].detach().cpu().numpy()

        # Select the corresponding rows of p
        if combine:
            selected_p = pred[0]
            preds = pred[1]
            rows_with_errors = selected_p < 0.5
            preds = preds[s][rows_with_ones]
            delta = delta.detach().cpu().numpy()[rows_with_ones]

            if len(preds) != (config.length - 1):
                preds = preds[1:]
                selected_gt = selected_gt[1:]
                delta = delta[1:]

            if preds.shape[1] == 10:
                preds = preds[:, 1:]

            # new_column = np.ones((selected_p.shape[0], 1))
            new_column = selected_p.reshape(-1, 1) # Create a tensor of ones with the same shape as pred
            new_column[rows_with_errors] = 0.0  # Modify values based on rows_with_errors
            modified_pred = np.concatenate((new_column, preds.detach().cpu().numpy()), axis=1)  # Concatenate the new column to the beginning of pred
            modified_pred[:, 1:] = modified_pred[:, 1:] * (1 - modified_pred[:, 0][:, np.newaxis])  # Update values in the modified_pred tensor based on the first column value
            selected_p = modified_pred

        else:
            selected_p = pred[s][rows_with_ones].detach().cpu().numpy()
            delta = delta.detach().cpu().numpy()[rows_with_ones]

    if not combine and (len(selected_p) != (config.length - 1)):
        selected_p = selected_p[1:]
        selected_gt = selected_gt[1:]
        delta = delta[1:]

    return selected_p, selected_gt, delta


def student_evaluation(preds, gt, config):

    threshold = get_threshold(config)
    data, _ = threshold_nested_lists(preds, threshold, config)
    incorrect_error = 0
    correct_pass = 0
    incorrect_pass = 0

    student_data = preds  # data
    student_gt = gt

    if config.task_c:
        for i in range(len(student_data)):
            # print("student_data[i]",student_data[i])
            # print("student_gt[i]",student_gt[i])
            if np.all(student_data[i] == 0.0) and np.all(student_gt[i] == 0.0):
                correct_pass += 1
            elif np.any(student_data[i] == 1.0) and np.all(student_gt[i] == 0.0):
                incorrect_error += 1
            elif np.all(student_data[i] == 0.0) and np.any(student_gt[i] == 1.0):
                incorrect_pass += 1

    elif not config.task_c and config.train_errors_only:    # task B
        for i in range(len(student_data)):
            if np.all(student_data[i] == 0.0) and np.any(student_gt[i] == 1.0):
                incorrect_pass += 1

    else:
        incorrect_pass = np.sum(np.all(student_data == 0.0, axis=1))

    return incorrect_pass


def check_predictions(data, gt, config):
    # Check if there's any prediction where none of the classes are above 0.5
    threshold = get_threshold(config)
    data_probs = data
    data, threshold = threshold_nested_lists(data, threshold, config)
    incorrect_error = 0
    correct_pass = 0
    incorrect_pass = 0
    if config.task_c:
        data, threshold = threshold_nested_lists(data, threshold, config)
        for i in range(len(data)):
            if np.all(data[i] == 0.0) and np.all(gt[i] == 0.0):
                correct_pass += 1
            elif np.any(data[i] == 1.0) and np.all(gt[i] == 0.0):
                incorrect_error += 1
            elif np.all(data[i] == 0.0) and np.any(gt[i] == 1.0):
                incorrect_pass += 1
        none_above_0_5_count = [correct_pass, incorrect_pass, incorrect_error]
        misprediction_count = 0
    elif not config.task_c and config.train_errors_only:
        data, threshold = threshold_nested_lists(data, threshold, config)
        for i in range(len(data)):
            if np.all(data[i] == 0.0) and np.any(gt[i] == 1.0):
                incorrect_error += 1
        none_above_0_5_count = incorrect_error
        misprediction_count = 0
    else:
        none_above_0_5_count = np.sum(np.all(data == 0.0, axis=1))

        # Find the index with the highest probability for each row
        misprediction_count = 0
        max_indices = np.argmax(data_probs, axis=1)

        # Create a mask for values above 0.5
        above_0_5_mask = data == 1
        # Set values to zero based on conditions
        for i in range(data.shape[0]):
            if max_indices[i] == 0:
                above_0_5_mask[i][0] = False
                if above_0_5_mask[i][1:].any():
                    misprediction_count += 1
            else:
                above_0_5_mask[i][1:] = False
                if above_0_5_mask[i][0]:
                    misprediction_count += 1
            data[i][above_0_5_mask[i]] = 0.0

    return data, none_above_0_5_count, misprediction_count


def logging_evaluation_metrics(first_total_scores_list, scores_list, first_scores_list, performance_list, mis_classification_list,
                               confusion_matrix_list, error_score_list, first_scores_pass_list, scores_pass_list, score_per_error_list, 
                               config, ErrorID_LEN, save_result, fold, assignment_metrics_list=None, assignment_cms_list=None, 
                               assignment_error_metrics_list=None, assignment_error_scores_list=None):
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
    print("best fold is :   ",fold[0])
    print("Average Errror Score:", np.mean(error_score_list))

    # Log per-assignment error scores
    if assignment_error_scores_list:
        avg_assignment_error_scores = log_assignment_error_scores(assignment_error_scores_list, config)
    

    # Update wandb logs to include assignment error scores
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

    # Add assignment metrics and error scores to wandb logs
    if assignment_metrics_list:
        assignment_wandb_logs = log_assignment_metrics(assignment_metrics_list, config)
        wandb_logs.update(assignment_wandb_logs)
    
    # Log all metrics at once
    wandb.log(wandb_logs)
    print("***************************************** logged ******************************************")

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
    # get the best confusion matrix i.e. the matrix with higher f1score_weighted
    performance_array = np.array(performance_list)
    max_index = np.argmax(performance_array[:, 1])

    # Define the labels for the first 10 errorIDs subset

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
    plot_confusion_matrix(config,confusion_matrices, labels_first, cm_filename)

    if ErrorID_LEN > 11:
        cm_filename = os.path.join(save_result, "confusion_matrices_first_part2_" + str(
            config.data_category) + '_' + str(ErrorID_LEN) + '_' + config.Prediction + ".pdf")
        labels_last = ['ErrorID ' + str(i) for i in range(ErrorID_LEN - range_value, ErrorID_LEN)]
        plot_confusion_matrix(confusion_matrices, labels_last, cm_filename)


def log_scores_errorIDs(error_score_list, filename):
    metric = ["errorIDs", "Precision", "Recall", "F1score"]

    # Calculate the average precision, recall, and F1-score for each class
    num_classes = len(error_score_list[0][0])
    average_precision = [0] * num_classes
    average_recall = [0] * num_classes
    average_f1 = [0] * num_classes

    num_folds = len(error_score_list)

    for fold in error_score_list:
        for i in range(num_classes):
            average_precision[i] += fold[0][i]
            average_recall[i] += fold[1][i]
            average_f1[i] += fold[2][i]

    # Calculate the average values by dividing by the number of folds
    average_precision = [round(precision / num_folds, 3) for precision in average_precision]
    average_recall = [round(recall / num_folds, 3) for recall in average_recall]
    average_f1 = [round(f1 / num_folds, 3) for f1 in average_f1]

    table_data = []
    for i in range(num_classes):
        problem_data = ["ErrorID" + str(i + 1), average_precision[i], average_recall[i], average_f1[i]]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=metric)
    wandb.log({filename: table})


def print_metrics_binary(prefix, metrics_values):
    output = (
        f'{prefix} hamming: {metrics_values["Hamming_Loss"]}'
        f' f1: {metrics_values["F1_Score"]}'
        f' f1_beta: {metrics_values["F1_Score_Beta"]}'
        f' precision: {metrics_values["Precision"]}'
        f' recall: {metrics_values["Recall"]}'
        f' sub_acc: {metrics_values["Accuracy"]}'
    )
    print(output)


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


def extract_scores(metrics_values, score_names):
    return [metrics_values[name] for name in score_names]


def calculate_average_metrics(scores_errorIDs_list, columns, metrics, filename):
    avg_metrics = []
    for problem in range(len(scores_errorIDs_list[0])):
        avg_problem_metrics = []

        for metric_idx, metric in enumerate(metrics):
            metric_sum = 0

            for run_scores in scores_errorIDs_list:
                metric_sum += run_scores[problem][metric_idx]

            avg_problem_metrics.append(metric_sum / len(scores_errorIDs_list))

        avg_metrics.append(avg_problem_metrics)

    avg_metrics = np.array(avg_metrics)

    table_data = []
    for problem_id, metrics in enumerate(avg_metrics):
        problem_data = ["Problem" + str(problem_id + 1)] + metrics.tolist()
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({filename: table})


def plot_confusion_matrix(config,confusion_matrices: object, labels_first: object, filename: object) -> object:
    # Create subplots for the first subset
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    axes = axes.ravel()

    print("confusion matrx file name ",filename)
    # Create a PDF file to save the confusion matrices
    pdf_pages = PdfPages(filename)

    # Plot and save the confusion matrices for the first subset
    for i in range(len(labels_first)):
        if config.oneVsAll:
            j = i + 1
        else:
            j = i
        # Plot the confusion matrix
        axes[i].imshow(confusion_matrices[j], interpolation='nearest', cmap=plt.cm.Blues)
        axes[i].set_title('Confusion Matrix - ' + labels_first[i])
        axes[i].set_xticks([0, 1])
        axes[i].set_yticks([0, 1])
        axes[i].set_xticklabels(['Negative', 'Positive'])
        axes[i].set_yticklabels(['Negative', 'Positive'])
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('True')

        # Add text annotations to indicate correct/incorrect predictions
        for row in range(2):
            for col in range(2):
                # Determine the text color based on the cell value
                text_color = 'brown' if confusion_matrices[j][row, col] > confusion_matrices[i][col, col]/2 else 'black'

                # Add the text annotation to the cell
                axes[i].text(col, row, confusion_matrices[j][row, col], ha='center', va='center', color=text_color)

    # Display the confusion matrix
    plt.tight_layout()
    # plt.show()

    # Save the figure to the PDF file
    pdf_pages.savefig(fig)

    pdf_pages.close()
    plt.close()

    # Log the confusion matrix to Weights & Biases

    wandb.log({labels_first[i]: wandb.Image(fig)})

    # Clear the current figure
    plt.clf()


def plot_heatmap(batch, pred, fold, batch_n, config, task):
    best_fold = fold[0]
    fold = fold[1]
    if best_fold == fold:
        if config.Prediction == "ErrorIDs":
            save_images = os.path.join(current_dir, '../../heatmaps/errors/'
                                       + task
                                       + '_' + str(config.loss_type)
                                       + '_D_' + str(config.dynamic)
                                       + '_S_' + str(config.single_threshold)
                                       + '_C_' + str(config.use_code)
                                       + '_E_' + str(config.use_errorIDs)
                                       + '_R_' + str(config.use_reference)
                                       + '_P_' + str(config.use_problem)
                                       )
            print("the saving folder is at :", save_images)
            if not os.path.isdir(save_images):
                os.makedirs(save_images)
            heat_map_errorIDs(pred, batch, fold, batch_n, config, save_images,task)
        else:
            save_images = os.path.join(current_dir, '../../heatmaps/performance/'
                                       + task
                                       + '_' + str(config.loss_type)
                                       + '_D_' + str(config.dynamic)
                                       + '_S_' + str(config.single_threshold)
                                       + '_C_' + str(config.use_code)
                                       + '_E_' + str(config.use_errorIDs)
                                       + '_R_' + str(config.use_reference)
                                       + '_P_' + str(config.use_problem)
                                       )
            print("the saving folder is at :", save_images)
            if not os.path.isdir(save_images):
                os.makedirs(save_images)
            heat_map_performance(pred, batch, fold, batch_n,  config, save_images)


def heat_map_performance(pred, batch, fold, batch_n, config, save_file):
    for s in range(pred.shape[0]):
        problems = []
        heatmap = True
        p, a, delta = select_student_performance(s, batch, pred, config, heatmap)

        for sk in delta:
            indices_with_one = np.where(sk == 1)[0]
            problems.append(indices_with_one[0]+1)

        # Define your threshold for considering p as 1
        threshold = get_threshold(config)
        # p, _ = threshold_nested_lists(p, threshold, config)
        p = p.T
        a = a.T
        # Create a binary mask for correct predictions
        mask_black_I = (a == 1) & (p >= threshold)
        mask_black_II = (a == 0) & (p < threshold)

        # Create a binary mask for incorrect predictions
        mask_red_I = (a == 0) & (p >= threshold)
        mask_red_II = (a == 1) & (p < threshold)

        # Create a custom colormap for the heatmap
        cmap = plt.cm.get_cmap("Blues")

        # Plot the heatmap
        fig, ax = plt.subplots(figsize=(15, 8))
        heatmap = ax.imshow(p, cmap=cmap, vmin=0, vmax=1)

        # Overlay the boxes on top of the heatmap
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                if i == problems[j]-1:
                    text = ax.text(j, i, int(a[i, j]), ha='center', va='center', color='black') # Display the labels on the heatmap
                    if mask_black_I[i, j] or mask_black_II[i,j]:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=None, edgecolor='yellow', lw=2))
                    elif mask_red_I[i, j] or mask_red_II[i, j]:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=None, edgecolor='red', lw=2))

        # Set x and y ticks
        ax.set_xticks(np.arange(len(problems)), problems)
        if config.train_errors_only:
            ax.set_yticks(np.arange(config.questions), np.arange(config.questions - 1) + 1)
        else:
            ax.set_yticks(np.arange(config.questions), np.arange(config.questions)+1)

        plt.colorbar(heatmap)
        plt.xlabel("Attempting Problem")
        plt.ylabel("Problems")

        plt.title("Heatmap for student " + str(s) + " fold " + str(fold))
        plt.tight_layout()
        plt.savefig(save_file + "/b" + str(batch_n) + "_s" + str(s) + "_f" + str(fold) + ".png")
        plt.close(fig=None)


def heat_map_errorIDs(pred, batch, fold, batch_n, config, save_file, task):
    if task == "taskBI-II":
        length = pred[0].shape[0]
    else:
        length = pred.shape[0]

    for s in range(length):
        problems = []
        if task == "taskBI-II":
            pred_1 = pred[0]
            pred_2 = pred[1]
            heatmap = False
            p_I, a, delta = select_student_performance(s, batch, pred_1, config, heatmap)
            p, a, delta = select_student_errorIDs(s, batch, [p_I, pred_2], config, combine=True)
        else:
            p, a, delta = select_student_errorIDs(s, batch, pred, config, combine=False)

        for sk in delta:
            indices_with_one = np.where(sk == 1)[0]
            problems.append(indices_with_one[0]+1)

        # Define your threshold for considering p as 1
        threshold = get_threshold(config)  # Adjust as needed
        p_thresholded, _ = threshold_nested_lists(p, threshold, config)
        p = p.T
        a = a.T

        # Create a binary mask for correct predictions
        mask_black_I = (a == 1) & (p_thresholded.T == 1 )

        # Create a binary mask for incorrect predictions unable to capture students errors
        mask_red_I = (a == 1) & (p_thresholded.T == 0 )

        # Create a binary mask for incorrect predictions assumes a student will commit an error while they will pass
        mask_red_II = (a == 0) & (p_thresholded.T == 1)

        # Create a custom colormap for the heatmap
        cmap = plt.cm.get_cmap("Blues")

        # Plot the heatmap
        fig, ax = plt.subplots(figsize=(15, 8))
        heatmap = ax.imshow(p, cmap=cmap, vmin=0, vmax=1)

        # Overlay the boxes on top of the heatmap
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                if mask_red_II[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=None, edgecolor='grey', lw=1.5))
                    text = ax.text(j, i, int(a[i, j]), ha='center', va='center', color='black')
                elif mask_black_I[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=None, edgecolor='yellow', lw=1.5))
                    text = ax.text(j, i, int(a[i, j]), ha='center', va='center', color='white')
                elif mask_red_I[i, j] :
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=None, edgecolor='red', lw=1.5))
                    text = ax.text(j, i, int(a[i, j]), ha='center', va='center', color='black')

        # Set x and y ticks
        ax.set_xticks(np.arange(len(problems)), problems)
        if config.train_errors_only:
            ax.set_yticks(np.arange(config.questions-1), np.arange(config.questions - 1) + 1)
        else:
            ax.set_yticks(np.arange(config.questions), ["pass", 1, 2, 3, 4, 5, 6, 7, 8, 9])

        # Display the labels on the heatmap
        '''
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                text = ax.text(j, i, int(a[i, j]), ha='center', va='center', color='black')
        '''
        plt.colorbar(heatmap)
        plt.xlabel("Attempting Problem")
        plt.ylabel("Results (Pass/specific errorsIDs)")

        plt.title("Heatmap for student " + str(s) + " fold " + str(fold))
        plt.tight_layout()
        plt.savefig(save_file + "/b" + str(batch_n) + "_s" + str(s) + "_f" + str(fold) + ".png")
        plt.close(fig=None)


def get_predictions_for_pass_fail(original_pred, original_gt):
    preds = []
    gts = []
    
    #print("original_pred",original_pred)
    #print("original_gt", original_gt)
    length = original_gt[0].shape[0]

    if length == 10 or length == 8:  # task C or task B or generalisation
        for i in range(len(original_gt)):
            if original_pred[i][0] == 1.0:
                preds.append(0.0)
            else:
                preds.append(1.0)

            gts.append(float(1 - original_gt[i][0]))  # 0 = no errors(pass) 1 = committed error(s)

    else:
        for i in range(len(original_gt)):
            if np.all(original_pred[i] == 0):
                preds.append(0.)
            else:
                preds.append(1.0)

            if np.all(original_gt[i] == 0):
                gts.append(0.0)
            else:
                gts.append(1)

    return preds, gts
