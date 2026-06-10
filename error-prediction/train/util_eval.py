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
    

def threshold_nested_lists(y_pred, threshold, config):
    # Initialize an empty list to store thresholded predictions
    y_pred_thresholded = []
    
    # Iterate through the elements in y_pred
    for pred in y_pred:
        # print("pred in threshold_nested_lists", y_pred)
        if isinstance(pred, list):
            # If the element is a list, recursively call the function
            thresholded = threshold_nested_lists(pred, threshold, config)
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
    if config.cold_start != 'student':
        #print("y_pred before thresholding", y_pred)
        y_pred_thresholded, threshold = threshold_nested_lists(y_pred, threshold, config)
    else:
        y_pred_thresholded = y_pred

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


def print_metrics_multilabel(prefix, metrics_values):
    output = (
        f'{prefix} hamming: {metrics_values["Hamming_Loss"]}'
        f' f1: {metrics_values["F1_Score_Weighted"]}'
        f' f1_beta: {metrics_values["F1_Score_Beta_Weighted"]}'
        f' precision: {metrics_values["Precision_Weighted"]}'
        f' recall: {metrics_values["Recall_Weighted"]}'
        # f' f1_macro: {metrics_values["F1_Score_Macro"]}'
        # f' f1_beta_macro: {metrics_values["F1_Score_Beta_Macro"]}'
        # f' precision_macro: {metrics_values["Precision_Macro"]}'
        # f' recall_macro: {metrics_values["Recall_Macro"]}'
        f' sub_acc: {metrics_values["Accuracy"]}'
    )
    print(output)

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


def plot_confusion_matrix(config, confusion_matrices, labels_first, filename, title_prefix=""):
    # Create subplots for the first subset
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    axes = axes.ravel()

    print("confusion matrix file name", filename)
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
        
        # Add title prefix if provided
        title = f'{title_prefix} - Confusion Matrix - {labels_first[i]}' if title_prefix else f'Confusion Matrix - {labels_first[i]}'
        axes[i].set_title(title)
        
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
                text_color = 'brown' if confusion_matrices[j][row, col] > confusion_matrices[j][col, col]/2 else 'black'

                # Add the text annotation to the cell
                axes[i].text(col, row, confusion_matrices[j][row, col], ha='center', va='center', color=text_color)

    # Display the confusion matrix
    plt.tight_layout()

    # Save the figure to the PDF file
    pdf_pages.savefig(fig)
    pdf_pages.close()
    plt.close()

    # Log the confusion matrix to Weights & Biases
    if title_prefix:
        wandb.log({f"{title_prefix}_{labels_first[0]}": wandb.Image(fig)})
    else:
        wandb.log({labels_first[0]: wandb.Image(fig)})

    # Clear the current figure
    plt.clf()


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
        threshold = get_threshold(config)
        selected_p, selected_gt, delta = select_student_errorIDs(s, batch, pred, config, combine=False)

        if config.oneVsAll:
            selected_p = selected_p[:, class_label]
            selected_gt = selected_gt[:, class_label]
        else:
            selected_p, threshold = threshold_nested_lists(selected_p, threshold, config)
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