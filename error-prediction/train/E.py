import torch
import os
import sys
import numpy as np
import wandb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from sklearn.metrics import hamming_loss, accuracy_score, precision_score, recall_score, f1_score, \
    multilabel_confusion_matrix, roc_auc_score
from matplotlib.backends.backend_pdf import PdfPages


def performance_granular(batch, pred, ground_truth, prediction, config):
    scores = {}
    first_scores = {}
    score_names = ['Hamming_Loss', 'F1_Score_Weighted', 'Precision_Weighted', 'Recall_Weighted', 'Accuracy']

    if config.Prediction == "ErrorIDs":
        preds, gts, first_preds, first_gts = get_attempted_questions(pred, batch, config)
    else:
        preds, gts, first_preds, first_gts = get_attempted_questions_performance(pred, batch, config)

    ## calculate per question
    first_total_gts = []
    first_total_preds = []

    for j in range(config.questions):
        print("problem",j,len(preds[j]))

        metrics_values = evaluate_multilabel_classification(config, gts[j], preds[j])
        first_metrics_values = evaluate_multilabel_classification(config, first_gts[j],first_preds[j])

        scores[j] = extract_scores(metrics_values, score_names)
        first_scores[j] = extract_scores(first_metrics_values, score_names)

        print_metrics(' overall problem ' + str(j), metrics_values)
        print_metrics(' first problem   ' + str(j), first_metrics_values)

        first_total_gts.extend(first_gts[j])
        first_total_preds.extend(first_preds[j])
    print("************ overall performance *****************")

    # calculate overall
    prediction, all_zero_count, swap_count = check_predictions(prediction.detach().numpy())
    print("the values of prediction with all zeros,  ", all_zero_count)
    print("the values of prediction with pass and error altogether,  ", swap_count)

    mis_classification = [prediction.shape[0], all_zero_count, swap_count]
    overall_metrics_values = evaluate_multilabel_classification(config, ground_truth.detach().numpy(),
                                                                prediction)

    overall_first_metrics_values = evaluate_multilabel_classification(config, first_total_gts,first_total_preds)

    first_total_scores = extract_scores(overall_first_metrics_values, score_names)
    overall_total_scores = extract_scores(overall_metrics_values, score_names)

    print_metrics('overall  :', overall_metrics_values)
    print_metrics('First    :', overall_metrics_values)

    return first_total_scores, first_scores, scores, overall_total_scores,mis_classification, overall_metrics_values[
        'confusion_matrix']


def evaluate_multilabel_classification(config, y_true, y_pred):
    # y_pred_thresholded = (y_pred >= 0.5).astype(int)
    threshold = 0.5
    #y_pred_thresholded = [np.where(pred >= threshold, 1, 0) for pred in y_pred]
    y_pred_thresholded = threshold_nested_lists(y_pred, threshold)
    # Calculate subset accuracy
    if config.Prediction == "ErrorIDs":
        accuracy = accuracy_score(y_true, y_pred_thresholded)
    else:
        try:
            accuracy = roc_auc_score(y_true, y_pred)
        except ValueError:
            accuracy = 0.5

    # Calculate Hamming Loss
    hamming = hamming_loss(y_true, y_pred_thresholded)

    # Calculate micro-averaged precision, recall, and F1 score
    micro_precision = precision_score(y_true, y_pred_thresholded, average='micro')
    micro_recall = recall_score(y_true, y_pred_thresholded, average='micro')
    micro_f1 = f1_score(y_true, y_pred_thresholded, average='micro')

    # Calculate weighted-averaged precision, recall, and F1 score
    weighted_precision = precision_score(y_true, y_pred_thresholded, average='weighted')  # , zero_division=1
    weighted_recall = recall_score(y_true, y_pred_thresholded, average='weighted')
    weighted_f1 = f1_score(y_true, y_pred_thresholded, average='weighted')

    # Calculate macro-averaged precision, recall, and F1 score
    macro_precision = precision_score(y_true, y_pred_thresholded, average='macro')
    macro_recall = recall_score(y_true, y_pred_thresholded, average='macro')
    macro_f1 = f1_score(y_true, y_pred_thresholded, average='macro')

    # calculate multilabel_confusion_matrix
    cm = multilabel_confusion_matrix(y_true, y_pred_thresholded)

    # Create a dictionary to store the results
    metrics = {
        'Hamming_Loss': hamming,
        'Precision_Micro': micro_precision,
        'Precision_Macro': macro_precision,
        'Precision_Weighted': weighted_precision,
        'Recall_Micro': micro_recall,
        'Recall_Macro': macro_recall,
        'Recall_Weighted': weighted_recall,
        'F1_Score_Micro': micro_f1,
        'F1_Score_Macro': macro_f1,
        'F1_Score_Weighted': weighted_f1,
        'Accuracy': accuracy,
        'confusion_matrix': cm,
    }

    return metrics

def threshold_nested_lists(y_pred, threshold):
    # Initialize an empty list to store thresholded predictions
    y_pred_thresholded = []

    # Iterate through the elements in y_pred
    for pred in y_pred:
        if isinstance(pred, list):
            # If the element is a list, recursively call the function
            thresholded = threshold_nested_lists(pred, threshold) #y_pred_thresholded = [np.where(pred >= threshold, 1, 0) for pred in y_pred]
        elif isinstance(pred, np.ndarray):
            # If it's a NumPy array, apply the threshold
            thresholded = np.where(pred >= threshold, 1.0, 0.0)
        else:
            raise ValueError("Unsupported data type in y_pred")

        # Append the thresholded prediction to the result list
        y_pred_thresholded.append(thresholded)

    return np.array(y_pred_thresholded)


def get_attempted_questions(pred, batch, config):
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}

    for s in range(pred.shape[0]):
        delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
        # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
        gt = batch[s][1:, config.questions * 2 + config.MAX_CODE_LEN * 3 + config.MAX_QUESTION_LEN_partII
                      + config.MAX_QUESTION_LEN_partI + config.Reference_LEN:]
        if config.train_errors_only:
            # Exclude index 0, select indices 1 to 9
            rows_with_ones = torch.any(gt[:, 1:10] == 1, dim=1)
            selected_gt = gt[rows_with_ones]
            selected_gt = selected_gt[:, 1:].detach().cpu().numpy()
            # Select the corresponding rows of p
            selected_p = pred[s][rows_with_ones].detach().cpu().numpy()

        else:
            rows_with_ones = torch.any(gt == 1, dim=1)
            selected_gt = gt[rows_with_ones].detach().cpu().numpy()
            # Select the corresponding rows of p
            selected_p = pred[s][rows_with_ones].detach().cpu().numpy()
            # Check if there is any irregular prediction i.e predicts a pass and an error at the same time
            selected_p, all_zero_count, swap_count = check_predictions(selected_p)

        delta = delta.detach().cpu().numpy()[rows_with_ones]

        for i in range(len(selected_p)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    preds[j].append(selected_p[i])
                    gts[j].append(selected_gt[i])
                    if i == 0 or delta[i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(selected_p[i])
                        first_gts[j].append(selected_gt[i])
                    break

    return preds, gts, first_preds, first_gts


def get_attempted_questions_performance(pred, batch, config):
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}

    for s in range(pred.shape[0]):
        delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
        temp = pred[s][:config.length - 1].mm(delta.T)
        index = torch.tensor([[i for i in range(config.length - 1)]],
                             dtype=torch.long)
        p = temp.gather(0, index)[0].detach().cpu().numpy()
        a = (((batch[s][:, 0:config.questions] - batch[s][:, config.questions:config.questions * 2]).sum(1) + 1) // 2)[
            1:].detach().cpu().numpy()

        for i in range(len(p)):
            if p[i] > 0:
                p = p[i:]
                a = a[i:]
                delta = delta.detach().cpu().numpy()[i:]
                break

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


def check_predictions(data):
    # Check if there's any prediction where none of the classes are above 0.5
    none_above_0_5_count = np.sum(np.all(data < 0.45, axis=1))

    # Find the index with the highest probability for each row
    max_indices = np.argmax(data, axis=1)

    # Create a mask for values above 0.5
    above_0_5_mask = data > 0.5

    misprediction_count = 0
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


def logging_evaluation_metrics(first_total_scores_list, scores_list, first_scores_list, performance_list,mis_classification_list,
                               confusion_matrix_list, config,ErrorID_LEN,save_result):
    print("***************************************** done ******************************************")
    print("Average scores of the first attempts:   ", np.mean(first_total_scores_list, axis=0))
    print("Average scores of all overall attempts: ", np.mean(performance_list, axis=0))
    print("Average values of mis classification : ", np.mean(mis_classification_list, axis=0))

    wandb.log(
            {"First_F1_score": np.mean(first_total_scores_list, axis=0)[1],
             "Overall_F1_score": np.mean(performance_list, axis=0)[1],
             "avg_all_zero": np.mean(mis_classification_list, axis=0)[1],
             "avg_swap": np.mean(mis_classification_list, axis=0)[2],
             "total": np.mean(mis_classification_list, axis=0)[0],
             })


    # calculating overall performance for all folds
    metrics = ['hamming', 'f1', 'precision', 'recall', 'accuracy']
    columns = ["category", "hm", "f1", "recall", "precision", "acc"]

    table_data = []
    data = np.mean(first_total_scores_list, axis=0)
    table_data.append(["first", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(performance_list, axis=0)
    table_data.append(["overall", data[0], data[1], data[2], data[3], data[4]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance": table})

    # calculating overall per problem for all folds
    calculate_average_metrics(first_scores_list, columns, metrics, "Avg First per problem")
    calculate_average_metrics(scores_list, columns, metrics, "Avg Overall per problem")

    # plotting the confusion matrix
    # get the best confusion matrix i.e. the matrix with higher f1score_weighted
    performance_array = np.array(performance_list)
    max_index = np.argmax(performance_array[:, 1])
    confusion_matrices = confusion_matrix_list[max_index]
    # Define the labels for the first 10 errorIDs subset

    if config.train_errors_only:
        ErrorID_LEN -= 1

    if ErrorID_LEN >= 10:
        range_value = 10
    else:
        range_value = ErrorID_LEN

    if config.Prediction == "Performance":
        range_value = 1

    labels_first = ['ErrorID ' + str(i) for i in range(range_value)]
    cm_filename = os.path.join(save_result, "confusion_matrices_first_part1_"
                               + str(config.data_category)
                               + '_' + str(config.model_type)
                               + 'C_' + str(config.use_code)
                               + 'E_' + str(config.use_errorIDs)
                               + 'R_' + str(config.use_reference)
                               + 'P_' + str(config.use_problem)
                               + '_' + str(ErrorID_LEN)
                               + '_' + config.Prediction + ".pdf")
    plot_confusion_matrix(confusion_matrices, labels_first, cm_filename)

    if ErrorID_LEN > 11:
        cm_filename = os.path.join(save_result, "confusion_matrices_first_part2_" + str(
            config.data_category) + '_' + str(ErrorID_LEN) + '_' + config.Prediction + ".pdf")
        labels_last = ['ErrorID ' + str(i) for i in range(ErrorID_LEN - range_value, ErrorID_LEN)]
        plot_confusion_matrix(confusion_matrices, labels_last, cm_filename)


def print_metrics(prefix, metrics_values):
    output = (
        f'{prefix} hamming: {metrics_values["Hamming_Loss"]}'
        f' f1: {metrics_values["F1_Score_Weighted"]}'
        f' precision: {metrics_values["Precision_Weighted"]}'
        f' recall: {metrics_values["Recall_Weighted"]}'
        f' f1_macro: {metrics_values["F1_Score_Macro"]}'
        f' precision_macro: {metrics_values["Precision_Macro"]}'
        f' recall_macro: {metrics_values["Recall_Macro"]}'
        f' sub_acc: {metrics_values["Accuracy"]}'
        f' f1_micro: {metrics_values["F1_Score_Micro"]}'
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
    wandb.log({"Average metrics per problem": table})


def plot_confusion_matrix(confusion_matrices, labels_first,filename):
    # Create subplots for the first subset
    fig, axes = plt.subplots(2, 5, figsize=(16, 8))
    axes = axes.ravel()

    print("confusion matrx file name ",filename)
    # Create a PDF file to save the confusion matrices
    pdf_pages = PdfPages(filename)

    # Plot and save the confusion matrices for the first subset
    for i in range(len(labels_first)):
        # Plot the confusion matrix
        axes[i].imshow(confusion_matrices[i], interpolation='nearest', cmap=plt.cm.Blues)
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
                text_color = 'brown' if confusion_matrices[i][row, col] > confusion_matrices[i][col, col]/2 else 'black'

                # Add the text annotation to the cell
                axes[i].text(col, row, confusion_matrices[i][row, col], ha='center', va='center', color=text_color)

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



