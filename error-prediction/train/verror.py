import tqdm
import torch
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import torch.nn as nn
import wandb
import ast
import matplotlib
import torch.utils.data as Data
from readdata import data_reader
import evaluation as evaluation

matplotlib.use('Agg')
import matplotlib.pyplot as plt

current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from src.config import Config
from c2vRNNModel import c2vRNNModel
from dataloader import get_test_loader
from evaluation import print_metrics, extract_scores, calculate_average_metrics, plot_confusion_matrix
from baseline import extract_and_convert_top_frequent_pairs, process_top_frequent_errors
from sklearn.metrics import hamming_loss, accuracy_score, precision_score, recall_score, f1_score, \
    multilabel_confusion_matrix, roc_auc_score
from matplotlib.backends.backend_pdf import PdfPages


def setup_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    config = Config()
    setup_seed(0)
    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # retrieve all necessary data
    df_errors = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/' + str(
        config.assignment) + "/" + str(config.data_category) + '/occured_errors.csv'))

    ErrorID_LEN = len(df_errors)
    print("ErrorID_LEN", ErrorID_LEN)

    error_indices_df = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                + str(config.assignment) + '/' + str(config.data_category)
                                                + '/error_indices.csv'))

    # define saving  files
    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/october/9agents/final/")
    print("save_model", save_model)

    save_result = os.path.join(current_dir, '../../result/' + str(config.assignment) + "/error_classifiers/")
    if not os.path.isdir(save_result):
        os.mkdir(save_result)

    run = wandb.init(
        # Set the project where this run will be logged
        project="October 9agents combined model Error prediction",
        # Track hyperparameters and run metadata
        config={
            "mode": 'Eval',
            "learning_rate": config.lr,
            "epochs": config.epochs,
            "batch": config.bs,
            "hidden": config.hidden,
            "layers": config.layers,
            "device": device,
            "error_vector": ErrorID_LEN,
            "loss_type": config.loss_type,
            "use_problem": config.use_problem,
            "use_reference": config.use_reference,
            "use_code": config.use_code,
            "use_errorIDs": config.use_errorIDs,
            "train_with_val": config.train_with_val,
            "train_errors_only": config.train_errors_only,
            "data_category": config.data_category,
            "number_errors": config.number_errors,
        })

    first_total_scores_errorIDs_list = []
    scores_errorIDs_list = []
    first_scores_errorIDs_list = []
    overall_total_scores_errorIDs_list = []
    confusion_matrix_list = []
    best_score = 0
    best_fold = 0

    for fold in range(2):
        print("----", fold, "-th run----")

        train_errors_only = False
        test_loader = get_test_loader(config, config.questions, config.length, fold, ErrorID_LEN)

        # load the model
        node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                      + str(config.assignment)
                                                      + "_" + str(config.data_category)
                                                      + "/np_counts.npy"))

        model = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            config.ErrorID_LEN,
                            node_count, path_count, device)

        print("model", model)
        classifiers = []
        for i in range(ErrorID_LEN - 1):
            # Load the saved model weights
            path = os.path.join(save_model, 'model_'
                                + str(config.data_category)
                                + '_' + str(config.loss_type)
                                + '_' + str(fold)
                                + 'classifier_' + str(i)
                                + '_' + str(config.task_c)
                                + 'S' + str(config.single_threshold)
                                + 'C_' + str(config.use_code)
                                + 'E_' + str(config.use_errorIDs)
                                + 'R_' + str(config.use_reference)
                                + 'P_' + str(config.use_problem)
                                + '_' + str(ErrorID_LEN - 1)
                                + '_' + str(config.Prediction) + '.pth')
            print("path", path)
            model.load_state_dict(torch.load(path))
            classifiers.append(model)

        # perform inference loop
        loss_func = LossFunc(config.questions, config.length, device, classifiers, config)
        # Inference time
        first_total_scores, first_scores, scores, overall_total_scores, confusion_matrix = test_epoch(classifiers, test_loader, loss_func, device, config)

        # Save the model with the best performance:
        if best_score < first_total_scores[1]:
            best_score = first_total_scores[1]
            best_fold = fold

        print("best_score", best_score, "fold", best_fold)

        first_total_scores_errorIDs_list.append(first_total_scores)
        scores_errorIDs_list.append(scores)
        first_scores_errorIDs_list.append(first_scores)
        overall_total_scores_errorIDs_list.append(overall_total_scores)
        confusion_matrix_list.append(confusion_matrix)

    logging_evaluation_metrics(first_total_scores_errorIDs_list,
                               first_scores_errorIDs_list,
                               scores_errorIDs_list,
                               overall_total_scores_errorIDs_list,
                               confusion_matrix_list, config, ErrorID_LEN, save_result)


class LossFunc(nn.Module):
    def __init__(self, num_of_questions, max_step, device, classifiers, config):
        super(LossFunc, self).__init__()
        self.num_of_questions = num_of_questions
        self.max_step = max_step
        self.device = device
        self.classifiers = classifiers
        self.config = config
        self.threshold = evaluation.get_threshold(config)
        self.student = 0

    def forward(self, pred, batch, class_label):
        prediction = torch.tensor([])
        ground_truth = torch.tensor([])
        pred = pred.to('cpu')

        for student in range(pred.shape[0]):
            self.student = self.student + 1
            selected_p, selected_gt = self.get_attempted_question_ErrorID(pred, batch, student, class_label)
            prediction = torch.cat([prediction, selected_p])
            ground_truth = torch.cat([ground_truth, selected_gt])

        return prediction, ground_truth

    def get_attempted_question_ErrorID(self, preds, batch, student, class_label):
        starting_point = self.config.questions * 2 + self.config.MAX_CODE_LEN * 3 + self.config.MAX_QUESTION_LEN_partI \
                         + self.config.MAX_QUESTION_LEN_partII + self.config.Reference_LEN
        gt = batch[student][1:, starting_point:]
        rows_with_ones = torch.any(gt == 1, dim=1)
        a = gt[rows_with_ones]
        a = a[:, 1:]
        p = preds[student][rows_with_ones]
        p = p[:, class_label]
        a = a[:, class_label]

        if len(p) != (self.config.length - 1):
            p = p[1:]
            a = a[1:]

        return p, a


def get_test_loader(config, num_of_questions, max_step, fold, ErrorID_LEN):
    handle = data_reader(config, fold,
                         os.path.join(current_dir,
                                      '../../data/prepared/DKTFeatures_' + str(config.assignment) + "_" + str(
                                          config.data_category) + '/train_firstatt_' + str(fold) + '.csv'),
                         os.path.join(current_dir,
                                      '../../data/prepared/DKTFeatures_' + str(config.assignment) + "_" + str(
                                          config.data_category) + '/val_firstatt_' + str(fold) + '.csv'),
                         os.path.join(current_dir,
                                      '../../data/prepared/DKTFeatures_' + str(config.assignment) + "_" + str(
                                          config.data_category) + '/test_firstatt_' + str(fold) + '.csv'), max_step,
                         num_of_questions, ErrorID_LEN)

    # dtest = torch.tensor(handle.get_test_data().astype(float).tolist(), dtype=torch.float32)

    data_test, test_samples_per_class, test_num = handle.get_test_data()
    dtest = torch.tensor(data_test.astype(float).tolist(), dtype=torch.float32)

    test_loader = Data.DataLoader(dtest, batch_size=config.bs, shuffle=False)

    return test_loader


def test_epoch(classifiers, test_loader, loss_func, device, config):
    ground_truth_performance = torch.tensor([])
    prediction_performance = torch.tensor([])
    full_data = torch.tensor([])
    preds_performance = torch.tensor([])


    batch_n = 0
    passed = 0

    for batch in tqdm.tqdm(test_loader, desc='Testing:     ', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        prediction = {k: [] for k in range(len(classifiers))}
        ground_truth = {k: [] for k in range(len(classifiers))}
        total_preds = {k: [] for k in range(len(classifiers))}
        for i in range(len(classifiers)):
            model = classifiers[i]
            model.to(device)
            model.eval()
            with torch.no_grad():
                pred = model(batch_new)

                p, a = loss_func(pred, batch, i)

            prediction[i].append(p)
            ground_truth[i].append(a)
            total_preds[i].append(pred[:, :, i])

        preds = get_combined_prediction(prediction)
        gts = get_combined_prediction(ground_truth)
        model_preds = get_model_prediction(total_preds,config)
        prediction_performance = torch.cat([prediction_performance, preds])
        ground_truth_performance = torch.cat([ground_truth_performance, gts])
        full_data = torch.cat([full_data, batch])  # includes all 50
        preds_performance = torch.cat([preds_performance, model_preds.cpu()])

        # plot_heatmap(batch, pred, fold, batch_n)
        batch_n += 1

    print("total attempts that had a pass", )
    return performance_granular(full_data, prediction_performance, ground_truth_performance,  preds_performance, config)


def get_combined_prediction(pred):
    tensor_0 = torch.stack(pred[0])
    tensor_1 = torch.stack(pred[1])
    tensor_2 = torch.stack(pred[2])
    tensor_3 = torch.stack(pred[3])
    tensor_4 = torch.stack(pred[4])
    tensor_5 = torch.stack(pred[5])
    tensor_6 = torch.stack(pred[6])
    tensor_7 = torch.stack(pred[7])
    tensor_8 = torch.stack(pred[8])

    # Stack the extracted tensors vertically
    combined_tensor = torch.vstack([tensor_0, tensor_1, tensor_2, tensor_3, tensor_4, tensor_5, tensor_6, tensor_7, tensor_8])
    combined_tensor = combined_tensor.T
    print("the shape is ", combined_tensor.shape)

    return combined_tensor


def get_model_prediction(pred, config):
    combined_tensor = torch.zeros(pred[0][0].shape[0], config.length-1, 9)
    for i in range(9):
        tensor = torch.stack(pred[i])
        combined_tensor[:, :, i] = tensor

    return combined_tensor


def performance_granular(batch, prediction_performance, ground_truth_performance, preds_performance, config):

    scores_errorIDs = {}
    first_scores_errorIDs = {}
    first_total_gts_errorIDs = []
    first_total_preds_errorIDs = []
    threshold = evaluation.get_threshold(config)
    score_names = ['Hamming_Loss', 'F1_Score_Weighted', 'Precision_Weighted', 'Recall_Weighted', 'Accuracy']

    preds, gts, first_preds, first_gts = get_attempted_questions(preds_performance,  batch, config)

    for j in range(config.questions):
        print("problem", j, len(preds[j]))

        metrics_values_performance = evaluate_multilabel_classification(gts[j], apply_threshold_to_tensors(preds[j],threshold))
        first_metrics_values_performance = evaluate_multilabel_classification(first_gts[j],
                                                                              apply_threshold_to_tensors(first_preds[j],threshold))

        scores_errorIDs[j] = extract_scores(metrics_values_performance, score_names)
        first_scores_errorIDs[j] = extract_scores(first_metrics_values_performance, score_names)

        print_metrics('performance overall problem ' + str(j), metrics_values_performance)
        print_metrics('performance First problem ' + str(j), first_metrics_values_performance)

        first_total_gts_errorIDs.extend(first_gts[j])  # first ground truth for all 10 errors
        first_total_preds_errorIDs.extend(apply_threshold_to_tensors(first_preds[j],threshold))

    print("******************************************* overall performance *****************************************************")

    overall_metrics_values_errorIDs = evaluate_multilabel_classification( ground_truth_performance.detach().numpy(),
                                                                          apply_threshold_to_tensors(prediction_performance.detach().numpy(),
                                                                                                     threshold))

    overall_first_metrics_values_errorIDs = evaluate_multilabel_classification(first_total_gts_errorIDs,
                                                                               first_total_preds_errorIDs)

    first_total_scores_errorIDs = extract_scores(overall_first_metrics_values_errorIDs, score_names)
    overall_total_scores_performance = extract_scores(overall_metrics_values_errorIDs, score_names)

    print_metrics('overall Performance :', overall_metrics_values_errorIDs)
    print_metrics('First ErrorIDs :', overall_first_metrics_values_errorIDs)

    return first_total_scores_errorIDs, first_scores_errorIDs, scores_errorIDs, overall_total_scores_performance, overall_metrics_values_errorIDs['confusion_matrix']


def apply_threshold_to_tensors(tensor_list, threshold):
    converted_tensors = []
    for tensor in tensor_list:
        converted_tensor = (tensor > threshold).astype(float) # Convert True to 1.0 and False to 0.0
        converted_tensors.append(converted_tensor)
    return converted_tensors


def get_attempted_questions(pred,  batch, config):
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}

    for s in range(pred.shape[0]):
        delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
        # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
        gt = batch[s][1:, config.questions * 2 + config.MAX_CODE_LEN * 3 + config.MAX_QUESTION_LEN_partII
                      + config.MAX_QUESTION_LEN_partI + config.Reference_LEN:]
        # Exclude index 0, select indices 1 to 9
        rows_with_ones = torch.any(gt == 1, dim=1)
        selected_gt = gt[rows_with_ones]
        selected_gt = selected_gt[:, 1:].detach().cpu().numpy()
        selected_p = pred[s][rows_with_ones].detach().cpu().numpy()

        delta = delta.detach().cpu().numpy()[rows_with_ones]

        if len(selected_p) != (config.length - 1):
            selected_p = selected_p[1:]
            selected_gt = selected_gt[1:]
            delta = delta[1:]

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


def evaluate_multilabel_classification(y_true, y_pred):
    # y_pred_thresholded = (np.array(y_pred) >= 0.5).astype(int)
    y_pred_thresholded = y_pred

    # Convert y_true and y_pred_thresholded into numpy arrays
    y_true_array = np.array([tensor.numpy() if isinstance(tensor, torch.Tensor) else tensor for tensor in y_true])
    y_pred_thresholded_array = np.array(
        [tensor.numpy() if isinstance(tensor, torch.Tensor) else tensor for tensor in y_pred_thresholded])

    # Flatten the arrays
    y_true_flattened = y_true_array.flatten()
    y_pred_flattened = y_pred_thresholded_array.flatten()

    # Calculate subset accuracy
    accuracy = accuracy_score(y_true_flattened, y_pred_flattened)

    # Calculate Hamming Loss
    hamming = hamming_loss(y_true_array, y_pred_thresholded_array)

    # Calculate micro-averaged precision, recall, and F1 score
    micro_precision = precision_score(y_true_array, y_pred_thresholded_array, average='micro', zero_division=0)
    micro_recall = recall_score(y_true_array, y_pred_thresholded_array, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true_array, y_pred_thresholded_array, average='micro', zero_division=0)

    # Calculate weigthed-averaged precision, recall, and F1 score
    weighted_precision = precision_score(y_true_array, y_pred_thresholded_array, average='weighted',
                                         zero_division=0)  # , zero_division=1
    weighted_recall = recall_score(y_true_array, y_pred_thresholded_array, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_true_array, y_pred_thresholded_array, average='weighted', zero_division=0)

    # Calculate macro-averaged precision, recall, and F1 score
    macro_precision = precision_score(y_true_array, y_pred_thresholded_array, average='macro', zero_division=0)
    macro_recall = recall_score(y_true_array, y_pred_thresholded_array, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true_array, y_pred_thresholded_array, average='macro', zero_division=0)

    # calculate multilabel_confusion_matrix
    cm = multilabel_confusion_matrix(y_true_array, y_pred_thresholded_array)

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


def logging_evaluation_metrics(first_total_scores_errorIDs_list,
                               first_scores_errorIDs_list,
                               scores_errorIDs_list,
                               overall_total_scores_errorIDs_list,
                               confusion_matrix_list, config, ErrorID_LEN, save_result):

    print("***************************************** done ******************************************")

    print("Average scores of the first error attempts:   ", np.mean(first_total_scores_errorIDs_list, axis=0))
    print("Average scores of all overall error attempts: ", np.mean(overall_total_scores_errorIDs_list, axis=0))

    wandb.log(
        {
            "First_error_F1": np.mean(first_total_scores_errorIDs_list, axis=0)[1],
            "Overall_error_F1": np.mean(overall_total_scores_errorIDs_list, axis=0)[1],
        })

    # calculating overall performance for all folds
    metrics = ['hamming', 'f1', 'precision', 'recall', 'accuracy']
    columns = ["category", "hm", "f1", "recall", "precision", "acc"]

    table_data = []
    data = np.mean(first_total_scores_errorIDs_list, axis=0)
    table_data.append(["first_errorIDs", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(overall_total_scores_errorIDs_list, axis=0)
    table_data.append(["overall_errorIDs", data[0], data[1], data[2], data[3], data[4]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance of the dataset": table})

    # calculating average metrics per problem for all folds
    calculate_average_metrics(first_scores_errorIDs_list, columns, metrics, "First errorIDs")
    calculate_average_metrics(scores_errorIDs_list, columns, metrics, "Overall errorIDs")

    # plotting the confusion matrix
    # get the best confusion matrix i.e. the matrix with higher f1 score_weighted
    performance_array = np.array(first_total_scores_errorIDs_list)
    max_index = np.argmax(performance_array[:, 1])
    confusion_matrices = confusion_matrix_list[max_index]

    # Define the labels for the first 10 errorIDs
    range_value = 9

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


# create a main function and load the test case and perform evaluation
if __name__ == '__main__':
    main()

