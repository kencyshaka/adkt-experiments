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

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evaluation as evaluation
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from src.config import Config
from c2vRNNModel import c2vRNNModel
from dataloader import get_test_loader
from evaluation import print_metrics,extract_scores,calculate_average_metrics,plot_confusion_matrix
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
    error_indices = error_indices_df.set_index('key')['value'].to_dict()

    error_probability_per_problem = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                             + str(config.assignment) + "/" + str(
        config.data_category) + "/" + 'error_probability.csv'))

    error_per_attempts = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                  + str(config.assignment) + "/" + str(
        config.data_category) + "/" + 'errors_per_attempts.csv'))
    top_5_per_problem = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                 + str(config.assignment) + "/" + str(config.data_category) + 'top_5_per_problem.csv'))

    top_5_per_problem['top_2_frequency'] = top_5_per_problem['top_5_frequent_errors'].apply(
        process_top_frequent_errors)

    top_5_per_problem['top_2_pair'] = top_5_per_problem['top_5_common_pairs'].apply(
        extract_and_convert_top_frequent_pairs)

    # print(top_5_per_problem[['top_5_frequent_errors', 'top_2_frequency', 'top_2_pair']])

    # define saving  files
    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment)+"/final/")
    
    save_model2 = os.path.join(current_dir, '../../model/' + str(config.assignment)+"/october/")
    print("save_model", save_model)

    save_result = os.path.join(current_dir, '../../result/' + str(config.assignment) + "-October/combined/")
    
    if not os.path.isdir(save_result):
        os.makedirs(save_result)

    run = wandb.init(
        # Set the project where this run will be logged
        project="October Combined model Error prediction",
        # Track hyperparameters and run metadata
        config={
            "mode": 'Eval',
            "learning_rate": config.lr,
            "epochs": config.epochs,
            "attempts": config.length,
            "batch": config.bs,
            "hidden": config.hidden,
            "layers": config.layers,
            "assignment": config.assignment,
            "device": device,
            "model_type": config.model_type,
            "q_embedds_type": config.embedds_type,
            "error_vector": ErrorID_LEN,
            "prediction": config.Prediction,
            "loss_type": config.loss_type,
            "use_problem": config.use_problem,
            "use_reference": config.use_reference,
            "use_code": config.use_code,
            "use_errorIDs": config.use_errorIDs,
            "train_with_val": config.train_with_val,
            "train_errors_only": config.train_errors_only,
            "data_category": config.data_category,
            "number_errors":config.number_errors,
            "oneVsAll":config.oneVsAll,
        })

    first_total_scores_errorIDs_list = []
    first_total_scores_complex_list = []
    first_total_scores_performance_list = []
    scores_errorIDs_list = []
    scores_complex_list = []
    scores_performance_list = []
    first_scores_performance_list = []
    first_scores_errorIDs_list = []
    first_scores_complex_list = []
    overall_total_scores_performance_list = []
    overall_total_scores_errorIDs_list = []
    overall_total_scores_complex_list = []
    confusion_matrix_list = []
    best_score = 0
    best_fold = 0
    for fold in range(8):
        print("----", fold, "-th run----")

        train_errors_only = False
        test_loader = get_test_loader(config, config.questions, config.length, fold, ErrorID_LEN)

        # load the model
        if config.assignment == 487:
            node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                          + str(config.assignment) + "_"
                                                          + str(config.data_category) + "/np_counts_"
                                                          + "_" + str(fold) + ".npy"))
        else:
            node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                          + str(config.assignment)
                                                          + "_" + str(config.data_category)
                                                          + "/np_counts.npy"))
        config.train_errors_only = False
        config.layers = 1
        config.hidden = 512
        config.use_reference = False
        config.use_code = False
        config.use_problem = False
        config.use_errorIDs = False
        model = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            config.ErrorID_LEN,
                            node_count, path_count, device)

        print("model", model)

        path = os.path.join(save_model, 'model_'
                            + str(config.data_category)
                            + '_' + str(config.model_type)
                           #      + '_' + str(config.loss_type)      
                            + '_' + str(fold)
                           #     + '_' + str(config.task_c)
                           #     + 'S' + str(config.single_threshold)
                            + 'C_' + str(config.use_code)
                            + 'E_' + str(config.use_errorIDs)
                            + 'R_' + str(config.use_reference)
                            + 'P_' + str(config.use_problem)
                            + '_' + str(ErrorID_LEN)
                            + '_Performance.pth')

        print("path1 ", path)
        model.load_state_dict(torch.load(path))
        print("done loading model 1")

        config.train_errors_only = True
        config.layers = 2
        config.hidden = 256

        config.use_problem = True
        config.use_errorIDs = True
        model_errors_only = c2vRNNModel(config, config.questions * 2,
                                        config.hidden,
                                        config.layers,
                                        ErrorID_LEN,
                                        node_count, path_count, device)
        print("model_errors_only", model_errors_only)
        # Load the saved model weights

        path_2 = os.path.join(save_model2, 'model_'
                                                        + str(config.data_category)
                                                        + str(fold)
                                                        + '_' + str(config.loss_type)
                                                        + 'top_'+ str(config.number_errors)
                                                        + 'T_' + str(config.task_c)
                                                        + 'S_' + str(config.single_threshold)
                                                        + 'C_' + str(config.use_code)
                                                        + 'E_' + str(config.use_errorIDs)
                                                        + 'R_' + str(config.use_reference)
                                                        + 'P_' + str(config.use_problem)
                                                        + '_' + str(ErrorID_LEN-1)
                                                        + '_ErrorIDs.pth')
        print("path", path_2)

        model_errors_only.load_state_dict(torch.load(path_2))
        print("done loading model 2")      
    
        # Set the model in evaluation mode
        model.eval()
        model_errors_only.eval()
        # perform inference loop
        loss_func = evaluateLossFunc(config.questions, config.length, device, config.Prediction,
                                     top_5_per_problem, error_probability_per_problem, error_per_attempts, config)

        # Inference time
        results = test_epoch(model, model_errors_only, test_loader,loss_func,device, config, error_per_attempts, error_probability_per_problem,
                                                                     error_indices, [best_fold, fold])
        # Save the model with the best performance:
        if best_score < results[4][1]:
            best_score = results[4][1]
            best_fold = fold
            best_error_score_errorIDs = results[13]
            best_error_score_complex = results[14]

        print("best_score", best_score, "best_fold", best_fold)

        first_total_scores_complex_list.append(results[5])
        first_total_scores_errorIDs_list.append(results[4])
        first_total_scores_performance_list.append(results[3])
        scores_complex_list.append(results[8])
        scores_errorIDs_list.append(results[6])
        scores_performance_list.append(results[10])
        first_scores_performance_list.append(results[11])
        first_scores_errorIDs_list.append(results[7])
        first_scores_complex_list.append(results[9])
        overall_total_scores_performance_list.append(results[0])
        overall_total_scores_errorIDs_list.append(results[1])
        overall_total_scores_complex_list.append(results[2])
        confusion_matrix_list.append(results[12])

    logging_evaluation_metrics(first_total_scores_errorIDs_list, first_total_scores_performance_list, first_total_scores_complex_list,first_scores_performance_list, first_scores_errorIDs_list, first_scores_complex_list, scores_performance_list, scores_errorIDs_list, scores_complex_list, overall_total_scores_performance_list, overall_total_scores_errorIDs_list, overall_total_scores_complex_list,confusion_matrix_list,[best_error_score_errorIDs,best_error_score_complex], config, ErrorID_LEN, save_result)


class evaluateLossFunc(nn.Module):
    def __init__(self, num_of_questions, max_step, device, prediction_type, top_5_per_problem, error_probability_per_problem, error_per_attempts, config):
        super(evaluateLossFunc, self).__init__()
        self.num_of_questions = num_of_questions
        self.max_step = max_step
        self.device = device
        self.prediction = prediction_type
        self.config = config
        self.top_5_per_problem = top_5_per_problem
        self.error_probability_per_problem = error_probability_per_problem
        self.error_per_attempts = error_per_attempts
        self.threshold = evaluation.get_threshold(config)
        self.student = 0

    def forward(self, pred, pred_2, batch):
        prediction = torch.tensor([])
        prediction_kt_errorIDs = torch.tensor([])
        prediction_kt_complex = torch.tensor([])
        ground_truth = torch.tensor([])
        ground_truth_2 = torch.tensor([])
        pred = pred.to('cpu')
        pred_2 = pred_2.to('cpu')
        passed = 0
        for student in range(pred.shape[0]):
            self.student = self.student + 1
            selected_p, selected_gt, count = self.get_attempted_question_performance(pred, batch, student)
            
            passed += count
            
            selected_p_errorIDs, selected_p_complex, selected_gt_errorIDS = self.get_attempted_question_ErrorID(selected_p, pred_2[student],
                                                                              batch[student])

            if len(selected_p_errorIDs) > 0 :
                prediction = torch.cat([prediction, selected_p])
                # print("selected_p_errorIDs",selected_p_errorIDs)
                prediction_kt_errorIDs = torch.cat([prediction_kt_errorIDs, selected_p_errorIDs])
                prediction_kt_complex = torch.cat([prediction_kt_complex, selected_p_complex])
                ground_truth = torch.cat([ground_truth, selected_gt])
                ground_truth_2 = torch.cat([ground_truth_2, selected_gt_errorIDS])

        return prediction, ground_truth, prediction_kt_errorIDs, prediction_kt_complex, ground_truth_2, passed

    def get_attempted_question_ErrorID(self, selected_p, preds, batch):
        starting_point = self.config.questions * 2 + self.config.MAX_CODE_LEN * 3 + self.config.MAX_QUESTION_LEN_partI \
                         + self.config.MAX_QUESTION_LEN_partII + self.config.Reference_LEN
        gt = batch[1:, starting_point:]
        rows_with_ones = torch.any(gt == 1, dim=1)
        a = gt[rows_with_ones]
        pred = preds[rows_with_ones]
        rows_with_errors = selected_p < 0.5

        delta = (batch[1:, 0:self.config.questions] + batch[1:, self.config.questions: self.config.questions * 2])
        delta = delta.detach().cpu()
        delta = delta[rows_with_ones]
        
        if len(pred) != (self.config.length - 1):
            pred = pred[1:]
            a = a[1:]
            delta = delta[1:]
        
        # retrieving KT_9_errorIDs based on prediction of 0 and 1 (selected_p)
        if self.config.number_errors == 1:
            # print(selected_p1)
            max_indices = torch.argmax(pred, axis=1)
            temp = torch.zeros_like(pred)
            for i in range(len(pred)):
                temp[i, max_indices[i]] = 1
            p = temp
            threshold = self.threshold
        else:
            p, threshold = evaluation.threshold_nested_lists(pred.detach().numpy(), self.threshold, self.config)
            p = torch.tensor(p)
       
        new_column = torch.ones(pred.shape[0], 1)  # Create a tensor of ones with the same shape as pred
        new_column[rows_with_errors] = 0.0  # Modify values based on rows_with_errors
        modified_pred = torch.cat((new_column, p), dim=1)  # Concatenate the new column to the beginning of pred
        modified_pred[:, 1:] = modified_pred[:, 1:] * (1 - modified_pred[:, 0]).unsqueeze(1)  # Update values in the modified_pred tensor based on the first column value

        # retrieving predictions for complex baseline based on prediction of 0 and 1 (selected_p)
        selected_complex = torch.zeros(a.shape[0], 10)
        selected_complex[:, 0] = 1
        # print(selected_complex[0])
        attempts_per_question = [0] * self.config.questions
        for i in range(len(a)):
            if rows_with_errors[i]:
                for j in range(self.config.questions):
                    if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                        # get the complex baseline prediction
                        error = self.error_per_attempts.iloc[j, attempts_per_question[j]] 
                        preds_complex = predict_top_frequency(self.config, error)
                        selected_complex[i] = preds_complex

                        attempts_per_question[j] += 1

        if self.student == 5 or self.student == 6:
            print("batch size", self.student)
            print("the student with in correct pass count and threshold", threshold)
            print("probabilities of performance ", [float(f"{val:.3f}") for val in selected_p])
            print("probabilities of DKT-9   ", [[float(f"{val:.3f}") for val in row] for row in pred])
            print("rows with the error",rows_with_errors)
            print("predicted DKT-9 original ", modified_pred)
            print("predicted DKT-9 complex  ", selected_complex)
            print("ground thruth            ", a)

        return modified_pred, selected_complex, a

    def get_attempted_question_performance(self, pred, batch, student):
        delta = batch[student][:, 0:self.num_of_questions] + batch[student][:,
                                                             self.num_of_questions:self.num_of_questions * 2]  # shape: [length, questions]
        x = pred[student][:self.max_step - 1]
        y = delta[1:].t()
        temp = x.mm(y)
        index = torch.tensor([[i for i in range(self.max_step - 1)]],
                             dtype=torch.long)
        p = temp.gather(0, index)[0]  # which prediction, the next q+1 or all of the questions?
        a = (((batch[student][:, 0:self.num_of_questions] -
               batch[student][:, self.num_of_questions:self.num_of_questions * 2]).sum(1) + 1) //
             2)[1:]

        count_ones = torch.sum(a == 1)
        for i in range(len(p)):
            if p[i] > 0:
                p = p[i:]
                a = a[i:]
                break
        
        if len(p) != (self.config.length - 1):
            p = p[1:]
            a = a[1:]
            count_ones = count_ones - 1
        return p, a, count_ones


def predict_top_frequency(config, positions_errors):
    # print(positions_errors,ErrorID_LEN)
    try:
        error_list = eval(positions_errors)  # Using eval to convert the string to a list
        if config.number_errors == 1:
            positions = error_list[0]
        else:
            positions = error_list

    # print(positions,"the errors")    
    except (SyntaxError, TypeError):
        error_list = None
        print(positions_errors, "is non")
        positions = ['1'] #the most common error
    
    prediction = [1 if str(i) in map(str, positions) else 0 for i in range(config.ErrorID_LEN)]

    # baseline_predictions = np.array(prediction, dtype=np.float32)
    baseline_predictions = torch.tensor(prediction, dtype=torch.float32)

    # Convert predictions to numpy array
    # baseline_predictions = torch.tensor(baseline_predictions, dtype=torch.float32)

    baseline_predictions = torch.unsqueeze(baseline_predictions, dim=0)

    return baseline_predictions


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


def test_epoch(model, model_2, test_loader, loss_func, device, config, error_per_attempts, error_probability_per_attempt, error_indicesi,fold):
    model.to(device)
    model_2.to(device)
    ground_truth_performance = torch.tensor([])
    ground_truth_errorIDs = torch.tensor([])
    prediction_performance = torch.tensor([])
    prediction_KT_errorIDs = torch.tensor([])
    prediction_KT_complex = torch.tensor([])
    full_data = torch.tensor([])
    preds_performance = torch.tensor([])
    preds_KT_errorIDs = torch.tensor([])
    batch_n = 0
    passed = 0

    for batch in tqdm.tqdm(test_loader, desc='Testing:     ', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        with torch.no_grad():
            config.use_problem = False
            config.use_errorIDs = False
            pred = model(batch_new)
            
            config.use_problem = True
            config.use_errorIDs = True
            pred_2 = model_2(batch_new)

        p, a, p_kt_errorIDs, p_kt_complex, a_errorIDs, pass_count = loss_func(pred, pred_2, batch)

        passed += pass_count
        prediction_performance = torch.cat([prediction_performance, p])
        prediction_KT_errorIDs = torch.cat([prediction_KT_errorIDs, p_kt_errorIDs])
        prediction_KT_complex = torch.cat([prediction_KT_complex, p_kt_complex])
        ground_truth_performance = torch.cat([ground_truth_performance, a])
        ground_truth_errorIDs = torch.cat([ground_truth_errorIDs, a_errorIDs])
        full_data = torch.cat([full_data, batch])  # includes all 50
        preds_performance = torch.cat([preds_performance, pred.cpu()])
        preds_KT_errorIDs = torch.cat([preds_KT_errorIDs, pred_2.cpu()])
       # evaluation.plot_heatmap(batch, [pred,pred_2], fold, batch_n, task="taskBI-II")
       # evaluation.plot_heatmap(batch, pred, fold, batch_n, task="taskB-I")
        batch_n += 1

    print("total attempts that had a pass", passed)
    return performance_granular(full_data, prediction_performance, prediction_KT_errorIDs,prediction_KT_complex, ground_truth_performance, ground_truth_errorIDs, preds_performance, preds_KT_errorIDs,
                                config, error_per_attempts, error_probability_per_attempt, error_indices)


def performance_granular(batch, prediction_performance, prediction_KT_errorIDs,prediction_KT_complex, ground_truth_performance,
                         ground_truth_errorIDs, preds_performance, preds_KT_errorIDs, config, error_per_attempts, error_probability_per_attempt, error_indices):
    scores_errorIDs = {}
    first_scores_errorIDs = {}
    scores_performance = {}
    first_scores_performance = {}
    complex_scores_errorIDs = {}
    complex_first_scores_errorIDs = {}
    first_total_gts = []
    first_total_preds = []
    first_total_gts_errorIDs = []
    first_total_preds_errorIDs = []
    first_total_preds_complex = []
    score_names = ['Hamming_Loss', 'F1_Score_Weighted', 'Precision_Weighted', 'Recall_Weighted', 'Accuracy']

    preds, gts, first_preds, first_gts, gts_errorIDs, first_gts_errorIDs,  preds_errorIDs, first_preds_errorIDs, preds_complex, first_preds_complex = get_attempted_questions(preds_performance, preds_KT_errorIDs, batch, config, error_per_attempts, error_probability_per_attempt)

    for j in range(config.questions):
        print("problem", j, len(preds[j]))

        metrics_values_performance = evaluate_multilabel_classification(config, gts[j], np.where(np.array(preds[j]) > 0.5, 1, 0))
        metrics_values_errorIDs = evaluate_multilabel_classification(config,  gts_errorIDs[j], preds_errorIDs[j])
        metrics_values_complex = evaluate_multilabel_classification(config, gts_errorIDs[j], preds_complex[j])
        first_metrics_values_performance = evaluate_multilabel_classification(config, first_gts[j],
                                                                              np.where(np.array(first_preds[j]) > 0.5, 1, 0))
        first_metrics_values_errorIDs = evaluate_multilabel_classification(config, first_gts_errorIDs[j], first_preds_errorIDs[j])
        first_metrics_values_complex = evaluate_multilabel_classification(config, first_gts_errorIDs[j], first_preds_complex[j])

        scores_errorIDs[j] = extract_scores(metrics_values_errorIDs, score_names)
        first_scores_errorIDs[j] = extract_scores(first_metrics_values_errorIDs, score_names)
        complex_scores_errorIDs[j] = extract_scores(metrics_values_complex, score_names)
        complex_first_scores_errorIDs[j] = extract_scores(first_metrics_values_complex, score_names)
        scores_performance[j] = extract_scores(metrics_values_performance, score_names)
        first_scores_performance[j] = extract_scores(first_metrics_values_performance, score_names)

        print_metrics('performance overall problem ' + str(j), metrics_values_performance)
        print_metrics('performance First problem ' + str(j), first_metrics_values_performance)
        print_metrics('errorIDs overall problem ' + str(j), metrics_values_errorIDs)
        print_metrics('errorIDs First problem ' + str(j), first_metrics_values_errorIDs)
        print_metrics('complex overall problem ' + str(j), metrics_values_complex)
        print_metrics('complex First problem ' + str(j), first_metrics_values_complex)

        first_total_gts.extend(first_gts[j])  # first ground truth of performance
        first_total_preds.extend(np.where(np.array(first_preds[j]) > 0.5, 1, 0))  # first prediction from KT model 1
        first_total_gts_errorIDs.extend(first_gts_errorIDs[j])  # first ground truth for all 10 errors
        first_total_preds_errorIDs.extend(first_preds_errorIDs[j])  # first prediction from KT model 2
        first_total_preds_complex.extend(first_preds_complex[j]) # first prediction from KT model 2

    print("******************************************* overall performance *****************************************************")
    print(" ")
    
    prediction_KT_errorIDs, all_zero_count, swap_count = check_predictions(prediction_KT_errorIDs.detach().numpy(),ground_truth_errorIDs.detach().numpy(),config)
    print("total prediction in the test case,  ", prediction_KT_errorIDs.shape[0])
    print("the values of prediction with all zeros,  ", all_zero_count)
    print("the values of prediction with pass and error altogether,  ", swap_count)

    overall_metrics_values_complex = evaluate_multilabel_classification(config, ground_truth_errorIDs.detach().numpy(),
                                                                         torch.where(prediction_KT_complex > evaluation.get_threshold(config),
                                                                                     torch.tensor(1),
                                                                                     torch.tensor(0)).detach().numpy())
    overall_metrics_values_errorIDs = evaluate_multilabel_classification(config, ground_truth_errorIDs.detach().numpy(),np.where(np.array(prediction_KT_errorIDs) > evaluation.get_threshold(config), 1, 0))
                                                                                                                    

    overall_metrics_values_performance = evaluate_multilabel_classification(config, ground_truth_performance.detach().numpy(),
                                                                            torch.where(prediction_performance > evaluation.get_threshold(config),
                                                                                        torch.tensor(1),
                                                                                        torch.tensor(
                                                                                            0)).detach().numpy())

    overall_first_metrics_values_performance = evaluate_multilabel_classification(config, first_total_gts,
                                                                                  first_total_preds)

    overall_first_metrics_values_errorIDs = evaluate_multilabel_classification(config, first_total_gts_errorIDs,
                                                                               first_total_preds_errorIDs)
    overall_first_metrics_values_complex = evaluate_multilabel_classification(config, first_total_gts_errorIDs,
                                                                              first_total_preds_complex)


    
    # calculating the metrics per errorIds

    precision_per_class, recall_per_class, f1_per_class = evaluation.evaluate_per_error(ground_truth_errorIDs.detach().numpy(),
                                                                         torch.where(prediction_KT_complex > evaluation.get_threshold(config),
                                                                                     torch.tensor(1),
                                                                                     torch.tensor(0)).detach().numpy())
    error_score_complex = [precision_per_class, recall_per_class, f1_per_class]

    precision_per_class, recall_per_class, f1_per_class = evaluation.evaluate_per_error(ground_truth_errorIDs.detach().numpy(),np.where(np.array(prediction_KT_errorIDs) > evaluation.get_threshold(config), 1, 0))
    error_score_errorIDs = [precision_per_class, recall_per_class, f1_per_class]

    first_total_scores_performance = extract_scores(overall_first_metrics_values_performance, score_names)
    first_total_scores_errorIDs = extract_scores(overall_first_metrics_values_errorIDs, score_names)
    first_total_scores_complex = extract_scores(overall_first_metrics_values_complex, score_names)
    overall_total_scores_errorIDs = extract_scores(overall_metrics_values_errorIDs, score_names)
    overall_total_scores_complex = extract_scores(overall_metrics_values_complex, score_names)
    overall_total_scores_performance = extract_scores(overall_metrics_values_performance, score_names)

    print_metrics('overall Performance :', overall_metrics_values_performance)
    print_metrics('overall ErrorIDs :', overall_metrics_values_errorIDs)
    print_metrics('overall Complex :', overall_metrics_values_complex)
    print_metrics('First Performance :', overall_first_metrics_values_performance)
    print_metrics('First ErrorIDs :', overall_first_metrics_values_errorIDs)
    print_metrics('First Complex :', overall_first_metrics_values_complex)

    results = [overall_total_scores_performance, overall_total_scores_errorIDs, overall_total_scores_complex, first_total_scores_performance, first_total_scores_errorIDs,first_total_scores_complex,\
           scores_errorIDs, first_scores_errorIDs, complex_scores_errorIDs, complex_first_scores_errorIDs, scores_performance, first_scores_performance, overall_metrics_values_errorIDs['confusion_matrix'],error_score_errorIDs,error_score_complex]

    return results


def apply_threshold_to_tensors(tensor_list, threshold):
    converted_tensors = []
    for tensor in tensor_list:
        converted_tensor = (tensor > threshold).float()  # Convert True to 1.0 and False to 0.0
        converted_tensors.append(converted_tensor)
    return converted_tensors


# Function to process update for error prediction per problem
def update_error_prediction_per_problem(error_per_problem, config):

    prediction = [1 if str(i) in map(str, error_per_problem) else 0 for i in range(config.ErrorID_LEN)]

    # baseline_predictions = np.array(prediction, dtype=np.float32)
    baseline_predictions = torch.tensor(prediction, dtype=torch.float32)
    baseline_predictions = torch.unsqueeze(baseline_predictions, dim=0)

    return baseline_predictions


def check_predictions(data, gt, config):
    # Check if there's any prediction where none of the classes are above 0.5
    incorrect_error = 0
    correct_pass = 0
    incorrect_pass = 0
    if config.task_c:
        for i in range(len(data)):
            if np.all(data[i] == 0.0) and np.all(gt[i] == 0.0):
                correct_pass += 1
            elif np.any(data[i] == 1.0) and np.all(gt[i] == 0.0):
                incorrect_error += 1
            elif np.all(data[i] == 0.0) and np.any(gt[i] == 1.0):
                incorrect_pass += 1
        none_above_0_5_count = [correct_pass, incorrect_pass, incorrect_error]
    elif not config.task_c and config.train_errors_only:
        for i in range(len(data)):
            if np.all(data[i] == 0.0) and np.any(gt[i] == 1.0):
                incorrect_error += 1
        none_above_0_5_count = incorrect_error
    else:
        none_above_0_5_count = np.sum(np.all(data == 0.0, axis=1))

    # Find the index with the highest probability for each row
    max_indices = np.argmax(data, axis=1)

    # Create a mask for values above 0.5
    above_0_5_mask = data == 1

    misprediction_count = 0
    if config.task_c:
        misprediction_count = 0
    elif config.train_errors_only and not config.task_c:
        misprediction_count = 0
    else:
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



def get_attempted_questions(pred, pred_errors, batch, config, error_per_attempts, error_probability_per_problem):
    preds_errorIDs = {k: [] for k in range(config.questions)}
    preds_complex = {k: [] for k in range(config.questions)}
    gts_errorIDs = {k: [] for k in range(config.questions)}
    first_gts_errorIDs = {k: [] for k in range(config.questions)}
    first_preds_errorIDs = {k: [] for k in range(config.questions)}
    first_preds_complex = {k: [] for k in range(config.questions)}
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}

    for student in range(batch.shape[0]):

        delta = batch[student][:, 0:config.questions] + batch[student][:,config.questions:config.questions * 2]  # shape: [length, questions]
        x = pred[student][:config.length - 1]
        y = delta[1:].t()
        temp = x.mm(y)
        index = torch.tensor([[i for i in range(config.length - 1)]],dtype=torch.long)
        performance_pred = temp.gather(0, index)[0]  # which prediction, the next q+1 or all of the questions?
        performance_gt = (((batch[student][:, 0:config.questions] - batch[student][:, config.questions:config.questions * 2]).sum(1) + 1) // 2)[1:]

        for i in range(len(performance_pred)):
            if performance_pred[i] > 0:
                performance_pred = performance_pred[i:]
                performance_gt = performance_gt[i:]
                break

        # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
        error_gt = batch[student][1:, config.questions * 2 + config.MAX_CODE_LEN * 3 + config.MAX_QUESTION_LEN_partII
                          + config.MAX_QUESTION_LEN_partI + config.Reference_LEN:]

        rows_with_ones = torch.any(error_gt == 1, dim=1)

        # Select the rows of a that contain at least a 1
        selected_gt = error_gt[rows_with_ones]
        selected_p = pred_errors[student][rows_with_ones]

        rows_with_errors = performance_pred < 0.5

        # retrieving KT_9_errorIDs based on prediction of 0 and 1 (selected_p)
        delta = batch[student][1:, 0:config.questions] + batch[student][1:, config.questions: config.questions * 2]
        delta = delta.detach().cpu()
        delta = delta[rows_with_ones]
        new_column = torch.ones(performance_pred.shape[0], 1)  # Create a tensor of ones with the same shape as pred
        new_column[rows_with_errors] = 0.0  # Modify values based on rows_with_errors
        modified_pred = torch.cat((new_column, selected_p), dim=1)  # Concatenate the new column to the beginning of pred
        # Apply thresholding
        mask = modified_pred[:, 1:] > 0.5
        modified_pred[:, 1:] = torch.where(mask, torch.tensor(1.0), torch.tensor(0.0))
        modified_pred[:, 1:] = modified_pred[:, 1:] * (1 - modified_pred[:, 0]).unsqueeze(1)  # Update values in the modified_pred tensor based on the first column value

        # simple_predications = np.random.choice([1, 0], size=len(selected_gt), p=[0.41, 0.59])  # Probability for 0 is 0.41
        selected_complex = torch.zeros(selected_p.shape[0], 10)
        selected_complex[:, 0] = 1

        attempts_per_question = [0] * config.questions  # Initialize attempts per question
        for i in range(len(selected_gt)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    # try to use the same prediction given before
                    preds[j].append(performance_pred[i])
                    gts[j].append(performance_gt[i])
                    gts_errorIDs[j].append(selected_gt[i])
                    preds_errorIDs[j].append(modified_pred[i])

                    if performance_pred[i] < 0.5 :
                        # get the complex baseline prediction update if the error is committed for that particular question
                        complex_error = error_per_attempts.iloc[j, attempts_per_question[j]]
                        preds_cb = update_error_prediction_per_problem(complex_error, config)
                        preds_complex[j].append(preds_cb[0])
                    else:
                        preds_complex[j].append(selected_complex[i])

                    if i == 0 or delta[i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(performance_pred[i])
                        first_gts[j].append(performance_gt[i])
                        first_gts_errorIDs[j].append(selected_gt[i])
                        first_preds_errorIDs[j].append(modified_pred[i])
                        if performance_pred[i] < 0.5:
                            # get the complex baseline prediction update if the error is committed for that particular question
                            first_preds_complex[j].append(preds_cb[0])
                        else:
                            first_preds_complex[j].append(selected_complex[i])

                    break

    return preds, gts, first_preds, first_gts, gts_errorIDs, first_gts_errorIDs, preds_errorIDs, first_preds_errorIDs, preds_complex, first_preds_complex


def evaluate_multilabel_classification(config, y_true, y_pred):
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
    """
        try:
            accuracy = roc_auc_score(y_true, y_pred)
        except ValueError:
            accuracy = 0.5
    """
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


def logging_evaluation_metrics(first_total_scores_errorIDs_list, first_total_scores_performance_list, first_total_scores_complex_list,
                               first_scores_performance_list, first_scores_errorIDs_list, first_scores_complex_list,
                               scores_performance_list, scores_errorIDs_list, scores_complex_list,
                               overall_total_scores_performance_list, overall_total_scores_errorIDs_list, overall_total_scores_complex_list,
                               confusion_matrix_list,best_error_score, config, ErrorID_LEN, save_result):
    print("***************************************** done ******************************************")
    
    best_error_score_simple = best_error_score[0]
    best_error_score_complex = best_error_score[1]

    print("Average scores of the first performance:   ", np.mean(first_total_scores_performance_list, axis=0))
    print("Average scores of the first error attempts:   ", np.mean(first_total_scores_errorIDs_list, axis=0))
    print("Average scores of the first complex attempts:   ", np.mean(first_total_scores_complex_list, axis=0))
    print("Average scores of the overall performance:   ", np.mean(overall_total_scores_performance_list, axis=0))
    print("Average scores of all overall error attempts: ", np.mean(overall_total_scores_errorIDs_list, axis=0))
    print("Average scores of all overall complex attempts: ", np.mean(overall_total_scores_complex_list, axis=0))

    wandb.log(
        {
         "First_F1_performance": np.mean(first_total_scores_performance_list, axis=0)[1],
         "First_error_F1": np.mean(first_total_scores_errorIDs_list, axis=0)[1],
         "First_complex_F1": np.mean(first_total_scores_complex_list, axis=0)[1],
         "Overall_performance": np.mean(overall_total_scores_performance_list, axis=0)[1],
         "Overall_error_F1": np.mean(overall_total_scores_errorIDs_list, axis=0)[1],
         "Overall_complex_F1": np.mean(overall_total_scores_complex_list, axis=0)[1]
        })

    # calculating overall performance for all folds
    metrics = ['hamming', 'f1', 'precision', 'recall', 'accuracy']
    columns = ["category", "hm", "f1", "recall", "precision", "acc"]

    table_data = []
    data = np.mean(first_total_scores_errorIDs_list, axis=0)
    table_data.append(["first_errorIDs", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(first_total_scores_complex_list, axis=0)
    table_data.append(["first_complex", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(first_total_scores_performance_list, axis=0)
    table_data.append(["first_performance", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(overall_total_scores_errorIDs_list, axis=0)
    table_data.append(["overall_errorIDs", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(overall_total_scores_complex_list, axis=0)
    table_data.append(["overall_complex", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(overall_total_scores_performance_list, axis=0)
    table_data.append(["overall_performance", data[0], data[1], data[2], data[3], data[4]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance of the dataset": table})

    # calculating average metrics per problem for all folds
    calculate_average_metrics(first_scores_performance_list, columns, metrics, "First performance")
    calculate_average_metrics(first_scores_errorIDs_list, columns, metrics, "First errorIDs")
    calculate_average_metrics(first_scores_complex_list, columns, metrics, "First complex")
    calculate_average_metrics(scores_performance_list, columns, metrics, "Overall performance")
    calculate_average_metrics(scores_errorIDs_list, columns, metrics, "Overall errorIDs")
    calculate_average_metrics(scores_complex_list, columns, metrics, "Overall complex")

    # plotting the confusion matrix
    # get the best confusion matrix i.e. the matrix with higher f1 score_weighted
    performance_array = np.array(first_total_scores_errorIDs_list)
    max_index = np.argmax(performance_array[:, 1])
    confusion_matrices = confusion_matrix_list[max_index]

    # Define the labels for the first 10 errorIDs
    range_value = 10
    

    # logging the error per id performance
    table_data = []
    metric = ["Precision", "Recall", "F1score"]
    columns_3 = ["metric", "0", "1", "2", "3", "4", "5", "6", "7", "8","9"]
    for i in range(len(best_error_score_simple)):
        problem_data = [metric[i], best_error_score_simple[i][0], best_error_score_simple[i][1],
                        best_error_score_simple[i][2],
                        best_error_score_simple[i][3], best_error_score_simple[i][4], best_error_score_simple[i][5],
                        best_error_score_simple[i][6],
                        best_error_score_simple[i][7], best_error_score_simple[i][8], best_error_score_simple[i][9]
                        ]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns_3)
    wandb.log({"Average metrics per Dkt-9 error": table})

# logging the error per id performance
    table_data = []
    metric = ["Precision", "Recall", "F1score"]
    columns_3 = ["metric", "0", "1", "2", "3", "4", "5", "6", "7", "8","9"]
    for i in range(len(best_error_score_complex)):
        problem_data = [metric[i], best_error_score_complex[i][0], best_error_score_complex[i][1],
                        best_error_score_complex[i][2],
                        best_error_score_complex[i][3], best_error_score_complex[i][4], best_error_score_complex[i][5],
                        best_error_score_complex[i][6],
                        best_error_score_complex[i][7], best_error_score_complex[i][8], best_error_score_complex[i][9]
                        ]
        table_data.append(problem_data)

    table = wandb.Table(data=table_data, columns=columns_3)
    wandb.log({"Average metrics per Complex, error": table})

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

