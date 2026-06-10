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
import error_classifier as errorClassifier
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import loss_function
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from src.config import Config
from c2vRNNModel_general import c2vRNNModel
from dataloader import get_test_loader
from evaluation import logging_evaluation_metrics, get_predictions_for_pass_fail
from evaluation_general import process_student_cold_start, process_problem_cold_start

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

    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/August/")
    if not os.path.isdir(save_model):
        os.makedirs(save_model)

    save_result = os.path.join(current_dir, '../../result/'+str(config.assignment)+"/August/Two_Step_General/")
    if not os.path.isdir(save_result):
        os.makedirs(save_result)

    df_errors = pd.read_csv(os.path.join(current_dir, '../../data_general/error_indices.csv'))

    ErrorID_LEN = len(df_errors)

    print("ErrorID_LEN", ErrorID_LEN)
    if config.cold_start == 'student':
        project="EDKT_general_student_cold_start"
    elif config.cold_start == 'problem':
        project="EDKT_general_problem_cold_start"
    else:
        project="EDKT_general"

    run = wandb.init(
        # Set the project where this run will be logged
        project=project,
        # Track hyperparameters and run metadata
        config={
            "mode": 'Two-step',
            "learning_rate": config.lr,
            "epochs": config.epochs,
            "attempts": config.length,
            "batch": config.bs,
            "hidden": config.hidden ,
            "layers" : config.layers,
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
            "number_errors": config.number_errors,
            "class_label":config.class_label,
            "ttwo_step": config.two_step,
            "cold_start": config.cold_start,
            "cold_start_assignment": config.cold_start_assignment,
        })

    
    performance_list = []
    mis_classification_list = []
    scores_list = []
    first_scores_list = []
    first_total_scores_list = []
    confusion_matrix_list = []
    score_per_error_list = []
    error_score_list = []
    scores_pass_list = []
    first_scores_pass_list = []
    assignment_metrics_list = []
    assignment_cms_list = []
    assignment_error_metrics_list = []
    assignment_error_scores_list = [] 

    if config.train_errors_only:
        errorIDs_length = ErrorID_LEN - 1
    else:
        errorIDs_length = ErrorID_LEN
    
    if config.oneVsAll:
        class_label = config.class_label
    else:
        class_label = 0
    
    best_fold = 0
    best_score = 0
    combined_metric = 0

    for fold in range(1):
        print("----", fold, "-th run----")

        test_loader = get_test_loader(config, config.questions, config.length, fold, ErrorID_LEN)
        node_count = 0
        path_count = 0

        model = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            ErrorID_LEN,
                            node_count, path_count, device)

        saving_path = os.path.join(save_model, 'model_'
                           + str(config.data_category)
                           + '_' + str(config.loss_type)
                           + 'top_' + str(config.number_errors)
                           + '_' + str(config.task_c)
                           + 'S' + str(config.single_threshold)
                           + 'C_' + str(config.use_code)
                           + 'E_' + str(config.use_errorIDs)
                           + 'R_' + str(config.use_reference)
                           + 'P_' + str(config.use_problem)
                           + '_' + str(errorIDs_length)
                           + '_' + str(config.Prediction) + '.pth')

        
        model.load_state_dict(torch.load(saving_path))
        print("model is loaded from", saving_path)
        print(model)

        loss_func = loss_function.lossFunc(config.questions, config.length, device, config.Prediction,
                                           config.loss_type,
                                           config.train_with_val, config)

        # Inference time
        if config.cold_start == 'student':
            print("Cold start for student only")
            test_epoch(model, test_loader, save_result, class_label, device, config)

        elif config.cold_start == 'problem':
            print("Cold start for problem only")
            test_epoch(model, test_loader, save_result, class_label, device, config)
            # loss_function.test_epoch(model, test_loader, samples_per_class, sample_num, loss_func, device, config, [best_fold, fold], class_label)
        else:
            first_total_scores, first_scores, scores, performance, mis_classification, confusion_matrix, score_per_error, first_pass_scores, overall_pass_scores, error_scores, assignment_metrics, assignment_cms, assignment_error_metrics, assignment_error_scores = test_epoch(model, test_loader, save_result, class_label, device, config)

        # if best_score <= (first_total_scores[1] + performance[1]):
        #     best_score = first_total_scores[1] + performance[1]
        #     best_fold = fold
        #     print("model is saved at", saving_path)
        #     torch.save(model.state_dict(), saving_path)

            print("best_score", best_score, "fold", best_fold)

            first_total_scores_list.append(first_total_scores)
            scores_list.append(scores)
            first_scores_list.append(first_scores)
            performance_list.append(performance)
            mis_classification_list.append(mis_classification)
            confusion_matrix_list.append(confusion_matrix)
            error_score_list.append(error_scores)
            score_per_error_list.append(score_per_error)
            scores_pass_list.append(overall_pass_scores)
            first_scores_pass_list.append(first_pass_scores)


            assignment_metrics_list.append(assignment_metrics)
            assignment_cms_list.append(assignment_cms)
            assignment_error_metrics_list.append(assignment_error_metrics)
            assignment_error_scores_list.append(assignment_error_scores)  
        
            logging_evaluation_metrics(first_total_scores_list, scores_list, first_scores_list, performance_list, mis_classification_list,
                                confusion_matrix_list, error_score_list, first_scores_pass_list, scores_pass_list, score_per_error_list, 
                                config, ErrorID_LEN, save_result, [best_fold, fold], assignment_metrics_list, assignment_cms_list, 
                                assignment_error_metrics_list, assignment_error_scores_list)

def test_epoch(model, test_loader, save_result, class_label, device, config):
    model.to(device)
    model.eval()
    if config.train_errors_only:
        output = config.ErrorID_LEN - 1
    else:
        output = config.ErrorID_LEN
    if config.cold_start == 'student':
        prediction= []
        ground_truth = []
    else:
        prediction = np.array([]).reshape(0, output)
        ground_truth = np.array([]).reshape(0, output)
    full_data = []
    batch_n = 0
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}
    first_gts_pass = {k: [] for k in range(config.questions)}
    first_preds_pass = {k: [] for k in range(config.questions)}
    for batch in tqdm.tqdm(test_loader, desc='Testing:', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        pred = model(batch_new)

        p,a, delta, preds, gts, first_preds, first_gts, first_preds_pass, first_gts_pass = two_step_predictions(pred, batch, config, preds, gts, first_preds, first_gts, first_preds_pass, first_gts_pass)        
        
        if config.cold_start == 'student':
            prediction.extend(p)
            ground_truth.extend(a)
        else:
            prediction = np.vstack((prediction, p))
            ground_truth = np.vstack((ground_truth, a))
        full_data.extend(delta)

        #evaluation.plot_heatmap(batch, pred.cpu(), fold, batch_n, config, task="taskA")
        batch_n += 1
        
#    print("student max",maximum_student_list[:][0])
    if config.cold_start == 'student':
        print("************cold start student model prediction************")
        print("******************* calculating overall on test metrics")
        process_student_cold_start(prediction, ground_truth, config)
    elif config.cold_start == 'problem':   
        print("************cold start question model prediction************")
        print("******************* calculating overall on test metrics")
        process_problem_cold_start([preds, gts, [first_preds, first_preds_pass], [first_gts, first_gts_pass]], full_data, save_result, config) 
    else:
        return evaluation.performance_granular(full_data, [preds, gts, [first_preds, first_preds_pass], [first_gts, first_gts_pass]], ground_truth, prediction, config, class_label)


def two_step_predictions(pred,batch, config, preds, gts, first_preds, first_gts, first_preds_pass, first_gts_pass):
    pred = pred.to('cpu')
    threshold = evaluation.get_threshold(config)
    if config.cold_start == 'student':
        prediction= []
        ground_truth = []    
    else:
        prediction = np.array([]).reshape(0, 8)
        ground_truth = np.array([]).reshape(0, 8)
    delta_list = []
    for s in range(pred.shape[0]):
        threshold = evaluation.get_threshold(config)
        delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])
        # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
        gt = batch[s][1:, config.questions * 2 + config.MAX_QUESTION_LEN_partII
                    + config.MAX_QUESTION_LEN_partI :] #+ config.MAX_CODE_LEN * 3 + config.Reference_LEN

        rows_with_ones = torch.any(gt == 1, dim=1)
        a = gt[rows_with_ones].detach().cpu().numpy()
        delta = delta.detach().cpu().numpy()[rows_with_ones]
      
        pred_II = pred[s][rows_with_ones]

        # if len(pred_II) != (config.length - 1):
        pred_II = pred_II[1:]
        a = a[1:]
        rows_with_errors = a[:,0] < 0.5
        error_class = pred_II[:,1:]
        p = torch.tensor(error_class)
        new_column = torch.ones(pred_II.shape[0], 1)
        new_column_pred = new_column
        new_column_pred[rows_with_errors] = 0.0  # Modify values based on rows_with_errors
        
        modified_pred = torch.cat((new_column_pred, p), dim=1)  # Concatenate the new column to the beginning of pred
        
        modified_pred[:, 1:] = modified_pred[:, 1:] * (1 - modified_pred[:, 0]).unsqueeze(1)  # Update values in the modified_pred tensor based on the first column value


        selected_p = modified_pred.numpy()
        selected_gt = a
        p, threshold = evaluation.threshold_nested_lists(selected_p, threshold, config)
        pass_preds, pass_gts = get_predictions_for_pass_fail(selected_p, selected_gt)
        selected_p = p
        # get the predictions for per problem
        for i in range(len(selected_p)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    preds[j].append(selected_p[i])
                    gts[j].append(selected_gt[i])
                    if i == 0 or delta[i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(selected_p[i])
                        first_gts[j].append(selected_gt[i])
                        if not config.oneVsAll:
                            first_preds_pass[j].append(pass_preds[i])
                            first_gts_pass[j].append(pass_gts[i])
                    break
        if config.cold_start == 'student':
            prediction.append(p)
            ground_truth.append(a)
        else:
            prediction = np.concatenate((prediction, selected_p), axis=0)
            ground_truth = np.concatenate((ground_truth, a), axis=0)
        delta_list.append(delta)

    return prediction, ground_truth, delta_list, preds, gts, first_preds, first_gts, first_preds_pass, first_gts_pass

if __name__ == '__main__':
    main()