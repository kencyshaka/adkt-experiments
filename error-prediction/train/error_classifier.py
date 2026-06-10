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
from evaluation import log_scores_errorIDs, find_dynamic_threshold, print_metrics_multilabel,print_metrics_binary, extract_scores, calculate_average_metrics, plot_confusion_matrix
from sklearn.metrics import hamming_loss, accuracy_score, precision_score, recall_score, f1_score, multilabel_confusion_matrix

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
    
    df_classifier_settings = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/' + str(
        config.assignment) + "/" + str(config.data_category) + '/classifier_settings.csv'))

    ErrorID_LEN = len(df_errors)
    print("ErrorID_LEN", ErrorID_LEN)

    error_indices_df = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                + str(config.assignment) + '/' + str(config.data_category)
                                                + '/error_indices.csv'))

    # define saving  files
    save_model_stageI = os.path.join(current_dir, '../../model/' + str(config.assignment)+"/Jan/")
    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/Jan/")
    print("save_model", save_model)

    save_result = os.path.join(current_dir, '../../result/' + str(config.assignment) + "/Jan/9agents/")
    if not os.path.isdir(save_result):
        os.makedirs(save_result)
    
    run = wandb.init(
        # Set the project where this run will be logged
        project="Jan Prediction",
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
    scores_pass_list = []
    first_scores_pass_list = []
    first_scores_errorIDs_list = []
    overall_total_scores_errorIDs_list = []
    confusion_matrix_list = []
    error_score_list = []
    best_score = 0
    best_fold = 0

    for fold in range(10):
        print("----", fold, "-th run----")

        train_errors_only = False
        test_loader = get_test_loader(config, config.questions, config.length, fold, ErrorID_LEN)

        # load the model
        node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                      + str(config.assignment)
                                                      + "_" + str(config.data_category)
                                                      + "/np_counts.npy"))
        

        config.train_errors_only = False
        config.layers = 1
        config.hidden = 512
        config.loss_type = 'BCE-1'
        config.use_reference = False
        config.use_code = False
        config.use_problem = False
        config.use_errorIDs = False
        config.task_c = False
        config.single_threshold = True
        model_stageI = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            config.ErrorID_LEN,
                            node_count, path_count, device)

        print("model", model_stageI)

        path = os.path.join(save_model_stageI, 'model_'
                            + str(config.data_category)
                           # + '_' + str(config.model_type)
                                 + '_' + str(config.loss_type)      
                          #  + '_' + str(fold)
                            + 'top_' + str(config.number_errors)
                                + '_' + str(config.task_c)
                                + 'S' + str(config.single_threshold)
                            + 'C_' + str(config.use_code)
                            + 'E_' + str(config.use_errorIDs)
                            + 'R_' + str(config.use_reference)
                            + 'P_' + str(config.use_problem)
                            + '_' + str(ErrorID_LEN)
                            + '_Performance.pth')

        print("path1 ", path)
        model_stageI.load_state_dict(torch.load(path))
        print("done loading model 1")
        

        config.train_errors_only = True
        config.task_c = True
        config.single_threshold = True
        classifiers = []
        for i in range(ErrorID_LEN - 1):
            # Load the saved model weights
            config.loss_type = df_classifier_settings.at[i, 'loss']
            config.threshold_1 = df_classifier_settings.at[i, 'threshold']
            config.hidden = df_classifier_settings.at[i, 'hidden']
            config.layers = df_classifier_settings.at[i, 'layer']
            config.use_code = df_classifier_settings.at[i, 'code']
            config.use_errorIDs = df_classifier_settings.at[i, 'error']
            config.use_reference = df_classifier_settings.at[i, 'reference']
            config.use_problem = df_classifier_settings.at[i, 'problem']

            model = c2vRNNModel(config, config.questions * 2,
                                config.hidden,
                                config.layers,
                                config.ErrorID_LEN,
                                node_count, path_count, device)        

            path = os.path.join(save_model, 'model_'
                                + str(config.data_category)
                                + '_' + str(config.loss_type)
                         #       + '_' + str(fold)
                                + 'classifier_' + str(i)
#                                + '_' + str(config.task_c)
#                                + 'S' + str(config.single_threshold)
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
        first_total_scores, first_scores, scores, overall_total_scores, confusion_matrix, error_scores, first_pass_scores, overall_pass_scores = test_epoch(classifiers,df_classifier_settings,model_stageI, test_loader, loss_func, device, [best_fold, fold], config)

        # Save the model with the best performance:
        if best_score < first_total_scores[1]:
            best_score = first_total_scores[1]
            best_fold = fold

        print("best_score", best_score, "fold", best_fold)

        first_total_scores_errorIDs_list.append(first_total_scores)
        scores_errorIDs_list.append(scores)
        scores_pass_list.append(overall_pass_scores)
        first_scores_errorIDs_list.append(first_scores)
        first_scores_pass_list.append(first_pass_scores)
        overall_total_scores_errorIDs_list.append(overall_total_scores)
        confusion_matrix_list.append(confusion_matrix)
        error_score_list.append(error_scores)

    logging_evaluation_metrics(first_total_scores_errorIDs_list,
                               first_scores_errorIDs_list,
                               scores_errorIDs_list,
                               overall_total_scores_errorIDs_list,
                               confusion_matrix_list, error_score_list,
                               first_scores_pass_list, scores_pass_list,
                               config, ErrorID_LEN, save_result, [best_fold, fold])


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
                                          config.data_category) + '/test_set.csv'), max_step,
                         num_of_questions, ErrorID_LEN)

    # dtest = torch.tensor(handle.get_test_data().astype(float).tolist(), dtype=torch.float32)

    data_test, test_samples_per_class, test_num = handle.get_test_data()
    dtest = torch.tensor(data_test.astype(float).tolist(), dtype=torch.float32)

    test_loader = Data.DataLoader(dtest, batch_size=config.bs, shuffle=False)

    return test_loader


def test_epoch(classifiers,df_classifier_settings, model_stageI, test_loader, loss_func, device, fold, config):
    model_stageI.to(device)
    model_stageI.eval()
    ground_truth_performance = torch.tensor([])
    prediction_performance = torch.tensor([])
    full_data = torch.tensor([])
    preds_stageI = torch.tensor([])
    preds_performance = torch.tensor([])
    batch_n = 0
    two_step = False

    for batch in tqdm.tqdm(test_loader, desc='Testing:     ', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        prediction = {k: [] for k in range(len(classifiers))}
        ground_truth = {k: [] for k in range(len(classifiers))}
        total_preds = {k: [] for k in range(len(classifiers))}

        config.use_errorIDs = False
        config.use_reference = False
        model_stageI_preds = model_stageI(batch_new)  # model prediction of stageI

        for i in range(len(classifiers)):
            model = classifiers[i]
            model.to(device)
            model.eval()

            config.use_code = df_classifier_settings.at[i, 'code']
            config.use_errorIDs = df_classifier_settings.at[i, 'error']
            config.use_reference = df_classifier_settings.at[i, 'reference']
            config.use_problem = df_classifier_settings.at[i, 'problem']

            with torch.no_grad():
                pred = model(batch_new)
                p, a = loss_func(pred, batch, i)

            prediction[i].append(p)
            ground_truth[i].append(a)
            total_preds[i].append(pred[:, :, i])

        preds = get_combined_prediction(prediction)
        gts = get_combined_prediction(ground_truth)
        model_preds = get_model_prediction(total_preds,config)
        if two_step:
            config.train_errors_only = True
            preds, gts = prediction_two_step(model_stageI_preds, model_preds, batch, config)
            config.train_errors_only = False
            evaluation.plot_heatmap(batch, [model_stageI_preds.cpu(), model_preds.cpu()], fold, batch_n, config, task="taskBI-II")
            preds_stageI = torch.cat([preds_stageI, model_stageI_preds.cpu()])
        else:
            evaluation.plot_heatmap(batch, model_preds.cpu(), fold, batch_n, config, task="9agents")

        prediction_performance = torch.cat([prediction_performance, preds])
        ground_truth_performance = torch.cat([ground_truth_performance, gts])
        full_data = torch.cat([full_data, batch])  # includes all 50
        preds_performance = torch.cat([preds_performance, model_preds.cpu()])
        batch_n += 1

       # performance_granular(full_data, prediction_performance, ground_truth_performance, preds_performance,preds_stageI, config, two_step)

    return performance_granular(full_data, prediction_performance, ground_truth_performance,  preds_performance, preds_stageI, config, two_step)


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


def prediction_two_step(pred_stageI, pred_stageII, batch, config):
    prediction = torch.tensor([])
    ground_truth = torch.tensor([])
    pred_stageI = pred_stageI.to('cpu')
    pred_stageII = pred_stageII.to('cpu')

    for student in range(pred_stageI.shape[0]):
        select_p, select_gt, _ = evaluation.select_student_performance(student, batch, pred_stageI, config, heatmap=False)
        #print("select_p",select_p)
        #print("select_gt",select_gt)
        print("change for the two step prediction to OG also")
        p, a = get_step_II_prediction(config, batch[student], pred_stageII[student], select_p)
       # p, a = get_step_II_prediction(config, batch[student], pred_stageII[student], select_gt)

        prediction = torch.cat([prediction, p])
        ground_truth = torch.cat([ground_truth, a])
    
    return prediction, ground_truth


def get_step_II_prediction(config, batch, preds_stageII, preds_stageI):
    threshold = evaluation.get_threshold(config)
    starting_point = config.questions * 2 + config.MAX_CODE_LEN * 3 + config.MAX_QUESTION_LEN_partI \
                     + config.MAX_QUESTION_LEN_partII + config.Reference_LEN
    gt = batch[1:, starting_point:]
    rows_with_ones = torch.any(gt == 1, dim=1)
    a = gt[rows_with_ones]
    pred = preds_stageII[rows_with_ones]

    if len(pred) != (config.length - 1):
        pred = pred[1:]
        a = a[1:]
    rows_with_errors = preds_stageI < 0.5
  
 #   print("rows_with_errors",rows_with_errors)
    # combination fot task models
    if pred.shape[1] == 9:
        # retrieving KT_9_errorIDs based on prediction of stageI (preds_stageI)
        p, threshold_new = evaluation.threshold_nested_lists(pred.detach().numpy(), threshold, config)

    else:
        data = pred[:, 1:].detach().numpy()
        #threshold = threshold[1:]
        p = data
        #p, threshold_new = evaluation.threshold_nested_lists(data, threshold, config)

    p = torch.tensor(p)
    new_column = torch.ones(pred.shape[0], 1)
    new_column_pred = new_column
    new_column_pred[rows_with_errors] = 0.0  # Modify values based on rows_with_errors
    
    modified_pred = torch.cat((new_column_pred, p), dim=1)  # Concatenate the new column to the beginning of pred
    
    modified_pred[:, 1:] = modified_pred[:, 1:] * (1 - modified_pred[:, 0]).unsqueeze(1)  # Update values in the modified_pred tensor based on the first column value
    count = 0;
    
    for row_idx in range(modified_pred.size(0)):
        if torch.all(modified_pred[row_idx] == 0):
            count = count + 1
    if count > 0:
        print("the count with no predictions", count)
#    if threshold != threshold_new:
 #       print("the selected threshold is ", threshold)
#    modified_pred = evaluation.threshold_nested_lists(modified_pred.tolist(), threshold, config)
    print("final modified_pred", torch.tensor(modified_pred))

    return modified_pred, a


def get_model_prediction(pred, config):
    combined_tensor = torch.zeros(pred[0][0].shape[0], config.length-1, 9)
    for i in range(9):
        tensor = torch.stack(pred[i])
        combined_tensor[:, :, i] = tensor

    return combined_tensor


def performance_granular(batch, prediction_performance, ground_truth_performance, preds_performance, preds_stageI, config, two_step):

    scores_errorIDs = {}
    first_scores_errorIDs = {}
    first_total_gts_errorIDs = []
    first_total_gts_errorIDs_pass = []
    first_total_preds_errorIDs = []
    first_total_preds_errorIDs_pass = []
    threshold = evaluation.get_threshold(config)
    
    score_names_multilabel = ['Hamming_Loss', 'F1_Score_Weighted', 'F1_Score_Beta_Weighted', 'Precision_Weighted',
                              'Recall_Weighted', 'Accuracy']
    score_names_binary = ['Hamming_Loss', 'Accuracy', 'Precision', 'Recall', 'F1_Score', 'F1_Score_Beta']
    config.single_threshold = False
    if two_step:
        config.train_errors_only = False
        preds, gts, first_preds, first_gts = get_attempted_questions_step_two(preds_stageI, preds_performance, batch, config)
        config.train_errors_only = False
    else:
        preds, gts, first_preds, first_gts = get_attempted_questions(preds_performance,  batch, config)

    for j in range(config.questions):
        print("problem", j, len(preds[j]))

        metrics_values_performance = evaluation.evaluate_multilabel_classification(config,gts[j], preds[j])
        first_metrics_values_performance = evaluation.evaluate_multilabel_classification(config,first_gts[0][j], first_preds[0][j])

        scores_errorIDs[j] = extract_scores(metrics_values_performance, score_names_multilabel)
        first_scores_errorIDs[j] = extract_scores(first_metrics_values_performance, score_names_multilabel)

        print_metrics_multilabel('performance overall problem ' + str(j), metrics_values_performance)
        print_metrics_multilabel('performance First problem ' + str(j), first_metrics_values_performance)

        first_total_gts_errorIDs.extend(first_gts[0][j])  # first ground truth for all 10 errors
        first_total_gts_errorIDs_pass.extend(first_gts[1][j])  # first ground truth for all 10 errors
        first_total_preds_errorIDs.extend(apply_threshold_to_tensors(first_preds[0][j], threshold,config))
        first_total_preds_errorIDs_pass.extend(first_preds[1][j])

    print("******************************************* overall performance *****************************************************")

    overall_metrics_values_errorIDs = evaluation.evaluate_multilabel_classification(config, ground_truth_performance.detach().numpy(),
                                                                         apply_threshold_to_tensors(prediction_performance.detach().numpy(),
                                                                                                    threshold, config))
    overall_first_metrics_values_errorIDs = evaluation.evaluate_multilabel_classification(config, first_total_gts_errorIDs, first_total_preds_errorIDs)
    
    pm_error_score = evaluation.get_error_reward(config, 
                                                 ground_truth_performance.detach().numpy(),
                                                 apply_threshold_to_tensors(prediction_performance.detach().numpy(),threshold,config)) #based on other studies using PM reward system
    print("*********pm_error_score****",pm_error_score)
#    exit()
    # calculate for the prediction of pass/fail
    pass_fail_preds, pass_fail_gts = evaluation.get_predictions_for_pass_fail(apply_threshold_to_tensors(prediction_performance.detach().numpy(),
                                   threshold,config), ground_truth_performance.detach().numpy())

    print("first_total_gts_errorIDs_pass",first_total_gts_errorIDs_pass)
    print("first_total_preds_errorIDs_pass", first_total_preds_errorIDs_pass)
    print("overall pass_fail_preds",pass_fail_preds)
    overall_metrics_values_pass = evaluation.evaluate_binary_classification(config, pass_fail_gts,pass_fail_preds,
                                                                 "Performance-error")

    overall_first_metrics_values_pass = evaluation.evaluate_binary_classification(config, first_total_gts_errorIDs_pass,first_total_preds_errorIDs_pass,
                                                                 "Performance-error")
    first_total_scores_pass = extract_scores(overall_first_metrics_values_pass, score_names_binary)
    overall_total_scores_pass = extract_scores(overall_metrics_values_pass, score_names_binary)
    print_metrics_binary('over pass:', overall_metrics_values_pass)
    print_metrics_binary('First pas:', overall_first_metrics_values_pass)

    precision_per_class, recall_per_class, f1_per_class = evaluation.evaluate_per_error(ground_truth_performance.detach().numpy(),
                                                                                        apply_threshold_to_tensors(prediction_performance.detach().numpy(),
                                                                                        threshold,config))
    error_scores = [precision_per_class, recall_per_class, f1_per_class, pm_error_score]
    
    first_total_scores_errorIDs = extract_scores(overall_first_metrics_values_errorIDs, score_names_multilabel)
    overall_total_scores_performance = extract_scores(overall_metrics_values_errorIDs, score_names_multilabel)

    print_metrics_multilabel('overall Performance :', overall_metrics_values_errorIDs)
    print_metrics_multilabel('First ErrorIDs :', overall_first_metrics_values_errorIDs)
    
    print("overall_metrics_values_errorIDs['confusion_matrix']",overall_metrics_values_errorIDs['confusion_matrix'])
    return first_total_scores_errorIDs, first_scores_errorIDs, scores_errorIDs, overall_total_scores_performance, \
           overall_metrics_values_errorIDs['confusion_matrix'], error_scores, \
           first_total_scores_pass, overall_total_scores_pass


def get_attempted_questions_step_two(pred, pred_errors, batch, config):
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_preds_pass = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}
    first_gts_pass = {k: [] for k in range(config.questions)}
    threshold = evaluation.get_threshold(config)

    for student in range(batch.shape[0]):

        delta = batch[student][:, 0:config.questions] + batch[student][:,config.questions:config.questions * 2]  # shape: [length, questions]
        x = pred[student][:config.length - 1]
        y = delta[1:].t()
        temp = x.mm(y)
        index = torch.tensor([[i for i in range(config.length - 1)]],dtype=torch.long)
        performance_pred = temp.gather(0, index)[0]  # which prediction, the next q+1 or all of the questions?
        performance_gt  = torch.div((torch.sub(batch[student][:, 0:config.questions], batch[student][:, config.questions:config.questions * 2]).sum(1) + 1), 2,
                  rounding_mode='trunc')[1:]
        
       # print("performance_pred",performance_pred)
       # print("performance_gt", performance_gt)
        for i in range(len(performance_pred)): 
            if performance_pred[i] > 0:
                print("change for the two step prediction to OG")
        #        performance_pred = performance_gt[i:]
                performance_pred = performance_pred[i:]
                break
       # print("afterperformance_pred",performance_pred)
        # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
        error_gt = batch[student][1:, config.questions * 2 + config.MAX_CODE_LEN * 3 + config.MAX_QUESTION_LEN_partII
                          + config.MAX_QUESTION_LEN_partI + config.Reference_LEN:]

        rows_with_ones = torch.any(error_gt == 1, dim=1)

        # Select the rows of a that contain at least a 1
        selected_gt = error_gt[rows_with_ones].detach().cpu().numpy()
        selected_p = pred_errors[student][rows_with_ones].detach().cpu()
       # print(selected_gt,selected_p)
#        selected_p, _  = evaluation.threshold_nested_lists(selected_p.numpy(), threshold, config)
        
        rows_with_errors = performance_pred < 0.5

        # retrieving KT_9_errorIDs based on prediction of 0 and 1 (selected_p)
        delta = batch[student][1:, 0:config.questions] + batch[student][1:, config.questions: config.questions * 2]
        delta = delta.detach().cpu()
        delta = delta[rows_with_ones]
        
        if selected_p.shape[1] == 10:
            selected_p = selected_p[:, 1:]
        
        new_column = np.ones((performance_pred.shape[0], 1))  # Create a tensor of ones with the same shape as pred
        delta = batch[student][1:, 0:config.questions] + batch[student][1:, config.questions: config.questions * 2]
        delta = delta.detach().cpu()
        delta = delta[rows_with_ones]

        if selected_p.shape[1] == 10:
            selected_p = selected_p[:, 1:]
        
        new_column = np.ones((performance_pred.shape[0], 1))  # Create a tensor of ones with the same shape as pred
        new_column[rows_with_errors] = 0.0  # Modify values based on rows_with_errors
        modified_pred = np.concatenate((new_column, selected_p), axis=1) # Concatenate the new column to the beginning of pred
        modified_pred[:, 1:] = modified_pred[:, 1:] * (1 - modified_pred[:, 0][:, np.newaxis])  # Update values in the modified_pred tensor based on the first column value
        
        #print("modiefied_pred",modified_pred)
        modiefied_pred = evaluation.threshold_nested_lists(modified_pred, threshold, config)
        #print("after modiefied_pred",modified_pred)
        pass_preds, pass_gts = evaluation.get_predictions_for_pass_fail(modified_pred, selected_gt)

        if len(selected_gt) != (config.length - 1):
            selected_gt = selected_gt[1:]
            modified_pred = modified_pred[1:]
            delta = delta[1:]
            pass_preds = pass_preds[1:]
            pass_gts = pass_gts[1:]
    
        for i in range(len(selected_gt)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    # try to use the same prediction given before
                    preds[j].append(modified_pred[i])
                    gts[j].append(selected_gt[i])

                    if i == 0 or delta[i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(modified_pred[i])
                        first_preds_pass[j].append(pass_preds[i])
                        first_gts[j].append(selected_gt[i])
                        first_gts_pass[j].append(pass_gts[i])
                    break

    return preds, gts, [first_preds,first_preds_pass], [first_gts,first_gts_pass]


def apply_threshold_to_tensors(tensor_list, threshold,config):
    converted_tensors = []
    # currently the list is array
    for tensor in tensor_list:
        #converted_tensor = (tensor > threshold).astype(float) # Convert True to 1.0 and False to 0.0
        if not config.dynamic:
            #print("pred in threshold",pred, threshold)
            thresholded = (tensor > threshold).astype(float)
        else:
            # Find a dynamic threshold for this prediction
#            print("dynamic threshold")
            dynamic_threshold = evaluation.find_dynamic_threshold(tensor, threshold, config)
            thresholded = (tensor > dynamic_threshold).astype(float)
        
        converted_tensors.append(thresholded)
    
    return converted_tensors


def get_attempted_questions(pred,  batch, config):
    preds = {k: [] for k in range(config.questions)}
    preds_pass = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    gts_pass = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_preds_pass = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}
    first_gts_pass = {k: [] for k in range(config.questions)}
    threshold = evaluation.get_threshold(config)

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
        selected_p, threshold = evaluation.threshold_nested_lists(selected_p, threshold, config)

        delta = delta.detach().cpu().numpy()[rows_with_ones]

        if len(selected_p) != (config.length - 1):
            selected_p = selected_p[1:]
            selected_gt = selected_gt[1:]
            delta = delta[1:]

        pass_preds, pass_gts = evaluation.get_predictions_for_pass_fail(selected_p, selected_gt)

        for i in range(len(selected_p)):
            for j in range(config.questions):
                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    preds[j].append(selected_p[i])
                    preds_pass[j].append(pass_preds[i])
                    gts[j].append(selected_gt[i])
                    gts_pass[j].append(pass_gts[i])
                    if i == 0 or delta[i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(selected_p[i])
                        first_preds_pass[j].append(pass_preds[i])
                        first_gts[j].append(selected_gt[i])
                        first_gts_pass[j].append(pass_gts[i])
                    break

    return preds, gts, [first_preds, first_preds_pass], [first_gts, first_gts_pass]


def evaluate_multilabel_classification(y_true, y_pred, category):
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
    if category == "errors":
        accuracy = accuracy_score(y_true_flattened, y_pred_flattened)
    else:
        try:
            accuracy = roc_auc_score(y_true_array, y_pred_thresholded_array)
        except ValueError:
            accuracy = 0.5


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


def logging_evaluation_metrics(first_total_scores_list,
                               first_scores_list,
                               scores_list,
                               overall_total_scores_list,
                               confusion_matrix_list, error_score_list,
                               first_scores_pass_list, scores_pass_list,
                               config, ErrorID_LEN, save_result, fold):
    
    print("***************************************** done ******************************************")

    print("Average scores of the first attempts:   ", np.mean(first_total_scores_list, axis=0))
    print("Average scores of the first attempts std:", np.std(first_total_scores_list, axis=0))
    print("Average scores of all overall attempts: ", np.mean(overall_total_scores_list, axis=0))
    print("Average scores of all overall attempt std:", np.std(overall_total_scores_list, axis=0))
    print("Average scores of the first pass attempts:   ", np.mean(first_scores_pass_list, axis=0))
    print("Average scores of the first pass attempts std:   ", np.std(first_scores_pass_list, axis=0))
    print("Average scores of all overall pass attempts: ", np.mean(scores_pass_list, axis=0))
    print("Average scores of all overall pass attempts std: ", np.std(scores_pass_list, axis=0))

    wandb.log(
        {"First_F1_score": np.mean(first_total_scores_list, axis=0)[1],
         "Overall_F1_score": np.mean(overall_total_scores_list, axis=0)[1],
         "First_F1Beta_score": np.mean(first_total_scores_list, axis=0)[2],
         "Overall_F1Beta_score": np.mean(overall_total_scores_list, axis=0)[2],
         "First_pass_F1": np.mean(first_scores_pass_list, axis=0)[1],
         "Overall_pass_F1": np.mean(scores_pass_list, axis=0)[1],
         })

    # calculating overall performance for all folds
    metrics = ['hamming', 'f1', 'f1Beta', 'precision', 'recall', 'accuracy']
    columns = ["category", "hm", "f1", "f1Beta", "recall", "precision", "acc"]

    table_data = []
    data = np.mean(first_total_scores_list, axis=0)
    table_data.append(["first_errorIDs", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(first_total_scores_list, axis=0)
    table_data.append(["first_errorIDs_std", data[0], data[1], data[2], data[3], data[4], data[5]])

    data = np.mean(overall_total_scores_list, axis=0)
    table_data.append(["overall_errorIDs", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(overall_total_scores_list, axis=0)
    table_data.append(["overall_errorIDs_std", data[0], data[1], data[2], data[3], data[4], data[5]])

    data = np.mean(first_scores_pass_list, axis=0)
    table_data.append(["first_pass", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(first_scores_pass_list, axis=0)
    table_data.append(["first_pass_std", data[0], data[1], data[2], data[3], data[4], data[5]])

    data = np.mean(scores_pass_list, axis=0)
    table_data.append(["overall_pass", data[0], data[1], data[2], data[3], data[4], data[5]])
    data = np.std(scores_pass_list, axis=0)
    table_data.append(["overall_pass_std", data[0], data[1], data[2], data[3], data[4], data[5]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance of the dataset": table})

    # calculating average metrics per problem for all folds
    calculate_average_metrics(first_scores_list, columns, metrics, "Avg First per problem")
    calculate_average_metrics(scores_list, columns, metrics, "Avg Overall per problem")
    
    # logging the error per id performance
    if not config.oneVsAll and config.Prediction != "Performance":
        evaluation.log_scores_errorIDs(error_score_list, "Average metrics per error")
    # plotting the confusion matrix
    # get the best confusion matrix i.e. the matrix with higher f1 score_weighted
    performance_array = np.array(first_total_scores_list)
    max_index = np.argmax(performance_array[:, 1])
    confusion_matrices = confusion_matrix_list[max_index]

    # Define the labels for the first 10 errorIDs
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

    confusion_matrices = confusion_matrix_list[0]
    plot_confusion_matrix(config,confusion_matrices, labels_first, cm_filename)

    if ErrorID_LEN > 11:
        cm_filename = os.path.join(save_result, "confusion_matrices_first_part2_" + str(
            config.data_category) + '_' + str(ErrorID_LEN) + '_' + config.Prediction + ".pdf")
        labels_last = ['ErrorID ' + str(i) for i in range(ErrorID_LEN - range_value, ErrorID_LEN)]
        plot_confusion_matrix(confusion_matrices, labels_last, cm_filename)
