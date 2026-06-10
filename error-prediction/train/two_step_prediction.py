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

current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from src.config import Config
from c2vRNNModel import c2vRNNModel
from dataloader import get_test_loader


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
    save_model_stageI = os.path.join(current_dir, '../../model/' + str(config.assignment)+"/July/")
    save_model_stageII = os.path.join(current_dir, '../../model/' + str(config.assignment)+"/July/")
    print("save_model", save_model_stageII)

    save_result = os.path.join(current_dir, '../../result/' + str(config.assignment) + "/July/combined/")
    if not os.path.isdir(save_result):
        os.mkdir(save_result)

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
            "task_c": config.task_c,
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

    for fold in range(1):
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
        # Load the saved model weights
        path_stageI = os.path.join(save_model_stageII, 'model_'
                                   + str(config.data_category)
                            #       + '_' + str(config.model_type)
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
        print("path", path_stageI)
        model_stageI.load_state_dict(torch.load(path_stageI))

        # Load the saved model weights
        config.train_errors_only = False
        config.layers = 1
        config.hidden = 256
        config.loss_type = 'FL'
        config.use_code = False
        config.use_problem = True
        config.use_errorIDs = True
        config.use_reference =False
        config.task_c = False
        config.single_threshold = False
        model_stageII = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            config.ErrorID_LEN,
                            node_count, path_count, device)

        print("model", model_stageII)

        if config.train_errors_only:
            length = ErrorID_LEN-1
        else:
            length = ErrorID_LEN

        path_2 = os.path.join(save_model_stageII, 'model_'
                              + str(config.data_category)
                                       + '_' + str(config.loss_type)
                        #               + '_' + str(fold)
                                       + 'top_' + str(config.number_errors)
                                       + '_' + str(config.task_c)
                                       + 'S' + str(config.single_threshold)
                                       + 'C_' + str(config.use_code)
                                       + 'E_' + str(config.use_errorIDs)
                                       + 'R_' + str(config.use_reference)
                                       + 'P_' + str(config.use_problem)
                                       + '_' + str(length)
                                       + '_' + str(config.Prediction) + '.pth')
        print("path", path_2)
        model_stageII.load_state_dict(torch.load(path_2))

        # Inference time
        first_total_scores, first_scores, scores, overall_total_scores, confusion_matrix, error_scores, first_pass_scores, overall_pass_scores = test_epoch(model_stageI, model_stageII, test_loader, device, [best_fold, fold], config)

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

    errorClassifier.logging_evaluation_metrics(first_total_scores_errorIDs_list,
                                                first_scores_errorIDs_list,
                                                scores_errorIDs_list,
                                                overall_total_scores_errorIDs_list,
                                                confusion_matrix_list, error_score_list,
                                                first_scores_pass_list, scores_pass_list,
                                                config, ErrorID_LEN, save_result, [best_fold, fold])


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


def test_epoch(model_stageI, model_stageII, test_loader, device, fold, config):
    model_stageI.to(device)
    model_stageII.to(device)

    model_stageI.eval()
    model_stageII.eval()

    ground_truth_performance = torch.tensor([])
    prediction_performance = torch.tensor([])
    full_data = torch.tensor([])
    preds_stageI = torch.tensor([])
    preds_performance = torch.tensor([])
    batch_n = 0

    for batch in tqdm.tqdm(test_loader, desc='Testing:     ', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        config.use_reference = False
        config.use_code = False
        config.use_problem = False
        config.use_errorIDs = False
        model_stageI_preds = model_stageI(batch_new)  # model prediction of stageI
        config.use_code = False
        config.use_problem = True
        config.use_errorIDs = True
        config.use_reference = False
        model_stageII_preds = model_stageII(batch_new)  # model prediction of stageII

        config.train_errors_only = False
        preds, gts = errorClassifier.prediction_two_step(model_stageI_preds, model_stageII_preds, batch, config)

        config.train_errors_only = False
        #evaluation.plot_heatmap(batch, [model_stageI_preds.cpu(), model_stageII_preds.cpu()], fold, batch_n, config,task="taskBI-II")

        preds_stageI = torch.cat([preds_stageI, model_stageI_preds.cpu()])
        prediction_performance = torch.cat([prediction_performance, preds])
        ground_truth_performance = torch.cat([ground_truth_performance, gts])
        full_data = torch.cat([full_data, batch])  # includes all 50
        preds_performance = torch.cat([preds_performance, model_stageII_preds.cpu()])
        batch_n += 1    
    #to switch betwwen normal and OG edit predicion_two_step and get_attempted_questions_step_two
    return errorClassifier.performance_granular(full_data, prediction_performance, ground_truth_performance,
                                                preds_performance, preds_stageI, config, two_step=True)


# create a main function and load the test case and perform evaluation
if __name__ == '__main__':
    main()

