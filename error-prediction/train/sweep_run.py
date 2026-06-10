import os
import random
import wandb
import torch
import sys
import torch.optim as optim
import numpy as np
import pandas as pd
from dataloader import get_data_loader
import sweep_loss_function
import sweep_loss_function2
import warnings
import matplotlib
import evaluation
matplotlib.use('Agg')
import matplotlib.pyplot as plt
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
warnings.filterwarnings("ignore")
from matplotlib.backends.backend_pdf import PdfPages
from c2vRNNModel import c2vRNNModel
from evaluation import logging_evaluation_metrics
wandb.login()


def setup_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    wandb.init()
    config = wandb.config

    setup_seed(0)

    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/sweep/")
    if not os.path.isdir(save_model):
        os.mkdir(save_model)

    save_result = os.path.join(current_dir, '../../result/' + str(config.assignment) + "/sweep/Jan/")
    
    if not os.path.isdir(save_result):
        os.makedirs(save_result)

    df_errors = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/' + str(
        config.assignment) + "/" + str(config.data_category) + '/occured_errors.csv'))

    ErrorID_LEN = len(df_errors)

    print("ErrorID_LEN", ErrorID_LEN)
    
    performance_list = []
    mis_classification_list = []
    scores_list = []
    first_scores_list = []
    first_total_scores_list = []
    confusion_matrix_list = []
    error_score_list = []
    scores_pass_list = []
    first_scores_pass_list = []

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

    for fold in range(10):
        print("----", fold, "-th run----")

        train_loader, val_loader, test_loader, samples_per_class, sample_num = get_data_loader(config, config.questions,
                                                                                   config.length, fold, ErrorID_LEN)

        if config.assignment == 487:
            node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                          + str(config.assignment) + "_"
                                                          + str(config.data_category) + "/np_counts_"
                                                          + "_" + str(fold) + ".npy"))
        else:
            node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                          + str(config.assignment) + "_"
                                                          + str(config.data_category)
                                                          + "/np_counts.npy"))

        if config.loss_func == 2:
            loss_function = sweep_loss_function2
            save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/November/9agents/final")
            if not os.path.isdir(save_model):
                os.makedirs(save_model)
        else:
            loss_function = sweep_loss_function

        model = c2vRNNModel(config, config.questions * 2,
                                    config.hidden,
                                    config.layers,
                                    ErrorID_LEN,
                                    node_count, path_count, device)

        optimizer = optim.Adam(model.parameters(), lr=config.lr)
        loss_func = loss_function.lossFunc(config.questions, config.length, device, config.Prediction,
                                               config.loss_type,
                                               config.train_with_val, config)
        # training
        for epoch in range(config.epochs):
            print('epoch: ' + str(epoch))
            model, optimizer, _ = loss_function.train_epoch(model, train_loader, val_loader, samples_per_class,sample_num, optimizer,
                                                             loss_func, config, device, epoch, [class_label, combined_metric])

            # Inference time
        model.eval()
        first_total_scores, first_scores, scores, performance, mis_classification, confusion_matrix, error_scores,first_pass_scores, overall_pass_scores = loss_function.test_epoch(
                model, test_loader, samples_per_class, sample_num, loss_func, device, config, [best_fold, fold], class_label)
            # Save the model with the best performance:
        if config.oneVsAll:
            saving_path = os.path.join(save_model, 'model_'
                                           + str(config.data_category)
                                           + '_' + str(config.loss_type)
                                           + '_' + str(fold)
                                           + 'classifier_' + str(class_label)
                                           + 'C_' + str(config.use_code)
                                           + 'E_' + str(config.use_errorIDs)
                                           + 'R_' + str(config.use_reference)
                                           + 'P_' + str(config.use_problem)
                                           + '_' + str(errorIDs_length)
                                           + '_' + str(config.Prediction) + '.pth')

        else:
            saving_path = os.path.join(save_model, 'model_'
                                       + str(config.data_category)
                                       + '_' + str(config.loss_type)
                                       + '_' + str(fold)
                                       + 'top_' + str(config.number_errors)
                                       + '_' + str(config.task_c)
                                       + 'S' + str(config.single_threshold)
                                       + 'C_' + str(config.use_code)
                                       + 'E_' + str(config.use_errorIDs)
                                       + 'R_' + str(config.use_reference)
                                       + 'P_' + str(config.use_problem)
                                       + '_' + str(errorIDs_length)
                                       + '_' + str(config.Prediction) + '.pth')

        
        if best_score <= (first_total_scores[1] + performance[1]):
            best_score = first_total_scores[1] + performance[1]
            best_fold = fold
        #    print("model is saved at", saving_path)
        #    torch.save(model.state_dict(), saving_path)

        print("best_score", best_score, "fold",best_fold)

        first_total_scores_list.append(first_total_scores)
        scores_list.append(scores)
        first_scores_list.append(first_scores)
        performance_list.append(performance)
        mis_classification_list.append(mis_classification)
        confusion_matrix_list.append(confusion_matrix)
        error_score_list.append(error_scores)
        first_scores_pass_list.append(first_pass_scores)
        scores_pass_list.append(overall_pass_scores)


    logging_evaluation_metrics(first_total_scores_list, scores_list, first_scores_list, performance_list, mis_classification_list,
                                       confusion_matrix_list, error_score_list,first_scores_pass_list, scores_pass_list, config, ErrorID_LEN, save_result, [best_fold, fold])


if __name__ == '__main__':
    sweep_config = {
        'method': 'grid',  # grid, random, bayes
        'name': 'class-0-final',
        'metric': {
            'name': 'combined_metric',  #'combined_metric',  # val_all_zero_count
            'goal': 'maximize'   
        },
        'early_terminate': {
            'type': 'hyperband',
            'min_iter': 8
        },
        'parameters': {
            'epochs': {
                'values': [20,30]
            },
            'bs': {
                'values': [16]
            },
            'lr': {
              #  'distribution': 'uniform',
              #  'min': 0.00001,
              #  'max': 0.0001
                'values': [0.000036,0.000067] #,0.00005,0.00001]
            },
            'hidden': {
                'values': [256,512]
            },
            'layers': {
                'values': [2]  # 6, 8]
            },
            'loss_type': {
                'values': ["BCE-1"]  #CBloss-noFocal ["BCE-1", "BCE-2", "FL", "CB-BCE", "CBloss","DBloss", "R-BCE-Focal", "NTR-Focal","DBloss-noFocal","CBloss-ntr"]
            },
            "fl_alpha": {
               # 'distribution': 'uniform',
               # 'min': 0.0,
               # 'max': 1.0,
                'values': [0.96] # ,0.9,0.99,0.999]
            },
            "fl_gamma": {
               # 'distribution': 'uniform',
               # 'min': 0.0,
               # 'max': 5.0,
                'values': [3.29] # ,1,2]
            },
            "mp_alpha": {
               # 'distribution': 'uniform',
               # 'min': 0.0,
               # 'max': 1.0,
                'values': [0.93] #,0.5,1]
            },
            "cb_beta": {
               # 'distribution': 'uniform',
               # 'min': 0.5,
               # 'max': 1.0,
                'values': [0.52] #,10,0.5,5]
            },
            "mp_beta": {
               # 'distribution': 'uniform',
               # 'min': 0.0,
               # 'max': 5.0,
               'values': [1.53] #,10,0.5,5]
            },
            "mp_gamma": {
              #  'distribution': 'uniform',
              #   'min': 0.0,
              #   'max': 1.0
               'values': [0.89] #,0.99,0.999]
            },
            'length': {
                'values': [50]
            },
            'questions': {
                'values': [10]
            },
            'assignment': {
                'values': [439]
            },
            'frequency': {
                'values': [20]
            },
            'code_path_length': {
                'values': [8]
            },
            'code_path_width': {
                'values': [2]
            },
            'MAX_CODE_LEN': {
                'values': [100]
            },
            'Reference_LEN': {
                'values': [200]
            },
            'embedds_type': {
                'values': ["t100"]
            },
            'Prediction': {
                'values': ["ErrorIDs"] # "ErrorIDs,Performance"]
            },
            'ErrorID_LEN': {
                'values': [10]  # [34,8,11,15] change with the data category all together
            },
            'data_category': {
                'values': ["final"]  # ["final","overall_medium","head", "medium","tail"]
            },
            'model_type': {
                'values': ['DKT']  # 'E-Code-DKT', 'R-Code-DKT', 'P-Code-DKT', 'DKT','Code-DKT']
            },
            'MAX_QUESTION_LEN_partI': {
                'values': [768]
            },
            'MAX_QUESTION_LEN_partII': {
                'values': [128]
            },
            'train_with_val': {
                'values': [False]
            },
            'train_errors_only': {
                'values': [True]
            },
            'number_errors': {
                'values': [0]
            },
            'loss_func': {
                'values': [2]
            },
            'oneVsAll': {
                'values': [True]
            },
            'class_label': {
                'values': [0]
            },
            'run_ablation': {
                'values': [True]
            },
            'use_problem': {
                'values': [False,True]
            },
            'use_reference': {
                'values': [True,False]
            },
            'use_code': {
                'values':[True,False]
            },
            'use_errorIDs': {
                'values': [True,False]
            },
            'transfer_learning': {
                'values': [False]
            },
            'single_threshold': {
                'values': [True]
            },
            'threshold_step': {
               # 'distribution': 'uniform',
               # 'min': 0.0001,
               # 'max': 0.1,
                'values': [0.005]
            },
            'task_c': {
                'values': [True]
            },
            'dynamic': {
                'values': [False]
            },
            'threshold_1': {
               # 'distribution': 'uniform',
               # 'min': 0.2,
               #'max': 0.8,
               'values': [0.34]
            },
            'threshold_2': {
              #  'distribution': 'uniform',
              #  'min': 0.3,
              #  'max': 0.5,
                 'values': [0.41]
            },
            'threshold_3': {
              #  'distribution': 'uniform',
              #  'min': 0.3,
              #  'max': 0.5,
                 'values': [0.34]
            },
            'threshold_4': {
               #  'distribution': 'uniform',
               # 'min': 0.25,
               # 'max': 0.5,
                 'values': [0.27]
            },
            'threshold_5': {
              #  'distribution': 'uniform',
              #  'min': 0.25,
              #  'max': 0.5,
                 'values': [0.41]
            },
            'threshold_6': {
               #  'distribution': 'uniform',
               #  'min': 0.25,
               # 'max': 0.5,
                'values': [0.26]
            },
            'threshold_7': {
              # 'distribution': 'uniform',
              #  'min': 0.25,
              #  'max': 0.5,
                 'values': [0.32]
            },
            'threshold_8': {
               # 'distribution': 'uniform',
               # 'min': 0.25,
               # 'max': 0.5,
               'values': [0.44]
            },
            'threshold_9': {
              #  'distribution': 'uniform',
              #  'min': 0.25,
              #  'max': 0.5,
               'values': [0.27]
            },
            'threshold_10': {
              #  'distribution': 'uniform',
              #  'min': 0.25,
              # 'max': 0.5,
              'values': [0.32] # ,0.9,0.99,0.999]
            },
        }
    }

    # 3: Start the sweep
    sweep_id = wandb.sweep(
        sweep=sweep_config,
        project="Jan ErrorIDs IE Sweep"
    )
#    print("the sweep_id is", sweep_id)

    wandb.agent(sweep_id, function=main) # count=50) #  , count=30)


