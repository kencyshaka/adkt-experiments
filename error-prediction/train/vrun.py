import os
import random
import wandb
import torch
import sys
import torch.optim as optim
import numpy as np
import pandas as pd
from dataloader import get_data_loader
import loss_function
import torch.onnx
import warnings
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
warnings.filterwarnings("ignore")

from c2vRNNModel import c2vRNNModel
from src.config import Config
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
    config = Config()

    setup_seed(0)

    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/october/trial/")
    if not os.path.isdir(save_model):
        os.makedirs(save_model)

    save_result = os.path.join(current_dir, '../../result/'+str(config.assignment)+"/october/trial/")
    if not os.path.isdir(save_result):
        os.makedirs(save_result)

    df_errors = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/' + str(
        config.assignment) +"/" + str(config.data_category) +'/occured_errors.csv'))

    ErrorID_LEN = len(df_errors)

    print("ErrorID_LEN", ErrorID_LEN)

    run = wandb.init(
        # Set the project where this run will be logged
        project="October Trial-3 Future Error prediction",
        # Track hyperparameters and run metadata
        config={
            "mode": 'Train',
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
        })
    class_label = 0
    if config.oneVsAll:
        performance_list = {k: [] for k in range(8)}
        mis_classification_list = {k: [] for k in range(8)}
        scores_list = {k: [] for k in range(8)}
        first_scores_list = {k: [] for k in range(8)}
        first_total_scores_list = {k: [] for k in range(8)}
        confusion_matrix_list = {k: [] for k in range(8)}
    else:
        performance_list = []
        mis_classification_list = []
        scores_list = []
        first_scores_list = []
        first_total_scores_list = []
        confusion_matrix_list = []
    best_score = 0
    if config.train_errors_only:
        errorIDs_length = ErrorID_LEN - 1
    else:
        errorIDs_length = ErrorID_LEN

    for fold in range(8):
        print("----", fold, "-th run----")
        train_loader, val_loader, test_loader, samples_per_class, sample_num = get_data_loader(config, config.questions,
                                                                                   config.length, fold, ErrorID_LEN)

        node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                      + str(config.assignment) + "_"+str(config.data_category)
                                                      + "/np_counts.npy"))

        model = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            ErrorID_LEN,
                            node_count, path_count, device)

        optimizer = optim.Adam(model.parameters(), lr=config.lr)

        if config.oneVsAll:
            classifiers = []  # Create a list to hold binary classifiers
            for i in range(errorIDs_length):   # errorIDs_length
                class_label = i
                # training
                loss_func = loss_function.lossFunc(config.questions, config.length, device, config.Prediction,
                                                   config.loss_type,
                                                   config.train_with_val, config)
                for epoch in range(config.epochs):
                    print('epoch: ' + str(epoch))
                    model, optimizer = loss_function.train_epoch(model, train_loader, val_loader, samples_per_class,
                                                                 sample_num, optimizer,
                                                                 loss_func, config, device, epoch, class_label)
                classifiers.append(model)

            # Inference time
            predictions = [] # Make predictions using all binary classifiers
            for i in range(len(classifiers)):
                classifiers[i].eval()
                loss_func = loss_function.lossFunc(config.questions, config.length, device, config.Prediction,
                                                   config.loss_type,
                                                   config.train_with_val, config)
                first_total_scores, first_scores, scores, performance, mis_classification, confusion_matrix = loss_function.test_epoch(
                    classifiers[i], test_loader, samples_per_class, sample_num, loss_func, device, config, i)

                # Save the model with the best performance:
                if best_score < first_total_scores[1]:
                    best_score = first_total_scores[1]

                saving_path = os.path.join(save_model, 'model_'
                                           + str(config.data_category)
                                           + '_' + str(config.loss_type)
                                           + '_' + str(fold)
                                           + 'classifier_' + str(i)
                                           + 'C_' + str(config.use_code)
                                           + 'E_' + str(config.use_errorIDs)
                                           + 'R_' + str(config.use_reference)
                                           + 'P_' + str(config.use_problem)
                                           + '_' + str(errorIDs_length)
                                           + '_' + str(config.Prediction) + '.pth')

                print("model is saved at", saving_path)
                torch.save(classifiers[i].state_dict(), saving_path)

                print("best_score", best_score)

                first_total_scores_list[fold].append(first_total_scores)
                scores_list[fold].append(scores)
                first_scores_list[fold].append(first_scores)
                performance_list[fold].append(performance)
                mis_classification_list[fold].append(mis_classification)
                confusion_matrix_list[fold].append(confusion_matrix)

            logging_evaluation_metrics(first_total_scores_list[fold], scores_list[fold], first_scores_list[fold], performance_list[fold],
                                       mis_classification_list[fold],
                                       confusion_matrix_list[fold], config, ErrorID_LEN, save_result)

        else:
            loss_func = loss_function.lossFunc(config.questions, config.length, device, config.Prediction,
                                               config.loss_type,
                                               config.train_with_val, config)
            # training
            for epoch in range(config.epochs):
                print('epoch: ' + str(epoch))
                model, optimizer = loss_function.train_epoch(model, train_loader, val_loader, samples_per_class,sample_num, optimizer,
                                                             loss_func, config, device, epoch, class_label)

            # Inference time
            model.eval()
            first_total_scores, first_scores, scores, performance, mis_classification, confusion_matrix = loss_function.test_epoch(
                model, test_loader, samples_per_class, sample_num,loss_func, device, config, class_label)

            # Save the model with the best performance:
            if best_score < first_total_scores[1]:
                best_score = first_total_scores[1]

            saving_path = os.path.join(save_model, 'model_'
                                       + str(config.data_category)
                                       + '_' + str(config.loss_type)
                                       + '_' + str(fold)
                                       + '_' + str(config.task_c)
                                       + 'S' + str(config.single_threshold)
                                       + 'C_' + str(config.use_code)
                                       + 'E_' + str(config.use_errorIDs)
                                       + 'R_' + str(config.use_reference)
                                       + 'P_' + str(config.use_problem)
                                       + '_' + str(errorIDs_length)
                                       + '_' + str(config.Prediction) + '.pth')

            print("model is saved at", saving_path)
            torch.save(model.state_dict(), saving_path)

            print("best_score", best_score)

            first_total_scores_list.append(first_total_scores)
            scores_list.append(scores)
            first_scores_list.append(first_scores)
            performance_list.append(performance)
            mis_classification_list.append(mis_classification)
            confusion_matrix_list.append(confusion_matrix)

        if not config.oneVsAll:
            logging_evaluation_metrics(first_total_scores_list, scores_list, first_scores_list, performance_list,mis_classification_list,
                                       confusion_matrix_list, config,ErrorID_LEN,save_result)


if __name__ == '__main__':
    main()

