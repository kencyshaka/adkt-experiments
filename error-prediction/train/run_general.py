import os
import random
import wandb
import torch
import sys
import torch.optim as optim
import numpy as np
import pandas as pd
#from OKT import model
from dataloader import get_data_loader
import loss_function
import torch.onnx
import warnings
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
warnings.filterwarnings("ignore")

from c2vRNNModel_general import c2vRNNModel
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
        os.environ["CUDA_VISIBLE_DEVICES"] = '1'
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Device: {'-'*40}", device)    

    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment) + "/August/")
    if not os.path.isdir(save_model):
        os.makedirs(save_model)

    save_result = os.path.join(current_dir, '../../result/'+str(config.assignment)+"/August/")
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
    print(f"Project: {'-'*40}", project)

    run = wandb.init(
        # Set the project where this run will be logged
        project=project,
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

        train_loader, val_loader, test_loader, samples_per_class, sample_num = get_data_loader(config, config.questions,
                                                                                   config.length, fold, ErrorID_LEN)
        node_count = 0
        path_count = 0

        model = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            ErrorID_LEN,
                            node_count, path_count, device)

        

        loss_func = loss_function.lossFunc(config.questions, config.length, device, config.Prediction,
                                           config.loss_type,
                                           config.train_with_val, config)
        
        if config.inference_only:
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
        else:    
            optimizer = optim.Adam(model.parameters(), lr=config.lr)
            # training
            for epoch in range(config.epochs):
                print('epoch: ' + str(epoch))
                model, optimizer, _ = loss_function.train_epoch(model, train_loader, val_loader, samples_per_class,sample_num, optimizer,
                                                            loss_func, config, device, epoch, [class_label, combined_metric])
          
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
                
            print("model is saved at", saving_path)
            torch.save(model.state_dict(), saving_path)    
        # Inference time
            
        model.eval()
        if config.cold_start == 'student':
            print("Cold start for student only")
            loss_function.test_epoch(model, test_loader, samples_per_class, sample_num, loss_func, device, config, save_result, class_label)
        
        elif config.cold_start == 'problem':   
            print("Cold start for question only")
            loss_function.test_epoch(model, test_loader, samples_per_class, sample_num, loss_func, device, config, save_result, class_label)
        else:
            print("Cold start for all")
        # Save the model with the best performance:
            first_total_scores, first_scores, scores, performance, mis_classification, confusion_matrix, score_per_error, first_pass_scores, overall_pass_scores, error_scores, assignment_metrics, assignment_cms, assignment_error_metrics, assignment_error_scores = loss_function.test_epoch(model, test_loader, samples_per_class, sample_num, loss_func, device, config, [best_fold, fold], class_label)

        # Save the model with the best performance:

            

            if best_score <= (first_total_scores[1] + performance[1]):
                best_score = first_total_scores[1] + performance[1]
                best_fold = fold
                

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


if __name__ == '__main__':
    main()
