import tqdm
import torch
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import torch.nn as nn
import wandb
import random
import ast
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evaluation as evaluation
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from evaluation import check_predictions,print_metrics,extract_scores,calculate_average_metrics,plot_confusion_matrix
from src.config import Config
from c2vRNNModel import c2vRNNModel
from dataloader import get_test_loader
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

    if config.top_frequency:
        top_5 = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                            + str(config.assignment) + "/" + str(config.data_category) + 'top_5_frequency'))
        positions_errors = top_5.iloc[1:3, 0].tolist()

        positions_errors = [error_indices.get(int(id), None) for id in positions_errors] # use the predifined key values fro error Ids

    else:
        top_5 = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                         + str(config.assignment) + "/" + str(config.data_category) + 'top_5_pairs'))

        positions_errors = process_top_frequent_errors(top_5['Pairs'].iloc[0])

        positions_errors = [error_indices.get(int(id), None) for id in positions_errors]

    print(positions_errors)
    error_probability_per_problem = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                             + str(config.assignment) + "/" + str(
        config.data_category) + "/" + 'error_probability.csv'))

    error_per_attempts = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                             + str(config.assignment) + "/" + str(
        config.data_category) +"/" + 'errors_per_attempts.csv'))

    top_5_per_problem = pd.read_csv(os.path.join(current_dir, '../../data/prepared/errors/'
                                                 + str(config.assignment) + "/" + str(
        config.data_category) + 'top_5_per_problem.csv'))

    top_5_per_problem['top_2_frequency'] = top_5_per_problem['top_5_frequent_errors'].apply(
            process_top_frequent_errors)

    top_5_per_problem['top_2_pair'] = top_5_per_problem['top_5_common_pairs'].apply(extract_and_convert_top_frequent_pairs)

    # define saving  files
    save_model = os.path.join(current_dir, '../../model/' + str(config.assignment)+"trial-3/final/")

    save_result = os.path.join(current_dir, '../../result/' + str(config.assignment) + "-October/baseline/")
    if not os.path.isdir(save_result):
        os.makedirs(save_result)
    run = wandb.init(
        # Set the project where this run will be logged
        project="October Baseline model Error prediction",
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
        })
    overall_total_scores_list = []
    overall_total_scores_simple_list = []
    overall_total_scores_complex_list = []
    scores_list = []
    scores_simple_list = []
    scores_complex_list = []
    first_scores_list = []
    first_scores_simple_list = []
    first_scores_complex_list = []
    first_total_scores_list = []
    first_total_scores_simple_list = []
    first_total_scores_complex_list = []
    confusion_matrix_list = []
    error_score_list_simple = [] 
    error_score_list_complex = []
    best_score = 0
    best_fold = 0
    for fold in range(8):
        print("----", fold, "-th run----")

        test_loader = get_test_loader(config, config.questions, config.length, fold, ErrorID_LEN)
        # load the model
        if config.assignment == 487:
            node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                          + str(config.assignment) + "_" + str(
                config.data_category) + "/np_counts_"
                                                          + "_" + str(fold) + ".npy"))
        else:
            node_count, path_count = np.load(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"
                                                          + str(config.assignment) + "_" + str(
                config.data_category) + "/np_counts.npy"))

        model = c2vRNNModel(config, config.questions * 2,
                            config.hidden,
                            config.layers,
                            config.ErrorID_LEN,
                            node_count, path_count, device)

        path = os.path.join(save_model, 'model_'
                                + str(config.data_category)
                  #              + '_' + str(config.model_type)
                                + '_' + str(config.loss_type)
                                + '_' + str(fold)
                                + '_' + str(config.task_c)
                                + 'S' + str(config.single_threshold)
                                + 'C_' + str(config.use_code)
                                + 'E_' + str(config.use_errorIDs)
                                + 'R_' + str(config.use_reference)
                                + 'P_' + str(config.use_problem)
                                + '_' + str(config.ErrorID_LEN)
                                + '_' + str(config.Prediction) + '.pth')
        print("path", path)
        print(model)
        model.load_state_dict(torch.load(path))

        # Set the model in evaluation mode
        model.eval()

        # perform inference loop
        loss_func = BaselinelossFunc(config.questions, config.length, device, config.Prediction,
                                     positions_errors, config)

        # Inference time
        scores, scores_simple, scores_complex, first_scores, first_scores_simple, first_scores_complex, overall_total_scores_simple, overall_total_scores_complex, overall_total_scores, first_total_scores, first_total_scores_simple, first_total_scores_complex, confusion_matrix, error_score_simple, error_score_complex = test_epoch(
            model, test_loader, loss_func, device, config, top_5_per_problem, error_probability_per_problem,
            error_per_attempts, error_indices)

        print("best_score", best_score)
        # Save the model with the best performance:
        if best_score < first_total_scores[1]:
            best_score = first_total_scores[1]
            best_fold = fold
            torch.save(model.state_dict(), os.path.join(save_model, 'model_' + str(config.data_category)
                                                        + '_' + str(config.loss_type)
                                                        + '_' + str(config.Prediction) + '.pth'))
        
        print("best_score", best_score, "best fold", best_fold)
        first_total_scores_list.append(first_total_scores)
        first_total_scores_simple_list.append(first_total_scores_simple)
        first_total_scores_complex_list.append(first_total_scores_complex)
        scores_list.append(scores)
        scores_simple_list.append(scores_simple)
        scores_complex_list.append(scores_complex)
        first_scores_list.append(first_scores)
        first_scores_simple_list.append(first_scores_simple)
        first_scores_complex_list.append(first_scores_complex)
        overall_total_scores_list.append(overall_total_scores)
        overall_total_scores_simple_list.append(overall_total_scores_simple)
        overall_total_scores_complex_list.append(overall_total_scores_complex)
        confusion_matrix_list.append(confusion_matrix)
        error_score_list_simple.append(error_score_simple)
        error_score_list_complex.append(error_score_complex)

    logging_evaluation_metrics(first_total_scores_list, first_total_scores_simple_list, first_total_scores_complex_list,
                               scores_list, scores_simple_list, scores_complex_list, first_scores_list,
                               first_scores_simple_list, first_scores_complex_list,
                               overall_total_scores_list, overall_total_scores_simple_list,
                               overall_total_scores_complex_list,
                               confusion_matrix_list, error_score_list_simple, error_score_list_complex, config, ErrorID_LEN, save_result)


class BaselinelossFunc(nn.Module):
    def __init__(self, num_of_questions, max_step, device, prediction_type, positions_errors, config):
        super(BaselinelossFunc, self).__init__()
        self.crossEntropy = nn.BCELoss()
        self.num_of_questions = num_of_questions
        self.max_step = max_step
        self.device = device
        self.prediction = prediction_type
        self.config = config
        self.positions_errors = positions_errors

    def forward(self, pred, batch, error_probability_per_problem, error_per_attempts , top_5_per_problem, error_indices):
        prediction_simple = torch.tensor([])
        prediction_complex = torch.tensor([])
        ground_truth = torch.tensor([])
        prediction = torch.tensor([])
        pred = pred.to('cpu')

        if self.config.baseline_per_problem and self.config.top_frequency:
            error_per_problems = top_5_per_problem['top_2_frequency']
        elif self.config.baseline_per_problem and not self.config.top_frequency:
            error_per_problems = top_5_per_problem['top_2_pair']

        for student in range(pred.shape[0]):
            selected_complex, selected_simple, selected_gt, selected_p = self.get_attempted_question_ErrorID(pred,
                                                                                                             batch,
                                                                                                             student,
                                                                                                             error_probability_per_problem,
                                                                                                             error_per_attempts,
                                                                                                             error_per_problems,
                                                                                                             error_indices)

            prediction = torch.cat([prediction, selected_p])
            prediction_simple = torch.cat([prediction_simple, selected_simple])
            prediction_complex = torch.cat([prediction_complex, selected_complex])
            ground_truth = torch.cat([ground_truth, selected_gt])

        return prediction_simple, prediction_complex, prediction, ground_truth

    def get_attempted_question_ErrorID(self, pred, batch, student, error_probability_per_problem, error_per_attempts, error_per_problems,  error_indices):
        starting_point = self.config.questions * 2 + self.config.MAX_CODE_LEN * 3 + self.config.MAX_QUESTION_LEN_partI \
                         + self.config.MAX_QUESTION_LEN_partII + self.config.Reference_LEN
        delta = (batch[student][1:, 0:self.config.questions] + batch[student][1:, self.config.questions: self.config.questions * 2])
        delta = delta.detach().cpu()

        gt = batch[student][1:, starting_point:]
        rows_with_ones = torch.any(gt == 1, dim=1)

        # Select the rows of a that contain at least a 1
        a = gt[rows_with_ones]
        delta = delta[rows_with_ones]

        # Select the corresponding rows of p
        p = pred[student][rows_with_ones]

        # prediction for a simple baseline
        y_true = np.random.choice([1, 0], size=len(a), p=[0.41, 0.59])  # Probability for 0 is 0.41

        selected_complex = torch.tensor([])
        selected_simple = torch.tensor([])

        attempts_per_question = [0] * self.config.questions  # Initialize attempts per question
        for i in range(len(p)):

            for j in range(self.config.questions):
                simple_error = [error_indices.get(int(id), None) for id in error_per_problems[j]]  # use the predifined key values for error Ids

                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    # get the complex baseline prediction
                    error_probability = error_probability_per_problem.iloc[j, attempts_per_question[j]]
                    error = error_per_attempts.iloc[j, attempts_per_question[j]]
                    preds_cb = np.random.choice([1, 0], size=1, p=[1-error_probability, error_probability])  # Probability for 0 is 1-error_probability
                    preds_complex = predict_top_frequency(self.config.ErrorID_LEN, preds_cb, error)
                    selected_complex = torch.cat([selected_complex, preds_complex], dim=0)

                    # get the simple baseline prediction
                    preds_simple = predict_top_frequency(self.config.ErrorID_LEN, [y_true[i]], simple_error)
                    selected_simple = torch.cat([selected_simple, preds_simple], dim=0)

                    attempts_per_question[j] += 1  # Increment attempt count for this question

        return selected_complex, selected_simple, a, p


def predict_top_frequency(ErrorID_LEN, y_true, positions_errors):

    for true_label in y_true:
        if true_label == 1:     # has passed i.e attempts with no errors
            positions = [0]
            prediction = [1 if i in positions else 0 for i in range(ErrorID_LEN)]

        else:
            positions = positions_errors
            prediction = [1 if str(i) in map(str, positions) else 0 for i in range(ErrorID_LEN)]

        # baseline_predictions = np.array(prediction, dtype=np.float32)
        baseline_predictions = torch.tensor(prediction, dtype=torch.float32)

    baseline_predictions = torch.unsqueeze(baseline_predictions, dim=0)

    return baseline_predictions


def test_epoch(model, test_loader, loss_func, device, config, top_5_per_problem, error_probability_per_problem, error_per_attempts, error_indices):
    model.to(device)
    ground_truth = torch.tensor([])
    simple_prediction = torch.tensor([])
    complex_prediction = torch.tensor([])
    full_data = torch.tensor([])
    prediction = torch.tensor([])
    preds = torch.tensor([])
    batch_n = 0
    for batch in tqdm.tqdm(test_loader, desc='Testing:     ', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        pred = model(batch_new)

        simple_p, complex_p, p, a = loss_func(pred, batch, error_probability_per_problem, error_per_attempts,top_5_per_problem, error_indices)

        prediction = torch.cat([prediction, p])
        simple_prediction = torch.cat([simple_prediction, simple_p])
        complex_prediction = torch.cat([complex_prediction, complex_p])
        ground_truth = torch.cat([ground_truth, a])
        full_data = torch.cat([full_data, batch])  # includes all 50
        preds = torch.cat([preds, pred.cpu()])
        batch_n += 1

    return performance_granular(full_data, preds, simple_prediction, complex_prediction, prediction, ground_truth, error_probability_per_problem, error_per_attempts, config, top_5_per_problem, error_indices)



def performance_granular(batch, preds, simple_prediction, complex_prediction, prediction,ground_truth, error_probability_per_problem, error_per_attempts, config, top_5_per_problem, error_indices):
    scores = {}
    scores_simple = {}
    scores_complex = {}
    first_scores = {}
    first_scores_simple = {}
    first_scores_complex = {}
    first_total_gts = []
    first_total_simple = []
    first_total_complex = []
    first_total_preds = []

    score_names = ['Hamming_Loss', 'F1_Score_Weighted', 'Precision_Weighted', 'Recall_Weighted', 'Accuracy']

    preds, gts, first_preds, first_gts, preds_simple, first_preds_simple , preds_complex, first_preds_complex = get_attempted_questions(preds, batch, config, error_probability_per_problem, error_per_attempts, top_5_per_problem, error_indices)

    for j in range(config.questions):
        print("problem", j, len(preds[j]))

        metrics_values = evaluate_multilabel_classification(config, gts[j], np.where(np.array(preds[j]) > 0.5, 1, 0))
        metrics_values_simple = evaluate_multilabel_classification(config, gts[j], [tensor[0].numpy() for tensor in preds_simple[j]] )
        metrics_values_complex = evaluate_multilabel_classification(config, gts[j], [tensor[0].numpy() for tensor in preds_complex[j]])

        first_metrics_values = evaluate_multilabel_classification(config, first_gts[j], np.where(np.array(first_preds[j]) > 0.5, 1, 0))
        first_metrics_values_simple = evaluate_multilabel_classification(config, first_gts[j], [tensor[0].numpy() for tensor in first_preds_simple[j]])
        first_metrics_values_complex = evaluate_multilabel_classification(config, first_gts[j], [tensor[0].numpy() for tensor in first_preds_complex[j]])

        scores[j] = extract_scores(metrics_values, score_names)
        first_scores[j] = extract_scores(first_metrics_values, score_names)
        scores_simple[j] = extract_scores(metrics_values_simple, score_names)
        first_scores_simple[j] = extract_scores(first_metrics_values_simple, score_names)
        scores_complex[j] = extract_scores(metrics_values_complex, score_names)
        first_scores_complex[j] = extract_scores(first_metrics_values_complex, score_names)

        print_metrics('problem ' + str(j), metrics_values)
        print_metrics('first problem ' + str(j), first_metrics_values)
        print_metrics('simple problem ' + str(j), metrics_values_simple)
        print_metrics('first simple problem ' + str(j), first_metrics_values_simple)
        print_metrics('complex problem ' + str(j), metrics_values_complex)
        print_metrics('first complex problem ' + str(j), first_metrics_values_complex)

        # total_preds.extend(preds[j])
        first_total_gts.extend(first_gts[j])
        first_total_preds.extend(np.where(np.array(first_preds[j]) > 0.5, 1, 0))
        first_total_simple.extend([tensor[0].numpy() for tensor in first_preds_simple[j]])
        first_total_complex.extend([tensor[0].numpy() for tensor in first_preds_complex[j]])

    print(" ")
    print("**************************** overall **************************************")
    prediction, all_zero_count, swap_count = check_predictions(prediction.detach().numpy(),ground_truth,config)
    print("total prediction in the test case,  ", prediction.shape[0])
    print("the values of prediction with all zeros,  ", all_zero_count)
    print("the values of prediction with pass and error altogether,  ", swap_count)

    overall_metrics_values_simple = evaluate_multilabel_classification(config, ground_truth, simple_prediction)
    overall_metrics_values = evaluate_multilabel_classification(config, ground_truth, np.where(np.array(prediction) > 0.5, 1, 0))
    overall_metrics_values_complex = evaluate_multilabel_classification(config, ground_truth, complex_prediction)
    overall_first_metrics_values = evaluate_multilabel_classification(config, first_total_gts, first_total_preds)
    overall_first_metrics_values_simple = evaluate_multilabel_classification(config, first_total_gts, first_total_simple)
    overall_first_metrics_values_complex = evaluate_multilabel_classification(config, first_total_gts, first_total_complex)
    
    # calculating the metrics per errorIds
    
    precision_per_class, recall_per_class, f1_per_class = evaluation.evaluate_per_error(ground_truth, simple_prediction)
    error_score_simple = [precision_per_class, recall_per_class, f1_per_class]
    
    precision_per_class, recall_per_class, f1_per_class = evaluation.evaluate_per_error(ground_truth, complex_prediction)
    error_score_complex = [precision_per_class, recall_per_class, f1_per_class]
     
   # print("comfusion matrix for simple",overall_metrics_values_simple['confusion_matrix'])
   # print("confusion matrix for complex",overall_metrics_values_complex['confusion_matrix'])
    overall_total_scores = extract_scores(overall_metrics_values, score_names)
    overall_total_scores_simple = extract_scores(overall_metrics_values_simple, score_names)
    overall_total_scores_complex = extract_scores(overall_metrics_values_complex, score_names)
    first_total_scores = extract_scores(overall_first_metrics_values, score_names)
    first_total_scores_simple = extract_scores(overall_first_metrics_values_simple, score_names)
    first_total_scores_complex = extract_scores(overall_first_metrics_values_complex, score_names)

    print_metrics('first kt', overall_first_metrics_values)
    print_metrics('overall kt', overall_metrics_values)
    print_metrics('overall simple  ', overall_metrics_values_simple)
    print_metrics('first simple  ', overall_first_metrics_values_simple)
    print_metrics('overall complex  ', overall_metrics_values_complex)
    print_metrics('first complex  ', overall_first_metrics_values_complex)

    return scores, scores_simple, scores_complex, first_scores, first_scores_simple, first_scores_complex, overall_total_scores_simple, overall_total_scores_complex,overall_total_scores, first_total_scores, first_total_scores_simple, first_total_scores_complex, overall_metrics_values_complex[
        'confusion_matrix'], error_score_simple, error_score_complex

# Extract the first two values and process them
def process_top_frequent_errors(error_list):
    values = error_list.split(", ")
    values = [int(value.strip("'[]")) for value in values]
    if 0 in values:
        values.remove(0)
        return values[:2]
    else:
        return values[:2]


# Extract the first pair and convert it to a list of integers
def extract_and_convert_top_frequent_pairs(pair_str):
    pair_list = ast.literal_eval(pair_str)[0]
    pair_list = [int(value) for value in pair_list]
    return pair_list


# Function to process update for error prediction per problem
def update_error_prediction_per_problem(arr,error_per_problem):
    if arr[0] != 1.:
        new_arr = np.zeros_like(arr)
        new_arr[error_per_problem] = 1.
        return new_arr
    return arr


def get_attempted_questions(pred, batch, config, error_probability_per_problem, error_per_attempts, top_5_per_problem, error_indices ):
    preds_simple = {k: [] for k in range(config.questions)}
    preds_complex = {k: [] for k in range(config.questions)}
    first_preds_simple = {k: [] for k in range(config.questions)}
    first_preds_complex = {k: [] for k in range(config.questions)}
    preds = {k: [] for k in range(config.questions)}
    gts = {k: [] for k in range(config.questions)}
    first_preds = {k: [] for k in range(config.questions)}
    first_gts = {k: [] for k in range(config.questions)}
    error_per_problem = {}

    if config.baseline_per_problem and config.top_frequency:
        error_per_problems = top_5_per_problem['top_2_frequency']
    elif config.baseline_per_problem and not config.top_frequency:
        error_per_problems = top_5_per_problem['top_2_pair']

    student_start_attempt = 0
    student_end_attempt = 0
    for s in range(batch.shape[0]):
        delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2])

        # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted the question
        gt = batch[s][1:, config.questions * 2 + config.MAX_CODE_LEN * 3 + config.MAX_QUESTION_LEN_partII
                          + config.MAX_QUESTION_LEN_partI + config.Reference_LEN:]
        rows_with_ones = torch.any(gt == 1, dim=1)

        # Select the rows of a that contain at least a 1
        selected_gt = gt[rows_with_ones].detach().cpu().numpy()
        selected_p = pred[s][rows_with_ones].detach().cpu().numpy()

        delta = delta.detach().cpu().numpy()[rows_with_ones]

        simple_predications = np.random.choice([1, 0], size=len(selected_gt), p=[0.41, 0.59])  # Probability for 0 is 0.41

        attempts_per_question = [0] * config.questions  # Initialize attempts per question
        for i in range(len(selected_gt)):
            for j in range(config.questions):
                simple_error = [error_indices.get(int(id), None) for id in error_per_problems[j]]  # use the predifined key values for error Ids

                if delta[i, j] == 1:  # student attempted this question and add their prediction and ground thruth
                    # try to use the same prediction given before
                    preds[j].append(selected_p[i])
                    gts[j].append(selected_gt[i])

                    # get the simple baseline prediction
                    pred_simple = predict_top_frequency(config.ErrorID_LEN, [simple_predications[i]], simple_error)
                    preds_simple[j].append(pred_simple)

                    # get the complex baseline prediction
                    error_probability = error_probability_per_problem.iloc[j, attempts_per_question[j]]
                    complex_error = error_per_attempts.iloc[j, attempts_per_question[j]]
                    preds_cb = np.random.choice([1, 0], size=1, p=[1 - error_probability,error_probability])  # Probability for 0 is 1-error_probability
                    preds_complex[j].append(predict_top_frequency(config.ErrorID_LEN, preds_cb, complex_error))

                    if i == 0 or delta[i - 1, j] != 1:  # for that attempt check if the previous is not 1, i.e its a first attempt
                        first_preds[j].append(selected_p[i])
                        first_preds_complex[j].append(predict_top_frequency(config.ErrorID_LEN, preds_cb, complex_error))
                        first_preds_simple[j].append(pred_simple)
                        first_gts[j].append(selected_gt[i])
                    break

    return preds, gts, first_preds, first_gts, preds_simple, first_preds_simple , preds_complex, first_preds_complex


def evaluate_multilabel_classification(config, y_true, y_pred):
    # y_pred_thresholded = (np.array(y_pred) >= 0.5).astype(int)
    y_pred_thresholded = y_pred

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
    micro_precision = precision_score(y_true, y_pred_thresholded, average='micro', zero_division=0)
    micro_recall = recall_score(y_true, y_pred_thresholded, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true, y_pred_thresholded, average='micro', zero_division=0)

    # Calculate weigthed-averaged precision, recall, and F1 score
    weighted_precision = precision_score(y_true, y_pred_thresholded, average='weighted',
                                         zero_division=0)  # , zero_division=1
    weighted_recall = recall_score(y_true, y_pred_thresholded, average='weighted', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred_thresholded, average='weighted', zero_division=0)

    # Calculate macro-averaged precision, recall, and F1 score
    macro_precision = precision_score(y_true, y_pred_thresholded, average='macro', zero_division=0)
    macro_recall = recall_score(y_true, y_pred_thresholded, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true, y_pred_thresholded, average='macro', zero_division=0)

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


def logging_evaluation_metrics(first_total_scores_list, first_total_scores_simple_list, first_total_scores_complex_list,
                               scores_list, scores_simple_list, scores_complex_list, first_scores_list, first_scores_simple_list, first_scores_complex_list,
                               overall_total_scores_list,overall_total_scores_simple_list, overall_total_scores_complex_list,
                               confusion_matrix_list,error_score_list_simple,error_score_list_complex, config, ErrorID_LEN, save_result):
    

    print("***************************************** done ******************************************")
    print("Average scores of the first attempts:   ", np.mean(first_total_scores_list, axis=0))
    print("Average scores of the first simple attempts:   ", np.mean(first_total_scores_simple_list, axis=0))
    print("Average scores of the first complex attempts:   ", np.mean(first_total_scores_complex_list, axis=0))
    print("Average scores of all overall attempts: ", np.mean(overall_total_scores_list, axis=0))
    print("Average scores of all overall simple attempts: ", np.mean(overall_total_scores_simple_list, axis=0))
    print("Average scores of all overall complex attempts: ", np.mean(overall_total_scores_complex_list, axis=0))

    wandb.log(
        {"First_F1_score": np.mean(first_total_scores_list, axis=0)[1],
         "First_simple_F1": np.mean(first_total_scores_simple_list, axis=0)[1],
         "First_complex_F1": np.mean(first_total_scores_complex_list, axis=0)[1],
         "Overall_F1-score": np.mean(overall_total_scores_list, axis=0)[1],
         "Overall_simple_F1": np.mean(overall_total_scores_simple_list, axis=0)[1],
         "Overall_complex_F1": np.mean(overall_total_scores_complex_list, axis=0)[1]})

    # calculating overall performance for all folds
    metrics = ['hamming', 'f1', 'precision', 'recall', 'accuracy']
    columns = ["category", "hm", "f1", "recall", "precision", "acc"]

    table_data = []
    data = np.mean(first_total_scores_simple_list, axis=0)
    table_data.append(["first_simple", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(first_total_scores_complex_list, axis=0)
    table_data.append(["first_complex", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(overall_total_scores_simple_list, axis=0)
    table_data.append(["overall_simple", data[0], data[1], data[2], data[3], data[4]])

    data = np.mean(overall_total_scores_complex_list, axis=0)
    table_data.append(["overall_complex", data[0], data[1], data[2], data[3], data[4]])

    table = wandb.Table(data=table_data, columns=columns)
    wandb.log({"Overall performance": table})

    # calculating overall performance  per problem for all folds
    calculate_average_metrics(first_scores_list, columns, metrics, "Avg First KT-10 per problem")
    calculate_average_metrics(first_scores_simple_list, columns, metrics, "Avg First Simple per problem")
    calculate_average_metrics(first_scores_complex_list, columns, metrics, "Avg First Complex per problem")
    calculate_average_metrics(scores_list, columns, metrics, "Avg Overall KT-10 per problem")
    calculate_average_metrics(scores_simple_list, columns, metrics, "Avg Overall Simple per problem")
    calculate_average_metrics(scores_complex_list, columns, metrics, "Avg Overall Complex per problem")

    # plotting the confusion matrix

    # get the best confusion matrix i.e. the matrix with higher f1score_weighted
    performance_array = np.array(overall_total_scores_complex_list)
    max_index = np.argmax(performance_array[:, 1])
    confusion_matrices = confusion_matrix_list[max_index]
    # Define the labels for the first 10 errorIDs subset

    # Define the labels for the first 10 errorIDs
    range_value = 10

    # logging the error per id performance
    evaluation.log_scores_errorIDs(error_score_list_simple, "Average metrics per simple errorIDs")
    evaluation.log_scores_errorIDs(error_score_list_complex, "Average metrics per complex errorIDs") 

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

