import tqdm
import torch
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import torch.nn as nn
import wandb
from evaluation import performance_granular, evaluate_multilabel_classification
from util_loss import ResampleLoss
import evaluation as evaluation
from evaluation_general import process_student_cold_start, process_problem_cold_start
# from cbloss.loss import ClassBalancedLoss, FocalLoss


class lossFunc(nn.Module):
    def __init__(self, num_of_questions, max_step, device, prediction_type, loss_type, train_with_validation, config):
        super(lossFunc, self).__init__()
        self.crossEntropy = nn.BCELoss()
        self.num_of_questions = num_of_questions
        self.max_step = max_step
        self.device = device
        self.prediction = prediction_type
        self.loss_type = loss_type
        self.config = config
        self.threshold = evaluation.get_threshold(config)
        self.train_with_validation = train_with_validation
        self.student = 0

    def forward(self, pred, samples_per_class, num_samples, batch, dataset, class_label):
        loss = 0
        starting_point = self.config.questions * 2 + self.config.MAX_QUESTION_LEN_partI + self.config.MAX_QUESTION_LEN_partII #+ self.config.Reference_LEN #+ self.config.MAX_CODE_LEN*3 + 2*self.numofques
        correctness = batch[:, :, :self.config.questions * 2]
        full_batch = batch
        if self.prediction == "Performance" or self.config.oneVsAll:
            prediction = np.array([])
            ground_truth = np.array([])
            if self.config.oneVsAll:
                batch = batch[:, :, starting_point:]
            else:
                batch = correctness
        else:   #self.prediction == "ErrorIDs"
            prediction = np.array([]).reshape(0, pred.shape[2])
            ground_truth = np.array([]).reshape(0, pred.shape[2])
            batch = batch[:, :, starting_point:]

        pred = pred.to('cpu')
        preds = []
        gts = []
        delta_list = []
        train_num = num_samples

        if self.config.train_errors_only:
            if self.config.oneVsAll:
                class_freq = [samples_per_class[class_label]]
            else:
                class_freq = samples_per_class[1:]
        else:
            class_freq = samples_per_class
        count_max = 0

        for student in range(pred.shape[0]):

            # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attempted a question
            if self.prediction == "ErrorIDs":
                selected_p, selected_gt, delta = self.get_attempted_question_ErrorID(pred, batch, full_batch, student, class_label)
                length = selected_gt.shape[0]

                has_negative = (selected_p.detach().numpy() < 0).any()

                if length > 0:
                    if self.config.number_errors == 1:
                        # print(selected_p1)
                        max_indices = torch.argmax(selected_p, axis=1)
                        temp = torch.zeros_like(selected_p)
                        for i in range(len(selected_p)):
                            temp[i, max_indices[i]] = selected_p[i, max_indices[i]]
                        selected_p = temp

                    if dataset != "Train":
                        selected_p1 = selected_p.detach().numpy()
                        selected_gt1 = selected_gt.detach().numpy()
                        p, threshold = evaluation.threshold_nested_lists(selected_p1, self.threshold, self.config)

                        preds.append(p)
                        gts.append(selected_gt.detach().numpy())
                        delta_list.append(delta.detach().numpy())
                        # print("the prediction is",selected_p1)
                        if self.config.oneVsAll:
                            prediction = np.concatenate((prediction, p), axis=0)
                            ground_truth = np.concatenate((ground_truth, selected_gt1), axis=0)
                        else:
                            prediction = np.vstack((prediction, p))
                            ground_truth = np.vstack((ground_truth, selected_gt1))
                        if dataset == "Test":
                            self.student = self.student + 1
                            c_max = evaluation.student_evaluation(p, selected_gt1, self.config)
                            # print("the incorrect max ", c_max)
                            if self.student == 5005:
                                count_max = c_max
                                print("batch size", self.student)
                                print("the student with in correct pass count and threshold",count_max, threshold)
                                if self.config.oneVsAll:
                                    print("probabilities  ", [float(f"{val:.3f}") for val in selected_p])
                                else:
                                    print("probabilities  ", [[float(f"{val:.3f}") for val in row] for row in selected_p])
                               # print("correct vector ", correctness[student])
                                print("prediction     ", p)
                                print("ground thruth  ", selected_gt1)

                        if has_negative:
                            print("model prediction", pred[student])
                            print("selected_p d", selected_p.detach())
                            print("selected_p d + n", selected_p1)
                            print("selected_p plain", selected_p)
                            print("preds", preds)
            else:
                selected_p, selected_gt = self.get_attempted_question_performance(pred, batch, student)
                length = selected_gt.shape[0]
                if length > 0:
                    if dataset != "Train":
                        selected_p1 = selected_p.detach().numpy()
                        selected_gt1 = selected_gt.detach().numpy()
                        p, threshold = evaluation.threshold_nested_lists(selected_p1, self.threshold, self.config)
                        prediction = np.concatenate((prediction, p), axis=0)
                        ground_truth = np.concatenate((ground_truth, selected_gt1), axis=0)
                        if dataset == "Test":
                            self.student = self.student + 1
                            if self.student == 22:
                                print("batch size", self.student)
                                print("the student with in correct pass count and threshold", count_max,
                                      threshold)
                                print("probabilities  ", [float(f"{val:.3f}") for val in selected_p])
                               #print("correct vector ", correctness[student])
                                print("prediction     ", p)
                                print("ground thruth  ", selected_gt1)

            if length > 0:
                if self.loss_type == "BCE-1":
                    loss += self.crossEntropy(selected_p, selected_gt)

                elif self.loss_type == 'BCE-2':

                    loss_func = ResampleLoss(reweight_func=None, loss_weight=1.0,
                                             focal=dict(focal=False, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'FL':

                    loss_func = ResampleLoss(reweight_func=None, loss_weight=1.0,
                                             focal=dict(focal=True, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(),
                                             class_freq=class_freq, train_num=train_num)

                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'CBloss':  # CB
                    loss_func = ResampleLoss(reweight_func='CB', loss_weight=10.0,
                                             focal=dict(focal=True, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(),
                                             CB_loss=dict(CB_beta=0.9, CB_mode='by_class'),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'CBloss-noFocal':  # CB
                    loss_func = ResampleLoss(reweight_func='CB', loss_weight=10.0,
                                             focal=dict(focal=False, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(),
                                             CB_loss=dict(CB_beta=0.9, CB_mode='by_class'),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'CBloss-ntr':  # CB-NTR
                    loss_func = ResampleLoss(reweight_func='CB', loss_weight=10.0,
                                             focal=dict(focal=True, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(init_bias=0.05, neg_scale=1.0),
                                             CB_loss=dict(CB_beta=0.9, CB_mode='by_class'),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'R-BCE-Focal':  # R-FL
                    loss_func = ResampleLoss(reweight_func='rebalance', loss_weight=1.0,
                                             focal=dict(focal=True, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(),
                                             map_param=dict(alpha=self.config.mp_alpha[0], beta=self.config.mp_beta[0],
                                                            gamma=self.config.mp_gamma[0]),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'NTR-Focal':  # NTR-FL
                    loss_func = ResampleLoss(reweight_func=None, loss_weight=1.0,
                                             focal=dict(focal=True, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(init_bias=0.05, neg_scale=2.0),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'DBloss-noFocal':  # DB-0FL
                    loss_func = ResampleLoss(reweight_func='rebalance', loss_weight=0.5,
                                             focal=dict(focal=False, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(init_bias=0.05, neg_scale=2.0),
                                             map_param=dict(alpha=self.config.mp_alpha[0], beta=self.config.mp_beta[0],
                                                            gamma=self.config.mp_gamma[0]),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

                elif self.loss_type == 'DBloss':  # DB
                    loss_func = ResampleLoss(reweight_func='rebalance', loss_weight=1.0,
                                             focal=dict(focal=True, alpha=self.config.fl_alpha[0],
                                                        gamma=self.config.fl_gamma[0]),
                                             logit_reg=dict(init_bias=0.05, neg_scale=1.0),  # neg_scale=2.0
                                             map_param=dict(alpha=self.config.mp_alpha[0], beta=self.config.mp_beta[0],
                                                            gamma=self.config.mp_gamma[0]),
                                             class_freq=class_freq, train_num=train_num)
#                    print(self.config.mp_gamma[0],self.config.mp_gamma)
                    loss += loss_func(selected_p, selected_gt)

        return loss, prediction, ground_truth, preds, gts, delta_list

    def get_attempted_question_ErrorID(self, pred, batch, full_batch, student,class_label):
        gt = batch[student][1:, ]
        x = full_batch[student][1:, 0:self.config.questions] 
        y = full_batch[student][1:, self.config.questions:self.config.questions * 2]
        delta = (x + y)  # shape: [length-1, questions]
        if self.config.train_errors_only and self.config.task_c:
            # Exclude index 0, select indices 1 to 9
            rows_with_ones = torch.any(gt == 1, dim=1)
            a = gt[rows_with_ones]
            a = a[:, 1:]
            p = pred[student][rows_with_ones]

        elif self.config.train_errors_only and not self.config.task_c:
            # Exclude index 0, select indices 1 to 9
            rows_with_ones = torch.any(gt[:, 1:10] == 1, dim=1)
            a = gt[rows_with_ones]
            a = a[:, 1:]
            p = pred[student][rows_with_ones]
        else:
            rows_with_ones = torch.any(gt == 1, dim=1)
            a = gt[rows_with_ones]
            p = pred[student][rows_with_ones]
            delta = delta[rows_with_ones]

        if len(a) != (self.config.length - 1):
            p = p[1:]
            a = a[1:]
            delta = delta[1:]

        if self.config.oneVsAll:
            p = p[:, class_label]
            a = a[:, class_label]

        return p, a, delta

    def get_attempted_question_performance(self, pred, batch, student): 
        delta = batch[student][:, 0:self.num_of_questions] + batch[student][:,self.num_of_questions:self.num_of_questions * 2]  # shape: [length, questions]
        x = pred[student][:self.max_step - 1]
        y = delta[1:].t()
        temp = x.mm(y)
        index = torch.tensor([[i for i in range(self.max_step - 1)]],
                             dtype=torch.long)
        p = temp.gather(0, index)[0]  # which prediction, the next q+1 or all of the questions?
        a = (((batch[student][:, 0:self.num_of_questions] - batch[student][:, self.num_of_questions:self.num_of_questions * 2]).sum(1) + 1) //2)[1:]

        for i in range(len(p)):
            if p[i] > 0:
                p = p[i:]
                a = a[i:]
                break

        if len(a) != (self.config.length - 1):
            p = p[1:]
            a = a[1:]

        return p, a


def train_epoch(model, train_loader, val_loader, samples_per_class,sample_num, optimizer, loss_func, config, device, epoch, metrics):
    model.to(device)
    # Training
    model.train()
    train_loss = 0.0
    class_label = metrics[0]
    combined = metrics[1]

    for batch in tqdm.tqdm(train_loader, desc='Training:', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)  # pass except the last one.
        pred = model(batch_new)  # trains the model and gets the results [batch,49,85 (size of errorIDs)]

        loss, _, _, _, _, _ = loss_func(pred, samples_per_class[0], sample_num[0], batch, "Train", class_label)

        if loss > 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # Validation
    if not config.train_with_val:
        model.eval()
        if config.train_errors_only:
            output = config.ErrorID_LEN - 1
        else:
            output = config.ErrorID_LEN

        if config.Prediction == "Performance" or config.oneVsAll:
            prediction = np.array([])
            ground_truth = np.array([])
        else:  # self.prediction == "ErrorIDs"
            prediction = np.array([]).reshape(0, output)
            ground_truth = np.array([]).reshape(0, output)

        full_data = torch.tensor([])
        preds = torch.tensor([])
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm.tqdm(val_loader, desc='Validation:', mininterval=2):
                batch_new = batch[:, :-1, :].to(device)
                pred = model(batch_new)

                loss, p, a, _, _, _ = loss_func(pred, samples_per_class[1], sample_num[1], batch, "Val", class_label)
                if loss > 0:
                    val_loss += loss.item()

                if config.Prediction == "Performance" or config.oneVsAll:
                    prediction = np.concatenate((prediction, p), axis=0)
                    ground_truth = np.concatenate((ground_truth, a), axis=0)
                else:  # self.prediction == "ErrorIDs"
                    prediction = np.vstack((prediction, p))
                    ground_truth = np.vstack((ground_truth, a))

                full_data = torch.cat([full_data, batch])  # includes all 50
                preds = torch.cat([preds, pred.cpu()])

        print("************validation model prediction************")
        print("******************* calculating overall on validation metrics")

        if config.Prediction == "ErrorIDs":
            pred, gts, first_preds, first_gts = evaluation.get_attempted_questions(preds, full_data, config, class_label)
            if config.oneVsAll:
                print("the values of total prediction, all zeros, swap    ",[prediction.shape[0], 0, 0])
            else:
                prediction, all_zero_count, swap_count = evaluation.check_predictions(prediction, ground_truth, config)
                print("the values of total prediction, all zeros, swap    ",
                  [prediction.shape[0], all_zero_count, swap_count])
        else:
            pred, gts, first_preds, first_gts = evaluation.get_attempted_questions_performance(preds, full_data, config)

        # prediction, all_zero_count, swap_count = evaluation.check_predictions(prediction, ground_truth, config)
        # print("the values of total prediction, all zeros, swap    ", [prediction.shape[0],all_zero_count,swap_count])

        first_preds_list = []
        first_gts_list = []
        for i in range(config.questions):
            if config.oneVsAll or config.Prediction == "Performance" or (config.train_errors_only and not config.task_c):
                first_gts_list.append(first_gts[i])
                first_preds_list.append(first_preds[i])
            else:
                first_gts_list.append(first_gts[0][i])
                first_preds_list.append(first_preds[0][i])

        if config.Prediction == "Performance" or config.oneVsAll:
            val_overall = evaluation.evaluate_binary_classification(config, ground_truth, prediction,config.Prediction)
            val_first = evaluation.evaluate_binary_classification(config, first_gts_list[0], first_preds_list[0],config.Prediction)
            val_first_F1_score = val_first["F1_Score_Beta"]
            val_overall_F1_score = val_overall["F1_Score_Beta"]
        else:
            val_overall = evaluation.evaluate_multilabel_classification(config, ground_truth, prediction)
            val_first = evaluation.evaluate_multilabel_classification(config, first_gts_list[0], first_preds_list[0])
            val_first_F1_score = val_first["F1_Score_Beta_Weighted"]
            val_overall_F1_score = val_overall["F1_Score_Beta_Weighted"]

        combined_metric = val_first_F1_score + val_overall_F1_score
        avg_val_loss = val_loss / len(val_loader)

        print("the validation loss, first f1score, overall f1 score ",
              [avg_val_loss, val_first_F1_score, val_overall_F1_score])
        # Logging
        wandb.log({"train_loss": avg_train_loss,
                   "val_loss": avg_val_loss,
                   "val_first_F1_score": val_first_F1_score,
                   "val_overall_F1_score": val_overall_F1_score,
                   "combined_metric": combined/(class_label+1),
                   "class_label": class_label,
                   "epoch": epoch})
    else:
        wandb.log({"train_loss": avg_train_loss, "epoch": epoch})
        combined_metric = combined

    return model, optimizer, combined_metric


def test_epoch(model, test_loader, samples_per_class, sample_num,loss_func, device, config, save_result, class_label):
    model.to(device)
    if config.train_errors_only:
        output = config.ErrorID_LEN - 1
    else:
        output = config.ErrorID_LEN

    if config.cold_start == 'student':
        prediction= []
        ground_truth = []    
        delta_list = []
    else:
        if config.Prediction == "Performance" or config.oneVsAll:
            prediction = np.array([])
            ground_truth = np.array([])
        else:  # self.prediction == "ErrorIDs"
            prediction = np.array([]).reshape(0, output)
            ground_truth = np.array([]).reshape(0, output)
    
    full_data = torch.tensor([])
    preds = torch.tensor([])
    batch_n = 0
    for batch in tqdm.tqdm(test_loader, desc='Testing:', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        pred = model(batch_new)
        loss, p, a, out, gts, delta = loss_func(pred, samples_per_class[2], sample_num[2], batch, "Test", class_label)

        if config.cold_start == 'student':
            prediction.extend(out)
            ground_truth.extend(gts)
            # if config.cold_start == 'problem':
            #     delta_list.extend(delta)
        else:
            if config.Prediction == "Performance" or config.oneVsAll:
                prediction = np.concatenate((prediction, p), axis=0)
                ground_truth = np.concatenate((ground_truth, a), axis=0)
            else:   # self.prediction == "ErrorIDs"
                prediction = np.vstack((prediction, p))
                ground_truth = np.vstack((ground_truth, a))

            full_data = torch.cat([full_data, batch])  # includes all 50
            preds = torch.cat([preds, pred.cpu()])
        #evaluation.plot_heatmap(batch, pred.cpu(), fold, batch_n, config, task="taskA")
        batch_n += 1
        
#    print("student max",maximum_student_list[:][0])

    if config.cold_start == 'student':
        print("************cold start student model prediction************")
        print("******************* calculating overall on test metrics")
        process_student_cold_start(prediction, ground_truth, config)
    elif config.cold_start == 'problem':
        print("************cold start problem model prediction************")
        print("******************* calculating overall on test metrics")
        process_problem_cold_start(preds, full_data, save_result, config)    
    else:    
        return evaluation.performance_granular(full_data, preds, ground_truth, prediction, config, class_label)

