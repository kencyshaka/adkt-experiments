import tqdm
import torch
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pylab as plt
import torch.nn as nn
import wandb
import evaluation
from util_loss import ResampleLoss
from cbloss.loss import ClassBalancedLoss, FocalLoss

def plot_heatmap(batch, pred, fold, batch_n, config):
    # TODO: No hardcoding problem dict but what about other assignments?
    problem_dict = {"000000010": "1",
                    "000000001": "3",
                    "000010000": "5",
                    "010000000": "13",
                    "001000000": "232",
                    "000100000": "233",
                    "100000000": "234",
                    "000001000": "235",
                    "000000100": "236"
                    }
    problems = []
    for s in range(pred.shape[0]):

        delta = (batch[s][1:, 0:config.questions] + batch[s][1:,
                                                    config.questions:config.questions * 2]).detach().cpu().numpy()

        a = (((batch[s][:, 0:config.questions] - batch[s][:, config.questions:config.questions * 2]) + 1) // 2)[
            1:].detach().cpu().numpy()
        p = pred[s].detach().cpu().numpy()

        for i in range(len(delta)):
            if np.sum(delta, axis=1)[i] > 0:
                p = p[i:]
                a = a[i:]
                delta = delta[i:]
                break

        problems = [problem_dict["".join([str(int(i)) for i in sk])] for sk in delta]

        plt.figure(figsize=(15, 6), dpi=80)

        ax = sns.heatmap(p.T, annot=a.T, linewidth=0.5, vmin=0, vmax=1, cmap="Blues")

        plt.xticks(np.arange(len(problems)) + 0.5, problems, rotation=45)
        plt.yticks(np.arange(config.questions) + 0.5, ['234', '13', '232', '233', '5', '235', '236', '1', '3'],
                   rotation=45)
        plt.xlabel("Attempting Problem")
        plt.ylabel("Problem")

        plt.title("Heatmap for student " + str(s) + " fold " + str(fold))
        plt.tight_layout()
        plt.savefig("heatmaps/b" + str(batch_n) + "_s" + str(s) + "_f" + str(fold) + ".png")


class lossFunc(nn.Module):
    def __init__(self, num_of_questions, max_step, device, prediction_type, loss_type, train_with_validation, config):
        super(lossFunc, self).__init__()

        self.crossEntropy = nn.BCELoss()
        self.m = nn.Sigmoid()
        self.num_of_questions = num_of_questions
        self.max_step = max_step
        self.device = device
        self.prediction = prediction_type
        self.loss_type = loss_type
        self.config = config
        self.threshold = evaluation.get_threshold(config)
        self.train_with_validation = train_with_validation
        self.student = 0


    def forward(self, pred, samples_per_class, num_samples, batch, dataset):
        loss = 0
        starting_point = self.config.questions * 2 + self.config.MAX_CODE_LEN * 3 + self.config.MAX_QUESTION_LEN_partI + self.config.MAX_QUESTION_LEN_partII + self.config.Reference_LEN
        correctness = batch[:, :, :self.config.questions * 2]
        if self.prediction == "ErrorIDs":
            prediction = np.array([]).reshape(0, pred.shape[2])
            ground_truth = np.array([]).reshape(0, pred.shape[2])
            batch = batch[:, :, starting_point:]
        else:
            prediction = np.array([])
            ground_truth = np.array([])
            batch = correctness

        pred = pred.to('cpu')
        preds = []
        gts = []
        train_num = num_samples
        
        if self.config.train_errors_only:
            class_freq = samples_per_class[1:]
        else:
            class_freq = samples_per_class
        count_max = 0
        
        for student in range(pred.shape[0]):

            # Find rows in ground truth that contain at least a 1 in any of their column i.e. student attmpted a question

            if self.prediction == "ErrorIDs":
                selected_p, selected_gt = self.get_attempted_question_ErrorID(pred, batch, student)
                #print("I am here 2", selected_p.shape, selected_gt.shape)
                length = selected_gt.shape[0]
                has_negative = (selected_p.detach().numpy() < 0).any()
                selected_p2 = selected_p.detach().numpy()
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
                        prediction = np.vstack((prediction, p))
                        ground_truth = np.vstack((ground_truth, selected_gt1))
                        
                        if dataset == "Test":
                            self.student = self.student + 1 
                            if self.student == 5:
                                c_max = evaluation.student_evaluation(p, selected_gt1, self.config)
                                count_max = c_max
                                print("batch size", self.student)
                                print("the student with in correct pass count and threshold",count_max, threshold)
                                print("probabilities  ", [[float(f"{val:.3f}") for val in row] for row in selected_p2])
                                print("correct vector ", correctness[student])
                                print("prediction     ", p)
                                print("ground thruth  ", selected_gt1)
                    if has_negative:
                        print("model has negatives prediction",pred[student])
                        print("selected_p d", selected_p.detach())
                        print("selected_p d + n", selected_p1)
                        print("selected_p plain",selected_p)
                        

            else:
                selected_p, selected_gt = self.get_attempted_question_performance(pred, batch, student)
                length = selected_gt.shape[0]
                if length > 0:
                    if dataset != "Train":
                        p, threshold = evaluation.threshold_nested_lists(selected_p.detach().numpy(),self.threshold,self.config)
                        prediction = np.vstack((prediction, p))
                        ground_truth = np.vstack((ground_truth, selected_gt.detach().numpy()))
                        if dataset == "Test":
                            self.student = self.student + 1
                            if self.student == 5:
                                print("batch size", self.student)
                                print("the student with in correct pass count and threshold", count_max,
                                      threshold)
                                print("probabilities  ", [float(f"{val:.3f}") for val in selected_p2])
                                print("correct vector ", correctness[student])
                                print("prediction     ", p)
                                print("ground thruth  ", selected_gt.detach().numpy())

            if self.loss_type == "BCE-1" and length > 0:
                loss += self.crossEntropy(selected_p, selected_gt)

            elif self.loss_type == 'BCE-2' and length > 0:
                 loss_func = ResampleLoss(reweight_func=None, loss_weight=1.0,
                                         focal=dict(focal=False,
                                                    alpha=round(self.config.fl_alpha, 2),
                                                    gamma=int(self.config.fl_gamma)),
                                         logit_reg=dict(),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'FL' and length > 0:

                loss_func = ResampleLoss(reweight_func=None, loss_weight=1.0,
                                         focal=dict(focal=True,
                                                    alpha=round(self.config.fl_alpha, 2),
                                                    gamma=int(self.config.fl_gamma)),
                                         logit_reg=dict(),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'CBloss' and length > 0:  # CB
                loss_func = ResampleLoss(reweight_func='CB', loss_weight=10.0,
                                         focal=dict(focal=True,
                                                    alpha=round(self.config.fl_alpha, 2),
                                                    gamma=int(self.config.fl_gamma)),
                                         logit_reg=dict(),
                                         CB_loss=dict(CB_beta=round(self.config.cb_beta,2), CB_mode='by_class'),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)
            
            elif self.loss_type == 'CBloss-noFocal' and length > 0:  # CB
                    loss_func = ResampleLoss(reweight_func='CB', loss_weight=10.0,
                                             focal=dict(focal=False, alpha=round(self.config.fl_alpha,2),
                                                        gamma=round(self.config.fl_gamma,1)),
                                             logit_reg=dict(),
                                             CB_loss=dict(CB_beta=round(self.config.cb_beta,2), CB_mode='by_class'),
                                             class_freq=class_freq, train_num=train_num)
                    loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'R-BCE-Focal' and length > 0:  # R-FL
                loss_func = ResampleLoss(reweight_func='rebalance', loss_weight=1.0,
                                         focal=dict(focal=True, alpha=self.config.fl_alpha,
                                                    gamma=self.config.fl_gamma),
                                         logit_reg=dict(),
                                         map_param=dict(alpha=self.config.mp_alpha, beta=self.config.mp_beta,
                                                        gamma=self.config.mp_gamma),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'NTR-Focal' and length > 0:  # NTR-FL
                loss_func = ResampleLoss(reweight_func=None, loss_weight=1.0,
                                         focal=dict(focal=True, alpha=self.config.fl_alpha,
                                                    gamma=self.config.fl_gamma),
                                         logit_reg=dict(init_bias=0.05, neg_scale=2.0),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'DBloss-noFocal' and length > 0:  # DB-0FL
                loss_func = ResampleLoss(reweight_func='rebalance', loss_weight=0.5,
                                         focal=dict(focal=False, alpha=self.config.fl_alpha,
                                                    gamma=self.config.fl_gamma),
                                         logit_reg=dict(init_bias=0.05, neg_scale=2.0),
                                         map_param=dict(alpha=round(self.config.mp_alpha, 2),
                                                        beta=round(self.config.mp_beta, 2),
                                                        gamma=round(self.config.mp_gamma, 2)),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'CBloss-ntr' and length > 0:  # CB-NTR
        
                loss_func = ResampleLoss(reweight_func='CB', loss_weight=10.0,
                                         focal=dict(focal=True,
                                                    alpha=round(self.config.fl_alpha, 2),
                                                    gamma=int(self.config.fl_gamma)),
                                         logit_reg=dict(init_bias=0.05, neg_scale=2.0),
                                         CB_loss=dict(CB_beta=round(self.config.cb_beta,2), CB_mode='by_class'),
                                         class_freq=class_freq, train_num=train_num)
                loss += loss_func(selected_p, selected_gt)

            elif self.loss_type == 'DBloss' and length > 0:  # DB
                loss_func = ResampleLoss(reweight_func='rebalance', loss_weight=1.0,
                                         focal=dict(focal=True, alpha=round(self.config.fl_alpha, 2),
                                                    gamma=int(self.config.fl_gamma)),
                                         logit_reg=dict(init_bias=0.05, neg_scale=1.0),  # neg_scale=2.0
                                         map_param=dict(alpha=round(self.config.mp_alpha, 2),
                                                        beta=round(self.config.mp_beta, 2),
                                                        gamma=round(self.config.mp_gamma, 2)),
                                         class_freq=class_freq, train_num=train_num)

                # print(selected_p.shape,selected_gt.shape,len(class_freq))
                loss += loss_func(selected_p, selected_gt)           

#            prediction = torch.cat([prediction, selected_p])
#            ground_truth = torch.cat([ground_truth, selected_gt])

        return loss, prediction, ground_truth,preds, gts

    def get_attempted_question_ErrorID(self, pred, batch, student):
        gt = batch[student][1:, ]
        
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
            # Select the corresponding rows of p
            p = pred[student][rows_with_ones]
        
        if len(a) != (self.config.length - 1):
            p = p[1:]
            a = a[1:]

        return p, a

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

        for i in range(len(p)):
            if p[i] > 0:
                p = p[i:]
                a = a[i:]
                break

        if len(a) != (self.config.length - 1):
            p = p[1:]
            a = a[1:]

        return p, a


def train_epoch(model, train_loader, val_loader, samples_per_class,sample_num, optimizer, loss_func, config, device, epoch):
    model.to(device)

    # Training
    model.train()
    train_loss = 0.0

    for batch in tqdm.tqdm(train_loader, desc='Training:', mininterval=2):

        batch_new = batch[:, :-1, :].to(device)  # pass except the last one.
        pred = model(batch_new)  # trains the model and gets the results [batch,49,85 (size of errorIDs)]
        loss, _, _, _, _  = loss_func(pred, samples_per_class[0], sample_num[0], batch, "Train")
        if loss > 0.0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # Validation
    if not config.train_with_val:
        model.eval()

        if config.Prediction == "ErrorIDs":
            prediction = np.array([]).reshape(0, pred.shape[2])
            ground_truth = np.array([]).reshape(0, pred.shape[2])
        else:
            prediction = np.array([])
            ground_truth = np.array([])

        full_data = torch.tensor([])
        preds = torch.tensor([])
        val_loss = 0.0
        with torch.no_grad():
            for batch in tqdm.tqdm(val_loader, desc='Validation:', mininterval=2):
                batch_new = batch[:, :-1, :].to(device)
                pred = model(batch_new)

                loss, p, a, _, _ = loss_func(pred, samples_per_class[1], sample_num[1], batch, "Val")
                if loss > 0:
                    val_loss += loss.item()

                if config.Prediction == "ErrorIDs":
                    prediction = np.vstack((prediction, p))
                    ground_truth = np.vstack((ground_truth, a))
                else:
                    prediction = np.concatenate((prediction, p), axis=0)
                    ground_truth = np.concatenate((ground_truth, a), axis=0)

                full_data = torch.cat([full_data, batch])  # includes all 50
                preds = torch.cat([preds, pred.cpu()])

        print("************validation model prediction************")
        print("******************* calculating overall on validation metrics")

        if config.Prediction == "ErrorIDs":
            pred, gts, first_preds, first_gts = evaluation.get_attempted_questions(preds, full_data, config)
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
            first_gts_list.append(first_gts[i])
            first_preds_list.append(first_preds[i])

        val_overall = evaluation.evaluate_multilabel_classification(config, ground_truth, prediction)
        val_first = evaluation.evaluate_multilabel_classification(config, first_gts_list[0], first_preds_list[0])

        val_first_F1_score = val_first["F1_Score_Macro"]
        val_overall_F1_score = val_overall["F1_Score_Macro"]
        combined_metric = val_first_F1_score + val_overall_F1_score
        avg_val_loss = val_loss / len(val_loader)

        print("the validation loss, first f1score, overall f1 score ",
              [avg_val_loss, val_first_F1_score, val_overall_F1_score])
        # Logging
        wandb.log({"train_loss": avg_train_loss,
                   "val_loss": avg_val_loss,
                   "val_first_F1_score": val_first_F1_score,
                   "val_overall_F1_score": val_overall_F1_score,
                   "combined_metric": combined_metric,
                   "epoch": epoch})
    else:
        wandb.log({"train_loss": avg_train_loss, "epoch": epoch})

    return model, optimizer

def test_epoch(model, test_loader, samples_per_class, sample_num,loss_func, device, config, fold):    
    model.to(device)
    if config.train_errors_only:
        output = config.ErrorID_LEN - 1
    else:
        output = config.ErrorID_LEN

    if config.Prediction == "ErrorIDs":
        prediction = np.array([]).reshape(0, output)
        ground_truth = np.array([]).reshape(0, output)
    else:
        prediction = np.array([])
        ground_truth = np.array([])

    full_data = torch.tensor([])
    preds = torch.tensor([])
    batch_n = 0

    for batch in tqdm.tqdm(test_loader, desc='Testing:', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        pred = model(batch_new)
        loss, p, a, out, gts = loss_func(pred, samples_per_class[2], sample_num[2], batch, "Test")

        if config.Prediction == "ErrorIDs":
            prediction = np.vstack((prediction, p))
            ground_truth = np.vstack((ground_truth, a))
        else:
            prediction = np.concatenate((prediction, p), axis=0)
            ground_truth = np.concatenate((ground_truth, a), axis=0)

        full_data = torch.cat([full_data, batch])  # includes all 50
        preds = torch.cat([preds, pred.cpu()])
        # plot_heatmap(batch, pred, fold, batch_n)
        batch_n += 1
    
    return evaluation.performance_granular(full_data, preds, ground_truth, prediction, config)


