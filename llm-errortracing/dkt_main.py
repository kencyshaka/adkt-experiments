import os
import sys
import itertools

import torch
import numpy as np
import tqdm
import torch.utils.data as Data
import wandb
import pandas as pd

# --- Make sibling modules importable (package dir has a hyphen) ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS_DIR,
           os.path.abspath(os.path.join(_THIS_DIR, '..')),
           os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c2vRNNModel import c2vRNNModel
from model import generate_error_all_steps, generate_all_steps

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

def get_two_step_predictions_with_error(dkt_preds, df_llm, model, tokenizer, configs, filename, error_df, question_df):
    # Initialize counters
    count = 0
    changed = 0
    changed_error = 0


    # user_id,grade,problem_id,input_text,target_correctness,target_errors,raw_target_errors,target_code,text,generated_code,input_ids,token_size,output_ids,code,error_list,error_count,error_class


    for idx in range(len(dkt_preds)):
        print("processing index", idx)
        if dkt_preds[idx] > 0.5 :
            #print("df_llm.at[idx, 'error_count']", df_llm.at[idx, 'error_count'])
            # Check if the original value of error_list was not ["No errors"]
            if df_llm.at[idx, 'error_count'] > 0:
                # Replace the corresponding row in df_llms at the same index
                df_llm.at[idx, 'error_list'] = ["No errors"]
                df_llm.at[idx, 'error_count'] = 0
                df_llm.at[idx, 'error_class'] = "0"
                changed += 1
        else:
            #the DKT predicts the student will fail so our LLM should also predict errors if not force it
            if df_llm.at[idx, 'error_count'] == 0:
                row = df_llm.iloc[idx]
                # generate errors instead of a pass
                row['text'] = modify_prediction_text_to_error(row['text'])
                error_generation = 0
                
                while error_generation < 2:
                    print("entering the re generation of errors",error_generation)
                    error_message = generate_error_all_steps(row, model, tokenizer, configs, error_df,question_df)
                    if error_message['error_count'] > 0:
                        df_llm.at[idx, 'error_list'] = error_message['error_list']
                        df_llm.at[idx, 'error_count'] = error_message['error_count']
                        df_llm.at[idx, 'error_class'] = error_message['error_class']
                        changed_error += 1
                        break
                    error_generation += 1
                # Save the DataFrame to file after each 50 update
                if changed_error % 50 == 0:
                    print("saving at changed_error", changed_error, "*"*50, idx)
                    df_llm.to_csv(filename, index=False)
        count += 1
    df_llm.to_csv(filename, index=False)  # Final save
    print(f"Rows updated where original error_list != ['No errors']: {changed}")
    
    wandb.log(
        {
         "changed_to_pass": changed,
         "changed_to_error":changed_error,
         "df_size)":count
        })

    return df_llm


def modify_prediction_text_to_error(text):
    # Remove all mentions of [0] and No error
    text = text.replace("- 0: No error (If predicted, no other errors should be listed)", "")
    text = text.replace("[0] (if no errors) or ", "")
    text = text.replace("0 or a subset of ", "a subset of ")

    # Emphasize that at least one error will be committed
    text = text.replace("0-9", "1-9")

    # Return the modified text

    #print(text)
    #exit()
    return text


def get_two_step_predictions_with_code(dkt_preds, df_llm_pass, df_llm_error, model, filename, tokenizer, configs, error_df, question_df) :
    # List of indices to skip
    skip_indices = []

    # Initialize counters
    changed_to_pass = 0
    changed_to_error = 0
    count = 0
    code_changed = 0
    # Loop through the predictions and check the condition
    for idx in range(len(dkt_preds)):
        # Skip the index if it's in the skip_indices list
        print("processing index", idx)
        if idx in skip_indices:
            continue
        
        if dkt_preds[idx] > 0.5:
        
            # Check if the original value of error_list was not ["No errors"]
            if df_llm_error.at[idx, 'error_class'] != "0":
                if df_llm_pass.at[idx, 'error_count'] == 0:
                    code_changed +=1
                
                df_llm_error.at[idx, 'code'] = df_llm_pass.at[idx, 'code']
                
                df_llm_error.at[idx, 'error_list'] = ["No errors"]
                df_llm_error.at[idx, 'error_count'] = 0
                df_llm_error.at[idx, 'error_class'] = "0"
                
                # Increment the counter for each update
                changed_to_pass += 1
        else:
            print("regenerating code with errors", "*"*50)
            #means the predictions should generate code with errors

            if df_llm_error.at[idx, 'error_count'] == 0:
                if df_llm_pass.at[idx, 'error_count'] > 0: #means there is an error and we take this code solution
                    code_changed +=1
                    changed_to_error += 1
                    df_llm_error.at[idx, 'code'] = df_llm_pass.at[idx, 'code']
                    df_llm_error.at[idx, 'error_list'] = df_llm_pass.at[idx, 'error_list']
                    df_llm_error.at[idx, 'error_count'] = df_llm_pass.at[idx, 'error_count']
                    df_llm_error.at[idx, 'error_class'] = df_llm_pass.at[idx, 'error_class']
                else:
                    row = df_llm_error.iloc[idx]
                    error_generation = 0

                    while error_generation < 2:
                        print("entering the re generation of errors",error_generation)
                        updated_row = generate_all_steps(row, model, tokenizer, configs, error_df,question_df)
                        if updated_row['error_count'] > 0:
                            df_llm_error.at[idx, 'code'] = updated_row['code']
                            df_llm_error.at[idx, 'error_list'] = updated_row['error_list']
                            df_llm_error.at[idx, 'error_count'] = updated_row['error_count']
                            df_llm_error.at[idx, 'error_class'] = updated_row['error_class']
                            
                            changed_to_error += 1
                        error_generation += 1    
                    if changed_to_error % 50 == 0:
                        print("saving at changed_error", changed_to_error, "*"*50, idx)
                        df_llm_error.to_csv(filename, index=False)
            # Save the DataFrame to file after each update
    df_llm_error.to_csv(filename, index=False)
    # Print the total updates and the specific count where original values were not ["No errors"]
    print(f"Total updated rows: changed_to_error {changed_to_error} and changed_to_pass {changed_to_pass}")
    print(f"Total code changed {code_changed}")

    wandb.log(
        {"changed_to_error": changed_to_error,
         "changed_to_pass": changed_to_pass,
         "code_changed": code_changed,
         "df_size)":len(df_llm_error)
        })

    return df_llm_error


def get_dkt_pass_fail(configs,prompt_concept_df):
    ## load data
    test_loader = get_error_dataloader('../dataset/test_set.csv')
    node_count, path_count = np.load('../dataset/Fall/np_counts.npy')
    print("node_count, path_count",node_count, path_count)

    DKT = c2vRNNModel(configs, configs.questions * 2,
                      configs.hidden,
                      configs.layers,
                      configs.questions, node_count, path_count, device)  # 494, 34208
    
    model_path = "../model/OKT/DKT.pth"
    print("path", model_path)
    print(DKT)
    # Load the state_dict without assigning it to the model
    state_dict = torch.load(model_path)

    # Print the keys of the state_dict to see what parameters are saved
    print(state_dict.keys())
    
    DKT.load_state_dict(torch.load(model_path))
    dkt_preds, dkt_gt = DKT_predictions(DKT, test_loader, device, configs)

    return dkt_preds, dkt_gt


def DKT_predictions(model_stageI, test_loader, device, config):
    model_stageI.to(device)
    model_stageI.eval()

    ground_truth = torch.tensor([])
    prediction = torch.tensor([])

    for batch in tqdm.tqdm(test_loader, desc='Testing:     ', mininterval=2):
        batch_new = batch[:, :-1, :].to(device)
        preds = model_stageI(batch_new)  # okt prediction of stageI

        p, a, _ = select_student_performance(batch, preds.cpu(), config)
        prediction = torch.cat([prediction, p])
        ground_truth = torch.cat([ground_truth, a])
    
    return prediction, ground_truth


def select_student_performance(batch, pred, config):
    s = 0
    delta = (batch[s][1:, 0:config.questions] + batch[s][1:, config.questions:config.questions * 2]).detach().cpu()

    temp = pred[s][:config.length - 1].mm(delta.T).detach().cpu()
    index = torch.tensor([[i for i in range(config.length - 1)]],
                         dtype=torch.long)
    p = temp.gather(0, index)[0].detach().cpu()
    a = torch.div((torch.sub(batch[s][:, 0:config.questions], batch[s][:, config.questions:config.questions * 2]).sum(1) + 1), 2,
                  rounding_mode='trunc')[1:].detach().cpu()

    for i in range(len(p)):
        if p[i] > 0:
            p = p[i:]
            a = a[i:]
            delta = delta[i:]
            break

    if len(p) != (config.length - 1):
        p = p[1:]
        a = a[1:]
        delta = delta[1:]

    return p, a, delta


def get_error_dataloader(file_path,):
    data = []
    samples_num = 0
    maxstep = 50
    numofques = 10

    with open(file_path, 'r') as file:
        for lent, css, ques, ans, err in itertools.zip_longest(*[file] * 5):
            lent = int(lent.strip().strip(','))
            ques = [int(q) for q in ques.strip().strip(',').split(',')]
            ans = [int(a) for a in ans.strip().strip(',').split(',')]
            css = [cs for cs in css.strip().strip(',').split(',')]
            err = [er for er in err.strip().strip(',').split(',')]

            if lent > 0:
                temp = np.zeros(shape=[maxstep, 2 * numofques
                                       ])

                if lent >= maxstep:
                    steps = maxstep
                    extra = 0
                    ques = ques[-steps:]
                    ans = ans[-steps:]
                    css = css[-steps:]
                    err = err[-steps:]

                else:
                    steps = lent
                    extra = maxstep - steps

                samples_num += steps
                for j in range(steps):

                    # Adding the correctness vector
                    if ans[j] == 1:
                        temp[j + extra][ques[j]] = 1
                    else:
                        temp[j + extra][ques[j] + numofques] = 1

                data.append(temp.tolist())
                # print("the data is ", len(data))

        print('done: ' + str(np.array(data).shape))
        print("sample number ", samples_num)

    dtest = torch.tensor(data, dtype=torch.float32)

    test_loader = Data.DataLoader(dtest, batch_size=1, shuffle=False)

    return test_loader



