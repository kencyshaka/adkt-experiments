import pandas as pd
import random 
import itertools
import os
import sys

# Ensure the original src directory is importable during incremental migration.
this_dir = os.path.dirname(os.path.abspath(__file__))
original_src = os.path.abspath(os.path.join(this_dir, '..', '..', 'LLMs-ErrorTracing', 'src'))
if original_src not in sys.path:
    sys.path.insert(0, original_src)

# Ensure repository root is on sys.path so local `packages` package can be imported
repo_root = os.path.abspath(os.path.join(this_dir, '..', '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from collections import OrderedDict
import json
from common import util as common_util

# point dataset-relative paths to the original src dir
current_dir = original_src


# Local lightweight helpers (avoid importing the original util which pulls large deps)
def load_config(path):
    # delegate to common util to get a Munch-like config
    return common_util.load_config(path)


def get_question_details(df, question_id):
    # Return requirement, list of concepts, method header, and concept indices
    # handle mismatched dtypes (int vs str) by string comparison
    try:
        filtered_df = df[df['ProblemID'].astype(str) == str(question_id)]
    except Exception:
        filtered_df = df[df['ProblemID'] == question_id]
    if filtered_df.empty:
        return '', [], '', []
    requirement = filtered_df['Requirement'].iloc[0] if 'Requirement' in filtered_df.columns else ''
    method_head = filtered_df['Method'].iloc[0] if 'Method' in filtered_df.columns else ''
    concept_list = list(filtered_df.columns[4:]) if df.shape[1] > 4 else []
    concepts = [col for col in concept_list if filtered_df[col].notna().any()]
    concepts_ids = [concept_list.index(c) for c in concepts] if concept_list else []
    return requirement, concepts, method_head, concepts_ids


def get_committed_errors(error_df, error):
    return common_util.get_committed_errors(error_df, error)


def get_compiler_message(df, codeID):
    messages = df.loc[df['CodeStateID'] == codeID, 'CompileMessageData'].dropna().values.tolist()
    if not messages:
        return "No errors"
    return messages

def get_reference_solutions(main_table_path, codestate_path, assignment_id, output_csv):
    # Load MainTable and CodeState CSVs
    main_df = pd.read_csv(main_table_path)
    code_df = pd.read_csv(codestate_path)
    
    # Filter MainTable for the assignment and correct solutions
    filtered_main = main_df[(main_df['AssignmentID'] == assignment_id) & (main_df['Score'] == 1.0)]
    
    # Prepare output list
    reference_rows = []
    
    # For each question in the assignment
    q = 0
    for question_id in filtered_main['ProblemID'].unique():
        # Get all correct solutions for this question
        correct_rows = filtered_main[filtered_main['ProblemID'] == question_id]
        # Randomly select up to 10 student solutions
        selected = correct_rows.sample(n=min(5, len(correct_rows)), random_state=42)
        for _, row in selected.iterrows():
            # Get code solution from CodeState CSV
            code_row = code_df[code_df['CodeStateID'] == row['CodeStateID']]
            if not code_row.empty:
                reference_rows.append({
                    'AssignmentID': assignment_id,
                    'ProblemID': q,
                    'SubjectID': row['SubjectID'],
                    'CodeStateID': row['CodeStateID'],
                    'Solution': code_row.iloc[0]['Code'],
                })
        q += 1
    # Save as CSV
    pd.DataFrame(reference_rows).to_csv(output_csv, index=False)

def get_solution_by_problem_id(soln_df, problem_id):
    """
    Returns the solution string for the given problem_id from the reference solutions DataFrame.
    If not found, returns None.
    """
    row = soln_df[soln_df['pid'] == problem_id-1]
    if not row.empty:
        return row.iloc[0]['Solution']
    else:
        return None

# Function to generate the cumulative input text for code
def generate_input_code(submissions, question_numbers, scores, errors, dataframes, config):
    language = config['overview']['language']
    season = config['overview']['season']
    error_index = 0 # will return the error description and 1 will return the error ids
    code_df = dataframes[0]
    question_df = dataframes[1]
    error_df = dataframes[2]
    main_df = dataframes[3]
    soln_df = dataframes[5]

    num_questions = len(set(question_numbers))
    question_references = f'question '
    question_references += ', '.join([f" {i}" for i in range(1, num_questions + 1)])

    text = f"### Student past performance: \n"       
    current_question = question_numbers[0]
    text += "Question "
    
    if config['history']['questions']['id']:
        text += f"{int(current_question) + 1} \n"
    if config['history']['questions']['text']:
        text += f"{get_question_details(question_df, current_question)[0]}\n"
    if config['history']['questions']['concept']:
        text += f"Concept: {get_question_details(question_df, current_question)[1]}\n"
    if config['history']['questions']['method_head']:
        text += f"Given method signature: {get_question_details(question_df, current_question)[2]}\n"

    attempt_number = 1
    attempts = []

    for i in range(len(submissions) - 1):
        next_question = question_numbers[i + 1]

        if question_numbers[i] != current_question:
            if len(attempts) == 1:
                # Only one attempt for the question
                text += f"Code: {code_df.loc[code_df['CodeStateID'] == submissions[attempts[0]], 'Code'].values[0]}\n"
            else:
                # More than one attempt for the question
                text += f"Total attempts: {len(attempts)}\n"
                
                if config['history']['summary']['error']:
                    #get only the set of uniques errors from previous attempts
                    #print("all the list", [get_committed_errors(error_df, errors[att])[error_index] for att in attempts])
                    error_list = list(OrderedDict.fromkeys(error for att in attempts for error in get_committed_errors(error_df, errors[att])[error_index] if error != 'No error'))
                    #print("unique error list++",error_list)    
                    
                else:
                    #get all the list of errors from previous attempts
                    error_list = [get_committed_errors(error_df, errors[att])[error_index] for att in attempts]
                
                text += f"Errors: {error_list}\n"
                text += f"Final attempt code: {code_df.loc[code_df['CodeStateID'] == submissions[attempts[-1]], 'Code'].values[0]}\n"

            attempts = []  # Reset attempts for new question

            current_question = question_numbers[i]
            text += "Question "
            if config['history']['questions']['id']:
                text += f"{int(current_question) + 1} \n"
            if config['history']['questions']['text']:
                text += f"{get_question_details(question_df, current_question)[0]}\n"
            if config['history']['questions']['concept']:
                text += f"Concept: {get_question_details(question_df, current_question)[1]}\n"
            if config['history']['questions']['method_head']:
                text += f"Given method signature: {get_question_details(question_df, current_question)[2]}\n"
            attempt_number = 1

        attempts.append(i)
        attempt_number += 1

    # For the last set of attempts
    if len(attempts) == 1:
        text += f"Code: {code_df.loc[code_df['CodeStateID'] == submissions[attempts[0]], 'Code'].values[0]}\n"
    else:
        text += f"Total attempts: {len(attempts)}\n"
        error_list = [get_committed_errors(error_df, errors[att])[error_index] for att in attempts]
        text += f"Errors: {error_list}\n"
        text += f"Final attempt code: {code_df.loc[code_df['CodeStateID'] == submissions[attempts[-1]], 'Code'].values[0]}\n"
    
    if current_question == next_question:
        question_prompt = get_question_details(question_df, current_question)[0]
        method_header = get_question_details(question_df, current_question)[2]
        concept = get_question_details(question_df, current_question)[1]
    else:
        question_prompt = get_question_details(question_df, current_question+1)[0]
        method_header = get_question_details(question_df, current_question+1)[2]
        concept = get_question_details(question_df, current_question+1)[1]
        
    
    if current_question != next_question:
        text += f"\n### Task:\nBased on the student's past performance, Given question \n'{question_prompt}'\n"
        text += f"Concept: '{concept}'\n"
    else:
        text += f"\n### Task:\nBased on the student's past performance, Given question same question as last one, i.e Question {current_question+1}"    
    text += f"\nYour task is to fill in \n'{method_header}'\n"
    text += "with only code similar to what the student would write, based on their demonstrated programming knowledge. \nOutput only the code enclosed in triple single quotes (''').\n### PLEASE DON'T PROVIDE EXPLANATIONS OR ANY REASONING IN YOUR RESPONSE"

    print(text)   
    return text
    
# Function to generate the cumulative IDs input text template for correctness (pass/fail) and error prediction
def generate_input_with_ids(submissions, question_numbers, scores, errors, dataframes, config):
    question_df = dataframes[1]
    error_df = dataframes[2]
    main_df = dataframes[3]
 
    # Split history and next question
    history_submissions = submissions[:-1]
    history_questions = question_numbers[:-1]
    history_scores = ["pass" if s == 1 else "fail" for s in scores[:-1]]
    history_errors = errors[:-1]


    next_question = question_numbers[-1]
    next_kc_ids = get_question_details(question_df, next_question)[3]  # Extract KC IDs of next question

    text = "### Student problem-solving history: \n"
    text += f"Questions attempted: {history_questions} \n"

    if config['history']['summary']['kc']:
        kc_ids_sequence = [get_question_details(question_df, q)[3] for q in history_questions]
        text += f"Knowledge Concepts involved: {kc_ids_sequence} \n"

    if config['history']['summary']['error']:
        error_sequence =[get_committed_errors(error_df, err)[1] for err in history_errors]
        text += f"Committed Errors: {error_sequence} \n"
    
    if config['history']['summary']['score']:
        text += f"Results: {history_scores} \n"
   
    text += "\n### Next question prediction task: \n"
    text += f"Next Question ID: {next_question} \n"
    text += f"Knowledge Concepts for Next Question: {next_kc_ids} \n"
    if config['overview']['prediction'] == "correctness":
        text += "Prediction Target: Will the student pass or fail?\n"
    else:
        text += "Prediction Target: What errors will the student commit? The answer should be 0 or a subset of 1-9\n"
        text += "- 0: No error (If predicted, no other errors should be listed) \n"
        text += "- 1-9: Correspond to the 9 common errors (Can be multiple) \n"

    text += "\n### Consider the following when making your prediction: \n"
    text += "1. The student's overall correctness pattern. \n"
    text += "2. How the committed errors and debugging skills reflect on the student's understanding and confidence. \n"
    text += "3. The learner's progression and knowledge improvement. \n"
    text += "4. The student's current estimate of knowledge and how it matches the knowledge concepts in the next question. \n"

    if config['overview']['prediction'] == "correctness":
        text += "\n### Note: Output only one word: ['pass'] or ['fail'] \n"
    else:
        text += "\n### Note: Output only a list of numbers between 0-9 indicating the predicted error classes. \n"
        text += "Example: [0] (if no errors) or [2, 5] (if errors 2 and 5 are expected) \n"

    # print(text)
    
    return text

# Function to generate the descriptive input text for errors and correctness prediction
def generate_input_with_description(submissions, question_numbers, scores, errors, dataframes, config):
    question_df = dataframes[1]
    error_df = dataframes[2]
    main_df = dataframes[3]
    soln_df = dataframes[5]

    # Split history and next question
    history_submissions = submissions[:-1]
    history_questions = question_numbers[:-1]
    history_questions = list(dict.fromkeys(history_questions))
    history_scores_list = scores[:-1]
    history_error_list = errors[:-1]
    
    # Step 2: Group all associated errors
    history_errors = []
    history_scores = []

    if config['overview']['mixed']:
        error_index = 1 # will return ids
    else:
        error_index = 0 # will return the description

    for q in history_questions:
        grouped_errors = []  # List to hold all errors for the current question
        grouped_scores = []
        
        for i, question in enumerate(question_numbers[:-1]):
            if question == q:
                grouped_scores.append(["pass" if history_scores_list[i]  == 1 else "fail"])
                grouped_errors.append(get_committed_errors(error_df,history_error_list[i])[error_index])  # Collect all errors for the current question
        
        history_scores.append(grouped_scores)
        history_errors.append(grouped_errors)
 
    # Get next question details
    next_question = question_numbers[-1] + 1  # Shift ID by +1
    next_question_text, next_kc, next_kc_ids, _ = get_question_details(question_df, next_question - 1)  # Adjust back when querying

    text = "### Student problem-solving history: \n"

    for i, question_id in enumerate(history_questions):
        question_id += 1  # Shift ID by +1
        question_text, question_kcs, question_kcs_ids, _ = get_question_details(question_df, question_id - 1)  # Adjust back when querying
        
        # Get the errors committed for each attempt of this question
        error_sequence = history_errors[i]

        # Get the pass/fail results for each attempt
        result_sequence = history_scores[i]  # Wrap in list to match format
        
        # Format student history
        text += f"\n#### Question ID: {question_id} \n"
        text += f"Text: {question_text} \n"
        text += f"Knowledge Components: {question_kcs} \n"
        if config['overview']['summary'] == "model_solution":
            text += f"Reference solution: {get_solution_by_problem_id(soln_df, question_id)}\n"
          #  text += f"Reference solution: {soln_df.loc[question_id - 1, 'solutions']}\n"
        text += f"Error Sequence: {error_sequence} \n"
        text += f"Results Sequence: {result_sequence} \n"

    # Next question prediction task
    text += "\n### Next question prediction task: \n"
    text += f"Next Question ID: {next_question} \n"
    text += f"Text: {next_question_text} \n"
    text += f"Knowledge Components: {next_kc} \n"
    if config['overview']['summary'] == "model_solution" and next_question-1 != history_questions[-1] :
            text += f"Reference solution: {get_solution_by_problem_id(soln_df, next_question)}\n"
       #     text += f"Reference solution: {soln_df.loc[next_question - 1, 'solutions']}\n"
    
    if config['overview']['prediction'] == "correctness":
        text += "Prediction Target: Will the student pass or fail?\n"
    else:
        text += "Prediction Target: What errors will the student commit? The answer should be 0 or a subset of 1-9\n"
        text += "- 0: No error (If predicted, no other errors should be listed) \n"
        text += "- 1-9: Correspond to the 9 common errors (Can be multiple) \n"

    text += "\n### Consider the following when making your prediction: \n"
    text += "1. The student's overall correctness pattern. \n"
    text += "2. How the committed errors and debugging skills reflect on the student's understanding and confidence. \n"
    text += "3. The learner's progression and knowledge improvement. \n"
    text += "4. The student's current estimate of knowledge and how it matches the knowledge concepts in the next question. \n"

    if config['overview']['prediction'] == "correctness":
        text += "\n### Note: Output only one word: ['pass'] or ['fail'] \n"
    elif config['overview']['prediction'] == "error":
        text += "\n### Note: Output only a list of numbers between 0-9 indicating the predicted error classes. \n"
        text += "Example: [0] (if no errors) or [2, 5] (if errors 2 and 5 are expected) \n"
        if not config['overview']['mixed']:    
            text += "### Error Classes and Descriptions: \n"
            text += "- 0: No error (If predicted, no other errors should be listed) \n"
            text += "- 1: ';' expected (e.g., missing semicolon `;`) \n"
            text += "- 2: Missing return statement \n"
            text += "- 3: Illegal start of expression \n"
            text += "- 4: Not a statement \n"
            text += "- 5: 'else' without 'if' \n"
            text += "- 6: Cannot find variable (undeclared variable) \n"
            text += "- 7: Bad operand types for binary operator (e.g., `&&`, `||`, `*`, `+`, `>=`, `<`) \n"
            text += "- 8: Incompatible types (data type mismatch) \n"
            text += "- 9: Reached end of file while parsing (missing delimiter or closing brace) \n"

    # print(text)

    return text

# Read the file and process each student's data
def process_student(dataset, dataframes, category, directory_path, config, num_assignments, filter_assignment):
    code_df = dataframes[0]
    question_df = dataframes[1]
    error_df = dataframes[2]
    main_df = dataframes[3]
    grade_df = dataframes[4]

    count = 0
    rows = []
    isAttempts = config['history']['attempts']['max']
    #max_step = config['history']['attempts']['steps']
    if (config['overview']['summary'] == "code" or config['overview']['summary'] == "model_solution") and num_assignments > 3 and category != 'test':
        max_step = 150
    else:
        max_step = num_assignments  * 50

    with open(dataset, 'r') as file:
        for id, lent, css, ques, ans, err in itertools.zip_longest(*[file] * 6):
            # skip incomplete blocks produced when file line count isn't a multiple of 6
            if id is None or lent is None or css is None or ques is None or ans is None or err is None:
                print("Skipping incomplete student block due to missing lines")
                continue
            subject_id = id.strip().strip(',')
            # guard against malformed lent values
            try:
                lent = int(lent.strip().strip(','))
            except Exception as e:
                print(f"Skipping student {subject_id} due to lent parse error: {e}")
                continue
            css = [cs for cs in css.strip().strip(',').split(',')]
            ques = [int(q) for q in ques.strip().strip(',').split(',')]
            ans = [int(a) for a in ans.strip().strip(',').split(',')]
            err = [er for er in err.strip().strip(',').split(',')]
            print(lent)

            # if count == 12:
            if lent >= max_step:
                steps = max_step
                ques = ques[-steps:]
                ans = ans[-steps:]
                css = css[-steps:]
                err = err[-steps:]

            else:
                steps = lent
            
            #the the student ID and their final grade
            #print("css[0]",css[0])
            #print("row",main_df.loc[main_df['CodeStateID'] == css[0]])
            user_id = main_df.loc[main_df['CodeStateID'] == css[0], 'SubjectID'].values[0]
            #print("user_id",user_id)
            
            if not grade_df.loc[grade_df['SubjectID'] == user_id, 'X-Grade'].empty:
                grade = grade_df.loc[grade_df['SubjectID'] == user_id, 'X-Grade'].values[0]
            else:
                grade = "not found"

            print("user_id",user_id)
            print("grade",grade)
            print("steps",steps, "max_step",max_step)

            #if count < 1: # to select a portion of the testset
            for j in range(0, steps - 1):
               
                # Include all previous submissions up to the current one
                current_submissions = css[:j + 2]
                current_question_numbers = ques[:j + 2]
                current_scores = ans[:j + 2]
                current_errors = err[:j + 2]
                current_error_message = get_compiler_message(main_df, current_submissions[-1])
                
                if config['overview']['summary'] == "code":
                    input_text = generate_input_code(current_submissions, current_question_numbers,
                                        current_scores, current_errors, dataframes, config)
                elif config['overview']['summary'] == "id":
                    input_text = generate_input_with_ids(current_submissions, current_question_numbers,
                                        current_scores, current_errors, dataframes, config)
                elif config['overview']['summary'] == "description" or config['overview']['summary'] == "model_solution":
                    input_text = generate_input_with_description(current_submissions, current_question_numbers,
                                        current_scores, current_errors, dataframes, config)
                
                rows.append({"user_id": user_id,
                                "grade": grade,
                                "problem_id": current_question_numbers[-1],
                                "input_text": input_text,
                                "target_correctness": ['pass'] if current_errors[-1] == '0' else ['fail'],
                                "target_errors": current_errors[-1],
                                "raw_target_errors": current_error_message,
                            "target_code": code_df.loc[code_df['CodeStateID'] == current_submissions[-1], 'Code'].values[0]})
                #print("row",['pass'] if current_errors[-1] == '0' else ['fail'], current_errors[-1])
                
            count += 1
            print("based on the count", count)
            # if count == 10:
            #     break
    #exit()
     
    print("based on the count", count)
    # Create a DataFrame and save to CSV
    df = pd.DataFrame(rows)
    print("shape of the df", df.shape)
    
    output_csv_file_path = f"{category}_{filter_assignment}_isKC_{config['history']['summary']['kc']}_isError_{config['history']['summary']['error']}_{config['overview']['summary']}_prompts_problem.csv"
    '''
    if not config['overview']['mixed']:
        output_csv_file_path = f"{category}_isKC_{config['history']['summary']['kc']}_isError_{config['history']['summary']['error']}_{config['overview']['summary']}_not_mixed_prompts.csv"
    '''
    save_file = os.path.join(directory_path, output_csv_file_path)
    print("Prompts being saved at ===========",save_file)
    df.to_csv(save_file, index=False)

def collect_reference_solutions(assignments, semester, base_dir, output_csv):
    all_rows = []
    global_pid = 0
    for ass_id in assignments:
        soln_path = os.path.join(base_dir, f'{semester}/{ass_id}/reference_solutions.csv')
        if not os.path.exists(soln_path):
            print(f"File not found: {soln_path}")
            continue
        soln_df = pd.read_csv(soln_path)
        # Assign a unique id per question within this assignment
        for local_id, problem_id in enumerate(soln_df['ProblemID'].unique()):
            row = soln_df[soln_df['ProblemID'] == problem_id].iloc[0].copy()
            row['pid'] = global_pid
            all_rows.append(row)
            global_pid += 1
    # Combine and save
    result_df = pd.DataFrame(all_rows)
    # Move 'pid' to the first column
    cols = ['pid'] + [c for c in result_df.columns if c != 'pid']
    result_df = result_df[cols]
    result_df.to_csv(output_csv, index=False)
    print(f"Saved combined reference solutions to {output_csv}")


if __name__ == '__main__':
    
    # Load configuration, code, error and question details
    config_path  = os.path.join(current_dir, 'config.yaml')
    config = load_config(config_path)
    AssID = config['overview']['assignment']
    semester = config['overview']['season']
    
    error_path = os.path.join(current_dir, f'../dataset/{semester}/{AssID}/error_indices.csv')
    code_path = os.path.join(current_dir, f'../dataset/{semester}/CodeStates.csv')
    question_path = os.path.join(current_dir,f'../dataset/prompt_concept.csv')
    main_path = os.path.join(current_dir,f'../dataset/{semester}/MainTable.csv')
    subject_path = os.path.join(current_dir,f'../dataset/{semester}/Subject.csv')
    soln_path = os.path.join(current_dir,f'../dataset/model_solutions.csv')


    if config['overview']['prediction'] == "code":
        directory_path = os.path.join(current_dir,f'../dataset/{semester}/{AssID}/Code/')
    elif config['overview']['prediction'] == "error":
        directory_path = os.path.join(current_dir,f'../dataset/{semester}/{AssID}/Error/')
    elif config['overview']['prediction'] == "correctness":
        directory_path = os.path.join(current_dir,f'../dataset/{semester}/{AssID}/Correctness/')

    assignments = [439,487,492,494,502]
    num_assignments = config['overview']['num_assignments']
    filter_assignment = assignments[num_assignments-1]

    # base_dir = '/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset'
    # output_csv = f'/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/dataset/{semester}/all_reference_solutions.csv'
    # collect_reference_solutions(assignments, semester, base_dir, output_csv)
    
    soln_path = os.path.join(current_dir,f'../dataset/{semester}/all_reference_solutions.csv')
    soln_df = pd.read_csv(soln_path) # model solution dataframe
    #get_reference_solutions(main_path, code_path, AssID, soln_path)
    
    question_df = pd.read_csv(question_path)
    #question_df = question_df[question_df['AssignmentID'] == config['overview']['assignment']]
    question_df['ProblemID'] = range(len(question_df))
    print(question_df.shape)
    print(question_df.head())
    print(get_question_details(question_df, 0))
    print(get_question_details(question_df, 20))
    error_df = pd.read_csv(error_path)
    code_df = pd.read_csv(code_path)
    grade_df = pd.read_csv(subject_path)
    main_df = pd.read_csv(main_path)
    print("mainTable", main_df.shape)

    print("error", error_df['description'].tolist())

    # creating saving directory
    if directory_path:
        os.makedirs(directory_path, exist_ok=True)

    dataframes = [code_df, question_df, error_df, main_df, grade_df, soln_df]
    data_categories = ['train']
    
    for category in data_categories:
        
        dataset = os.path.join(current_dir,f'../dataset/{semester}/{AssID}/{category}_{filter_assignment}.csv')
        print(f"procesing the following file: {dataset}")
        print("--"*50)
        process_student(dataset, dataframes, category, directory_path, config, num_assignments, filter_assignment)
        print(f"procesing the following file: {dataset}")
        print("--"*50)
