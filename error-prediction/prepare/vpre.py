import os
import sys
import pandas as pd
import numpy as np
import csv
import itertools
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from itertools import combinations
from collections import Counter
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from src.config import Config


def plot_test_train_distribution(percentages,filename):
    print("percentages", percentages)
    # Extract the data from the percentage list
    errors = [item[0] for item in percentages]
    train_percentages = [item[1] for item in percentages]
    test_percentages = [item[2] for item in percentages]

    # Set the width of each bar
    bar_width = 0.35
    # Set the positions of the bars on the x-axis
    x_train = [i for i in range(len(errors))]
    x_test = [i + bar_width for i in x_train]

    # Set the figure size
    plt.figure(figsize=(12, 6))
    # Plot the bars for training percentages
    plt.bar(x_train, train_percentages, width=bar_width, align='center', label='Training')
    plt.bar(x_test, test_percentages, width=bar_width, align='center', label='Test')
    plt.xticks(x_train, errors, rotation=90)
    plt.ylabel('Percentage')

    # Set the title of the plot
    plt.title('Error Distribution')
    plt.legend()
    plt.savefig(filename + '.png', dpi=300)
    plt.close()

def plot_error_distribution(error_list, save_file_name):
    #all_labels = [label for label  in error_list]
    #print("totol number of errors",len(error_list))

    # Count the occurrence of each error label and calculate the percentages
    label_counts = pd.Series(error_list).value_counts()
    percentage = label_counts / len(error_list) * 100

    # Clear the plot
    plt.clf()
    # Plot the bar graph
    plt.bar(range(len(percentage)), percentage.values)
    plt.ylabel('Percentage')
    plt.title('Occurrence of Error IDs')

    # Remove x-axis labels
    plt.xticks([])

    plt.tight_layout()
    # Save the plot as a PNG file
    plt.savefig(save_file_name + '.png', dpi=300)
    plt.close()

def get_percentages(df_errors, y_train, y_test):
    percentages = []
    # get percentage distribution for each errors
    for error in df_errors['ErrorID']:  #
        #print("error", error)
        train_error_count = y_train.count(int(error))
        test_error_count = y_test.count(int(error))

        #print("count", train_error_count, test_error_count)

        frequency = df_errors[df_errors['ErrorID'] == error]['Frequency'].values[0]
        train_error_percentage = train_error_count / frequency
        test_error_percentage = test_error_count / frequency

        percentages.append([error, train_error_percentage, test_error_percentage, frequency])

    return percentages

def get_error_count(list_error, maximum,minimum,filename):
    '''Count the frequency of errors'''
    # Flatten the nested list
    flat_list = [item for sublist in list_error for item in sublist]
    counts = Counter(flat_list)
    sorted_numbers = sorted(counts.items(), key=lambda x: int(x[0]), reverse=False)

    # Print the counts
    standard_errors = []
    index = 0
    for number, count in sorted_numbers:
        if (count > minimum) and (count < maximum):
            standard_errors.append([index, number, count])
            index = index + 1
            print(f"{number}: {count}")
    print(len(standard_errors))
    sorted_list = sorted(standard_errors, key=lambda x: x[-1], reverse=True)
    print(sorted_list)
    with open(filename+".csv", "w", newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Index', 'ErrorID', 'Frequency'])
        writer.writerows(sorted_list)

    return sorted_list


def get_indices_to_remove(df, error_ids):
    ''' Filter the df to hold only records where at least one value in the sorted_label is in error_ids.
    '''
    filtered_rows = []
    indices_to_remove = []

    for i, row in enumerate(df.itertuples()):
        original_unique_values = row.sorted_label
        unique_values = [value for value in original_unique_values if value in error_ids]

        # If there are values to keep after filtering, update the row and add it to filtered_rows
        if unique_values:
            filtered_row = row._replace(sorted_label=unique_values)
            filtered_rows.append(filtered_row)
        else:
            indices_to_remove.append(row.Index)

    return filtered_rows, indices_to_remove


def get_error_frequency_cooccurance(df,labels_ref, filename):
    term2count_all = Counter([x for sublist in df['sorted_label'] for x in sublist if x in labels_ref])
    print(len(list(term2count_all.values())))
    print(list(term2count_all.values()))
    print(np.mean(list(term2count_all.values())))

    sorted_terms = term2count_all.most_common()
    print("sorted_terms", sorted_terms)
    sorted_values = [x[1] for x in sorted_terms]
    sorted_ids = [x[0] for x in sorted_terms]
    top_ids = sorted_ids[:5]
    print("top_ids", top_ids)

    # Write the top most frequent errorids to the CSV file
    with open(filename + "top_5_frequency", mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['ids'])
        writer.writerows([[val] for val in top_ids])

    # get the most frequent co_occurance errorids
    pair2count = Counter([x for sublist in df['sorted_label'] for x in combinations(sublist, 2)])
    print("pair2count", pair2count)

    # Extract the common elements iteratively for the top 5 pairs
    pairs_list = []
    common_elements = set()
    top_5_pairs = pair2count.most_common(5)  # Get the top 5 pairs and their counts

    for pair, count in top_5_pairs:
        common_elements.update(pair)
        pairs_list.append(list(common_elements))

    # Write the pairs and the list of common elements to the CSV file
    with open(filename + "top_5_pairs", mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Pairs', 'Common Elements'])
        for pair, common_elements_list in zip(top_5_pairs, pairs_list):
            writer.writerow([list(pair[0]), common_elements_list])


def get_error_frequency_cooccurance_per_problem(df,labels_ref, filename):
    # Group the DataFrame by 'problemId'
    grouped_df = df.groupby('problem_ID')

    # List to store the results for each problem
    results_list = []

    for problem_id, group_df in grouped_df:
        # Calculate term frequency for the current problemId
        term2count_all = Counter([x for sublist in group_df['sorted_label'] for x in sublist if x in labels_ref])
        sorted_terms = term2count_all.most_common()
        sorted_ids = [x[0] for x in sorted_terms]
        top_ids = sorted_ids[:5]

        # Calculate co-occurrence for the current problemId
        pair2count = Counter([x for sublist in group_df['sorted_label'] for x in combinations(sublist, 2)])
        top_5_pairs = pair2count.most_common(5)

        # Extract the common elements iteratively for the top 5 pairs
        pairs_list = []
        common_elements = set()
        for pair, count in top_5_pairs:
            common_elements.update(pair)
            pairs_list.append(list(common_elements))

        # Create a dictionary with the information for the current problemId
        result_dict = {
            'problem_ID': problem_id,
            'top_5_frequent_errors': top_ids,
            'top_5_common_pairs': pairs_list
        }

        # Append the dictionary to the results list
        results_list.append(result_dict)

    # Write the results to a CSV file
    with open(f"{filename}top_5_per_problem.csv", mode='w', newline='') as file:
        fieldnames = ['problem_ID', 'top_5_frequent_errors', 'top_5_common_pairs']
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_list)

def get_filtered_df(config, save_filepath,category_values):
    main_df = pd.read_csv(os.path.join(current_dir, "../../data/prepared/errors/error_MainTable.csv"))
    main_df = main_df[main_df["assignment_ID"] == config.assignment]
    main_df['error_labels'] = main_df['error_ID'].str.split('_')
    main_df['sorted_label'] = main_df['error_labels'].apply(lambda x: sorted(set(x)))
    error_list = main_df['sorted_label'].tolist()
    occured_errors = get_error_count(error_list, category_values[2], category_values[1], save_filepath+"/occured_errors")

    df_occured_errors = pd.DataFrame(occured_errors, columns=['Index', 'ErrorID','Frequency'])
    error_ids = df_occured_errors['ErrorID'].tolist() # Filter the DataFrame based on frequency of error occurance

    print("error_ids",error_ids)

    filtered_rows,rows_to_remove = get_indices_to_remove(main_df,error_ids)
    print("rows_to_remove", len(rows_to_remove))
    filtered_df = main_df.drop(rows_to_remove)

    #Update sorted_label by removing elements not in error_ids.
    for index, row in filtered_df.iterrows():
        filtered_df.at[index, 'sorted_label'] = [value for value in row['sorted_label'] if value in error_ids]

    # Create a dictionary mapping error IDs to their indices and save as the df
    error_indices = {error[1]: idx for idx, error in enumerate(occured_errors)}
    print(error_indices)
    # Reshape the dictionary to list of tuples (key, value)
    error_indices = [(k, v) for k, v in error_indices.items()]

    # Create the DataFrame from the resized dictionary
    error_indices_df = pd.DataFrame(error_indices, columns=['key', 'value'])
    error_indices_df.to_csv(os.path.join(save_filepath, "error_indices.csv"), index=False)

    return main_df,filtered_df, error_indices_df,df_occured_errors

def write_file(filename,df,problems_d):
    label_strings = df["sorted_label"].apply(lambda labels: "_".join(str(label) for label in labels))

    if len(df) > 0:
        filename.write(str(len(df)))  # number of attempts
        filename.write(",\n")
        filename.write(",".join(list(df["codestate_ID"])))  # code solutions id
        filename.write(",\n")
        filename.write(",".join([str(problems_d[i]) for i in df["problem_ID"]]))  # attempted questions
        filename.write(",\n")
        filename.write(",".join(list((df["isError"] == 0).astype(int).astype(str))))  # result
        filename.write(",\n")
        filename.write(",".join(label_strings))  # commited errors IDs
        filename.write(",\n")

    else:
        print("i am not saving anything for file", filename )



def get_error_probability(df, save_filepath):
    grouped = df.groupby(['subject_ID', 'assignment_ID', 'problem_ID'])
    df['total_attempts'] = grouped.cumcount() + 1

    grouped = df.groupby(['assignment_ID', 'problem_ID', 'total_attempts']).size().unstack(fill_value=0)
    # Reindex to ensure all attempt numbers from 1 to the maximum are included
    max_attempt = grouped.columns.max()
    all_attempt_numbers = range(1, max_attempt + 1)
    grouped_total_attempts = grouped.reindex(columns=all_attempt_numbers, fill_value=0)
    print(grouped_total_attempts)

    # Group by 'subject_ID', 'assignment_ID', 'problem_ID', and 'total_attempts' to count error attempts per problem per attempt number
    grouped = df.groupby(['assignment_ID', 'problem_ID', 'total_attempts'])['isError'].sum().unstack(fill_value=0)
    # Reindex to ensure all attempt numbers from 1 to the maximum are included
    max_attempt = grouped.columns.max()
    all_attempt_numbers = range(1, max_attempt + 1)
    grouped_error_attempts = grouped.reindex(columns=all_attempt_numbers, fill_value=0)
    print(grouped_error_attempts)

    # Calculate error probability based on total attempts and total error attempts
    error_probability_df = grouped_error_attempts.div(grouped_total_attempts)
    print(error_probability_df)
    error_probability_df.to_csv(os.path.join(save_filepath, "error_probability.csv"), index=False)

    # Calculate the top error per attempts per problem
    print(df.shape)
    sample_filtered = df[df['isError'] != 0]
    print("submissions without errors ",sample_filtered.shape)
    grouped_sorted_labels = sample_filtered.groupby(['problem_ID', 'total_attempts'])['sorted_label'].apply(list)
    result_df = grouped_sorted_labels.reset_index().copy()
    # Apply the get_top_errors function to each row and store the result in a new column
    result_df['top_errors'] = result_df['sorted_label'].apply(get_top_errors)
    pivoted_top_two_errors = result_df.pivot(index=[ 'problem_ID'], columns='total_attempts', values='top_errors')
    print(pivoted_top_two_errors)
    pivoted_top_two_errors.to_csv(os.path.join(save_filepath, "errors_per_attempts.csv"), index=False)


def get_top_errors(label_list):
    # Flatten the list of lists
    flattened_labels = [label for sublist in label_list for label in sublist]
    # Count the occurrence of each error
    error_counts = Counter(flattened_labels)
    # Get the most common errors and their frequencies
    most_common = error_counts.most_common()
    # Create a dictionary to store the combined counts of each error across all attempts
    combined_counts = {}
    # Update the combined counts for each error
    for error, count in most_common:
        if error in combined_counts:
            combined_counts[error] += count
        else:
            combined_counts[error] = count
    # Get the top two errors based on the combined counts
    top_errors = [error for error, _ in sorted(combined_counts.items(), key=lambda x: x[1], reverse=True)[:2]]
    return top_errors


def create_data_folds(config,save_filepath,category_values):

    main_df,filtered_df, error_indices_df, df_errors = get_filtered_df(config,save_filepath,category_values)
    get_error_probability(filtered_df, save_filepath)
    error_ids = df_errors['ErrorID'].tolist()
    get_error_frequency_cooccurance(filtered_df, error_ids, save_filepath)  # retrieve the top frequent class and common pair
    get_error_frequency_cooccurance_per_problem(filtered_df, error_ids, save_filepath) # retrieve the top frequent class and common pair per problem

    error_indices = error_indices_df.set_index('key')['value'].to_dict()
    grouped_df = filtered_df.groupby('subject_ID')['sorted_label'].apply(list).reset_index()
    grouped_df['unique_errors'] = grouped_df['sorted_label'].apply(lambda x: list(set([num for sublist in x for num in sublist]))) # Extract unique values from each row's nested list
    grouped_df['unique_errors_values'] = grouped_df['unique_errors'].apply(lambda x: [error_indices.get(str(val), None) for val in x])
    grouped_df['error_array'] = grouped_df['unique_errors_values'].apply(lambda values: np.array([1 if i in values else 0 for i in range(len(error_indices))])) # Convert the 'unique_errors' column into an array of 1s and 0s

    # get the student as features and all commited errors as labels
    features = [num for num in range(grouped_df.shape[0])]
    labels = np.array(grouped_df['error_array'].tolist())

    print(labels[0:10])
    print(len(features),labels.shape)

    # folders for storing the data features
    if not os.path.isdir(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"+str(config.assignment)+"_"+ category_values[0])):
        os.mkdir(os.path.join(current_dir, "../../data/prepared/DKTFeatures_"+str(config.assignment)+"_"+ category_values[0]))

    # create 8 folds of test and trainging set from two straftified techniques
    msss = MultilabelStratifiedShuffleSplit(n_splits=4, test_size=0.25, random_state=42)
    mskf = MultilabelStratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    # Split the training into validation and Training set
    msss_val = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)

    split_num=0
    print("3 sample features",features[:3])
    print("3 sample labels ",labels[:3])

    d = {}
    problems = sorted(pd.unique(filtered_df["problem_ID"]))
    problems_d = {k: v for (v, k) in enumerate(problems)}

    for train_index, test_index in msss.split(features, labels):
        # print("TRAIN:", train_index.tolist(), "TEST:", test_index)
        print("TRAIN:", len(train_index), "TEST:", len(test_index))
        train, test = grouped_df.drop(test_index.tolist()), grouped_df.drop(train_index.tolist())

        test_error_list = [int(item) for sublist1 in test['sorted_label'] for sublist2 in sublist1 for item in sublist2]
        train_error_list = [int(item) for sublist1 in train['sorted_label'] for sublist2 in sublist1 for item in sublist2]

        #get the percentage distirbution
        percentages = get_percentages(df_errors, train_error_list, test_error_list)
        plot_test_train_distribution(percentages, os.path.join(save_filepath,'test_train_distribution_msss_'+ str(split_num)))
        plot_error_distribution(train_error_list,os.path.join(save_filepath,'train_error_distribution_msss_' +  str(split_num)))
        plot_error_distribution(test_error_list,os.path.join(save_filepath,'test_error_distribution_msss_' + str(split_num)))

        np.save(os.path.join(current_dir,"../../data/prepared/DKTFeatures_" + str(config.assignment) +"_"+ category_values[0] + "/training_students.npy"),train['subject_ID'].tolist())
        np.save(os.path.join(current_dir,"../../data/prepared/DKTFeatures_" + str(config.assignment) +"_"+ category_values[0] + "/testing_students.npy"),test['subject_ID'].tolist())

        file_test = open(os.path.join(current_dir, "../../data/prepared/DKTFeatures_" + str(config.assignment) +"_"+ category_values[0] + "/test_firstatt_" + str(split_num) + ".csv"), "w")

        for s in test['subject_ID']:
            df = filtered_df[filtered_df["subject_ID"] == s]
            write_file(file_test,df,problems_d)


        #print("train_index",train_index)
        train.reset_index(drop=True, inplace=True)
        train['error_array'] = train['error_array'].apply(lambda x: np.array(x))
        array_list = np.array(train['error_array'].tolist())
        #print("train['error_array']",array_list)

        for train_sub_index, test_sub_index in msss_val.split(train['subject_ID'], array_list):
            print("TRAIN:", len(train_sub_index), "VAL:", len(test_sub_index))
          #  print("TRAIN:", train_sub_index, "VAL:", test_sub_index)
            train_sub, val = train.drop(test_sub_index.tolist()), train.drop(train_sub_index.tolist())

            file_train = open(os.path.join(current_dir,
                                          "../../data/prepared/DKTFeatures_" + str(config.assignment)
                                           +"_"+ category_values[0] + "/train_firstatt_" + str(split_num) + ".csv"), "w")
            for s in train_sub['subject_ID']:
                df = filtered_df[filtered_df["subject_ID"] == s]
                write_file(file_train,df,problems_d)

            file_val =  open(os.path.join(current_dir,
                                          "../../data/prepared/DKTFeatures_" + str(config.assignment)
                                          +"_"+ category_values[0] + "/val_firstatt_" + str(split_num) + ".csv"), "w")
            for s in val['subject_ID']:
                df = filtered_df[filtered_df["subject_ID"] == s]
                write_file(file_val, df, problems_d)

        split_num = split_num + 1

    #last four folds using the second strafied stratgy
    for train_index, test_index in mskf.split(features, labels):
        # print("TRAIN:", train_index.tolist(), "TEST:", test_index)
        print("TRAIN:", len(train_index), "TEST:", len(test_index))
        train, test = grouped_df.drop(test_index.tolist()), grouped_df.drop(train_index.tolist())

        test_error_list = [int(item) for sublist1 in test['sorted_label'] for sublist2 in sublist1 for item in sublist2]
        train_error_list = [int(item) for sublist1 in train['sorted_label'] for sublist2 in sublist1 for item in
                            sublist2]

        # get the percentage distirbution
        percentages = get_percentages(df_errors, train_error_list, test_error_list)
        plot_test_train_distribution(percentages,
                                     os.path.join(save_filepath, 'test_train_distribution_mskf_' + str(split_num)))
        plot_error_distribution(train_error_list,
                                os.path.join(save_filepath, 'train_error_distribution_mskf_' + str(split_num)))
        plot_error_distribution(test_error_list,
                                os.path.join(save_filepath, 'test_error_distribution_mskf_' + str(split_num)))

        np.save(os.path.join(current_dir,
                             "../../data/prepared/DKTFeatures_" + str(config.assignment) + "_" + category_values[
                                 0] + "/training_students.npy"), train['subject_ID'].tolist())
        np.save(os.path.join(current_dir,
                             "../../data/prepared/DKTFeatures_" + str(config.assignment) + "_" + category_values[
                                 0] + "/testing_students.npy"), test['subject_ID'].tolist())

        file_test = open(os.path.join(current_dir, "../../data/prepared/DKTFeatures_" + str(config.assignment) + "_" +
                                      category_values[0] + "/test_firstatt_" + str(split_num) + ".csv"), "w")

        for s in test['subject_ID']:
            df = filtered_df[filtered_df["subject_ID"] == s]
            print("the test df", df.shape)
            write_file(file_test, df, problems_d)

        # print("train_index",train_index)
        train.reset_index(drop=True, inplace=True)
        train['error_array'] = train['error_array'].apply(lambda x: np.array(x))
        array_list = np.array(train['error_array'].tolist())
        # print("train['error_array']",array_list)

        for train_sub_index, test_sub_index in msss_val.split(train['subject_ID'], array_list):
            print("TRAIN:", len(train_sub_index), "VAL:", len(test_sub_index))
            
            print("TRAIN:", train_sub_index, "VAL:", test_sub_index)
            train_sub, val = train.drop(test_sub_index.tolist()), train.drop(train_sub_index.tolist())

            file_train = open(os.path.join(current_dir,
                                           "../../data/prepared/DKTFeatures_" + str(config.assignment)
                                           + "_" + category_values[0] + "/train_firstatt_" + str(split_num) + ".csv"),
                              "w")
            for s in train_sub['subject_ID']:
                df = filtered_df[filtered_df["subject_ID"] == s]
                print("the train df", df.shape)
                write_file(file_train, df, problems_d)

            file_val = open(os.path.join(current_dir,
                                         "../../data/prepared/DKTFeatures_" + str(config.assignment)
                                         + "_" + category_values[0] + "/val_firstatt_" + str(split_num) + ".csv"), "w")
            for s in val['subject_ID']:
                df = filtered_df[filtered_df["subject_ID"] == s]
                write_file(file_val, df, problems_d)
                print("the val df", df.shape)
   
        split_num = split_num + 1
   
    print("done saving the files", split_num)

if __name__ == '__main__':
    config = Config()
    if not os.path.isdir(os.path.join(current_dir, "../../data/prepared/errors/" + str(config.assignment))):
        os.mkdir(os.path.join(current_dir, "../../data/prepared/errors/" + str(config.assignment)))

    save_filepath = os.path.join(current_dir, "../../data/prepared/errors/"+ str(config.assignment))

    # write for overall, head, medium and tail for DKT features 439 and saving all needed data
    category=["overall_medium"]#,"head","medium","tail"]
    min=[400]#,501,101,10] minimum count
    max=[10000]#,6000,500,100] maximum count
    for i in range(len(category)):
        filepath = os.path.join(save_filepath, category[i])
        if not os.path.isdir(filepath):
            os.mkdir(filepath)
        create_data_folds(config,filepath,[category[i],min[i],max[i]])
