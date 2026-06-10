import pandas as pd
from functools import reduce
import itertools
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
def get_subject_ids(file_path,assignment ):
    subject_ids = set()
    complete_path = os.path.join(current_dir,"../../data1/prepared/DKTFeatures_" + str(assignment)+ "_general_all/" + file_path[0])
    with open(complete_path, 'r') as file:
            for sub, lent, css, ques, ans, err in itertools.zip_longest(*[file] * 6):
                sub = sub.strip().strip(',')
                subject_ids.add(sub)
    return subject_ids

def filter_subjects(assignment, all_assignments, split_paths, position):
    # Get subject_ids for the current assignment and split
    path = split_paths[assignment][position]
    current_ids = get_subject_ids([path],assignment)
    # Get subject_ids for all other assignments (all splits)
    other_ids = []
    for a in all_assignments:
        if a != assignment:
            ids = set()
            for split_file in split_paths[a]:
                ids.update(get_subject_ids([split_file], a))
            other_ids.append(ids)
    # Keep only subject_ids present in all other assignments
    filtered_ids = current_ids.intersection(*other_ids)
    return filtered_ids

# Example usage
assignments = [439, 487, 492, 494, 502]
split_paths = {
    439: ['train_firstatt_4.csv', 'val_firstatt_4.csv', 'test_set.csv'],
    487: ['train_firstatt_4.csv', 'val_firstatt_4.csv', 'test_set.csv'],
    492: ['train_firstatt_4.csv', 'val_firstatt_4.csv', 'test_set.csv'],
    494: ['train_firstatt_4.csv', 'val_firstatt_4.csv', 'test_set.csv'],
    502: ['train_firstatt_4.csv', 'val_firstatt_4.csv', 'test_set.csv'],
}

# For assignment 1
assID = 502
position = 2 # 2 for test, 0 for train, 1 for validation
test_ids = filter_subjects(assID, assignments, {k: split_paths[k] for k in assignments},2)  # test split only
train_ids = filter_subjects(assID, assignments, {k: split_paths[k] for k in assignments},0) # train split only
val_ids = filter_subjects(assID, assignments, {k: split_paths[k] for k in assignments},1)   # val split only

print(f"Filtered subject IDs for assignment {assID}:")
print(f"Test IDs: {len(test_ids)}, Train IDs: {len(train_ids)}, Validation IDs: {len(val_ids)}")

# Save results
pd.DataFrame({'subject_id': list(test_ids)}).to_csv(os.path.join(current_dir,"../../data1/prepared/DKTFeatures_" + str(assID)+ "_general_all/test_filtered.csv"), index=False)
pd.DataFrame({'subject_id': list(train_ids)}).to_csv(os.path.join(current_dir,"../../data1/prepared/DKTFeatures_" + str(assID)+ "_general_all/train_filtered.csv"), index=False)
pd.DataFrame({'subject_id': list(val_ids)}).to_csv(os.path.join(current_dir,"../../data1/prepared/DKTFeatures_" + str(assID)+ "_general_all/val_filtered.csv"), index=False)