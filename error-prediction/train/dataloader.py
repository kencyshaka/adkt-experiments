import torch
import os
import torch.utils.data as Data
from readdata import data_reader
current_dir = os.path.dirname(os.path.abspath(__file__))


def get_data_loader(config, num_of_questions, max_step, fold, ErrorID_LEN):
    if config.general:
        handle = data_reader(config, fold, os.path.join(current_dir, f'../../data_general/DKTFeatures_439/Fall/fold_{fold}/train_{config.assignment}_set.csv'),
                                os.path.join(current_dir, f'../../data_general/DKTFeatures_439/Fall/fold_{fold}/val_{config.assignment}_set.csv'),
                                os.path.join(current_dir, f'../../data_general/DKTFeatures_439/Fall/fold_{fold}/test_502_set.csv'),
                                max_step,
                                num_of_questions,
                                ErrorID_LEN)
    else:
        handle = data_reader(config, fold,
                         os.path.join(current_dir, '../../data/prepared/DKTFeatures_' + str(config.assignment) +"_" +str(config.data_category) + '/train_firstatt_' + str(fold) + '.csv'),
                         os.path.join(current_dir, '../../data/prepared/DKTFeatures_' + str(config.assignment) +"_" +str(config.data_category) + '/val_firstatt_' + str(fold) + '.csv'),
                         os.path.join(current_dir, '../../data/prepared/DKTFeatures_' + str(config.assignment) +"_" +str(config.data_category) + '/test_set.csv'), max_step, num_of_questions, ErrorID_LEN)

    data_train, train_samples_per_class, train_num = handle.get_train_data()
    dtrain = torch.tensor(data_train.astype(float).tolist(), dtype=torch.float32)

    data_val, val_samples_per_class, val_num = handle.get_val_data()
    dval = torch.tensor(data_val.astype(float).tolist(), dtype=torch.float32)

    data_test, test_samples_per_class, test_num = handle.get_test_data()
    dtest = torch.tensor(data_test.astype(float).tolist(), dtype=torch.float32)

    train_loader = Data.DataLoader(dtrain, batch_size=config.bs, shuffle=True)
    val_loader = Data.DataLoader(dval, batch_size=config.bs, shuffle=False)
    test_loader = Data.DataLoader(dtest, batch_size=config.bs, shuffle=False)

    return train_loader, val_loader, test_loader, [train_samples_per_class,val_samples_per_class,test_samples_per_class],[train_num, val_num, test_num]


def get_test_loader(config, num_of_questions, max_step, fold, ErrorID_LEN):
    if config.general:
        test_file = os.path.join(current_dir, f'../../data_general/DKTFeatures_439/Fall/fold_{fold}/test_502_set.csv')
        if config.cold_start == 'problem':
            test_file = os.path.join(current_dir, f'../../data_general/DKTFeatures_439/test_502_set_problem.csv')
        handle = data_reader(config, fold, os.path.join(current_dir, f'../../data_general/DKTFeatures_439/Fall/fold_{fold}/train_{config.assignment}_set.csv'),
                                os.path.join(current_dir, f'../../data_general/DKTFeatures_439/Fall/fold_{fold}/val_{config.assignment}_set.csv'),
                                test_file,
                                150, # max_step,
                                num_of_questions,
                                ErrorID_LEN)
    else:
        handle = data_reader(config, fold,
                         os.path.join(current_dir, '../../data/prepared/DKTFeatures_' + str(config.assignment) +"_" +str(config.data_category) + '/train_firstatt_' + str(fold) + '.csv'),
                         os.path.join(current_dir, '../../data/prepared/DKTFeatures_' + str(config.assignment) +"_" +str(config.data_category) + '/val_firstatt_' + str(fold) + '.csv'),
                         os.path.join(current_dir, '../../data/prepared/DKTFeatures_' + str(config.assignment) +"_" +str(config.data_category) + '/test_set.csv'), max_step,
                         num_of_questions, ErrorID_LEN)

    # dtest = torch.tensor(handle.get_test_data().astype(float).tolist(), dtype=torch.float32)

    data_test, test_samples_per_class,test_num = handle.get_test_data()
    dtest = torch.tensor(data_test.astype(float).tolist(), dtype=torch.float32)

    test_loader = Data.DataLoader(dtest, batch_size=config.bs, shuffle=False)

    return test_loader

