import numpy as np
import itertools
import pandas as pd
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, '..')  # Adjust the number of '..' as per your file structure
sys.path.append(src_dir)
from src.config import Config
from collections import Counter


def create_word_index_table(vocab):
    """
    Creating word to index table
    Input:
    vocab: list. The list of the node vocabulary

    """
    ixtoword = {}
    # period at the end of the sentence. make first dimension be end token
    ixtoword[0] = 'END'
    ixtoword[1] = 'UNK'
    wordtoix = {}
    wordtoix['END'] = 0
    wordtoix['UNK'] = 1
    ix = 2
    for w in vocab:
        wordtoix[w] = ix
        ixtoword[ix] = w
        ix += 1
    return wordtoix, ixtoword

def convert_to_idx(sample, node_word_index, path_word_index):
    """
    Converting to the index 
    Input:
    sample: list. One single training sample, which is a code, represented as a list of neighborhoods.
    node_word_index: dict. The node to word index dictionary.
    path_word_index: dict. The path to word index dictionary.

    """
    sample_index = []
    for line in sample:
        components = line.split(",")
        if len(components) > 2:
            if components[0] in node_word_index:
                starting_node = node_word_index[components[0]]
            else:
                starting_node = node_word_index['UNK']
            if components[1] in path_word_index:
                path = path_word_index[components[1]]
            else:
                path = path_word_index['UNK']
            if components[2] in node_word_index:
                ending_node = node_word_index[components[2]]
            else:
                ending_node = node_word_index['UNK']

        sample_index.append([starting_node,path,ending_node])
    return sample_index


class data_reader():
    def __init__(self, config, fold, train_path, val_path, test_path, maxstep, numofques, ErrorID_LEN):
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.maxstep = maxstep
        self.numofques = numofques
        self.config = config
        self.fold = fold
        self.ErrorID_LEN = ErrorID_LEN
        error_indices_df = pd.read_csv(os.path.join(current_dir, '../../data_general/error_indices.csv'))
        self.error_indices = error_indices_df.set_index('key')['value'].to_dict()

        print(f"train_path: {self.train_path} and the maxstep is {self.maxstep} and numofques is {self.numofques}")
        print(f"test_path: {self.test_path}")
    def get_data(self, file_path):
        config = self.config
        # print("current_dir",current_dir)
        data = []
        if "test" in file_path.lower():
            category = "test"
        elif "val" in file_path.lower():
            category = "val"
        else:
            category = "train"
        """
        code_df = pd.read_csv(os.path.join(current_dir,"../../data/prepared/DKTFeatures_"+str(config.assignment)+"_"+str(config.data_category)+"/labeled_paths.tsv"),sep="\t")
        training_students = np.load(os.path.join(current_dir,"../../data/prepared/DKTFeatures_"+str(config.assignment)+"_"+str(config.data_category)+"/training_students.npy"),allow_pickle=True)
        all_training_code = code_df[code_df['subject_ID'].isin(training_students)]['RawASTPath']
        separated_code = []
        for code in all_training_code:
            if type(code) == str:
                separated_code.append(code.split("@"))

        node_hist = {}
        path_hist = {}
        starting_nodes = []
        path = []
        ending_nodes = []

        for paths in separated_code:
            if config.assignment == 487 :
                for p in paths:
                    if len(p.split(",")) > 2:
                        starting_nodes.append(p.split(",")[0])
                        path.append(p.split(",")[1])
                        ending_nodes.append(p.split(",")[2])
            else:
                starting_nodes = [p.split(",")[0] for p in paths]
                path = [p.split(",")[1] for p in paths]
                ending_nodes = [p.split(",")[2] for p in paths]

            nodes = starting_nodes + ending_nodes
            for n in nodes:
                if not n in node_hist:
                    node_hist[n] = 1
                else:
                    node_hist[n] += 1
            for p in path:
                if not p in path_hist:
                    path_hist[p] = 1
                else:
                    path_hist[p] += 1

        node_count = len(node_hist)
        path_count = len(path_hist)

        if config.assignment == 487:
            np.save(os.path.join(current_dir,"../../data/prepared/DKTFeatures_"+str(config.assignment)+"_"+str(config.data_category)+"/np_counts_"+str(self.fold)+".npy"), [node_count, path_count])
        else:
            print("node_count, path_count]",[node_count, path_count])
            np.save(os.path.join(current_dir,"../../data/prepared/DKTFeatures_"+str(config.assignment)+"_"+str(config.data_category)+"/np_counts.npy"), [node_count, path_count])

        # small 123
        # then abandon, for node and path
        valid_node = [node for node, count in node_hist.items()]
        valid_path = [path for path, count in path_hist.items()]

        # create ixtoword and wordtoix lists
        node_word_index, node_index_word = create_word_index_table(valid_node)
        path_word_index, path_index_word = create_word_index_table(valid_path)
        """
        # get the question embeddings

        # part I question embeddings from the GPT-2
        question_embeddings = pd.read_csv(os.path.join(current_dir, '../../data_general/question_embeddings.csv'))
        print(f'shape of the question embeddings {question_embeddings.shape}, {question_embeddings.columns}')

        # part II question embeddings from the bipartite graph embeddings
        embed_data = np.load(os.path.join(current_dir, '../../data/prepared/question/embedding/embedding_'+config.embedds_type+'.npz'))
        _, _, pre_pro_embed = embed_data['pro_repre'], embed_data['skill_repre'], embed_data['pro_final_repre']
        print(f'shape of the embeds {pre_pro_embed.shape}, {pre_pro_embed.dtype}')

        error_list = []
        samples_num = 0
        count = 0
        assignment = self.config.assignment
        print("assignment in data reader", assignment)
        with open(file_path, 'r') as file:
            for id, lent, css, ques, ans, err in itertools.zip_longest(*[file] * 6):
                lent = int(lent.strip().strip(','))
                ques = [int(q) for q in ques.strip().strip(',').split(',')]
                ans = [int(a) for a in ans.strip().strip(',').split(',')]
                css = [cs for cs in css.strip().strip(',').split(',')]
                err = [er for er in err.strip().strip(',').split(',')]

                # temp = np.zeros(shape=[self.maxstep, 2 * self.numofques+MAX_CODE_LEN*3]) # Skill DKT #1, original
                
                if lent > 0:

                    # Set maxstep to 300 for test category, else use self.maxstep
                    step_limit = 300 if category == "test" else self.maxstep
                    temp = np.zeros(shape=[step_limit, 2 * self.numofques
                                            + self.config.MAX_QUESTION_LEN_partI
                                            + self.config.MAX_QUESTION_LEN_partII
                                            + self.ErrorID_LEN
                                            ])
                    # Assignment-specific history slicing
                    if category == "test":
                        steps = min(lent, step_limit)
                    else:
                        if assignment == 439:
                            steps = min(lent, 50)
                        elif assignment == 487:
                            steps = min(lent, 100)
                        elif assignment in [492, 494, 502]:
                            steps = min(lent, self.maxstep)
                        else:
                            steps = min(lent, self.maxstep)

                    # print("steps---------", steps)    
                    extra = step_limit - steps
                    ques = ques[-steps:]
                    ans = ans[-steps:]
                    css = css[-steps:]
                    err = err[-steps:]


                    samples_num += steps
                    for j in range(steps):

                        # Adding the correctness vector
                        if ans[j] == 1:
                            temp[j+extra][ques[j]] = 1
                        else:
                            temp[j+extra][ques[j] + self.numofques] = 1

                        # extract the code vector of other embeddings
                        '''
                        filtered_df = code_df[code_df['CodeStateID'] == css[j]]
                        if len(filtered_df) > 0:
                            features = filtered_df['embedding'].values[0]
                            # Remove the square brackets and split the string by whitespace
                            features = features.strip("[]").split()
    
                            # Convert each value from string to float
                            features = [float(val) for val in features]
    
                        else:
                            count = count+1
                            #print("no match")
                            continue
                           
                        features = code_df[code_df['CodeStateID'] == css[j]]['embedding'].values[0]
    
                        #meant to stop here
                        code = code_df[code_df['CodeStateID']==css[j]]['RawASTPath'].iloc[0]
                        if type(code) == str:
                            code_paths = code.split("@")
                            raw_features = convert_to_idx(code_paths, node_word_index, path_word_index)
                            if len(raw_features) < self.config.MAX_CODE_LEN:
                                raw_features += [[0,0,0]]*(self.config.MAX_CODE_LEN - len(raw_features))
                            else:
                                raw_features = raw_features[:self.config.MAX_CODE_LEN]

                            features = np.array(raw_features).reshape(-1, self.config.MAX_CODE_LEN*3)

                            temp[j+extra][2*self.numofques: self.config.MAX_CODE_LEN*3 + 2*self.numofques] = features  #[20:320]
                        '''
                        # extract the question vector
                        if self.config.MAX_QUESTION_LEN_partI > 0 and self.config.MAX_QUESTION_LEN_partII > 0:
                            # extract the question embeddings for Part I GPT_2
                            question_embedding = question_embeddings.loc[question_embeddings['ProblemID'] == ques[j], 'prompt-embedding']
                            question_embedding = question_embedding[ques[j]]
                            values_str = question_embedding[question_embedding.index('[') + 1:question_embedding.index(']')]

                            question_embeds_partI = [float(val.strip()) for val in values_str.split(',')] # Split the values by comma and remove any leading/trailing whitespace
                            question_embeds_partI = np.array(question_embeds_partI).reshape(1,self.config.MAX_QUESTION_LEN_partI)

                            # extract the question embeddings for Part II bipartite
                            question_embeds_partII = pre_pro_embed[ques[j]]
                            question_embeds_partII = question_embeds_partII.reshape(1,self.config.MAX_QUESTION_LEN_partII)

                            question_embeds = np.concatenate((question_embeds_partI, question_embeds_partII), axis=1)

                        elif self.config.MAX_QUESTION_LEN_partII == 0 and self.config.MAX_QUESTION_LEN_partI > 0:
                            # extract the question embeddings for Part I GPT_2
                            question_embedding = question_embeddings.loc[question_embeddings['ProblemID'] == ques[j], 'prompt-embedding']
                            question_embedding = question_embedding[ques[j]]
                            values_str = question_embedding[question_embedding.index('[') + 1:question_embedding.index(']')]

                            question_embeds_partI = [float(val.strip()) for val in values_str.split(',')] # Split the values by comma and remove any leading/trailing whitespace
                            question_embeds = np.array(question_embeds_partI).reshape(1,self.config.MAX_QUESTION_LEN_partI)

                        elif self.config.MAX_QUESTION_LEN_partII > 0 and self.config.MAX_QUESTION_LEN_partI == 0:

                            # extract the question embeddings for Part II bipartite
                            question_embeds_partII = pre_pro_embed[ques[j]]
                            question_embeds = question_embeds_partII.reshape(1,self.config.MAX_QUESTION_LEN_partII)

                        section_two_question = self.config.MAX_QUESTION_LEN_partI + self.config.MAX_QUESTION_LEN_partII + 2*self.numofques #+ self.config.MAX_CODE_LEN*3 + 2*self.numofques
                        temp[j+extra][2*self.numofques: section_two_question ] = question_embeds    #[320: 1216]

                        """
                        # extract the reference embeddings
                        reference_embeds = question_embeddings.loc[question_embeddings['ProblemID'] == ques[j], 'reference-embedding']
                        reference_embeds = reference_embeds[ques[j]]
                        values_str = reference_embeds[reference_embeds.index('[') + 1:reference_embeds.index(']')]
                        reference_embeds = [float(val.strip()) for val in values_str.split(',')] # Split the values by comma and remove any leading/trailing whitespace
                        reference_embeds = np.array(reference_embeds).reshape(1,self.config.Reference_LEN)

                        section_two_reference = self.config.Reference_LEN + section_two_question
                        temp[j+extra][section_two_question: section_two_reference] = reference_embeds   #[1216: 1216+200]
                        """
                        # extract error embeddings
                        errorID_embeds = self.get_errorID_embeddings(err[j])
                        temp[j + extra][section_two_question:] = errorID_embeds

                    data.append(temp.tolist())
                    #print("the data is ", len(data))

                    error_list = self.get_error_list(err, error_list)
                    count += 1
                    # if count == 16:
                    #     break
           # print(f'Loaded data from {file_path}')
            print(f'done: {str(np.array(data).shape)}, samples_num: {samples_num}, errors: {len(error_list)}')

        return data, error_list, samples_num

    def get_error_list(self,error_values, new_list):

        for value in error_values:
            if '_' in value:
                split_values = value.split('_')
                unique_split_values = list(set(split_values))
                new_list.extend(unique_split_values)
            else:
                new_list.append(value)

        return new_list

    def get_errorID_embeddings(self, error):

        if '_' in error:
            error_ids = [int(id) for id in error.split('_')]
        else:
            error_ids = [error]

        # Remove duplicates and convert the error_labels to follow the names from the dictionary error_indices
        error_ids = list(set(error_ids))
        error_ids = [self.error_indices.get(int(id), None) for id in error_ids]

        # if self.config.train_errors_only:
        #   error_ids = [self.error_indices.get(int(id), None) - 1 for id in error_ids]

        # Create a vector of size 84 with 1s at the specified indices
        vector_size = self.ErrorID_LEN
        vector = np.zeros((1, vector_size))
        vector[0, error_ids] = 1

        return vector

    def get_train_data(self):
        train_data, train_error_list,train_num = self.get_data(self.train_path)
        val_data, val_error_list, val_num = self.get_data(self.val_path)
        
        if self.config.train_with_val:
            print('loading train and validation data...', self.train_path, self.val_path)
            label_counts = Counter(train_error_list+val_error_list)
            sorted_label_counts = sorted(label_counts.items(), key=lambda x: int(x[0]))
            samples_per_class = [count for _, count in sorted_label_counts]

            return np.array(train_data+val_data), samples_per_class, train_num+val_num

        else:
            print('loading train data only...', self.train_path, self.val_path)
            label_counts = Counter(train_error_list)
            sorted_label_counts = sorted(label_counts.items(), key=lambda x: int(x[0]))
            samples_per_class = [count for _, count in sorted_label_counts]
            return np.array(train_data), samples_per_class,train_num

    def get_val_data(self):
        print('loading validation data...',self.val_path)
        val_data, val_error_list, val_num = self.get_data(self.val_path)
       
        label_counts = Counter(val_error_list)
        sorted_label_counts = sorted(label_counts.items(), key=lambda x: int(x[0]))
        samples_per_class = [count for _, count in sorted_label_counts]

        return np.array(val_data), samples_per_class, val_num

    def get_test_data(self):
        print('loading test data...', self.test_path)
        test_data, test_error_list, test_num = self.get_data(self.test_path)
      
        label_counts = Counter(test_error_list)
        sorted_label_counts = sorted(label_counts.items(), key=lambda x: int(x[0]))
        samples_per_class = [count for _, count in sorted_label_counts]

        return np.array(test_data), samples_per_class, test_num

