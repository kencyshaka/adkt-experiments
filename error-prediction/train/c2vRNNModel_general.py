# -*- coding: utf-8 -*-
# Inspired by jarvis.zhang

import torch
import torch.nn as nn


class c2vRNNModel(nn.Module):
    def __init__(self, config, input_dim, hidden_dim, layer_dim, output_dim, node_count, path_count,
                 device):
        super(c2vRNNModel, self).__init__()

        self.embed_nodes = nn.Embedding(node_count + 2, 100)  # adding unk and end
        self.embed_paths = nn.Embedding(path_count + 2, 100)  # adding unk and end
        self.embed_dropout = nn.Dropout(0.2)
        self.path_transformation_layer = nn.Linear(input_dim + 300, input_dim + 300)
        self.attention_layer = nn.Linear(input_dim + 300, 1)
        #         self.feature_layer = nn.Linear(300,10)
        self.prediction_layer = nn.Linear(input_dim + 300, 1)
        self.attention_softmax = nn.Softmax(dim=1)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.output_dim = output_dim

        input_dimensions = self.input_dim

        if config.use_code:
            input_dimensions += input_dim + config.MAX_CODE_LEN * 3
        if config.use_reference:
            input_dimensions += config.Reference_LEN
        if config.use_problem:
            input_dimensions += config.MAX_QUESTION_LEN_partI + config.MAX_QUESTION_LEN_partII
        if config.use_errorIDs:
            input_dimensions += self.output_dim

        self.rnn = nn.LSTM(input_dimensions,
                           hidden_dim,
                           layer_dim,
                           batch_first=True)

        if config.train_errors_only:
            self.output_dim -= 1

        self.fc = nn.Linear(self.hidden_dim, self.output_dim)
        self.dropout = nn.Dropout(p=0.1)
        self.sig = nn.Sigmoid()
        self.device = device
        self.config = config

        print("the models predicts errors that are ", self.output_dim)

    def forward(self, x, evaluating=False):  # shape of input: [batch_size, length, input_dimensions]

        # h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim, device=self.device)

        # correctness vector
        rnn_first_part = x[:, :, :self.input_dim]  # (b,l,2q)

        

        # question vector
        question_vectors = x[:, :, self.input_dim : self.input_dim 
                                                    + self.config.MAX_QUESTION_LEN_partI
                                                    + self.config.MAX_QUESTION_LEN_partII]  # (b,l,q_embedds)

        # reference vector
        
        # errorID vector
        errorID_vectors = x[:, :, self.input_dim
                                  + self.config.MAX_QUESTION_LEN_partI
                                  + self.config.MAX_QUESTION_LEN_partII
                                  :]  # (b,l,errorID_embedds)

        rnn_input = rnn_first_part

        
        if self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, question_vectors), dim=2)
        if self.config.use_errorIDs:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors), dim=2)

        if self.config.use_errorIDs and self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, question_vectors), dim=2)

        #print("the model input feature", rnn_input.shape)

        out, hn = self.rnn(rnn_input)  # shape of out: [batch_size, length, hidden_size]
        #         out, hn = self.rnn(x, h0)  # shape of out: [batch_size, length, hidden_size]
        #         res = self.sig(self.fc(self.dropout(out)))  # shape of res: [batch_size, length, question]
        res = self.sig(self.fc(out))  # shape of res: [batch_size, length, question]
        # print(res)
        # print(res.shape)

        return res
    

    def get_path_unk(self, b, l , c,tens):
        for i in range(b):
            for j in range(l):
                for k in range(c):
                    if tens[i, j, k] > 33577:
                        # print(f"Value at ({i}, {j}, {k}): {tens[i, j, k]}")
                        tens[i, j, k] = 33576
        return tens


    def get_node_unk(self, b, l , c,tens):
        for i in range(b):
            for j in range(l):
                for k in range(c):
                    if tens[i, j, k] > 493:
                        # print(f"Value at ({i}, {j}, {k}): {tens[i, j, k]}")
                        tens[i, j, k] = 492
        return tens
