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

        # code vector
        rnn_attention_part = torch.stack([rnn_first_part] * self.config.MAX_CODE_LEN, dim=-2)  # (b,l,c,2q)

        c2v_input = x[:, :, self.input_dim:self.config.MAX_CODE_LEN * 3 + self.input_dim].reshape(x.size(0), x.size(1),
                                                                                                  self.config.MAX_CODE_LEN,
                                                                                                  3).long()  # (b,l,c,3)

        starting_node_index = c2v_input[:, :, :, 0]  # (b,l,c,1)
        ending_node_index = c2v_input[:, :, :, 2]  # (b,l,c,1)
        path_index = c2v_input[:, :, :, 1]  # (b,l,c,1)
        # print("starting_node_index",starting_node_index.shape)
        if self.config.transfer_learning:
            path_index = self.get_path_unk(path_index.shape[0], path_index.shape[1], path_index.shape[2], path_index)
            starting_node_index = self.get_node_unk(starting_node_index.shape[0], starting_node_index.shape[1], starting_node_index.shape[2], starting_node_index)
            ending_node_index = self.get_node_unk(ending_node_index.shape[0], ending_node_index.shape[1], ending_node_index.shape[2], ending_node_index)

        starting_node_embed = self.embed_nodes(starting_node_index)  # (b,l,c,1) -> (b,l,c,ne)
        ending_node_embed = self.embed_nodes(ending_node_index)  # (b,l,c,1) -> (b,l,c,ne)
        path_embed = self.embed_paths(path_index)  # (b,l,c,1) -> (b,l,c,pe)

        full_embed = torch.cat((starting_node_embed, ending_node_embed, path_embed, rnn_attention_part),
                               dim=3)  # (b,l,c,2ne+pe+q)

        if not evaluating:
            full_embed = self.embed_dropout(full_embed)  # (b,l,c,2ne+pe+2q)

        full_embed_transformed = torch.tanh(self.path_transformation_layer(full_embed))  # (b,l,c,2ne+pe+2q)
        context_weights = self.attention_layer(full_embed_transformed)  # (b,l,c,1)
        attention_weights = self.attention_softmax(context_weights)  # (b,l,c,1)
        code_vectors = torch.sum(torch.mul(full_embed, attention_weights), dim=2)  # (b,l,2ne+pe+2q)

        # question vector
        question_vectors = x[:, :, self.config.MAX_CODE_LEN * 3 + self.input_dim: self.config.MAX_CODE_LEN * 3
                                                                                  + self.input_dim
                                                                                  + self.config.MAX_QUESTION_LEN_partI
                                                                                  + self.config.MAX_QUESTION_LEN_partII]  # (b,l,q_embedds)

        # reference vector
        reference_vectors = x[:, :, self.config.MAX_CODE_LEN * 3
                                    + self.input_dim
                                    + self.config.MAX_QUESTION_LEN_partI
                                    + self.config.MAX_QUESTION_LEN_partII: self.config.MAX_CODE_LEN * 3
                                                                           + self.input_dim
                                                                           + self.config.MAX_QUESTION_LEN_partI
                                                                           + self.config.MAX_QUESTION_LEN_partII
                                                                           + self.config.Reference_LEN]  # (b,l,reference_embedds)

        # errorID vector
        errorID_vectors = x[:, :, self.config.MAX_CODE_LEN * 3
                                  + self.input_dim
                                  + self.config.MAX_QUESTION_LEN_partI
                                  + self.config.MAX_QUESTION_LEN_partII
                                  + self.config.Reference_LEN:]  # (b,l,errorID_embedds)

        rnn_input = rnn_first_part

        if self.config.use_code:
            rnn_input = torch.cat((rnn_first_part, code_vectors), dim=2)
        if self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, question_vectors), dim=2)
        if self.config.use_errorIDs:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors), dim=2)
        if self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, reference_vectors), dim=2)

        if self.config.use_code and self.config.use_errorIDs:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, code_vectors), dim=2)
        if self.config.use_code and self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, reference_vectors, code_vectors), dim=2)
        if self.config.use_code and self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, question_vectors, code_vectors), dim=2)
        if self.config.use_errorIDs and self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, question_vectors), dim=2)
        if self.config.use_errorIDs and self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, reference_vectors), dim=2)
        if self.config.use_problem and self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, reference_vectors, question_vectors), dim=2)

        if self.config.use_code and self.config.use_errorIDs and self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, question_vectors, code_vectors), dim=2)
        if self.config.use_code and self.config.use_errorIDs and self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, reference_vectors, code_vectors), dim=2)
        if self.config.use_code and self.config.use_problem and self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, reference_vectors, question_vectors, code_vectors), dim=2)
        if self.config.use_errorIDs and self.config.use_problem and self.config.use_reference:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, reference_vectors, question_vectors), dim=2)

        if self.config.use_code and self.config.use_errorIDs and self.config.use_reference and self.config.use_problem:
            rnn_input = torch.cat((rnn_first_part, errorID_vectors, reference_vectors, question_vectors, code_vectors),
                                  dim=2)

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
