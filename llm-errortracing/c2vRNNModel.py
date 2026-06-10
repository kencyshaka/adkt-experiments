import torch
import torch.nn as nn


class c2vRNNModel(nn.Module):
    def __init__(self, config, input_dim, hidden_dim, layer_dim, output_dim, node_count, path_count,device):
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

        input_dimensions = input_dim

        self.rnn = nn.LSTM(input_dimensions,
                           hidden_dim,
                           layer_dim,
                           batch_first=True)

        self.fc = nn.Linear(self.hidden_dim, self.output_dim)
        self.dropout = nn.Dropout(p=0.1)
        self.sig = nn.Sigmoid()
        self.device = device
        self.config = config

    def forward(self, x):  # shape of input: [batch_size, length, input_dimensions]

        # h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim, device=self.device)

        # correctness vector
        rnn_input = x[:, :, :self.input_dim]  # (b,l,2q)
        # print("the okt input feature", rnn_input.shape)
        out, hn = self.rnn(rnn_input)  # shape of out: [batch_size, length, hidden_size]
        #         out, hn = self.rnn(x, h0)  # shape of out: [batch_size, length, hidden_size]
        #         res = self.sig(self.fc(self.dropout(out)))  # shape of res: [batch_size, length, question]
        res = self.sig(self.fc(out))  # shape of res: [batch_size, length, question]
        # print(res)
        # print(res.shape)

        return res

