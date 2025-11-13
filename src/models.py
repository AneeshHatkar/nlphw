import torch
import torch.nn as nn

class RNNClassifier(nn.Module):
    """
    A flexible classifier supporting:
    - vanilla RNN
    - LSTM
    - Bidirectional LSTM
    - different activations (ReLU, Tanh, Sigmoid)
    """

    def __init__(
        self,
        vocab_size,
        embed_dim=100,
        hidden_size=64,
        num_layers=2,
        dropout=0.5,
        architecture="lstm",     # rnn / lstm / bilstm
        activation="relu"        # relu / tanh / sigmoid
    ):
        super().__init__()

        self.architecture = architecture.lower()
        self.activation_name = activation.lower()

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # RNN / LSTM / BiLSTM
        bidirectional = False
        if self.architecture == "rnn":
            self.rnn = nn.RNN(
                embed_dim,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0
            )

        elif self.architecture == "lstm":
            self.rnn = nn.LSTM(
                embed_dim,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0
            )

        elif self.architecture == "bilstm":
            self.rnn = nn.LSTM(
                embed_dim,
                hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=True
            )
            bidirectional = True

        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        self.bidirectional = bidirectional
        rnn_output_dim = hidden_size * (2 if bidirectional else 1)

        # Activation choices

        if self.activation_name == "relu":
            self.activation = nn.ReLU()
        elif self.activation_name == "tanh":
            self.activation = nn.Tanh()
        elif self.activation_name == "sigmoid":
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation: {activation}")


        # Classification layer
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(rnn_output_dim, 1)
        )

        # Final probability
        self.out_sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq_len, embed_dim)

        if isinstance(self.rnn, nn.LSTM):
            output, (h_n, c_n) = self.rnn(emb)
        else:
            output, h_n = self.rnn(emb)

        # h_n: (num_layers * directions, batch, hidden_size)

        if self.bidirectional:
            # last forward + last backward state
            last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            last_hidden = h_n[-1]

        # activation (ReLU / Tanh / Sigmoid)
        activated = self.activation(last_hidden)

        # classification
        logits = self.fc(activated).squeeze(1)
        probs = self.out_sigmoid(logits)

        return probs
