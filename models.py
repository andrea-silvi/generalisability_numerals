"""The two modules used in the paper.

The speaker is the identity: numerals reach the listener unchanged. The
listener is the LSTM with a Gaussian output head whose standard deviation
decays over training (Section 3.2).
"""

from torch import nn
import torch
from torch.nn.utils.rnn import pack_padded_sequence


class SpeakerDeterministic(nn.Module):
    # it just returns the input as is
    def __init__(self):
        super(SpeakerDeterministic, self).__init__()
    def forward(self, x, lengths):
        return x


class ListenerGaussianVarianceDeterministic(nn.Module):
    def __init__(self, lexicon_size, without_combinators, hidden_size=128):
        super(ListenerGaussianVarianceDeterministic, self).__init__()
        n_extra_char = 0 if without_combinators else 4
        # 1. Embeddings (Keep dim small to punish large vocabularies!)
        self.embed = nn.Embedding(lexicon_size + n_extra_char + 1, 5)
        
        # 2. LSTM Processor
        self.lstm = nn.LSTM(input_size=5, hidden_size=hidden_size, batch_first=True)
        
        # 3. Output head: predicts the mean (the estimated number).
        # The standard deviation is not learned; it follows the decay schedule below.
        self.mu_head = nn.Linear(hidden_size, 1)
        self.max_sigma = 0.15
        self.min_sigma = 0.01
        self.decay_steps = 10000
        nn.init.uniform_(self.mu_head.weight, -1.0, 1.0)

    def forward(self, x, lengths, epoch, tot_epochs):
        # Embed and Pack
        x = self.embed(x)
        x = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        
        _, (hx, _) = self.lstm(x)
        hidden = hx[-1]
        
        # Predicted Mean (Sigmoid forces output to 0.0-1.0 range)
        # We assume targets are normalized to 0-1 (e.g., Target 87 becomes 0.87)
        mu = torch.sigmoid(self.mu_head(hidden))
        # Scale to range [-0.1, 1.1] so 0.0 and 1.0 are easy to reach
        mu = mu * 1.2 - 0.1
        sigma = max(self.min_sigma, self.max_sigma - (epoch / self.decay_steps) * (self.max_sigma - self.min_sigma))

        # make sigma a tensor like mu
        sigma = torch.full_like(mu, sigma)

        return mu.squeeze(), sigma.squeeze()
