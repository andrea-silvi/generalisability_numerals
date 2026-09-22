import torch
from torch.utils.data import Dataset, Sampler

normalise = lambda my_vals: [x/sum(my_vals) for x in my_vals]

class NumeralsDataset(Dataset):
    def __init__(self, data, labels, lengths, numeral_range, prob_distribution=False, number_of_passes=1):
        self.data = data
        self.labels = labels
        self.lengths = lengths
        self.numeral_range = numeral_range
        if prob_distribution: # Power-law distribution
            self.probs = torch.tensor(normalise([i ** -2 for i in range(1,numeral_range+1)]))
        else: # Uniform distribution
            self.probs = torch.ones(self.numeral_range, dtype=torch.float32) / len(data)
        if number_of_passes > 1:
            self.data = self.data.repeat(number_of_passes, 1)
            self.labels = self.labels.repeat(number_of_passes)
            self.lengths = self.lengths.repeat(number_of_passes)
            self.probs = self.probs.repeat(number_of_passes)
            self.probs = self.probs / self.probs.sum()
            self.probs = self.probs.to(torch.float32)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx], self.lengths[idx]
    
    def get_probs(self):
        return self.probs
    
class NumeralsSampler(Sampler):
    def __init__(self, probabilities, batch_size):
        self.probabilities = probabilities
        self.batch_size = batch_size
    
    def __iter__(self):
        return iter(torch.multinomial(self.probabilities, self.batch_size, replacement=True).tolist())
    
    def __len__(self):
        return len(self.probabilities)