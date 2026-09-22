import torch

from numeral_grammar.grammar import exp_prior, unif_prior


def get_strings(reps, without_combinators=True, numeral_range=50, n_symbols=None):
    assert len(reps) == numeral_range
    if n_symbols is not None:
        extra_char_start_n = n_symbols
        dict_token = {int(tok): i+1 for i, tok in enumerate(sorted(list(set([int(x) for y in reps for x in y if x.isdigit()])))) }
    else:
        extra_char_start_n = numeral_range 
        dict_token = None
    for i in range(len(reps)):
        if without_combinators:
            reps[i] = [int(tok) for tok in reps[i] if tok not in ['*', '+', '-', '⊖']]
        else: 
            reps[i] = [format_token(tok, dict_token) if tok.isdigit() else (extra_char_start_n + 1 if tok == '*' 
                                else extra_char_start_n + 2 if tok == '+' else extra_char_start_n + 3 if tok == '-' else extra_char_start_n +4)
                                for tok in reps[i]]
    return reps

def format_token(token, dict_tokens=None):
    return int(token) if dict_tokens is None else dict_tokens[int(token)]

def format_for_lstm(batch, max_len=10):
    seq_lengths = torch.LongTensor(list(map(len, batch)))
    seq_tensor = torch.autograd.Variable(torch.zeros((len(batch), max_len))).long()
    for idx, (seq, seqlen) in enumerate(zip(batch, seq_lengths)):
        seq_tensor[idx, :seqlen] = torch.LongTensor(seq)
    return seq_tensor, seq_lengths


def pick_prior(use_exponential):
    if use_exponential:
        return exp_prior
    else:
        return unif_prior  # uniform prior