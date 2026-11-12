"""Experiment 3 (Section 4.4, Appendices I and J): generalisation to unseen numerals.

Same learner, training budget and test procedure as Experiment 2 (power-law
training, every epoch tested on all 99 numerals), except that k numerals drawn
uniformly from 5-99 are never trained on (1-4 are protected, see below). Three ways to set the training
distribution over the remaining 99-k numerals (--holdout_mode):
  rank            the n^-2 profile is refitted by rank: the j-th smallest seen
                  numeral gets weight j^-2. Same skew and same budget as
                  Experiment 2 in every seed; only which numbers carry each
                  frequency changes.
  drop (default)  Experiment 2 sampling with held-out draws removed from each
                  batch: seen numerals keep their exact Experiment 2 exposure;
                  with 1-4 protected the input shrinks by at most ~7% (k=20).
  renormalise     n^-2 restricted to the seen numerals and rescaled: same
                  shape as drop, same budget as Experiment 2. The held-out draw depends only on the seed: for a given seed,
every system holds out the same numbers, and the k=10 set is contained in the
k=20 set (both are prefixes of one permutation of the pool). Alternatively,
--heldout_range a-b (marked [RANGE]) holds out the fixed top block a..b in every
seed (train on 1-90, test on 91-99), to test extrapolation beyond the trained range. 1-4 are never
held out (--protect_up_to): they are learned item by item before counting
(subset-knowers), carry 87% of the n^-2 mass, and are atoms in all 60 human
systems. Protecting 1-10 (or even 1-6) would favour particular bases: 1-10 are
the base-10 atoms, and 6 = 5+1 in 14 human (base-5) systems.

For each run we store, per number 1-99, how many epochs it was predicted
exactly, how many within +-1, and the summed absolute error. Every AUC
(overall = the paper's measure, seen, held-out, derivable held-out, ...) is a
sum over these, so new splits need no rerun.

A held-out numeral is "derivable" if every atom in it occurs in at least one
training numeral; otherwise its embedding is never trained and no learner
could know it.

Relation to the paper's code. No existing file is modified; models.py, reward.py,
utils.py, dataset.py, numeral_grammar and two helpers from trainer.py are
imported unchanged. The per-system data preparation (from learnability.py) and
the training loop (from trainer.py) are copied line for line; every deviation
is marked [HELD-OUT] in the code. In short:
  - held-out numerals are removed from training (the only substantive change);
  - test predictions are also kept per item, to compute held-out/seen scores;
  - each run is seeded (the paper's runs were not);
  - the Grammar is built without its DFA (only lexicon size is needed here);
  - optionally (--arch transformer) the LSTM is swapped for a one-layer transformer
    encoder, marked [ARCH]; the default (--arch lstm) is the paper's listener, unchanged.

Usage:
  # once, to collect the forms of the systems in data/heldout_systems.csv
  python heldout_learnability.py --prepare
  # then, e.g. per array task
  python heldout_learnability.py --k 10 --indices 0-4 [--SL]
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch import nn
from torch.distributions import Normal
from torch.utils.data import DataLoader, WeightedRandomSampler

from numeral_grammar.grammar import Grammar
from utils import get_strings, format_for_lstm, pick_prior
from models import SpeakerDeterministic, ListenerGaussianVarianceDeterministic
from dataset import NumeralsDataset
from reward import calculate_reward
from trainer import set_optimizer, _supervised_gaussian_listener_loss

NUMERAL_RANGE = 99
COMBINATORS = {'*', '+', '-', '⊖'}
SYSTEMS_FILE = "data/heldout_systems.csv"
FORMS_FILE = "data/heldout_forms.csv"
SOURCE_FILES = {
    "human": ["data/numerals_human.csv"],
    "human-like": ["data/numerals_human-like.csv"],
    "artificial": sorted(glob.glob("data/numerals_artificial/*.csv")),
}
HOLDOUT_BASE_SEED = 20261107

# Experiment 2 hyperparameters, unchanged from learnability.py
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HIDDEN_SIZE = 10


def prepare_forms():
    systems = pd.read_csv(SYSTEMS_FILE)
    parts = []
    for lang_set, files in SOURCE_FILES.items():
        wanted = set(systems.loc[systems.language_set == lang_set, "language"])
        if not wanted:
            continue
        for f in files:
            df = pd.read_csv(f, dtype={"numeral": str}, usecols=["language", "numeral", "number"])
            parts.append(df[df.language.isin(wanted)].assign(language_set=lang_set))
    forms = pd.concat(parts, ignore_index=True)
    counts = forms.groupby("language").size()
    missing = set(systems.language) - set(counts.index)
    assert not missing, f"{len(missing)} systems not found in the source files, e.g. {sorted(missing)[:5]}"
    assert (counts == NUMERAL_RANGE).all(), "every system must have 99 numerals"
    forms.to_csv(FORMS_FILE, index=False)
    print(f"Wrote {FORMS_FILE}: {forms.language.nunique()} systems, {len(forms)} rows")


# [ARCH] new: transformer counterpart of models.ListenerGaussianVarianceDeterministic
def _sinusoid(max_len, dim):
    pos = torch.arange(max_len, dtype=torch.float32)[:, None]
    i = torch.arange(dim)
    angle = pos / (10000 ** (2 * (i // 2) / dim).float())
    return torch.where(i % 2 == 0, torch.sin(angle), torch.cos(angle))


class ListenerTransformerGaussian(nn.Module):
    """Same as the paper's LSTM listener (models.py) except for the sequence encoder.

    Kept identical: 5-dimensional token embeddings, a hidden_size-dimensional representation
    of the numeral, the mu head (Linear, uniform(-1, 1) weight init, 1.2 * sigmoid - 0.1) and
    the sigma schedule (0.15 -> 0.01 over 10,000 epochs). Changed: instead of an LSTM's last
    hidden state, one pre-norm transformer encoder layer (d_model = hidden_size, 2 heads,
    feed-forward 2 * hidden_size, no dropout, as the LSTM has none) over the embeddings plus
    fixed sinusoidal positions, mean-pooled over the numeral's tokens. Fixed positions rather
    than learned ones, so a held-out numeral longer than any seen one does not depend on an
    untrained position embedding. About 1,000 parameters in the encoder vs about 700 in the LSTM.
    """
    def __init__(self, lexicon_size, without_combinators, hidden_size=10, max_len=64, nhead=2):
        super().__init__()
        n_extra_char = 0 if without_combinators else 4
        self.embed = nn.Embedding(lexicon_size + n_extra_char + 1, 5)
        self.register_buffer("pos", _sinusoid(max_len, 5))
        self.proj = nn.Linear(5, hidden_size)
        layer = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=nhead, dim_feedforward=2 * hidden_size,
                                           dropout=0.0, batch_first=True, norm_first=True)
        try:
            self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        except TypeError:  # older torch without the argument
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.mu_head = nn.Linear(hidden_size, 1)
        self.max_sigma = 0.15
        self.min_sigma = 0.01
        self.decay_steps = 10000
        nn.init.uniform_(self.mu_head.weight, -1.0, 1.0)

    def forward(self, x, lengths, epoch, tot_epochs):
        T = x.shape[1]
        pad = torch.arange(T)[None, :] >= lengths[:, None]          # True at padding positions
        h = self.proj(self.embed(x) + self.pos[:T])
        h = self.encoder(h, src_key_padding_mask=pad)
        hidden = h.masked_fill(pad[..., None], 0.0).sum(1) / lengths[:, None].float()
        # from here identical to the LSTM listener
        mu = torch.sigmoid(self.mu_head(hidden))
        mu = mu * 1.2 - 0.1
        sigma = max(self.min_sigma, self.max_sigma - (epoch / self.decay_steps) * (self.max_sigma - self.min_sigma))
        sigma = torch.full_like(mu, sigma)
        return mu.squeeze(), sigma.squeeze()


def heldout_numbers(seed, k, protect_up_to):
    """First k of a seed-specific permutation of the pool (so k=10 is inside k=20)."""
    pool = np.arange(protect_up_to + 1, NUMERAL_RANGE + 1)
    rng = np.random.default_rng([HOLDOUT_BASE_SEED, protect_up_to, seed])
    return sorted(int(x) for x in rng.permutation(pool)[:k])


def atoms(form):
    return {tok for tok in form if tok not in COMBINATORS}


def train_one_run(dataset, test_dataloader, train_probs, lexicon_size, supervised_learning, n_epochs,
                  torch_seed, heldout_mask, curve_every, drop_heldout, arch="lstm"):
    """Experiment 2 training loop.

    Model and dataloader construction are copied from learnability.py, the loop
    from trainer.training_loop_speaker_deterministic_listener_gaussian, line for
    line with the original variable names. Every change is marked [HELD-OUT];
    everything unmarked is unchanged.
    """
    # [HELD-OUT] new: seed each run so it is reproducible (the paper's runs were unseeded)
    torch.manual_seed(torch_seed)

    # --- as in learnability.py ---
    speaker = SpeakerDeterministic()
    if arch == "lstm":
        listener = ListenerGaussianVarianceDeterministic(lexicon_size=lexicon_size, without_combinators=False, hidden_size=HIDDEN_SIZE)
    else:  # [ARCH] new
        listener = ListenerTransformerGaussian(lexicon_size=lexicon_size, without_combinators=False, hidden_size=HIDDEN_SIZE,
                                               max_len=dataset.data.shape[1])
    # [HELD-OUT] changed: sampler weights are train_probs (built in run()) instead of dataset.get_probs()
    sampler = WeightedRandomSampler(train_probs, num_samples=5*BATCH_SIZE, replacement=True)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

    # --- from here as in trainer.py ---
    epochs_accuracies = []
    optimizer_listener = set_optimizer(listener, LEARNING_RATE)
    scheduler_listener = optim.lr_scheduler.CosineAnnealingLR(optimizer_listener, T_max=20000, eta_min=1e-6)

    listener.train()

    # REINFORCE baseline: exponential moving average of the reward
    baseline = 0.0
    baseline_alpha = 0.01  # EMA step for baseline update (per batch)

    test_accuracies = []

    # [HELD-OUT] new: per-item test statistics, accumulated over epochs
    all_labels = test_dataloader.dataset.labels
    correct_counts = torch.zeros(len(all_labels), dtype=torch.long)
    pm1_counts = torch.zeros(len(all_labels), dtype=torch.long)
    abs_err_sum = torch.zeros(len(all_labels), dtype=torch.long)
    curves = {"epoch": [], "all": [], "seen": [], "heldout": []}

    for epoch in range(n_epochs):
        # [HELD-OUT] removed: per-epoch reward logging (epoch_rewards, results.update); it never
        # reached learnability.py's output and does not affect training
        epoch_accuracies = 0.0
        for batch in dataloader:
            # speaker
            data, targets, lengths = batch
            # [HELD-OUT] new: in "drop" mode, remove held-out draws from the batch
            # (Experiment 2 sampling, so seen numerals keep their exposure)
            if drop_heldout:
                keep = ~heldout_mask[targets - 1]
                if not keep.any():
                    continue
                data, targets, lengths = data[keep], targets[keep], lengths[keep]
            message = speaker(data, lengths)

            # listener
            mu, sigma = listener(message, lengths, epoch=epoch, tot_epochs=n_epochs)
            if not supervised_learning:
                num_distr = Normal(mu, sigma)
                num_pred = num_distr.sample()
            else:
                num_pred = mu
            # predictions are not clamped: out-of-range ones get zero reward
            num_pred_denorm = torch.round(num_pred * 100.0).long()

            # calculate reward
            rewards = calculate_reward(num_pred_denorm, targets)
            accuracies = (num_pred_denorm == targets).type(torch.float32)
            # --- Advantage / baseline: reduce variance by using (R - baseline)
            adv = rewards - baseline

            # calculate reinforce loss using advantage
            if supervised_learning:
                listener_loss = _supervised_gaussian_listener_loss(mu, targets, NUMERAL_RANGE)
            else:
                listener_loss = (-num_distr.log_prob(num_pred) * adv).mean()

            optimizer_listener.zero_grad()
            listener_loss.backward()
            optimizer_listener.step()

            reward_mean = rewards.mean().item()
            # update running baseline (EMA of rewards)
            accuracy_mean = accuracies.mean().item()
            baseline = (1.0 - baseline_alpha) * baseline + baseline_alpha * reward_mean

            epoch_accuracies += accuracy_mean

        scheduler_listener.step()  # unconditional: learnability.py always runs with scheduler=True

        # epoch averages
        avg_accuracy = epoch_accuracies / len(dataloader)
        epochs_accuracies.append(avg_accuracy)

        # test
        test_epoch_accuracies = 0.0
        test_preds = []  # [HELD-OUT] new: keep the per-item predictions
        listener.eval()
        with torch.no_grad():
            for test_batch in test_dataloader:
                test_data, test_labels, test_lengths = test_batch
                test_message = speaker(test_data, test_lengths)
                test_mu, _ = listener(test_message, test_lengths, epoch=epoch, tot_epochs=n_epochs)
                test_num_pred = torch.round(test_mu * 100.0).long().squeeze()
                test_accuracies_batch = (test_num_pred == test_labels).type(torch.float32)
                test_epoch_accuracies += test_accuracies_batch.mean().item()
                test_preds.append(test_num_pred.view(-1))  # [HELD-OUT] new
        test_avg_accuracy = test_epoch_accuracies / len(test_dataloader)
        test_accuracies.append(test_avg_accuracy)
        listener.train()

        # [HELD-OUT] new: per-item statistics (test_dataloader is unshuffled, so item i is number i+1)
        err = (torch.cat(test_preds) - all_labels).abs()
        correct = err == 0
        correct_counts += correct.long()
        pm1_counts += (err <= 1).long()
        abs_err_sum += err
        if curve_every and (epoch % curve_every == 0 or epoch == n_epochs - 1):
            curves["epoch"].append(epoch)
            curves["all"].append(round(correct.float().mean().item(), 4))
            curves["seen"].append(round(correct[~heldout_mask].float().mean().item(), 4))
            curves["heldout"].append(round(correct[heldout_mask].float().mean().item(), 4))

    # [HELD-OUT] changed: return the per-item statistics as well (trainer.py returns rewards,
    # train accuracies, test accuracies; rewards were not used by learnability.py)
    # [PRED] new: also return the final-epoch prediction for each number 1..99
    return epochs_accuracies, test_accuracies, correct_counts, pm1_counts, abs_err_sum, correct.long(), curves, torch.cat(test_preds)


def auc(counts, mask):
    """Sum over epochs of mean accuracy over the items in mask (the paper's L)."""
    m = int(mask.sum())
    return float(counts[mask].sum()) / m if m else float("nan")


def run(args):
    systems = pd.read_csv(SYSTEMS_FILE)
    if args.indices is not None:
        lo, hi = (int(i) for i in args.indices.split("-"))
        systems = systems.iloc[lo:hi + 1]
    if not os.path.exists(FORMS_FILE):
        raise SystemExit(f"{FORMS_FILE} not found: run `python heldout_learnability.py --prepare` once first.")
    forms = pd.read_csv(FORMS_FILE, dtype={"numeral": str})
    forms = forms[forms.language.isin(set(systems.language))]

    regime = "SL" if args.SL else "RL"
    n_epochs = args.n_epochs or (3000 if args.SL else 30000)
    lo, hi = (int(s) for s in args.seeds.split("-"))
    drop = args.holdout_mode == "drop"
    # [RANGE] new: --heldout_range a-b holds out the fixed block a..b in every seed (e.g. 91-99:
    # train on 1-90, test extrapolation to the top of the range) instead of a random draw.
    fixed_heldout = None
    if args.heldout_range is not None:
        a, b = (int(x) for x in args.heldout_range.split("-"))
        assert 1 <= a <= b <= NUMERAL_RANGE, args.heldout_range
        fixed_heldout = list(range(a, b + 1))
        args.k = len(fixed_heldout)
    tag = f"k{args.k}" if fixed_heldout is None else f"range{args.heldout_range}"  # random-draw paths unchanged
    out_dir = os.path.join(args.out_dir, f"{regime}_{tag}_{args.holdout_mode}"
                           + ("" if args.arch == "lstm" else f"_{args.arch}"))  # [ARCH] LSTM paths unchanged
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"heldout_{args.indices or 'all'}.csv")
    done = set()
    if os.path.exists(out_file):
        prev = pd.read_csv(out_file, usecols=["language", "seed"])
        done = set(zip(prev.language, prev.seed))

    for lang, lang_set in zip(systems.language, systems.language_set):
        # --- as in learnability.py (per-system data preparation) ---
        lang_df = forms[forms.language == lang].sort_values("number")
        numerals = lang_df["numeral"].tolist()
        numbers = lang_df["number"].tolist()
        assert numbers == sorted(numbers), f"Numbers are not sorted for language {lang}"
        assert numbers == list(range(1, NUMERAL_RANGE + 1)), lang  # [HELD-OUT] new check
        # [HELD-OUT] changed: coding=["word_n"] skips building the DFA. learnability.py builds it to
        # compute the predictors, which are already in language_metrics.csv; lexicon size is identical.
        g1 = Grammar(numerals, prior=pick_prior(use_exponential=True), numbers=numbers, coding=["word_n"])
        data = get_strings(g1.numerals.copy(), without_combinators=False, numeral_range=99, n_symbols=g1.lH("word_n"))
        labels = torch.tensor(numbers)
        formatted_data, lengths = format_for_lstm(data, max([len(x) for x in data]))
        dataset = NumeralsDataset(formatted_data, labels, lengths, numeral_range=99, prob_distribution=True, number_of_passes=1)
        # test_distr == "uniform": the whole system once, unshuffled
        test_dataset = NumeralsDataset(formatted_data, labels, lengths, numeral_range=99, prob_distribution=False, number_of_passes=1)
        test_dataloader = DataLoader(test_dataset, batch_size=33, shuffle=False)
        exp2_probs = dataset.get_probs()  # the Experiment 2 training distribution, n^-2
        # --- end of learnability.py preparation ---

        for seed in range(lo, hi + 1):
            if (lang, seed) in done:
                continue
            t0 = time.time()
            heldout = fixed_heldout or heldout_numbers(seed, args.k, args.protect_up_to)  # [RANGE]
            heldout_mask = torch.zeros(NUMERAL_RANGE, dtype=torch.bool)
            heldout_mask[[n - 1 for n in heldout]] = True
            # [HELD-OUT] new: a held-out numeral is derivable if all its atoms occur in some seen numeral
            train_atoms = set().union(*(atoms(g1.numerals[i]) for i in range(NUMERAL_RANGE) if not heldout_mask[i]))
            nonderivable = [n for n in heldout if not atoms(g1.numerals[n - 1]) <= train_atoms]
            derivable_mask = heldout_mask.clone()
            derivable_mask[[n - 1 for n in nonderivable]] = False

            # [HELD-OUT] new: training distribution. In "drop" mode it is exactly Experiment 2's and
            # held-out draws are removed from each batch inside the loop.
            probs = exp2_probs.clone()
            train_mass_kept = 1.0 - float(probs[heldout_mask].sum())   # share of Exp 2 draws on seen items
            if args.holdout_mode == "renormalise":
                probs[heldout_mask] = 0.0
            elif args.holdout_mode == "rank":
                ranked = exp2_probs[:NUMERAL_RANGE - args.k].clone()  # j-th seen numeral gets the j-th weight
                probs = torch.zeros_like(probs)
                probs[~heldout_mask] = ranked
            probs = probs / probs.sum()

            train_accs, test_accs, correct, pm1, abs_err, final_correct, curves, final_pred = train_one_run(
                dataset, test_dataloader, probs, g1.lH("word_n"), args.SL, n_epochs,
                torch_seed=seed, heldout_mask=heldout_mask, curve_every=args.curve_every,
                drop_heldout=drop, arch=args.arch)
            # sanity check: the per-item counts reproduce the paper's test AUC
            assert abs(np.sum(test_accs) - auc(correct, torch.ones(NUMERAL_RANGE, dtype=torch.bool))) < 1e-3 * n_epochs

            all_mask = torch.ones(NUMERAL_RANGE, dtype=torch.bool)
            seen_mask = ~heldout_mask
            row = {
                "language": lang, "language_set": lang_set, "regime": regime, "k": args.k, "seed": seed,
                "n_epochs": n_epochs, "holdout_mode": args.holdout_mode, "protect_up_to": args.protect_up_to, "arch": args.arch,
                "train_mass_kept": round(train_mass_kept, 4), "heldout": " ".join(map(str, heldout)),
                "nonderivable": " ".join(map(str, nonderivable)), "n_derivable": args.k - len(nonderivable),
                # sums over epochs of mean exact-match accuracy, as in the paper:
                # auc_train = learnability_AUC, auc_all = test_learnability_AUC (for one run)
                "auc_train": float(np.sum(train_accs)),
                "auc_all": auc(correct, all_mask), "auc_seen": auc(correct, seen_mask),
                "auc_heldout": auc(correct, heldout_mask), "auc_heldout_derivable": auc(correct, derivable_mask),
                "auc_pm1_heldout": auc(pm1, heldout_mask), "auc_pm1_heldout_derivable": auc(pm1, derivable_mask),
                "mae_heldout": float(abs_err[heldout_mask].sum()) / (args.k * n_epochs),
                "final_acc_all": final_correct.float().mean().item(),
                "final_acc_seen": final_correct[seen_mask].float().mean().item(),
                "final_acc_heldout": final_correct[heldout_mask].float().mean().item(),
                "correct_counts": " ".join(map(str, correct.tolist())),
                "pm1_counts": " ".join(map(str, pm1.tolist())),
                "abs_err_sum": " ".join(map(str, abs_err.tolist())),
                "final_correct": " ".join(map(str, final_correct.tolist())),
                "curves": json.dumps(curves),
                "seconds": round(time.time() - t0, 1),
            }
            if args.save_final_preds:  # [PRED] new, off by default so existing result files keep their columns
                row["final_pred"] = " ".join(str(int(x)) for x in final_pred.tolist())
            pd.DataFrame([row]).to_csv(out_file, mode="a", header=not os.path.exists(out_file), index=False)
            print(f"{lang} seed {seed}: heldout {row['final_acc_heldout']:.2f} seen {row['final_acc_seen']:.2f} "
                  f"({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Experiment 3: generalisation to unseen numerals.")
    p.add_argument("--prepare", action="store_true", help=f"Write {FORMS_FILE} from the source CSVs and exit.")
    p.add_argument("--k", type=int, choices=[10, 20], default=10, help="Number of numerals held out (from protect_up_to+1 to 99).")
    p.add_argument("--SL", action="store_true", help="Supervised regression instead of REINFORCE.")
    p.add_argument("--indices", type=str, default=None, help=f"Inclusive row range of {SYSTEMS_FILE}, e.g. 0-4.")
    p.add_argument("--seeds", type=str, default="0-19", help="Inclusive seed range; each seed = one hold-out set.")
    p.add_argument("--protect_up_to", type=int, default=4,
                   help="Numbers 1..N are never held out (default 4; 0 = draw from all of 1-99).")
    p.add_argument("--heldout_range", type=str, default=None,
                   help="[RANGE] Hold out the fixed block a-b (e.g. 91-99 or 81-99) in every seed instead of a "
                        "random draw; --k and --protect_up_to are then ignored and seeds only vary the initialisation.")
    p.add_argument("--holdout_mode", choices=["rank", "drop", "renormalise"], default="drop",
                   help="rank: n^-2 refitted by rank over the seen numerals (same skew and budget as Exp 2). "
                        "drop: Exp 2 sampling with held-out draws removed (seen items keep their exposure). "
                        "renormalise: n^-2 over the seen numerals, rescaled.")
    p.add_argument("--arch", choices=["lstm", "transformer"], default="lstm",
                   help="lstm: the paper's listener (default). transformer: one-layer encoder, see ListenerTransformerGaussian.")
    p.add_argument("--n_epochs", type=int, default=None, help="Override (smoke tests only). Default 30000 RL / 3000 SL.")
    p.add_argument("--save_final_preds", action="store_true",
                   help="[PRED] Also store the final-epoch prediction for every number 1-99 (column final_pred).")
    p.add_argument("--curve_every", type=int, default=100, help="Save overall/seen/held-out accuracy every N epochs.")
    p.add_argument("--out_dir", type=str, default="results/heldout")
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare_forms() if args.prepare else run(args)
