import glob
import os
from utils import *
from models import *
from dataset import *   
from torch.utils.data import DataLoader
from numeral_grammar.grammar import Grammar
import numpy as np
from torch.utils.data import WeightedRandomSampler
from utils import pick_prior
from trainer import training_loop_speaker_deterministic_listener_gaussian
import pandas as pd



def calculate_learnability_opt_languages(n_samples=None, use_exponential=False, supervised_learning=False, indices=None, test_distr="uniform", language_set="human", log_every=0):
    # hyperparameters
    batch_size = 32
    learning_rate = 0.001
    hidden_size = 10
    n_epochs = 30000 if not supervised_learning else 3000
    if n_samples is None:
        n_samples = 100
    training_distr_exp = use_exponential
    scheduler = True
    supervised_postfix = "_SL" if supervised_learning else ""
    results_postfix = f"_train_{'exp' if training_distr_exp else 'uniform'}_test_{test_distr}{supervised_postfix}" 


    languages_already_done = []

    data_files = {
        "human": ["data/numerals_human.csv"],
        "human-like": ["data/numerals_human-like.csv"],
        # split over several files to stay under GitHub's file-size limit
        "artificial": sorted(glob.glob("data/numerals_artificial/*.csv")),
    }
    df = pd.concat([pd.read_csv(f, dtype={"numeral": str}) for f in data_files[language_set]], ignore_index=True)
    languages = df['language'].unique().tolist() 
    if indices is not None:
        indices = [int(i) for i in indices.split('-')]
        languages = languages[indices[0]:indices[1]+1]
    learnability_dir = f"learnability_ICLR{results_postfix}_{language_set}"
    if not os.path.exists(f'results/{learnability_dir}'):
        os.makedirs(f'results/{learnability_dir}')
    postfix = f"_{indices}" if indices is not None else ""
    
    # if the results csv does not exist, create it otherwise load it
    if not os.path.exists(f'results/{learnability_dir}/learnability_all_languages{postfix}.csv'):
        metric_columns = [
            'language',
            'language_type',
            'regularity',
            'processing_complexity',
            'weighted_processing_complexity',
            'unweighted_processing_complexity',
            'morphosyntactic_complexity',
            'weighted_morphosyntactic_complexity',
            'unweighted_morphosyntactic_complexity',
            'lexicon_size',
        ]
        results_df = pd.DataFrame(columns=metric_columns + ['learnability_AUC', 'learnability_AUC_std', 'test_learnability_AUC', 'test_learnability_AUC_std'])
    else:
        results_df = pd.read_csv(f'results/{learnability_dir}/learnability_all_languages{postfix}.csv')
        languages_already_done = results_df['language'].unique().tolist()

    #accuracies_df should be a df with 1 column per epoch, and each row is a language
    # we will save accuracies at each epoch for each language to analyze later
    if not os.path.exists(f'results/{learnability_dir}/learnability_all_languages_accuracies{postfix}.csv'):
        accuracies_df = pd.DataFrame(columns=["language", "language_type", "run_idx", "regularity", "processing_complexity", "lexicon_size", "morphosyntactic_complexity"]+[f'{i}' for i in range(n_epochs)]+[f'test_{i}' for i in range(int(n_epochs))])
    else:
        accuracies_df = pd.read_csv(f'results/{learnability_dir}/learnability_all_languages_accuracies{postfix}.csv')
        
    if len(languages_already_done) > 0:
        languages = [lang for lang in languages if lang not in languages_already_done]
    for lang in languages:
        lang_df = df[df["language"] == lang].sort_values("number")
        numerals = lang_df["numeral"].tolist()
        numbers = lang_df["number"].tolist()
        # check numbers are sorted
        assert numbers == sorted(numbers), f"Numbers are not sorted for language {lang}"
        lang_type = lang_df['language_type'].tolist()[0]
        rewards_list = []
        accuracies_list = []
        test_accuracies_list = []
        g1 = Grammar(numerals, prior=pick_prior(use_exponential=use_exponential), numbers=numbers)
        regularity = g1.lH('dfa')
        processing_complexity = g1.get_encoded_data_length(codingScheme='dfa', prior=pick_prior(use_exponential=False))
        lexicon_size = g1.lH('word_n')
        morphosyntactic_complexity = g1.get_encoded_data_length(codingScheme='expected_complexity', prior=pick_prior(use_exponential=False))
        weighted_processing_complexity = g1.get_encoded_data_length(codingScheme='dfa', prior=pick_prior(use_exponential=True))
        unweighted_processing_complexity = g1.get_encoded_data_length(codingScheme='dfa', prior=pick_prior(use_exponential=False))  
        weighted_morphosyntactic_complexity = g1.get_encoded_data_length(codingScheme='expected_complexity', prior=pick_prior(use_exponential=True))
        unweighted_morphosyntactic_complexity = g1.get_encoded_data_length(codingScheme='expected_complexity', prior=pick_prior(use_exponential=False))
        data = get_strings(g1.numerals.copy(), without_combinators=False, numeral_range=99, n_symbols=g1.lH("word_n"))
        labels = torch.tensor(numbers)
        formatted_data, lengths = format_for_lstm(data, max([len(x) for x in data]))
        dataset = NumeralsDataset(formatted_data, labels, lengths, numeral_range=99, prob_distribution=use_exponential, number_of_passes=1)
        if training_distr_exp:
            sampler = WeightedRandomSampler(dataset.get_probs(), num_samples=5*batch_size, replacement=True)
            dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)
        else:
            dataloader = DataLoader(dataset, batch_size=11, shuffle=True)
        if test_distr == "uniform":
            test_dataset = NumeralsDataset(formatted_data, labels, lengths, numeral_range=99, prob_distribution=False, number_of_passes=1)
            # we want a test dataloader that goes through the whole dataset once, not sampled
            test_dataloader = DataLoader(test_dataset, batch_size=33, shuffle=False)
        elif test_distr == "exponential":
            test_dataset = NumeralsDataset(formatted_data, labels, lengths, numeral_range=99, prob_distribution=True, number_of_passes=1)
            sampler = WeightedRandomSampler(test_dataset.get_probs(), num_samples=len(test_dataset), replacement=True)
            test_dataloader = DataLoader(test_dataset, batch_size=len(test_dataset), sampler=sampler)
        else:
            raise ValueError(f"Unknown test distribution: {test_distr}")
            


        
        # compute learnability
        for i in range(n_samples):
            # models for speaker and listener
            speaker = SpeakerDeterministic()
            listener = ListenerGaussianVarianceDeterministic(lexicon_size=g1.lH("word_n"), without_combinators=False, hidden_size=hidden_size)
            rewards, accuracies, test_accuracies = training_loop_speaker_deterministic_listener_gaussian(
                n_epochs=n_epochs,
                num_range=99,
                speaker=speaker,
                listener=listener,
                dataloader=dataloader,
                lr=learning_rate,
                test_dataloader=test_dataloader,
                scheduler=scheduler,
                supervised_learning=supervised_learning,
                log_every=log_every
            )
            rewards_list.append(rewards)
            accuracies_list.append(accuracies)
            test_accuracies_list.append(test_accuracies)
        # save results
        # learnability: area under each run's accuracy curve (summed over epochs),
        # then the mean and standard deviation across runs
            
        areas = []
        for run_acc in accuracies_list:          # one accuracy curve per run, length T
            area = np.sum(run_acc)             # L_N: summed over epochs, per Section 3.3
            areas.append(area)
        area_mean = np.mean(areas)
        area_std  = np.std(areas, ddof=1)    
        test_areas = []
        for run_acc in test_accuracies_list:          # one accuracy curve per run, length T
            area = np.sum(run_acc)             # L_N: summed over epochs, per Section 3.3
            test_areas.append(area)
        test_area_mean = np.mean(test_areas)
        test_area_std  = np.std(test_areas, ddof=1)    
        results_df = results_df._append({
            'language': lang,  
            'language_type': lang_type,
            'regularity': regularity,
            'processing_complexity': processing_complexity,
            'weighted_processing_complexity': weighted_processing_complexity,
            'unweighted_processing_complexity': unweighted_processing_complexity,
            'lexicon_size': lexicon_size,
            'morphosyntactic_complexity': morphosyntactic_complexity,
            'weighted_morphosyntactic_complexity': weighted_morphosyntactic_complexity,
            'unweighted_morphosyntactic_complexity': unweighted_morphosyntactic_complexity,
            'learnability_AUC': area_mean,
            'learnability_AUC_std': area_std,
            'test_learnability_AUC': test_area_mean,
            'test_learnability_AUC_std': test_area_std
        }, ignore_index=True)
        for i, (accs, test_accs) in enumerate(zip(accuracies_list, test_accuracies_list)):
            accuracies_df = accuracies_df._append({
                'language': lang,
                'language_type': lang_type,
                'run_idx': i,
                'regularity': regularity,
                'processing_complexity': processing_complexity,
                'lexicon_size': lexicon_size,
                'morphosyntactic_complexity': morphosyntactic_complexity,
                **{f'{i}': acc for i, acc in enumerate(accs)},
                **{f'test_{i}': test_accs[i] for i in range(len(test_accs))}
            }, ignore_index=True)
        # save intermediate results directly to csv
        results_df.to_csv(f'results/{learnability_dir}/learnability_all_languages{postfix}.csv', index=False)
        #accuracies_df.to_csv(f'results/{learnability_dir}/learnability_all_languages_accuracies{postfix}.csv', index=False)

        


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Measure the learnability of recursive numeral systems.")
    parser.add_argument('--type_of_languages', type=str,
                        choices=['human', 'human-like', 'artificial'],
                        default='human',
                        help='Which set of numeral systems to evaluate: data/numerals_<type>.csv.')
    parser.add_argument('--indices', type=str, default=None,
                        help='Inclusive range of system indices to evaluate, e.g. "0-100". Used to shard across jobs.')
    parser.add_argument('--exponential', action='store_true',
                        help='Train on the power-law distribution P(n) proportional to n^-2. Without it, training is uniform.')
    parser.add_argument('--test_distr', type=str, choices=['uniform', 'exponential'], default='uniform',
                        help='Test distribution. "uniform" measures generalisation to the whole system.')
    parser.add_argument('--SL', action='store_true',
                        help='Train by supervised regression instead of REINFORCE.')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='Training repeats per system. Defaults to 100.')
    parser.add_argument('--log_every', type=int, default=0,
                        help='Print progress every N epochs. 0 disables epoch-level logging.')
    args = parser.parse_args()

    calculate_learnability_opt_languages(
        n_samples=args.n_samples,
        use_exponential=args.exponential,
        indices=args.indices,
        test_distr=args.test_distr,
        language_set=args.type_of_languages,
        supervised_learning=args.SL,
        log_every=args.log_every,
    )
