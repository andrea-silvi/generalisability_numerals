from tqdm import tqdm
from .grammar import Grammar
import re
import pickle
import json
import pandas as pd
from collections import defaultdict

def make_grammar_df(languageDf):
    out = []
    for language in tqdm(languageDf.language.unique()):
        ldf = languageDf.loc[languageDf.language == language]
        ldf = ldf.sort_values(by='extension').drop_duplicates(['morphology', 'extension'])
        assert len(ldf) == 99
        morphology = ldf.morphology
        grammar = Grammar(morphology)
        dfaLH = grammar.lH('dfa')
        dfaStateBits = grammar.lH('dfa_state_bits')
        dfaLDHw = grammar.lDH('dfa')
        dfaLDHnw = grammar.lDH('dfa', prior=lambda n: 1/99)
        out.append({
            'language': language,
            'grammar': grammar,
			'word_n': grammar.lH('word_n'),
			'expected_complexity': grammar.lDH('expected_complexity'),
			'expected_complexity_nw': grammar.lDH('expected_complexity', prior=lambda n: 1/99),
            'dfaLH': dfaLH,
            'dfaStateBits': dfaStateBits,
            'dfaLDHw': dfaLDHw,
            'dfaLDHnw': dfaLDHnw,
            'dfaLw': dfaLH + dfaLDHw,
            'dfaLnw': dfaLH + dfaLDHnw
        })
    return pd.DataFrame(out)

def make_yr_grammar_df(df):
    df = df.groupby('language').agg(list)
    df = df.reset_index()
    out = []
    for index, row in df.iterrows():
        language = row['language']
        if not language.startswith('artificial_language'):
            continue
        morphology = row['constructions']
        morphology = [x.replace("(", "").replace(")", "").replace(" ", "") for x in morphology]
        assert len(morphology) == 99
        grammar = Grammar(morphology)
        dfaLH = grammar.lH('dfa')
        dfaStateBits = grammar.lH('dfa_state_bits')
        dfaLDHw = grammar.lDH('dfa')
        dfaLDHnw = grammar.lDH('dfa', prior=lambda n: 1/99)
        out.append({
            'language': language,
            'grammar': grammar,
            'word_n': grammar.lH('word_n'),
            'expected_complexity': grammar.lDH('expected_complexity'),
            'expected_complexity_nw': grammar.lDH('expected_complexity', prior=lambda n: 1/99),
            'dfaLH': dfaLH,
            'dfaStateBits': dfaStateBits,
            'dfaLDHw': dfaLDHw,
            'dfaLDHnw': dfaLDHnw,
            'dfaLw': dfaLH + dfaLDHw,
            'dfaLnw': dfaLH + dfaLDHnw
        })
    return pd.DataFrame(out)


def split_numeral(numeral, combinators=['+', '*', '-', '⊖'], excludes=['(', ')']):
	assert all(len(comb) == 1 for comb in combinators)
	chunks = []
	currentChunk = ''
	for ch in numeral:
		if ch in excludes:
			continue
		if ch in combinators:
			chunks.append(currentChunk.strip())
			chunks.append(ch)
			currentChunk = ''
			continue
		currentChunk += ch
	chunks.append(currentChunk.strip())
	return chunks
	# return list(map(lambda s: s.strip(), re.split(rf'({"|".join(combinators)})', numeral.strip())))

def get_numeral_length(numeral, combinators=['+', '*', '-', '⊖']):
	return len(split_numeral(numeral, combinators))

def get_digits_bases_combinators(numerals, combinators=['+', '*', '-', '⊖'], excludes=['(', ')']):
	symbols = set()
	bases = set()
	combs = set()
	for numeral in numerals:
		numeral = ''.join(c for c in numeral if c not in excludes).strip()
		splittedNumeral = split_numeral(numeral, combinators)
		for i, symbol in enumerate(splittedNumeral):
			if i > 0 and splittedNumeral[i-1] == '*':
				bases.add(symbol)
			# there is a special case where the base only applies to some subrange of 1 to 10
			# but never acts as a multiplier
			# in this case it would come first in the numeral and followed by either + or -, so we can check the index
			if len(splittedNumeral) > 1:
				if (i == 0) and (splittedNumeral[i+1] in ['+', '-']):
					bases.add(symbol)
			if symbol in combinators:
				combs.add(symbol)
		symbols |= set(splittedNumeral)
	bases -= set(combinators)
	symbols -= set(combinators)
	digits = symbols - bases
	return (tuple(sorted(map(int, digits))), tuple(sorted(map(int, bases))), tuple(sorted(combs)))

def filter_shortest(altDict, k=1):
	# return only the shortest representations (including ties) 
	# from a dict of alternative representations (already sorted)
	# k is the lowest rank you want to include (e.g., k = 1 only include shortest reps, 
	# 2 also include the second shortest reps)
	filtered = defaultdict(list)
	for number, numerals in altDict.items():
		prevLength = 0
		rank = 0
		for numeral in numerals:
			currentLength = get_numeral_length(numeral)
			if currentLength > prevLength:
				rank += 1
			if rank > k:
				break
			filtered[number].append(numeral)
			prevLength = currentLength
	return filtered

def filter_match_length(altDict, referenceNumerals):
	if isinstance(referenceNumerals, list):
		referenceNumerals = {
			i + 1: n for i, n in enumerate(referenceNumerals)
		}
	filtered = defaultdict(list)
	for number, numerals in altDict.items():
		found = False
		for numeral in numerals:
			numeralLength = get_numeral_length(numeral)
			referenceNumeral = referenceNumerals[number]
			referenceNumeralLength = get_numeral_length(referenceNumeral)
			if numeralLength < referenceNumeralLength:
				continue
			elif numeralLength > referenceNumeralLength:
				break
			filtered[number].append(numeral)
			found = True
		if not found:
			raise Exception(f'Fail to find a match for numeral of length {referenceNumeralLength} ("{referenceNumeral}")')
	return filtered

def digits_and_bases_to_ds_optimal_language(digits, bases, mappingJson='data/data_dict/dm_to_ds_mapping.json'):
	# given digits and bases, 
	# returns dictionary of "language name": "numerals"
	# note that one (D, M) can yield many languages, all on the frontier
	key = str((tuple(sorted(digits)), tuple(sorted(bases))))
	with open(mappingJson) as f:
		d = json.load(f)
	return d[key]

def get_available_pairs(mappingJson='data/data_dict/data_dict_mapping.json'):
	with open(mappingJson) as f:
		data = json.load(f)
	o = []
	for pair in data.keys():
		if not pair.isalpha():			
			o.append(eval(pair))
	return o

def get_available_languages(path='data/natlang/natural_languages.csv'):
	df = pd.read_csv(path)
	return list(df.language.unique())

def get_natural_language_numerals(language, path='data/natlang/natural_languages.csv'):
	df = pd.read_csv(path)
	df = df.loc[df.language == language].sort_values(by='extension')
	assert len(df) == 99
	return df['morphology'].tolist()

def load_alt_pair_dict(digits=None, bases=None, combinators=None, language=None, dataDir='data_dict', mappingJson='data_dict/data_dict_mapping.json'):
	assert ((digits is not None) and (bases is not None)) or (language is not None)
	with open(mappingJson) as f:
		d = json.load(f)
	if (bases is not None) and (digits is not None):
		digits = tuple(sorted(digits))
		bases = tuple(sorted(bases))
		if combinators is not None:
			key = str((digits, bases, tuple(sorted(combinators))))
		else:
			key = str((digits, bases))
	elif language is not None:
		key = language
	fileName = d[key]
	with open(f'{dataDir}/{fileName}', 'rb') as f:
		return pickle.load(f)

def recursive_list_to_tuple(l):
	if not isinstance(l, list):
		return l 
	return tuple([recursive_list_to_tuple(elem) for elem in l])