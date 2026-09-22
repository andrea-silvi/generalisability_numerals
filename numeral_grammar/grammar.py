from collections import Counter
import math
import numbers
import re
from automata.fa.dfa import DFA


def unweighted_exp_prior(number):
	return number ** -2


def exp_prior(number):
	expPriorDenom = sum(unweighted_exp_prior(n) for n in range(1, 99 + 1))
	return unweighted_exp_prior(number) / expPriorDenom

def unif_prior(number):
	return 1 / 99

def compute_overall_regularity(numbers, numerals, n=5):
	assert len(numbers) == len(numerals), "Numbers and numerals must be of the same length"
	assert len(numbers) == 99, "Numbers must be from 1 to 99"
	small_grammars_regularities = []
	for i in range(0, len(numbers)-n+1): # if len(numbers) = 99 and n=99, this will be range(0, 1), so we will only have one grammar for the whole system, which is what we want for the optimal systems. If n=1, we will have 99 grammars, each for a single numeral, which is useless but ok
		# small_numbers = numbers[i:i+n] regularity does not care about prior over numbers
		small_numerals = numerals[i:i+n]
		small_numbers = numbers[i:i+n]
		g = Grammar(small_numerals, numbers=small_numbers)
		small_grammars_regularities.append(g.lH("dfa"))
	local_regularity = sum(small_grammars_regularities)#/len(small_grammars_regularities) # the overall amount of bits needed to encode the small grammars, avgd over all small grammars
	return local_regularity

class Grammar:
	def __init__(
		self, 
		strings,
		combinators = ['*', '+', '-', '⊖'], 
		prior = exp_prior,
		excludeSymbols = ['(',')'],
		coding = ['dfa'],
		numerals = None,
		SEP='',
		numbers = None
	):
		self.numeralStrings = strings
		self.combinators = set(combinators)
		self.excludeSymbols = excludeSymbols
		self.prior = prior
		self.SEP = SEP
		self.combSplitter = re.compile('(' + '|'.join(map(re.escape, combinators)) + ')')
		if numerals is None:
			self.numerals = [
				self.parse_string_to_numeral(str(string)) for string in strings
			]
		else:
			self.numerals = numerals
		self.numbers = numbers
		if numbers is None:
			self.numbers = list(range(1, len(self.numerals) + 1))
		self.coding = coding
		self._init_counter()
		self._symbolise_numerals()
		if 'dfa' in coding:
			self._init_dfa()
		#self.max_n = len(self.numerals)

	def __len__(self):
		return self.get_code_length() + self.get_encoded_data_length()

	def get_digits(self):
		raise NotImplementedError

	def get_bases(self):
		raise NotImplementedError
	
	def get_combinators(self):
		return self.combinators

	def parse_string_to_numeral(self, string):
		for exc in self.excludeSymbols:
			string = string.replace(exc, '')
		return [c.strip() for c in self.combSplitter.split(string)]
	
	def _init_counter(self):
		self.terminalCounter = Counter()
		for numeral in self.numerals:
			self.terminalCounter += Counter(numeral)

	def _symbolise_numerals(self, startCharCode=65):
		# create a string representation of numerals
		# ensures that each symbol corresponds to a single character
		self.humanAlphabet = set(self.terminalCounter.keys())
		numToSym = {}
		symToNum = {}
		charCode = startCharCode
		numAsSyms = {}
		for number, numeral in zip(self.numbers, self.numerals):
			numAsSym = ''
			for morph in numeral:
				if morph not in numToSym:
					numToSym[morph] = chr(charCode)
					symToNum[chr(charCode)] = morph
					charCode += 1
				numAsSym += numToSym[morph]
			numAsSyms[number] = numAsSym
		self.numToSym = numToSym
		self.symToNum = symToNum
		self.numAsSyms = numAsSyms

	def _init_dfa(self):
		alphabet = set(self.symToNum.keys())
		language = set(self.numAsSyms.values())
		self.dfa = DFA.from_finite_language(alphabet, language)

	def get_numeral(self, number, returnString=False):
		idx = self.numbers.index(number)
		if returnString:
			return self.numeralStrings[idx]
		return self.numerals[idx]
	
	def get_code_length(self, codingScheme = None):
		codingScheme = self.coding[0] if codingScheme is None else codingScheme
		if codingScheme == 'dfa':
			noOfTransitions = sum(map(len, self.dfa.transitions.values()))
			noOfStates = len(self.dfa.states)
			alphabetLength = len(self.symToNum)
			return noOfTransitions * (2 * math.log(noOfStates, 2) + math.log(alphabetLength, 2)) + math.log(noOfStates, 2) + noOfStates
		elif codingScheme == 'dfa_state_alpha':
			return math.log(len(self.dfa.states), 2) + math.log(len(self.symToNum), 2)
		elif codingScheme == 'dfa_state_count':
			return len(self.dfa.states)
		elif codingScheme == 'dfa_state_bits':
			return math.log(len(self.dfa.states), 2)
		elif codingScheme in ['word_n', 'count']:
			return len(set(self.humanAlphabet) - set(self.combinators))
	
	def get_encoded_data_length(self, codingScheme = None, prior = None):
		prior = self.prior if prior is None else prior
		numbers = self.numbers
		codingScheme = self.coding[0] if codingScheme is None else codingScheme
		totalLength = 0
		if codingScheme in ['count', 'expected_complexity']:
			for number, numeral in zip(numbers, self.numerals):
				weight = prior(number)
				totalLength += weight * len(numeral)
		elif codingScheme == 'dfa':
			# A la Brighton: We count the number of outward transitions of all states
			# that constitute the part of a given numeral 
			# Take log2 of this to measure it in bits, then weigh by the prior over numbers
			for number, numeral in zip(numbers, self.numerals):
				weight = prior(number)
				numLength = 0
				encodedNumeral = self.numAsSyms[number]
				# print(self.numAsSyms)
				steps = list(self.dfa.read_input_stepwise(encodedNumeral))
				stepLength = len(steps)
				for i, state in enumerate(steps):
					outwardTransitionCount = len(self.dfa.transitions[state])
					if state in self.dfa.final_states:
						# for accepting state, we +1
						numLength += 1
					if outwardTransitionCount > 0:
						numLength += math.log(outwardTransitionCount, 2)
				totalLength += weight * numLength 
		return totalLength

	def lH(self, *args, **kwargs):
		return self.get_code_length(*args, **kwargs)

	def lDH(self, *args, **kwargs):
		return self.get_encoded_data_length(*args, **kwargs)



