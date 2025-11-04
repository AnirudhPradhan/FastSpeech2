""" from https://github.com/keithito/tacotron """

"""
Defines the set of symbols used in text input to the model.

Updated to support:
- English (ARPAbet)
- Mandarin (Pinyin)
- Hindi (IPA from Epitran)
"""

from text import cmudict, pinyin

_pad = "_"
_punctuation = "!'(),.:;? "
_special = "-"
# Assuming the default English letters are intended for compatibility
_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" 

# Defining silences based on symbols found in your list and common TTS practice
_silences = ["spn", "sp", "sil", "@sp", "@spn", "@sil"] # Includes non-prefixed and prefixed versions

# Prepend "@" to ARPAbet symbols to ensure uniqueness
_arpabet = ["@" + s for s in cmudict.valid_symbols]
_pinyin = ["@" + s for s in pinyin.valid_symbols]

# IPA symbols (Based on the complete list you provided)
# Note: Any single letter from your list (like 'a', 'b', etc.) is assumed to be covered by _letters.

# Single character IPA symbols:
_ipa_single = list("æçðəɛɡɣɪɲɳŋɔɹɾʂʃʈʊʌʎʒʔɒɑɚɜθχ")

# Multi-character IPA symbols (long vowels, diphthongs, aspirated consonants, and diacritics):
_ipa_multi = [
    # Vowels/Diphthongs
    "aː", "aɪ", "aʊ",
    "eː",
    "iː",
    "oː",
    "uː",
    "əʊ",
    "ɔɪ",
    "ɑː",
    "hə", 
    
    # Consonants with diacritics/Affricates
    "b̤",
    "b̤̤", 
    "b̤̤̤", 
    "d̪",
    "d͡ʒ",
    "d̤͡ʒ",
    "d͡ʒ̤",
    "d̤",
    "d̤̤", 
    "kʰ",
    "pʰ",
    "ɾ̤",
    "t̪",
    "tʰ",
    "t͡ʃ",
    "t͡ʃʰ",
    "ɡ̤",
    
    # Nasalization/Other
    "̃",
    "ã",
    "ẽ",
    "õ",
    "ũ",
    "ə̃", 
    
    # Syllabic Consonants (vocalic)
    "m̩",
    "n̩",
    "ŋ̩",
    "l̩",
    "r̩",
]

# Export all symbols:
symbols = (
    [_pad]
    + list(_special)
    + list(_punctuation)
    + list(_letters)
    + _arpabet
    + _pinyin
    + _silences
    + _ipa_single
    + _ipa_multi
)