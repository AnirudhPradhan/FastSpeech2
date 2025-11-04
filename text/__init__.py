""" from https://github.com/keithito/tacotron """
import re
from text import cleaners
from text.symbols import symbols


# Mappings from symbol to numeric ID and vice versa:
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}

# Regular expression matching text enclosed in curly braces:
_curly_re = re.compile(r"(.*?)\{(.+?)\}(.*)")

# Multi-character symbols (IPA diphthongs, long vowels, etc.) - sort by length (longest first)
_multi_char_symbols = sorted([s for s in symbols if len(s) > 1 and not s.startswith('@')], 
                              key=len, reverse=True)


def text_to_sequence(text, cleaner_names):
    """Converts a string of text to a sequence of IDs corresponding to the symbols in the text.

    The text can optionally have ARPAbet sequences enclosed in curly braces embedded
    in it. For example, "Turn left on {HH AW1 S S T AH0 N} Street."
    
    For IPA phonemes, use space-separated phonemes in curly braces:
    "{n ə m s t e}" will be treated as IPA phonemes, not ARPAbet.

    Args:
      text: string to convert to a sequence
      cleaner_names: names of the cleaner functions to run the text through

    Returns:
      List of integers corresponding to the symbols in the text
    """
    sequence = []

    # Check for curly braces:
    while len(text):
        m = _curly_re.match(text)

        if not m:
            sequence += _symbols_to_sequence(_clean_text(text, cleaner_names))
            break
        sequence += _symbols_to_sequence(_clean_text(m.group(1), cleaner_names))
        
        # Process content inside braces - check if it's space-separated (IPA) or not (ARPAbet)
        brace_content = m.group(2)
        if ' ' in brace_content:
            # Space-separated: treat as IPA phonemes
            sequence += _ipa_to_sequence(brace_content)
        else:
            # No spaces: treat as ARPAbet
            sequence += _arpabet_to_sequence(brace_content)
            
        text = m.group(3)

    return sequence


def sequence_to_text(sequence):
    """Converts a sequence of IDs back to a string"""
    result = ""
    for symbol_id in sequence:
        if symbol_id in _id_to_symbol:
            s = _id_to_symbol[symbol_id]
            # Enclose ARPAbet back in curly braces:
            if len(s) > 1 and s[0] == "@":
                s = "{%s}" % s[1:]
            result += s
    return result.replace("}{", " ")


def _clean_text(text, cleaner_names):
    for name in cleaner_names:
        cleaner = getattr(cleaners, name)
        if not cleaner:
            raise Exception("Unknown cleaner: %s" % name)
        text = cleaner(text)
    return text


def _symbols_to_sequence(text):
    """Convert text to sequence, handling multi-character symbols"""
    sequence = []
    i = 0
    while i < len(text):
        # Try to match multi-character symbols first (longest match)
        matched = False
        for multi_sym in _multi_char_symbols:
            if text[i:i+len(multi_sym)] == multi_sym:
                if multi_sym in _symbol_to_id:
                    sequence.append(_symbol_to_id[multi_sym])
                i += len(multi_sym)
                matched = True
                break
        
        # If no multi-char match, try single character
        if not matched:
            symbol = text[i]
            if _should_keep_symbol(symbol):
                sequence.append(_symbol_to_id[symbol])
            i += 1
    
    return sequence


def _ipa_to_sequence(text):
    """Convert space-separated IPA phonemes to sequence"""
    phonemes = text.split()
    sequence = []
    for phoneme in phonemes:
        if phoneme in _symbol_to_id:
            sequence.append(_symbol_to_id[phoneme])
        else:
            # If not found, try to process it character by character
            print(f"Warning: IPA phoneme '{phoneme}' not in vocabulary")
            for char in phoneme:
                if char in _symbol_to_id:
                    sequence.append(_symbol_to_id[char])
    return sequence


def _arpabet_to_sequence(text):
    return _symbols_to_sequence(["@" + s for s in text.split()])


def _should_keep_symbol(s):
    return s in _symbol_to_id and s != "_" and s != "~"
