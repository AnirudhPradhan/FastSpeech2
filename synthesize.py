import re
import argparse
from string import punctuation

import torch
import yaml
import numpy as np
from torch.utils.data import DataLoader
from g2p_en import G2p
from pypinyin import pinyin, Style

# --- Import Epitran for Hindi IPA conversion ---
from epitran import Epitran

from utils.model import get_model, get_vocoder
from utils.tools import to_device, synth_samples
from dataset import TextDataset
from text import text_to_sequence

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_lexicon(lex_path):
    lexicon = {}
    with open(lex_path) as f:
        for line in f:
            temp = re.split(r"\s+", line.strip("\n"))
            word = temp[0]
            phones = temp[1:]
            if word.lower() not in lexicon:
                lexicon[word.lower()] = phones
    return lexicon


def preprocess_english(text, preprocess_config):
    text = text.rstrip(punctuation)
    lexicon = read_lexicon(preprocess_config["path"]["lexicon_path"])

    g2p = G2p()
    phones = []
    words = re.split(r"([,;.\-\?\!\s+])", text)
    for w in words:
        if w.lower() in lexicon:
            phones += lexicon[w.lower()]
        else:
            phones += list(filter(lambda p: p != " ", g2p(w)))
    phones = "{" + "}{".join(phones) + "}"
    phones = re.sub(r"\{[^\w\s]?\}", "{sp}", phones)
    phones = phones.replace("}{", " ")

    print("Raw Text Sequence: {}".format(text))
    print("Phoneme Sequence: {}".format(phones))
    sequence = np.array(
        text_to_sequence(
            phones, preprocess_config["preprocessing"]["text"]["text_cleaners"]
        )
    )

    return np.array(sequence)


def preprocess_mandarin(text, preprocess_config):
    lexicon = read_lexicon(preprocess_config["path"]["lexicon_path"])

    phones = []
    pinyins = [
        p[0]
        for p in pinyin(
            text, style=Style.TONE3, strict=False, neutral_tone_with_five=True
        )
    ]
    for p in pinyins:
        if p in lexicon:
            phones += lexicon[p]
        else:
            phones.append("sp")

    phones = "{" + " ".join(phones) + "}"
    print("Raw Text Sequence: {}".format(text))
    print("Phoneme Sequence: {}".format(phones))
    sequence = np.array(
        text_to_sequence(
            phones, preprocess_config["preprocessing"]["text"]["text_cleaners"]
        )
    )

    return np.array(sequence)


def preprocess_hindi(text, preprocess_config):
    """
    Preprocess Hindi text to phoneme sequence using Epitran for IPA conversion,
    with custom tokenization to handle multi-character IPA symbols correctly.
    """
    
    # Clean the input text
    text = text.rstrip(punctuation)
    
    # Optional: Load lexicon for common words if available
    lexicon = None
    if "lexicon_path" in preprocess_config.get("path", {}):
        try:
            lexicon = read_lexicon(preprocess_config["path"]["lexicon_path"])
            print(f"Loaded lexicon with {len(lexicon)} entries")
        except (FileNotFoundError, KeyError):
            print("Warning: Lexicon not found, using Epitran for all words")
            lexicon = None
    
    # Initialize Epitran
    epi = Epitran('hin-Deva')
    phones = []
    
    # Split text into words and punctuation
    words = re.split(r"([,;.\-\?\!\s+])", text)
    
    # --- IMPORTANT FIX: Defining multi-character symbols for re-tokenization ---
    # We define all known complex IPA strings that Epitran might output.
    multi_char_ipa_symbols = [
        "aː", "iː", "uː", "eː", "oː",  # Long vowels
        "aɪ", "aʊ", "eː", "iː", "oː", "uː", "əʊ", "ɔɪ", "ɑː", # Multi-vowels/Diphthongs
        "t͡ʃ", "d͡ʒ",                  # Affricates
        "kʰ", "pʰ", "tʰ", "t͡ʃʰ",     # Aspirated
        "ɾ̤", "d̪", "d͡ʒ̤", "d̤", "ɡ̤",  # Other complex
        "hə", "ə̃", "m̩", "n̩", "ŋ̩", "l̩", "r̩", # Syllabics/Nasalized
        "b̤", "b̤̤", "b̤̤̤", "d̤̤",       # Multi-diacritic
        "d̤͡ʒ", # The specific affricate with breathy voice that caused warnings
    ]
    
    # Create the regex pattern, prioritizing longer matches (e.g., 't͡ʃ' before 't')
    multi_char_pattern = "|".join(sorted(multi_char_ipa_symbols, key=len, reverse=True))
    single_char_pattern = r'(\S)' # Match any single non-whitespace character that wasn't matched above

    # The final pattern splits the string by matching either the complex symbol or a single character
    # This prevents fragmentation of tokens like 'kʰ' into 'k' and 'ʰ'.
    ipa_splitter = re.compile(f'({multi_char_pattern}|{single_char_pattern})')
    # -----------------------------------------------------------------------------------

    for word in words:
        word = word.strip()
        
        if not word:
            continue
        
        if re.match(r'^[,;.\-\?\!\s]+$', word):
            phones.append("sp") 
            continue
        
        # Check lexicon first 
        if lexicon and word.lower() in lexicon:
            phones.extend(lexicon[word.lower()])
            print(f"Using lexicon for: {word}")
        else:
            # Use Epitran for IPA conversion
            try:
                ipa_str = epi.transliterate(word)
                
                if not ipa_str or len(ipa_str) == 0:
                    print(f"Warning: Epitran returned empty IPA for '{word}', using 'sp'")
                    phones.append("sp")
                else:
                    # FIX: Tokenize the Epitran output using the complex regex pattern
                    ipa_tokens = [
                        token for token in ipa_splitter.split(ipa_str) 
                        if token and token.strip() and token != ' '
                    ]
                    
                    phones.extend(ipa_tokens)
                    print(f"Epitran for '{word}': {ipa_str} -> {ipa_tokens}")
                        
            except Exception as e:
                print(f"Warning: Epitran failed for word '{word}': {e}. Using 'sp'")
                phones.append("sp")
    
    # Format for the sequence processor - add braces and join with spaces
    phones_str = "{" + " ".join(phones) + "}"
    
    # Clean up multiple consecutive spaces
    phones_str = re.sub(r'\s+', ' ', phones_str)
    
    print("=" * 60)
    print("Raw Text Sequence: {}".format(text))
    print("Phoneme Sequence: {}".format(phones_str))
    print(f"Number of phonemes: {len(phones)}")
    print("=" * 60)
    
    # Convert to sequence indices
    try:
        sequence = np.array(
            text_to_sequence(
                phones_str, 
                preprocess_config["preprocessing"]["text"]["text_cleaners"]
            )
        )
    except Exception as e:
        print(f"Error in text_to_sequence: {e}")
        print(f"Phonemes list: {phones}")
        raise
    
    # Check for zero-length sequence
    if len(sequence) == 0:
        error_msg = (
            f"Phonemization failed: Sequence length is zero.\n"
            f"Input text: {text}\n"
            f"Phonemes generated: {phones}\n"
            f"Phoneme string: {phones_str}\n"
            f"This usually means the IPA phonemes don't match your model's vocabulary.\n"
            f"Check your 'symbols' list in the preprocessing config.\n"
        )
        raise ValueError(error_msg)
    
    print(f"Sequence length: {len(sequence)}")
    print(f"Sequence: {sequence}")
    
    return np.array(sequence)


def synthesize(model, step, configs, vocoder, batchs, control_values):
    preprocess_config, model_config, train_config = configs
    pitch_control, energy_control, duration_control = control_values

    for batch in batchs:
        batch = to_device(batch, device)
        with torch.no_grad():
            # Forward
            output = model(
                *(batch[2:]),
                p_control=pitch_control,
                e_control=energy_control,
                d_control=duration_control
            )
            synth_samples(
                batch,
                output,
                vocoder,
                model_config,
                preprocess_config,
                train_config["path"]["result_path"],
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        choices=["batch", "single"],
        required=True,
        help="Synthesize a whole dataset or a single sentence",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="path to a source file with format like train.txt and val.txt, for batch mode only",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="raw text to synthesize, for single-sentence mode only",
    )
    parser.add_argument(
        "--speaker_id",
        type=str,  # Kept as str to be flexible if you use names, but convert to int below
        default="0",
        help="speaker ID for multi-speaker synthesis, for single-sentence mode only",
    )
    parser.add_argument(
        "-p",
        "--preprocess_config",
        type=str,
        required=True,
        help="path to preprocess.yaml",
    )
    parser.add_argument(
        "-m", "--model_config", type=str, required=True, help="path to model.yaml"
    )
    parser.add_argument(
        "-t", "--train_config", type=str, required=True, help="path to train.yaml"
    )
    parser.add_argument(
        "--pitch_control",
        type=float,
        default=1.0,
        help="control the pitch of the whole utterance, larger value for higher pitch",
    )
    parser.add_argument(
        "--energy_control",
        type=float,
        default=1.0,
        help="control the energy of the whole utterance, larger value for larger volume",
    )
    parser.add_argument(
        "--duration_control",
        type=float,
        default=1.0,
        help="control the speed of the whole utterance, larger value for slower speaking rate",
    )
    
    args = parser.parse_args()

    # Check source texts
    if args.mode == "batch":
        assert args.source is not None and args.text is None
    if args.mode == "single":
        assert args.source is None and args.text is not None

    # Read Config
    preprocess_config = yaml.load(
        open(args.preprocess_config, "r"), Loader=yaml.FullLoader
    )
    model_config = yaml.load(open(args.model_config, "r"), Loader=yaml.FullLoader)
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    configs = (preprocess_config, model_config, train_config)

    # Get model
    model = get_model(args, configs, device, train=False)

    # Load vocoder
    vocoder = get_vocoder(model_config, device) 

    # Preprocess texts
    if args.mode == "batch":
        # Get dataset
        dataset = TextDataset(args.source, preprocess_config)
        batchs = DataLoader(
            dataset,
            batch_size=8,
            collate_fn=dataset.collate_fn,
        )
    if args.mode == "single":
        ids = raw_texts = [args.text[:100]]
        
        # Convert speaker_id to integer
        try:
            speaker_id_int = int(args.speaker_id)
        except ValueError:
            # If speaker_id is a name, you need a mapping from name to ID
            # For now, default to 0
            print(f"Warning: speaker_id '{args.speaker_id}' is not an integer, using 0")
            speaker_id_int = 0
        
        speakers = np.array([speaker_id_int]) 
        
        language = preprocess_config["preprocessing"]["text"]["language"]
        
        # Logic to call appropriate preprocessing based on language
        if language == "en":
            texts = np.array([preprocess_english(args.text, preprocess_config)])
        elif language == "zh":
            texts = np.array([preprocess_mandarin(args.text, preprocess_config)])
        elif language == "hi": 
            texts = np.array([preprocess_hindi(args.text, preprocess_config)])
        else:
            raise ValueError(f"Unsupported language: {language}. Must be 'en', 'zh', or 'hi'.")

        text_lens = np.array([len(texts[0])])
        batchs = [(ids, raw_texts, speakers, texts, text_lens, max(text_lens))]

    control_values = args.pitch_control, args.energy_control, args.duration_control

    synthesize(model, args.restore_step, configs, vocoder, batchs, control_values)