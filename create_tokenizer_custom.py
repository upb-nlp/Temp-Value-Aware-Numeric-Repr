from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Metaspace, Digits, Sequence, Punctuation
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from transformers import PreTrainedTokenizerFast
import json

PROJECT_FOLDER = "Num-Value-Model"

vocab = json.load(open(f"{PROJECT_FOLDER}/initial_vocab.json", "r"))

tok = Tokenizer(WordLevel(vocab=vocab, unk_token='<|unk|>'))
tok.pre_tokenizer = Sequence([
    Metaspace(replacement='_', prepend_scheme="never"),
    Digits(individual_digits=True),
    Punctuation()
])
tok.add_special_tokens(["<sn>", "<mn>", "<en>"])

# Mirror the pre-tokenizer with a matching decoder:
tok.decoder = MetaspaceDecoder(replacement='_', prepend_scheme="never")

hf_tok = PreTrainedTokenizerFast(
    tokenizer_object=tok,
    unk_token="<|unk|>",
    pad_token="<|pad|>",
    bos_token="<|bos|>",
    eos_token="<|eos|>",
)

hf_tok.save_pretrained(f"{PROJECT_FOLDER}/tokenizer_custom")
