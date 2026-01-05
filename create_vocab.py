import nltk
nltk.download('punkt')
from nltk.tokenize import word_tokenize
import json
from tqdm import tqdm

PROJECT_FOLDER = "Num-Value-Model"

dataset = json.load(open("Preprocess-NumberCookbook-Dataset/train_clean.json", "r"))
set_words = set()
for task, task_data in tqdm(dataset.items()):
    for num_d, example in task_data.items():
        for ex in example[:100]:
            wlist = word_tokenize(ex)
            wlist = [w for w in wlist if not any(char.isdigit() for char in w)]
            set_words.update(wlist)    

set_words.update(list("abcdefghijklmnopqrstuvwxyz"))
set_words.update(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
set_words.update(list("0123456789"))
set_words.update(['_'])

tokens = list(set_words)
tokens = sorted(tokens, key=lambda x: (len(x), x))

tokens = [
    '<|pad|>',
    '<|unk|>',
    '<|bos|>',
    '<|eos|>',
    '<sn>',
    '<mn>',
    '<en>'
] + tokens

vocab = {t: i for i, t in enumerate(tokens)}

json.dump(vocab, open(f"{PROJECT_FOLDER}/initial_vocab.json", "w"), indent=4)