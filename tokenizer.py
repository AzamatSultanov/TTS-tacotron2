import torch

class Tokenizer:

    def __init__(self):
        self.eos_token = "<EOS>" #end of sentence (models knows where is the end)
        self.pad_token = "<PAD>" #padding (so we can fill up the shorter texts)
        self.unk_token = "<UNK>" #used for every char that is not in the list

        self.chars = [self.pad_token, self.eos_token, self.unk_token] + \
            list('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!\'\"(),-.:;? ') #full list of allowed chars

        self.char2id = {char: i for i, char in enumerate(self.chars)} #maps a character to its number like '<PAD>': 0
        self.id2char = {i: char for i, char in enumerate(self.chars)} #reverse (0: '<PAD>')

        self.eos_token_id = self.char2id[self.eos_token]
        self.pad_token_id = self.char2id[self.pad_token]
        self.unk_token_id = self.char2id[self.unk_token]
        self.vocab_size = len(self.chars) 

    def encode(self, text, return_tensor=True):
        tokens = [self.char2id.get(char, self.unk_token_id) for char in text] + [self.eos_token_id]

        if return_tensor:
            tokens = torch.tensor(tokens, dtype=torch.long) #nn.embeding expects long

        return tokens

    def decode(self, token_ids, include_special_tokens=False): #don't care about decoding in this project
        chars = []
        for token_id in token_ids:
            char = self.id2char.get(token_id, self.unk_token)
            if include_special_tokens or char not in [self.pad_token, self.eos_token, self.unk_token]:
                chars.append(char)

        return "".join(chars)