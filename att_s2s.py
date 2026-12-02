"""Attention-based recurrent encoder-decoder baseline for CJOG."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from egc.io import read_json


class AttentionSeq2Seq(nn.Module):
    def __init__(self, vocabulary_size, embedding_size, hidden_size, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=pad_id)
        self.encoder = nn.GRU(embedding_size, hidden_size, bidirectional=True, batch_first=True)
        self.initialize_decoder = nn.Linear(2 * hidden_size, hidden_size)
        self.attention_keys = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.attention_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.energy = nn.Linear(hidden_size, 1, bias=False)
        self.decoder = nn.GRUCell(embedding_size + 2 * hidden_size, hidden_size)
        self.readout = nn.Linear(3 * hidden_size + embedding_size, vocabulary_size)

    def encode(self, tokens):
        encoded, final = self.encoder(self.embedding(tokens))
        initial = torch.tanh(self.initialize_decoder(torch.cat((final[0], final[1]), dim=-1)))
        return encoded, self.attention_keys(encoded), initial

    def step(self, previous, state, context, keys):
        query = self.attention_query(state).unsqueeze(1)
        weights = self.energy(torch.tanh(keys + query)).squeeze(-1).softmax(-1)
        attended = torch.bmm(weights.unsqueeze(1), context).squeeze(1)
        embedded = self.embedding(previous)
        decoder_input = torch.cat((embedded, attended), dim=-1)
        state = self.decoder(decoder_input, state)
        return self.readout(torch.cat((state, decoder_input), dim=-1)), state


class AttS2S:
    def __init__(self, directory, device):
        directory = Path(directory)
        cfg = read_json(directory / "config.json")
        self.vocabulary = read_json(directory / "vocab.json")
        if not isinstance(self.vocabulary, list) or not all(isinstance(t, str) and t for t in self.vocabulary):
            raise ValueError("AttS2S vocabulary must be a JSON array of tokens")
        self.ids = {token: i for i, token in enumerate(self.vocabulary)}
        if len(self.ids) != len(self.vocabulary) or not {"<bos>", "<eos>", "<pad>", "<unk>"} <= self.ids.keys():
            raise ValueError("AttS2S requires unique tokens and the four reserved tokens")
        self.max_input_tokens = int(cfg["max_input_tokens"])
        if self.max_input_tokens < 1:
            raise ValueError("AttS2S max_input_tokens must be positive")
        self.device = device
        self.model = AttentionSeq2Seq(len(self.ids), cfg["embedding_size"], cfg["hidden_size"], self.ids["<pad>"])
        self.model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def generate(self, facts, max_new_tokens):
        tokens = [self.ids.get(character, self.ids["<unk>"]) for character in facts.strip()]
        if not tokens or len(tokens) > self.max_input_tokens:
            return "", "input_length"
        states, keys, decoder = self.model.encode(torch.tensor([tokens], device=self.device))
        previous = torch.tensor([self.ids["<bos>"]], device=self.device)
        generated = []
        for _ in range(max_new_tokens):
            logits, decoder = self.model.step(previous, decoder, states, keys)
            logits[:, [self.ids["<pad>"], self.ids["<bos>"]]] = -torch.inf
            previous = logits.argmax(-1)
            index = previous.item()
            if index == self.ids["<eos>"]:
                return "".join(generated), "stop"
            generated.append(self.vocabulary[index])
        return "".join(generated), "length"
