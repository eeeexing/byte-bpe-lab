"""A small, deterministic byte-level BPE tokenizer."""
import argparse
from collections import Counter


def merge(ids, pair, new_id):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


class ByteBPE:
    def __init__(self):
        self.rules = []
        self.vocab = [bytes([i]) for i in range(256)]

    @classmethod
    def train(cls, text, steps=64):
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        model = cls()
        ids = list(text.encode())
        for _ in range(steps):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < 2:
                break
            left, right = pair
            ids = merge(ids, pair, len(model.vocab))
            model.rules.append(pair)
            model.vocab.append(model.vocab[left] + model.vocab[right])
        return model

    def encode(self, text):
        ids = list(text.encode())
        for token, pair in enumerate(self.rules, 256):
            ids = merge(ids, pair, token)
        return ids

    def decode(self, ids):
        data = bytearray()
        for token in ids:
            if not 0 <= token < len(self.vocab):
                raise ValueError(f"unknown token: {token}")
            data.extend(self.vocab[token])
        return data.decode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default="大模型学习AI")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--corpus", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    corpus = args.corpus.read() if args.corpus else "大模型学习语言。大模型学习知识。AI模型学习AI。"
    bpe = ByteBPE.train(corpus, args.steps)
    if args.trace:
        for index, pair in enumerate(bpe.rules, 256):
            print(f"{pair} -> {index} {bpe.vocab[index]!r}")
    tokens = bpe.encode(args.text)
    print(f"{len(args.text.encode())} bytes -> {len(tokens)} tokens")
    print(tokens)
    print(bpe.decode(tokens))
