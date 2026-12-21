"""CPU-only retrieval comparison. Never reads app credentials or writes to Pinecone."""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pymupdf
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
MODELS = ["all-MiniLM-L6-v2", "bge-small-en-v1.5", "multilingual-e5-small"]


def corpus(size):
    with pymupdf.open(HERE.parent / "data/Complete Works of Swami Vivekananda.pdf") as pdf:
        for number in range(18, 145):
            text = " ".join(pdf[number - 1].get_text().split())
            for offset in range(0, len(text), size * 4 // 5):
                yield number, text[offset:offset + size]
                if offset + size >= len(text):
                    break


def encoder(folder):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    model = ort.InferenceSession(str(folder / "model_quantized.onnx"), opts,
                                 providers=["CPUExecutionProvider"])
    bge = folder.name.startswith("bge")

    def encode(text, query=False):
        if folder.name.startswith("multilingual-e5"):
            text = ("query: " if query else "passage: ") + text
        elif query and bge:
            text = "Represent this sentence for searching relevant passages: " + text
        ids = np.array([tok.encode(text).ids], dtype=np.int64)
        inputs = dict(input_ids=ids, attention_mask=np.ones_like(ids), token_type_ids=np.zeros_like(ids))
        tokens = model.run(None, {i.name: inputs[i.name] for i in model.get_inputs()})[0][0]
        vector = tokens[0] if bge else tokens.mean(axis=0)
        return vector / np.linalg.norm(vector)
    return encode


def evaluate(encode, cases, size):
    docs = list(corpus(size))
    start = time.perf_counter()
    index = np.stack([encode(text) for _, text in docs])
    seconds = time.perf_counter() - start
    ranks, times = {}, []
    for page, anchor, question in cases:
        gold = {i for i, (p, text) in enumerate(docs) if p == int(page) and anchor in text}
        if not gold:
            raise ValueError(f"Missing evidence on page {page}")
        start = time.perf_counter()
        order = np.argsort(-(index @ encode(question, query=True)), kind="stable")
        times.append((time.perf_counter() - start) * 1000)
        ranks[page] = next(k for k, i in enumerate(order, 1) if i in gold)
    return dict(chars=size, chunks=len(docs), hits_at_5=sum(r <= 5 for r in ranks.values()),
                mrr=round(sum(1/r for r in ranks.values()) / len(cases), 4),
                median_query_ms=round(float(np.median(times)), 2), index_seconds=round(seconds, 2),
                index_bytes=index.nbytes, ranks=ranks)


if __name__ == "__main__":
    cases = list(csv.reader((HERE / "questions.tsv").read_text().splitlines(), delimiter="\t"))
    assert len(cases) == len({row[0] for row in cases}) == 30
    results = {}
    for name in MODELS:
        folder = Path(sys.argv[1]) / name
        encode = encoder(folder)
        results[name] = {"sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in [folder / "model_quantized.onnx", folder / "tokenizer.json"]}}
        for size in [500, 1000]:
            row = evaluate(encode, cases, size)
            results[name][size] = row
            print(name, size, row["hits_at_5"], row["mrr"], flush=True)
        (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
