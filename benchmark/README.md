# Which embedding retrieves the supporting passage?

On 30 English questions, E5-small and BGE-small both found the labeled
passage in the top five for 24 questions with 500-character chunks.
E5-small had the best mean reciprocal rank (MRR). BGE-small with larger
chunks lost one hit but used about half the vector storage.

| Encoder (quantized) | Characters | Hits@5 / 30 | MRR | Median query ms |
| --- | ---: | ---: | ---: | ---: |
| MiniLM L6 v2 | 500 | 20 | .4312 | 1.03 |
| MiniLM L6 v2 | 1000 | 12 | .3545 | .81 |
| BGE small en v1.5 | 500 | 24 | .6349 | 2.22 |
| BGE small en v1.5 | 1000 | 23 | .6326 | 1.83 |
| Multilingual E5 small | 500 | 24 | .6633 | 2.30 |
| Multilingual E5 small | 1000 | 21 | .5261 | 2.06 |

## Method

The test uses PDF pages 18 through 144 inclusive. Each TSV row gives the
one-based PDF page, an evidence substring and a question. Text is whitespace
normalized and split within pages at 20% overlap. The resulting 1,356 or 695
chunks use 2,082,816 or 1,067,520 bytes of float32 vectors respectively.
Encode one input at a time, up to 256 tokens, with query/passage prefixes
for E5 and a retrieval instruction for BGE queries. BGE uses CLS pooling,
the other models mean pooling. Rank by exact cosine similarity.

A hit requires the correct page and substring in a top-five chunk. MRR
averages the reciprocal of the first matching rank across the full list.
See results.json for ranks, file hashes and CPU timing including query
embedding and sorting. Timing varies with hardware and other workloads.
This small, manually labeled sample can miss other valid passages. It
measures retrieval only, without query expansion, reranking or generation.
It does not compare the deployed Pinecone E5-large model or change the app.

## Reproduce from the project root (Python 3.12)

Use an isolated environment. Model downloads are about 200 MB. Check the
SHA-256 values against the committed results if upstream revisions change.

```sh
python -m pip install -r benchmark/requirements.txt
models=$(mktemp -d)
for model in all-MiniLM-L6-v2 bge-small-en-v1.5 multilingual-e5-small; do
  mkdir -p "$models/$model"
  for file in tokenizer.json onnx/model_quantized.onnx; do
    curl -fsSL "https://huggingface.co/Xenova/$model/resolve/main/$file" -o "$models/$model/${file##*/}"
  done
done
python benchmark/compare.py "$models"
```
