# Vivekananda Knowledge Bot

Ask a question about *The Complete Works of Swami Vivekananda*, then ask a follow-up without repeating the topic. This Streamlit app searches the text and asks a language model to explain the retrieved passages in the third person.

Try **“What does Vivekananda say about attachment to the results of work?”** Then ask **“How would that apply to helping someone?”**

![Animation: a two-turn Streamlit chat asks about attachment to the results of work, retrieves passages via MultiQuery and MMR in Pinecone, and rewrites a follow-up question from the last six messages.](docs/demo.svg)

*Illustrative flow drawn from the README example. Live answers retrieve passages and quotations from the indexed PDF at runtime.*

[Retrieval benchmark](https://github.com/404-GeniusNotFound/swami-vivekananda-bot/blob/09d53580bfb5631010544b920b2d716836bbdac2/benchmark/README.md) · [30 labeled questions](https://github.com/404-GeniusNotFound/swami-vivekananda-bot/blob/09d53580bfb5631010544b920b2d716836bbdac2/benchmark/questions.tsv) · [Source PDF](data/Complete%20Works%20of%20Swami%20Vivekananda.pdf)

## How the answer is built

1. [Ingestion](ingest_pinecone.py) splits the PDF into chunks of up to 1,000 characters with 200 characters of overlap. Pinecone hosts the multilingual E5-large embeddings and a 1,024-dimensional cosine index.
2. [Retrieval](rag_chain.py) uses up to six recent messages to rewrite follow-ups. LangChain generates query variants and uses maximal marginal relevance to select two passages from eight candidates per search.
3. **Generation** sends the retrieved text and question to Groq. The prompt asks for a short explanation with direct quotations. Check quotations against the PDF before citing them. The app does not verify quotations or display page citations.
4. [Streamlit](app.py) keeps the conversation in session state. Use **Clear Conversation** to start over.

## Run locally

Use Python 3.12 and run from the repository root.

```sh
git clone https://github.com/404-GeniusNotFound/swami-vivekananda-bot.git
cd swami-vivekananda-bot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt langchain-classic langchain-text-splitters
```

Create a local `.env` file with these settings. Keep credentials out of Git and screenshots.

```dotenv
PINECONE_API_KEY=
PINECONE_INDEX_NAME=
GROQ_API_KEY=
```

**Already have a populated index?** Use its name and skip ingestion. An empty index cannot answer questions.

> [!WARNING]
> Running `ingest_pinecone.py` deletes an existing index with the configured name before recreating it. For a first run, choose an unused name in a dedicated test project. Never point ingestion at an index you want to keep. Index creation and API usage can incur charges.

For a new index only, run `python ingest_pinecone.py` once. It targets AWS us-east-1. Wait for ingestion to finish, then launch the app.

```sh
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Ask a substantive question to test retrieval. A greeting alone uses a canned response. If the UI loads but answers fail, check all three settings and confirm the index contains vectors. The legacy Google connectivity script is unrelated to this Groq and Pinecone pipeline.

## Retrieval experiment

![Animation: ingestion and RAG pipeline alongside CPU retrieval benchmark Hits@5 results for MiniLM L6 v2, BGE small en v1.5, and Multilingual E5 small at 500- and 1,000-character chunks.](docs/how-it-works.svg)

Which settings retrieve the labeled source passage in the first five results? The [CPU benchmark](https://github.com/404-GeniusNotFound/swami-vivekananda-bot/tree/09d53580bfb5631010544b920b2d716836bbdac2/benchmark) compares three local encoders on 30 English questions from PDF pages 18–144. No provider credentials are required for this experiment.

| Encoder | 500-character chunks | 1,000-character chunks |
| --- | ---: | ---: |
| MiniLM L6 v2 | 20/30 | 12/30 |
| BGE small en v1.5 | 24/30 | 23/30 |
| Multilingual E5 small | 24/30 | 21/30 |

The smaller chunks helped all three encoders on this sample. E5-small and BGE-small tied at 24 hits, with mean reciprocal ranks of 0.6633 and 0.6349 respectively. These scores measure passage retrieval on a subset of the book. They do not measure generated answers or the hosted E5-large configuration.

## Layout

| Path | What is in it |
| --- | --- |
| `app.py` | Streamlit UI, custom Vedanta styling, session chat state |
| `rag_chain.py` | `ConversationalRagChain`, follow-up rewriting, `MultiQueryRetriever` + MMR, Groq 70B prompt |
| `ingest_pinecone.py` | One-time PDF chunking (1,000 / 200) and batched Pinecone `multilingual-e5-large` upload |
| `data/` | Source PDF (*Complete Works of Swami Vivekananda*) |
| `docs/` | README animation generators (`make_demo.py`, `make_svg.py`) and rendered SVGs |
