# Dental Clinical RAG: decision support for medically compromised patients

A retrieval-augmented generation (RAG) system that answers dentists' questions about managing patients with **diabetes, hypertension, bleeding disorders / anticoagulation, and pregnancy**, grounded in open-access clinical literature and guideline pages. Built and evaluated by a practising oral and maxillofacial surgeon.

> **Status:** proof of concept for portfolio purposes. Not validated for clinical use.

## Architecture

```
PDFs (PyPDFLoader) + web pages (WebBaseLoader)
        -> RecursiveCharacterTextSplitter (800 chars, 150 overlap)
        -> BAAI/bge-large-en-v1.5 embeddings (local)
        -> ChromaDB (4,947 chunks, tagged by condition)
        -> similarity retriever (k=7)
        -> LLM (Groq-hosted) with a clinical prompt
        -> answer + retrieved sources
```

## Dataset

- **Knowledge base:** about 46 open-access journal PDFs and 13 web pages across the four conditions (4,947 chunks).
- **Evaluation set:** 72 clinician-written question/ground-truth pairs (29 hypertension, 15 diabetes, 15 pregnancy, 13 bleeding disorders), kept separate from the knowledge base. See `data/evaluation/dental_rag_qa_dataset.csv`.
- The source PDFs are copyrighted and are **not** included in this repository. `data/documents/urls.txt` lists the web sources.

## Evaluation

Scored with [RAGAS](https://docs.ragas.io) using GPT-4o-mini as the judge. All runs use the same 72 questions and the same ChromaDB index; only the generation model, prompt and retriever settings change.

| Version | Generator | Prompt | k | Faithfulness | Answer relevancy | Context recall | Context precision |
|---|---|---|---|---|---|---|---|
| v1 baseline | llama-3.3-70b | standard, numbered | 5 | 0.711 | 0.638 | 0.648 | 0.835 |
| v2 | llama-3.1-8b | stronger, numbered | 7 | 0.753 | invalid (judge errors) | 0.663 | 0.805 |
| v3 | qwen3-32b | stronger, numbered | 7 | 0.722 | 0.549 | 0.678 | 0.810 |
| v4 | qwen3-32b | adaptive | 7 | 0.699 | 0.662 | 0.664 | 0.821 |
| v5 | gpt-oss-120b | adaptive | 7 | 0.746 | 0.669 | 0.672 | 0.813 |
| v6 | v5 + Cohere rerank (planned) | adaptive | 10 -> 5 | not yet run | | | |

Notes:
- The v2 answer-relevancy score came from runs hit by OpenAI timeouts and rate limits, so it is excluded.
- Single runs, no repeats. Differences of about 0.02-0.03 are within normal run-to-run variation and should not be over-read.
- v5 is not a controlled comparison with v1-v4: the generator changed model family, and v1 used a different prompt and k. Groq retired llama-3.3-70b, llama-3.1-8b and qwen3-32b during 2026, so v1-v4 are documented results that cannot be re-run against the live API.
- The v5 adaptive prompt is a reconstruction of the v4 prompt, not byte-identical.
- Per-condition scores and per-question results are in `results/`.

### v5 by condition

| Condition | Faithfulness | Answer relevancy | Context recall | Context precision |
|---|---|---|---|---|
| Bleeding disorders (13) | 0.832 | 0.694 | 0.808 | 0.866 |
| Diabetes (15) | 0.683 | 0.720 | 0.450 | 0.823 |
| Hypertension (29) | 0.762 | 0.635 | 0.767 | 0.764 |
| Pregnancy (15) | 0.704 | 0.662 | 0.594 | 0.850 |

## Findings so far

- **Prompt format drives answer relevancy.** Forcing a four-point numbered structure on every question made simple factual questions score near zero on RAGAS relevancy. An adaptive format (short prose for simple questions) raised it from 0.549 to 0.662 on the same model.
- **Retrieval precision is consistently good (0.80-0.84)** but recall is the weak point (about 0.65-0.68), especially for multi-condition scenarios.
- **Recall varies sharply by condition.** In v5, bleeding disorders reaches 0.81 but diabetes only 0.45 and pregnancy 0.59. Diabetes is the clearest corpus-coverage gap.
- **Best run so far is v5 (gpt-oss-120b, adaptive prompt):** faithfulness 0.746 is up about 0.05 on v4. The other metrics moved by less than normal run-to-run variation.
- **Faithfulness is still below the level I would want for clinical use** (target above 0.85). Only bleeding disorders (0.83) comes close.

## Experiment history

1. **v1:** Llama-3.3-70B, baseline prompt, k=5.
2. **v2:** Llama-3.1-8B, stronger prompt, k=7 (relevancy score invalid because of judge errors).
3. **v3 / v4:** Qwen3-32B with the numbered prompt, then the adaptive prompt.
4. **v5:** gpt-oss-120b with the adaptive prompt (current best).

Groq retired the earlier models during 2026, so the notebooks in `notebooks/archive/` document that work but cannot be re-run as they are.

## Known limitations

- The corpus is open-access material, not all US-specific. For example, pregnancy antibiotic answers did not reliably surface amoxicillin as first line, traced to a gap in US dental-specific pregnancy sources.
- Some questions retrieve all chunks from a single paper (low source diversity).
- Evaluation is by LLM judge plus the author's own review, not independent multi-clinician validation.
- Not a medical device and not a substitute for clinical judgement.

## Repository layout

```
notebooks/          01_ingest_and_vectorstore, 02_rag_chain, 03_ragas_evaluation (current, v5)
notebooks/archive/  earlier Llama-8B / Llama-70B / Qwen runs (models since retired by Groq)
data/               evaluation/ (Q&A set), documents/urls.txt (PDFs excluded)
results/            RAGAS scores per run (retrieved text removed) and experiment logs
```

## Running it

```bash
conda create -n dental_rag python=3.10
conda activate dental_rag
pip install -r requirements.txt
```

Create a `.env` in the project root with your own keys: `groqkey=...` (Groq, for generation) and `OPENAI_API_KEY=...` (OpenAI, for the RAGAS judge). The notebooks read exactly these names. You will need to supply your own source PDFs in `data/documents/<condition>/`, then run notebook 01 to build the index. Index build with bge-large on CPU took about 2.5 hours.

## Roadmap

- Reranking (Cohere) experiment
- Streamlit app with source display, deployed publicly
- Larger and more US-specific corpus; multi-reviewer validation
