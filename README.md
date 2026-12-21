# Houseplant care assistant: fine-tuning vs RAG 🌿

Can a small language model answer houseplant questions ("How often do I water my Cyclamen?", "Is this plant safe for my dog?") reliably, and say so when it doesn't know?

We compared three versions of **Qwen2.5-1.5B-Instruct** on the same held-out test questions:

1. **Base model**, out of the box
2. **Fine-tuned** with LoRA on our question–answer data
3. **RAG**: the base model plus retrieval from a Chroma vector database

A team project at Metropolia University of Applied Sciences (team of 3).

| Notebook | |
|---|---|
| Fine-tuning + evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NikaDeg/plant-care-llm/blob/main/notebooks/fine_tuning.ipynb) |
| RAG + evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NikaDeg/plant-care-llm/blob/main/notebooks/rag.ipynb) |

Both run on a free Colab T4 GPU.

## Results

Test split: 120 questions that neither approach saw during training or tuning. All three are scored by the same code (`score()` in both notebooks).

| Question type | n | Base | Fine-tuned | RAG |
|---|---:|---:|---:|---:|
| Answerable: correct answer with the right source | 61 | 0.00 | 0.46 | **0.74** |
| No answer in the data: says "I could not find this" | 39 | 0.00 | **0.95** | 0.33 |
| Retrieval landed on another plant | 11 | 0.00 | 0.45 | **1.00** |
| Sources disagree: says so | 9 | 0.00 | 0.00 | 0.00 |
| **Overall** | 120 | 0.00 | **0.58** | **0.58** |

The overall scores tie, but the two approaches fail in opposite ways:

- **RAG is better at facts.** It answers from retrieved passages, so when the right passage is found it gives the correct answer with its source.
- **Fine-tuning learned the behaviour, not the facts.** The model picked up the dataset's style: citations, and "I could not find this in my sources" replies. But it also produces those replies in the wrong places. For example, it says "the excerpts I retrieved are about Anthurium", when no retrieval happened at all. Validation loss went up in the second epoch (0.62 → 0.72) while training loss kept dropping, so it overfitted. One epoch would likely be better.
- **The base model scores 0** because the metric expects the dataset's answer format (cited URLs, fixed phrases), which it has no reason to produce. Its answers can still sound plausible: it says the Peace Lily is pet-safe, which is wrong.
- **The metric checks behaviour and citations, not whether every fact is true**, so the numbers should be read together with the example answers printed in the notebooks.

## Screenshots

| Fine-tuned vs base (Streamlit) | RAG with retrieved passages (Streamlit) |
|---|---|
| ![Fine-tuned app](docs/screenshots/finetune_app_watering.jpg) | ![RAG app](docs/screenshots/rag_app.jpg) |

## Data

- `questions.jsonl`: 1,800 question–answer rows about 71 houseplant species. Each row has a `query`, a `completion` and `meta` (question type, species, split, cited URLs).
- Built from the free part of FloraDB (watering, toxicity) and linked Wikipedia articles, then turned into Q&A pairs with an LLM. Splits: 1,547 train, 133 validation, 120 test.
- Only a 20-row sample is published here: [`data/questions_sample.jsonl`](data/questions_sample.jsonl). To run the notebooks, upload the full file to the Colab session.

## Method

**Fine-tuning** (`notebooks/fine_tuning.ipynb`)
- LoRA on all attention and MLP projections (r = 16, alpha = 32) with Hugging Face PEFT.
- 2 epochs, learning rate 2e-4, cosine schedule, fp16. Trained on the train split only; validated on the validation split.
- About 23 minutes on a T4.

**RAG** (`notebooks/rag.ipynb`)
- Each fact becomes a document. Common plant names are mined from the questions ("chinese money plant" → *Pilea peperomioides*), so they match.
- Documents are embedded with `all-MiniLM-L6-v2` and stored in Chroma with cosine distance.
- The top 3 passages go into the prompt. The prompt says to answer only from them, cite the source URL, and say when the answer isn't there.
- The prompt was tuned on the validation split. Adding more rules made this 1.5B model worse on ordinary questions, so the prompt was kept short.

**Both** return structured output (Pydantic) and have a Streamlit app (`app/`).

## Data privacy and governance

- The data is about plants only, with no personal data. Only the free part of FloraDB was used.
- Every answer cites its source URL, so a user can check it. For pet-toxicity questions, which can matter for an animal's health, the assistant should point to a vet or a poison control service rather than be the only source.

## Running the apps

The apps in `app/` load the model on a GPU:
- `finetune_app.py` expects the trained adapter in `./my_qwen`, which the fine-tuning notebook creates.
- `rag_app.py` expects the Chroma database in `./chroma_db`, which the RAG notebook creates.

In Colab, run the notebook first, then start the app with the cells at the end of it.

```
pip install -r requirements.txt
streamlit run app/rag_app.py
```

## What we'd try next

- Fine-tune for 1 epoch, or combine both approaches: RAG for facts, plus a light fine-tune for the answer style.
- A vision model, so users can identify a plant from a photo.

## Team

A team project of 3 students, Metropolia University of Applied Sciences.

**My part (NikaDeg):** the fine-tuning (LoRA training, before/after comparison, Pydantic output, Streamlit comparison app) and the evaluation of the fine-tuned model against base and RAG on the shared test set.
