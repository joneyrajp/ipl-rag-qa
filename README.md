# 🏏 IPL 2024 RAG Q&A System

> A Retrieval-Augmented Generation (RAG) system that answers natural language questions about IPL 2024 using your own match data — no external API required.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-TF--IDF-orange)
![RAG](https://img.shields.io/badge/Architecture-RAG-green)

---

## 🧠 What is RAG?

**RAG (Retrieval-Augmented Generation)** is an AI architecture that:

1. **Retrieves** relevant information from a knowledge base (your data)
2. **Augments** a prompt with that retrieved context
3. **Generates** an accurate, grounded answer

Instead of relying on an LLM's pre-trained knowledge (which can hallucinate), RAG grounds answers in *your actual data*.

```
User Question → TF-IDF Vectorizer → Cosine Similarity Search → Retrieved Docs → Answer
```

---

## 📊 What can you ask?

| Sample Question | What it demonstrates |
|---|---|
| "Who won IPL 2024?" | Champion retrieval |
| "How did SRH perform this season?" | Team-level aggregation |
| "Who won the most Player of the Match awards?" | Player analytics |
| "Does winning the toss help?" | Statistical insight |
| "How did KKR perform?" | Team-specific filtering |
| "Tell me about the IPL final" | Event retrieval |

---

## 🏗️ Architecture

```
ipl-rag-qa/
│
├── data/
│   └── ipl_2024_matches.csv     ← Knowledge source (66 matches)
│
├── rag_engine.py                ← Core RAG logic
│   ├── IPLKnowledgeBase         # Converts CSV → 114 text documents
│   ├── VectorIndex              # TF-IDF vectorizer + cosine similarity
│   └── AnswerGenerator          # Formats retrieved context into answers
│
├── app.py                       ← Streamlit web interface
├── requirements.txt
└── README.md
```

---

## 🔧 RAG Pipeline (step by step)

### Step 1 — Knowledge Base (114 documents)
The CSV is converted into natural language documents:
- **66 match documents** — one per IPL 2024 match
- **10 team summary documents** — stats per team
- **38 player documents** — Player of Match records

### Step 2 — Vectorisation (TF-IDF)
Documents are converted to numerical vectors using **TF-IDF (Term Frequency–Inverse Document Frequency)** with bigrams. This captures the importance of words in context.

### Step 3 — Retrieval (Cosine Similarity)
When a question is asked, it is vectorised and **cosine similarity** is computed against all 114 document vectors. The top-4 most relevant documents are retrieved.

### Step 4 — Generation
Retrieved documents are passed to the answer generator, which formats a clear, structured response. The app also shows which source documents were used and their relevance scores.

---

## 🚀 How to Run

**Step 1 — Clone this repository**
```bash
git clone https://github.com/yourusername/ipl-rag-qa.git
cd ipl-rag-qa
```

**Step 2 — Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3 — Run the Streamlit app**
```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`

**Or test the RAG engine directly in terminal:**
```bash
python rag_engine.py
```

---

## 📈 Key Results

| Metric | Value |
|---|---|
| Documents indexed | 114 |
| TF-IDF features | ~1,163 |
| Matches covered | 66 (full IPL 2024 season) |
| Average retrieval time | < 0.1 seconds |
| Champion | KKR 🏆 |
| Runners-up | SRH 🟠 |
| SRH Win Rate | 68.8% |

---

## 🛠️ Tech Stack

| Tool | Role in RAG |
|---|---|
| Python 3 | Core language |
| Pandas | Data loading and document creation |
| Scikit-learn | TF-IDF vectorisation + cosine similarity |
| NumPy | Vector operations |
| Streamlit | Web interface |

---

## 🔮 Upgrade Path (LLM Integration)

This project uses rule-based generation for simplicity. To upgrade to full LLM-powered answers:

```python
# Replace AnswerGenerator with an OpenAI/Anthropic call:
import openai

def generate_with_llm(question, context_docs):
    context = "\n".join([d['text'] for d in context_docs])
    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Answer questions about IPL 2024 based on the context provided."},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content
```

---

## 👤 About

**Joney Raj** — Aspiring Data Analyst & AI Engineer  
Skills: Python · RAG · NLP · Streamlit · SQL · Power BI  
📍 Hyderabad, India

---

*Part of my GenAI portfolio. This project demonstrates RAG architecture concepts using cricket data.*
