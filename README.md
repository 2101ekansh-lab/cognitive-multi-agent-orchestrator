# Multi-Agent AI System

LangGraph • Google Gemini • Streamlit

## Architecture

```
User Input
    │
    ▼
┌─────────────┐
│  Supervisor │  ← decides which agents to call
└──────┬──────┘
       │  routes to one or more of:
  ┌────┼──────────┬──────────────┐
  ▼    ▼          ▼              ▼
📄 Doc  🖼️ Image  🌐 Web       ✍️ Response
Agent   Agent    Agent         Agent
  │      │         │              │
  └──────┴─────────┴──────────────┘
                                  │
                              Final Answer
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or install packages individually (see below).

### 2. Get API keys

| Key | Where to get |
|-----|-------------|
| Google API Key | https://aistudio.google.com/app/apikey |
| Tavily API Key | https://tavily.com (optional — for live web search) |

### 3. Run the app

```bash
streamlit run app.py
```

Enter your Google API key in the sidebar and start chatting.

---

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI — chat, evaluation dashboard, history |
| `agents.py` | LangGraph graph — supervisor + 4 specialist agents |
| `evaluation.py` | LLM-as-judge evaluation framework |
| `requirements.txt` | Python dependencies |

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Factual correctness vs ground truth |
| Hallucination | Rate of invented facts (lower = better) |
| Relevance | How on-topic the response is |
| Completeness | Whether all aspects of the task are addressed |
| Coherence | Logical structure and clarity |
| Overall | Mean of the above (hallucination inverted) |

All scores are on a 0 – 1 scale, computed by Gemini acting as judge.

---

## Batch Evaluation

```python
from agents import run_pipeline
from evaluation import Evaluator

evaluator = Evaluator(api_key="YOUR_GOOGLE_KEY")

test_cases = [
    {"task": "Explain black holes", "ground_truth": "..."},
    {"task": "What is photosynthesis?"},
]

def run_fn(task, document_text="", image_data=""):
    return run_pipeline(task=task, api_key="YOUR_GOOGLE_KEY",
                        document_text=document_text, image_data=image_data)

suite = evaluator.batch_evaluate(test_cases, run_fn)
print(suite.summary())
```# Multi-agent-document-analyzer
