# Financial AI Assistant (RAG + Fraud Detection)

An end-to-end Financial AI system that combines:

* RAG-based Question Answering over RBI and SEBI documents
* Real-time Fraud Detection Engine with behavioral features
* Explainable AI with Fraud Type Classification
* Chat-style UI built with Streamlit

---

## Key Features

### 1. Financial QA Assistant (RAG)

* Retrieval-Augmented Generation using FAISS and LLM (Ollama)
* Answers questions from RBI guidelines and SEBI regulations
* Displays source context and confidence score

---

### 2. Advanced Fraud Detection Engine

#### Behavioral Features

* Transaction amount risk
* Device recognition (new vs known)
* Time-based risk (15-minute granularity)
* Transaction velocity (last 1 hour)
* Location anomaly detection
* Account age profiling

---

#### Time-Based Modeling

* Supports 15-minute transaction intervals
* Uses structured time selection:

  * Hour and minute selection
  * Separate AM / PM control
* Converts into risk-aware time buckets

---

#### Explainable AI

* Clean and concise explanations
* No internal feature exposure
* Domain-aligned reasoning

---

#### Fraud Type Classification

* Account Takeover (ATO)
* Mule Activity
* Card Fraud
* Suspicious Transaction

---

### 3. Streamlit UI

* Chat-style conversational interface
* Bottom-aligned input (similar to ChatGPT)
* Sidebar with new chat functionality
* Interactive fraud analyzer dashboard
* Structured input controls for better usability

---

## Architecture

```
                Streamlit UI
                      |
        -------------------------------
        |                             |
   RAG Pipeline               Fraud Analyzer
        |                             |
 FAISS + Embeddings         Feature Engineering
 LLM (Ollama)               Risk Scoring
                            Classification
```

---

## Tech Stack

* LLM: Llama3 (Ollama)
* Vector Database: FAISS
* Backend: Python
* Frontend: Streamlit
* Retrieval: Hybrid (Semantic + BM25)

---

## Project Structure

```
qa-financial-rag/

├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── rag/
│   ├── retrieval/
│   ├── fraud/
│   ├── ingestion/
│   └── processing/
│
├── data/
│   ├── raw_docs/
│   ├── chunks/
│   └── embeddings/
│
├── scripts/
├── evaluation/
└── README.md
```

---

## How to Run

### 1. Clone Repository

```
git clone https://github.com/<your-username>/qa-financial-rag.git
cd qa-financial-rag
```

---

### 2. Install Dependencies

```
pip install -r requirements.txt
```

---

### 3. Start Ollama

```
ollama run llama3:instruct
```

---

### 4. Run Application

```
streamlit run app/streamlit_app.py
```

---

## Example Use Cases

### Financial QA

* What is KYC
* Investor rights as per SEBI

---

### Fraud Detection

Example input:

* Amount: 80000
* Time: 02:30 AM
* Device: new
* Location: new

Output:

* Risk Level: High
* Fraud Type: Account Takeover
* Explanation: Behavioral anomaly detected

---

## Key Highlights

* fraud scoring
* Hybrid retrieval (semantic + keyword search)
* Explainable AI
* Clean and intuitive UI
* Domain-specific fraud modeling

---

## Learnings and Impact

* Built a realistic fraud detection simulation
* Designed interpretable feature engineering
* Integrated LLM with structured decision systems
* Focused on usability and explainability

---

## Future Enhancements

* Fraud decision engine (Block, Review, Allow)
* Deployment on cloud platforms
* Analytics dashboard
* Integration with real transaction datasets

---

## Author

Vaishnavi Turkane
Data Scientist | Fraud Detection | Fintech AI

---

## Acknowledgement

If you find this project useful, consider starring the repository.

## ⭐ If you like this project

Give it a ⭐ on GitHub and feel free to connect!
