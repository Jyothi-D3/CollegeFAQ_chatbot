# 🎓 College FAQ Chatbot

An AI-powered College FAQ Chatbot that answers student queries using Retrieval-Augmented Generation (RAG). The application retrieves information from a college knowledge base and generates accurate, context-aware responses using Large Language Models (LLMs).

---

# ✨ Features

- 🎓 College information assistant
- 📚 Retrieval-Augmented Generation (RAG)
- 🔍 Semantic search using ChromaDB
- 📄 Knowledge base ingestion
- 🤖 AI-powered question answering
- 📊 Evaluation dashboard
- 📈 Response quality analysis
- ⚡ Fast Streamlit interface
- 🧠 Context-aware responses

---

# 🏗️ Architecture

```text
                 User Question
                      │
                      ▼
              Streamlit Frontend
                      │
                      ▼
            Question Processing
                      │
                      ▼
            ChromaDB Vector Search
                      │
                      ▼
        Retrieve Relevant Documents
                      │
                      ▼
           Large Language Model
                      │
                      ▼
              Final AI Response
```

---

# 📁 Project Structure

```text
CollegeFAQ_Chatbot/
│
├── app.py
├── ingest.py
├── retrieve.py
├── generate.py
├── evaluate.py
├── evaluation_dashboard.py
├── fix_evaluation.py
├── fix_last.py
├── test_key.py
├── requirements.txt
├── evaluation_results.json
├── evaluation_report.json
├── BVRIT_Hyderabad_Knowledge_Base.docx
├── chroma_db/
├── README.md
└── .gitignore
```

---

# 🛠️ Tech Stack

### Frontend

- Streamlit

### Backend

- Python

### AI & RAG

- OpenAI GPT
- LangChain
- ChromaDB
- Retrieval-Augmented Generation (RAG)

### Database

- ChromaDB Vector Store

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/Jyothi-D3/CollegeFAQ_Chatbot.git

cd CollegeFAQ_Chatbot
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configure Environment

Create a `.env` file.

```env
OPENAI_API_KEY=your_api_key
```

---

## Build the Knowledge Base

```bash
python ingest.py
```

---

## Run the Application

```bash
streamlit run app.py
```

---

# 🔄 Workflow

1. Load the college knowledge base.
2. Convert documents into vector embeddings.
3. Store embeddings in ChromaDB.
4. User asks a question.
5. Retrieve the most relevant documents.
6. Generate an AI response using retrieved context.
7. Display the final answer.
8. Evaluate response quality.

---

# 🎯 Supported Queries

- Admission Process
- Fee Structure
- Courses Offered
- Hostel Information
- Placements
- Scholarships
- Faculty Details
- Campus Facilities
- Examination Rules
- Contact Information

---

# 📊 Evaluation

The project includes evaluation scripts to measure chatbot performance.

- Response Accuracy
- Retrieval Quality
- Context Relevance
- Answer Completeness

---

# 📷 Screenshots

Create a folder named:

```text
screenshots/
├── home.png
├── chatbot.png
├── evaluation.png
└── dashboard.png
```

Then display them:

```markdown
## Home Page

![Home](screenshots/home.png)

## Chatbot

![Chatbot](screenshots/chatbot.png)
```

---

# 🚀 Future Enhancements

- Voice-based interaction
- Multi-language support
- Student login integration
- PDF upload support
- Admin dashboard
- Conversation history
- Feedback collection
- Mobile-friendly UI

---

# 👩‍💻 Author

**Jyothi Islavath**

GitHub: https://github.com/Jyothi-D3

---

# 📄 License

This project is developed for educational and portfolio purposes.
