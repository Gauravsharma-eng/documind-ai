<p align="center">
  <img src="assets/documind_ai_banner.png" alt="DocuMind AI" width="720">
</p>

<p align="center">
  <a href="https://smart-pdf-gaurav.streamlit.app/"><b>🚀 Live Demo</b></a> ·
  <a href="https://linkedin.com/in/gaurav-sharma-aa584a257">LinkedIn</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-App-red" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangChain-RAG-green" alt="LangChain">
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Store-orange" alt="ChromaDB">
  <img src="https://img.shields.io/badge/Groq-LLM-purple" alt="Groq">
</p>

# DocuMind AI

A RAG-powered PDF chatbot. Upload any PDF, get an instant executive summary, and ask questions. Every answer streams in real time and shows the **source page numbers** it came from.

> **No PDF handy?** Click **"Try sample PDF"** in the live demo to see it work in one click.

## ✨ Features

- 📂 **Upload and analyze PDFs** (up to 20 MB / 100 pages)
- 📌 **Auto summary:** a 3-bullet executive summary is generated on upload
- 💬 **Chat with your document:** answers are grounded only in the PDF content
- 📚 **Page-wise citations** under every answer
- ⚡ **Streaming responses** (word by word)
- 🧠 **Conversation memory:** follow-up questions work
- 💡 **Example question buttons** and a **sample PDF** for quick demo
- 📥 **Download chat history** as a text file
- 🔒 **Per-user isolation:** each session gets its own in-memory vector store

## 🧩 How it works

```
PDF → text chunks → embeddings → ChromaDB → top-k retrieval → Groq LLM → streamed answer + page sources
```

1. **Load and split:** `PyPDFLoader` reads the PDF; `RecursiveCharacterTextSplitter` creates chunks (600 characters, 100 overlap).
2. **Embed:** Hugging Face `all-MiniLM-L6-v2` converts each chunk to a vector.
3. **Store:** vectors go into an in-memory **ChromaDB** collection unique to the session.
4. **Retrieve:** the question is embedded and the 4 most similar chunks are fetched.
5. **Generate:** the chunks and the recent chat history are sent to a **Groq**-hosted LLM, with a prompt that tells it to answer only from the context.

## 🛠️ Tech stack

| Technology | Role |
|---|---|
| Python | Core language |
| Streamlit | Web UI, chat interface, deployment |
| LangChain | PDF loading, text splitting, vector store integration |
| ChromaDB | Vector database for similarity search |
| Hugging Face Embeddings | Semantic text embeddings (`all-MiniLM-L6-v2`) |
| Groq API | Fast LLM inference with streaming |

## ⚙️ Run locally

```bash
git clone https://github.com/Gauravsharma-eng/documind-ai.git
cd documind-ai
pip install -r requirements.txt
```

Create a file `.streamlit/secrets.toml` and add your Groq API key (get a free key from [console.groq.com](https://console.groq.com)):

```toml
GROQ_API_KEY = "your_key_here"
```

Start the app:

```bash
streamlit run app.py
```

> Never commit `secrets.toml` to GitHub. Add `.streamlit/secrets.toml` to your `.gitignore`.

## 📁 Project structure

```
documind-ai/
├── app.py              # Streamlit app (UI + RAG pipeline)
├── requirements.txt
├── assets/             # Logo, banner and sample PDF
└── .github/workflows/  # CI
```

## ⚠️ Limitations

- Scanned PDFs (images only) are not supported, because there is no text layer to read.
- The free Groq tier has rate limits. If the server is busy, wait about 30 seconds and retry.
- Please do not upload sensitive or personal documents.

## 🔮 Future improvements

- OCR support for scanned PDFs
- Multiple PDFs in one chat
- Highlighting the exact source passage
- Voice input

## 👨‍💻 Author

**Gaurav Sharma**, AI/ML Engineer
[LinkedIn](https://linkedin.com/in/gaurav-sharma-aa584a257) · [GitHub](https://github.com/Gauravsharma-eng)

⭐ If you found this project useful, please give it a star!
