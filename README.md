# Chat with PDFs 🤖

A simple app to upload PDFs and chat with them using AI. Ask questions about your documents, and get answers based on the content!

## What It Does

- Upload one or more PDF files
- The app reads the PDFs, breaks them into small pieces, and stores them in a database
- Use AI to find the right parts and answer your questions
- Keeps track of your chat history so the AI remembers previous questions
- Works with free AI services (Hugging Face) or local AI (Ollama) if available

## Features

- Easy upload and process PDFs
- Chat interface like a messenger
- Handles errors gracefully (falls back to simple echo if AI fails)
- Supports multiple PDFs at once
- Option to use local AI for privacy

## Quick Start

1. Make sure you have Docker installed (or Python 3.10+)
2. Clone or download the code
3. Set up your keys (see below)
4. Run with Docker or locally

## Installation

### Using Docker (Recommended)

If you have Docker:

1. Build the image:
   ```bash
   docker build -t chat-pdfs .
   ```

2. Run the container:
   ```bash
   docker run -p 8501:8501 chat-pdfs
   ```

3. Open your browser to `http://localhost:8501`

### Local Install (Without Docker)

1. Install Python 3.10+

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the app:
   ```bash
   streamlit run actualmain2.py
   ```

5. Open `http://localhost:8501` in your browser

## Setup

### Environment Variables

Create a `.env` file in the project root with these (get keys from the services):

```env
PINECONE_API_KEY=your_pinecone_key_here
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
```

- **Pinecone**: For storing PDF chunks (free tier works for small use)
- **Hugging Face**: For AI model (free API key from huggingface.co)

If you have Ollama installed locally (download from ollama.com), check the "Force Ollama" box in the sidebar for local AI.

### htmlTemplates.py

Make sure you have `htmlTemplates.py` in the same folder. It should have:

- `css`: Styles for the chat UI
- `bot_template` and `user_template`: HTML for message bubbles

## How to Use

1. Open the app in your browser
2. In the sidebar: Upload PDF(s) and click "Process"
3. (Optional) Check "Force Ollama" if you want local AI
4. In the main area: Type a question like "What is the main topic?"
5. Get answers! Chat history is saved during the session

## Tips

- Keep PDFs under 10MB total for fast processing
- Questions work best if specific (e.g., "Summarize page 5")
- If no answer, it might say "I don't know" or echo your question

## Troubleshooting

- **No text from PDF**: Try a different PDF; some scans don't extract well
- **AI fails**: Check your API keys. Or use Ollama local
- **Pinecone error**: Free tier limit? Delete old indexes or upgrade
- **Slow?**: Use smaller PDFs or lower max_new_tokens in code
- **Warnings in console**: Normal for LangChain; ignore unless errors

## Tech Stack

- **Frontend**: Streamlit (easy web app)
- **PDF Reading**: PyPDF
- **AI**: Hugging Face (default) or Ollama (local)
- **Search**: LangChain + Pinecone (vector database)
- **Embeddings**: Sentence Transformers (small model)

## License

MIT License – use it freely!

## Questions?

Open an issue or email [fariha.shaikh02@gmail.com]. Built with ❤️ using open-source tools.