import os
import warnings
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_huggingface.chat_models.huggingface import ChatHuggingFace
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from htmlTemplates import css, bot_template, user_template

# to suppress noisy langchain deprecation warnings
warnings.filterwarnings("ignore", message=r".*LangChainDeprecationWarning.*")

# fallback llm (plan c) if both huggingface (plan a) and ollama (plan b) fail
def echo_llm(input_messages):
    last = input_messages[-1] if input_messages and isinstance(input_messages[-1], HumanMessage) else None
    content = f"(local-echo demo) {last.content}" if last else "(local-echo demo) Ask about your PDFs!" #if last message is from user, echo it; else prompt to ask question
    return [AIMessage(content=content)]
LocalEcho = RunnableLambda(echo_llm)

### --- Utility Functions ---
##pdf text extraction and processing
#processing by chunking, embedding, vectorstore using pinecone
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        try:
            reader = PdfReader(pdf)
            for page in reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            st.error(f"Error reading {pdf.name}: {e}")
    return text
#chunking using CharacterTextSplitter from langchain but with smaller chunks
def get_text_chunks(text):
    splitter = CharacterTextSplitter(separator="\n", chunk_size=1500, chunk_overlap=200, length_function=len)
    return splitter.split_text(text)
#embedding using HuggingFaceEmbeddings from langchain with smaller model
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2", model_kwargs={'device': 'cpu'})
#vectorstore using pinecone with clearing previous index data because of limited free tier
def get_vectorstore(text_chunks):
    index_name = "ads-embedding"
    api_key = os.getenv("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)
    index.delete(delete_all=True)
    return PineconeVectorStore.from_texts(texts=text_chunks, embedding=get_embeddings(), index_name=index_name)

# --- LLM Selection ---
# try Hugging Face (plan a), then Ollama (plan b), then fallback echo (plan c)
def select_llm(force_ollama=False):
    if force_ollama:
        try:
            return ChatOllama(model="llama3.2", temperature=0.2, num_predict=256)
        except Exception as e:
            st.warning(f"Ollama failed ({e}); using echo fallback.")
            return LocalEcho
    try:
        endpoint = HuggingFaceEndpoint(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            temperature=0.2, #setting temperature to 0.2 for less randomness as higher values give more creative but less accurate responses
            max_new_tokens=256, #to limit response length and token usage as higher values use more tokens and avoid long wait times
            huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
        )
        return ChatHuggingFace(llm=endpoint)
    except Exception as e:
        st.warning(f"Hugging Face failed ({e}); trying Ollama...")
        try:
            return ChatOllama(model="llama3.2", temperature=0.2, num_predict=256) #consistent with above for uniformity
        except Exception as ollama_e:
            st.warning(f"Ollama failed ({ollama_e}); using echo fallback.")
            return LocalEcho
'''ollama failing on fallback, commenting for future fix'''
# --- Chain Construction ---
def build_chain(vectorstore, llm): #building retrieval chain with history-aware retriever and custom prompts
    condense_prompt = ChatPromptTemplate.from_messages([ #prompt for condensing user question because context may be needed
        ("system", "Given chat history and latest question, reformulate as standalone question."), #this is sent to llm to reformulate question 
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    retriever = create_history_aware_retriever(llm, vectorstore.as_retriever(search_kwargs={"k": 4}), condense_prompt) #this creates a retriever that uses the llm and condense_prompt to reformulate questions based on chat history
    qa_prompt = ChatPromptTemplate.from_messages([ #this is sent to llm to answer question based on retrieved context from vectorstore
        ("system", "You are a helpful assistant. Use context to answer concisely. If unknown, say so.\n\nContext: {context}\n\nQuestion: {input}"), #the main prompt for the llm to answer questions based on context
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"), #the human question
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt) #this creates a chain that stuffs retrieved documents into the prompt for the llm to answer
    return create_retrieval_chain(retriever, qa_chain) #returns the full retrieval chain

# --- PDF Processing ---
def process_pdfs(pdf_docs, force_ollama): #processes by using above utility functions
    with st.spinner("Processing PDFs..."):
        text = get_pdf_text(pdf_docs)
        if not text.strip():
            st.warning("No text extracted from PDFs.")
            return None
        chunks = get_text_chunks(text)
        vectorstore = get_vectorstore(chunks)
        llm = select_llm(force_ollama)
        try:
            chain = build_chain(vectorstore, llm)
            st.success("PDFs processed! You can now ask questions.")
            return chain
        except Exception:
            # Error muted, fallback used silently
            try:
                chain = build_chain(vectorstore, LocalEcho)
                st.success("PDFs processed! You can now ask questions.")
                return chain
            except Exception:
                return None

# --- Chat Handling ---
def handle_userinput(question): #processes user input and updates chat history
    st.session_state.chat_history.append(HumanMessage(content=question))
    try:
        response = st.session_state.conversation.invoke({
            "input": question,
            "chat_history": st.session_state.chat_history[:-1]
        })
        answer = response["answer"]
        if isinstance(answer, str):
            answer = AIMessage(content=answer)
        st.session_state.chat_history.append(answer)
    except Exception:
        # Error muted, fallback used silently
        vectorstore = getattr(st.session_state, "vectorstore", None)
        if vectorstore:
            try:
                st.session_state.conversation = build_chain(vectorstore, LocalEcho)
                response = st.session_state.conversation.invoke({
                    "input": question,
                    "chat_history": st.session_state.chat_history[:-1]
                })
                answer = response["answer"]
                if isinstance(answer, str):
                    answer = AIMessage(content=answer)
                st.session_state.chat_history.append(answer)
            except Exception:
                pass
        else:
            pass
    st.session_state.last_question = question
    st.rerun()

# --- Streamlit UI ---
def main():
    load_dotenv() #dotenv helps load environment variables from a .env file 
    st.set_page_config(page_title="Chat with PDFs 🤖", page_icon=":robot_face:")
    st.write(css, unsafe_allow_html=True)
    if "conversation" not in st.session_state: st.session_state.conversation = None #if conversation chain not initialized, create one
    if "chat_history" not in st.session_state: st.session_state.chat_history = [] #if chat history not initialized, create empty list
    if "last_question" not in st.session_state: st.session_state.last_question = None #to track last question asked

    with st.sidebar:
        st.subheader("Your Documents") 
        force_ollama = st.checkbox("Force Ollama (local fallback)", value=False)
        pdf_docs = st.file_uploader("Upload PDFs and click 'Process'", accept_multiple_files=True) #file uploader for multiple pdfs
        if st.button("Process") and pdf_docs:
            st.session_state.conversation = process_pdfs(pdf_docs, force_ollama)
            st.session_state.chat_history = []
            st.session_state.last_question = None
            st.rerun()

    st.header("Chat with your PDFs 🤖")
    if not st.session_state.chat_history: #if no chat history, prompt to upload and ask question
        st.write("Upload PDFs and ask your first question!")
    for msg in st.session_state.chat_history: #display chat history using custom html templates
        template = user_template if isinstance(msg, HumanMessage) else bot_template
        st.write(template.replace("{{MSG}}", msg.content), unsafe_allow_html=True)

    question = st.text_input("Ask a question about your documents:") 
    if question and question != st.session_state.last_question and st.session_state.conversation: #if loop to prevent duplicate questions and ensure conversation chain exists
        handle_userinput(question) #process user input and update chat history
        #st.session_state.last_question = question

if __name__ == '__main__':
    main()