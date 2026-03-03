import streamlit as st
import os
import pandas as pd
import plotly.express as px
import warnings
from Bio import SeqIO
from Bio.SeqUtils import molecular_weight
from io import StringIO
from dotenv import load_dotenv

# 1. INITIAL SETUP & CONSOLE CLEANUP
load_dotenv()
warnings.filterwarnings("ignore", category=DeprecationWarning)
# Απενεργοποίηση μηνυμάτων παραλληλισμού της HuggingFace για καθαρότερο log
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# AI & LangChain Imports
from langchain_groq import ChatGroq
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter

# Robust Import για το Tavily
try:
    from langchain_tavily import TavilySearchResults
except ImportError:
    from langchain_community.tools.tavily_search import TavilySearchResults

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

st.set_page_config(page_title="Bio-AI Expert Pro", layout="wide", page_icon="🧬")
st.title("🧬 Bio-AI Expert: Verified Genomic Agent")
st.markdown("---")

# 2. SIDEBAR: DATA PROCESSING & VISUALIZATION
with st.sidebar:
    st.header("🧬 Genomic Input")
    uploaded_file = st.file_uploader("Upload FASTA file", type=["fasta", "fa"])
    
    if uploaded_file:
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        sequences = list(SeqIO.parse(stringio, "fasta"))
        st.success(f"Loaded {len(sequences)} sequences")
        
        data = []
        for seq in sequences:
            seq_len = len(seq.seq)
            
            # Ασφαλής υπολογισμός Μοριακού Βάρους
            try:
                mw = molecular_weight(seq.seq, seq_type="DNA", ambiguous=True)
            except:
                mw = 0
            
            # Προστασία από ZeroDivisionError
            if seq_len > 0:
                gc_content = (seq.seq.count("G") + seq.seq.count("C")) / seq_len * 100
            else:
                gc_content = 0
            
            data.append({
                "ID": seq.id, 
                "Length": seq_len, 
                "GC%": round(gc_content, 2),
                "MW (Da)": round(mw, 2)
            })
        
        df = pd.DataFrame(data)
        st.subheader("Sequence Analytics")
        st.dataframe(df)
        
        # Interactive Chart
        fig = px.bar(df, x="ID", y="MW (Da)", title="Molecular Weight Analysis", 
                     color="GC%", color_continuous_scale="Viridis")
        st.plotly_chart(fig, use_container_width=True)

# 3. AI AGENT TOOLS (FIXED FOR GROQ COMPATIBILITY)
if uploaded_file:
    # RAG: Δημιουργία Vector Store για το αρχείο
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = []
    for seq in sequences:
        content = f"ID: {seq.id}\nDescription: {seq.description}\nSequence: {str(seq.seq)}"
        docs.extend(text_splitter.split_text(content))
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_texts(docs, embeddings)

    # Ορισμός Tool Functions με ρητά ορίσματα (Named Arguments)
    def query_local_dna(query: str):
        """Searches the uploaded genomic file for specific sequences or IDs."""
        results = vectorstore.similarity_search(query, k=2)
        return "\n".join([res.page_content for res in results])

    def bio_calculator(sequence: str):
        """Calculates molecular weight of a DNA sequence string. Handles 'N' bases."""
        from Bio.Seq import Seq
        try:
            clean_seq = sequence.strip().upper()
            if not clean_seq: return "Error: Empty sequence provided."
            temp_seq = Seq(clean_seq)
            mw = molecular_weight(temp_seq, seq_type="DNA", ambiguous=True)
            return f"The molecular weight is {mw:.2f} Daltons."
        except Exception as e:
            return f"Calculation Error: {str(e)}"

    # Κατασκευή Tools με Tool.from_function για σωστό Schema
    local_search = Tool.from_function(
        func=query_local_dna,
        name="Local_DNA_Search",
        description="Search the contents of the uploaded FASTA file. Input: a search query string."
    )

    bio_calc = Tool.from_function(
        func=bio_calculator,
        name="Bio_Calculator",
        description="Calculate the molecular weight of a DNA sequence. Input: a DNA sequence string."
    )
    
    web_search = TavilySearchResults(k=3)

    # AI Agent Initialization
    llm = ChatGroq(api_key=GROQ_API_KEY, model_name="llama-3.3-70b-versatile", temperature=0)
    agent = create_react_agent(llm, tools=[local_search, bio_calc, web_search])

    # 4. CHAT INTERFACE
    st.subheader("💬 AI Scientific Consultation")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Analyze these sequences..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent is reasoning and verifying..."):
                # System prompt instructions
                instruction = f"Context: Genomic research. Query: {prompt}. Use tools to find facts. Use Tavily for biological verification."
                
                try:
                    result = agent.invoke({"messages": [HumanMessage(content=instruction)]})
                    response_text = result["messages"][-1].content
                    
                    # Verification Logic (Badge)
                    is_verified = any(hasattr(m, 'tool_calls') and any('tavily' in str(tc['name']).lower() for tc in m.tool_calls) for m in result['messages'])
                    prefix = "✅ **Verified Analysis:**\n\n" if is_verified else "ℹ️ **Local Analysis:**\n\n"
                    
                    st.markdown(prefix + response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                except Exception as e:
                    st.error(f"Agent Error: {str(e)}")
                    st.info("Tip: Try re-uploading the file or refreshing the app.")
else:
    st.info("👋 Welcome! Please upload a FASTA file in the sidebar to activate the AI Agent.")