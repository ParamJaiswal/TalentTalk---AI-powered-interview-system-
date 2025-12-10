# src/dynamic_workflow.py
# Enhanced workflow with runtime-safe embeddings fallback (Google -> OpenAI -> local)

import os
import uuid
import time
from typing import TypedDict, Sequence, Annotated
from operator import add

# LangGraph imports
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages

# LangChain / Google / Chroma imports
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, ToolMessage
from langchain.tools.retriever import create_retriever_tool
from langchain.prompts import PromptTemplate
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# PDF generation helper (project-local)
from src.pdf_utils import generate_pdf

# Try to import optional Streamlit for friendly UI warnings; if not present, set st = None
try:
    import streamlit as st
except Exception:
    st = None

# Guard import for ResourceExhausted (Google errors). If not available, use a generic Exception class.
try:
    from google.api_core.exceptions import ResourceExhausted
except Exception:
    class ResourceExhausted(Exception):
        pass

# --- State Type ---
class AgentState(TypedDict):
    mode: str
    num_of_q: int
    num_of_follow_up: int
    position: str
    evaluation_result: Annotated[str, add]
    company_name: str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    report: Annotated[str, add]
    pdf_path: str | None
    resume_path: str | None
    questions_path: str | None

# --- LLMs ---
llm = init_chat_model("google_genai:gemini-2.5-flash-lite-preview-06-17")
evaluator_llm = init_chat_model("google_genai:gemini-2.5-flash-lite-preview-06-17", temperature=0.0)

# --- Embeddings: fallback order Google -> OpenAI -> Local (sentence-transformers) ---
embeddings = None

# 1) Try Google generative embeddings (may be present but runtime quota can still fail)
try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
except Exception:
    embeddings = None

# 2) If Google not available, try OpenAI (only if OPENAI_API_KEY present)
if embeddings is None:
    try:
        from langchain.embeddings import OpenAIEmbeddings
        if os.environ.get("OPENAI_API_KEY"):
            embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    except Exception:
        embeddings = None

# 3) Final fallback: local sentence-transformers (must have sentence-transformers installed)
if embeddings is None:
    try:
        from src.embeddings_local import LocalSentenceTransformerEmbeddings
        embeddings = LocalSentenceTransformerEmbeddings()
    except Exception as e:
        # raise a clear error if no backend is available
        raise RuntimeError(
            "No embeddings backend available. Install sentence-transformers or set OPENAI_API_KEY, "
            "or enable Google Generative API quota."
        ) from e

# --- Prompts (kept similar to original, trimmed for readability) ---
interviewer_prompt = PromptTemplate(
    input_variables=["mode", "company_name", "position", "number_of_questions", "number_of_followup"],
    template="""
        You are an {mode} AI interviewer for a leading tech company called {company_name}, conducting an interview for a {position} position.
        Start by introducing yourself as the interviewer and asking the candidate to introduce themselves.
        Use resume and question retrieval tools when appropriate.
        Ask one introduction question, one project question from the resume, then {number_of_questions} technical questions with up to {number_of_followup} follow-ups.
        After the interview finishes, output exactly: "Thank you, that's it for today."
        Begin the interview now.
    """
)

evaluator_prompt = PromptTemplate(
    input_variables=["num_of_q", "num_of_follow_up", "position"],
    template="""
You are an AI evaluator for a job interview. Evaluate the candidate's responses based on relevance, clarity, and depth.
You will receive one Introduction question, one project question, and {num_of_q} technical questions with up to {num_of_follow_up} follow-ups about {position}.
Output a structured evaluation with scores 1-10 and short reasoning for each evaluated item.
"""
)

report_writer_prompt = PromptTemplate(
    input_variables=["position", "company_name", "interview_transcript", "evaluation_report"],
    template="""
You are an AI HR Report Writer. Generate a concise, professional HR report for {company_name} about a candidate interviewed for {position}.
Focus on: Candidate Summary, Strengths, Areas for Development, Key Technical Skills, Communication, and Recommendation.
--- Interview Transcript:
{interview_transcript}
--- Evaluation Report:
{evaluation_report}
"""
)

# --- Text splitter (shared) ---
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# --- Helper: build Chroma with runtime fallback (handles Google 429 ResourceExhausted) ---
def build_chroma_from_documents(documents, embeddings_instance, collection_name_prefix="collection"):
    """
    Build a Chroma vectorstore from documents using the provided embeddings_instance.
    If a Google quota error (ResourceExhausted) occurs, this will fall back to OpenAI (if OPENAI_API_KEY set)
    and finally to local sentence-transformers.

    Returns: (vectorstore, backend_name)
    """
    collection_name = f"{collection_name_prefix}_{uuid.uuid4().hex[:8]}"
    try:
        vs = Chroma.from_documents(documents=documents, embedding=embeddings_instance, collection_name=collection_name)
        return vs, embeddings_instance.__class__.__name__ if hasattr(embeddings_instance, "__class__") else str(type(embeddings_instance))
    except ResourceExhausted as e:
        # Show Streamlit-friendly warning if running in UI
        try:
            if st:
                st.warning("Google embedding quota exhausted (429). Falling back to another embeddings backend.")
        except Exception:
            pass

        # Try OpenAI if available
        try:
            from langchain.embeddings import OpenAIEmbeddings
            if os.environ.get("OPENAI_API_KEY"):
                fallback = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
                vs = Chroma.from_documents(documents=documents, embedding=fallback, collection_name=collection_name + "_openai")
                return vs, "OpenAIEmbeddings"
        except Exception:
            pass

        # Final fallback: local sentence-transformers
        try:
            from src.embeddings_local import LocalSentenceTransformerEmbeddings
            fallback = LocalSentenceTransformerEmbeddings()
            vs = Chroma.from_documents(documents=documents, embedding=fallback, collection_name=collection_name + "_local")
            return vs, "LocalSentenceTransformerEmbeddings"
        except Exception as ex2:
            raise RuntimeError(
                "Failed to build vectorstore with Google/OpenAI/local embeddings. "
                "Install sentence-transformers or set OPENAI_API_KEY or enable Google quota."
            ) from ex2
    except Exception:
        # Any other runtime error: try local fallback before failing
        try:
            from src.embeddings_local import LocalSentenceTransformerEmbeddings
            fallback = LocalSentenceTransformerEmbeddings()
            vs = Chroma.from_documents(documents=documents, embedding=fallback, collection_name=collection_name + "_local")
            return vs, "LocalSentenceTransformerEmbeddings"
        except Exception:
            raise

# --- Retriever initializers (questions and resume) ---
INTERVIEW_QUESTIONS_DEFAULT = "data/default_questions.pdf"
DEFAULT_RESUME_DEFAULT = "data/default_resume.pdf"

def initialize_questions_retriever(questions_path=None):
    """
    Initialize the questions retriever tool using the provided PDF path or the default.
    Returns: create_retriever_tool result (a LangChain retriever tool)
    """
    questions_file = questions_path if questions_path and os.path.exists(questions_path) else INTERVIEW_QUESTIONS_DEFAULT
    loader = PyPDFLoader(questions_file)
    pages = loader.load()
    pages_split = text_splitter.split_documents(pages)
    # Build chroma safely (may fallback if Google embeddings 429)
    questions_vectorstore, backend = build_chroma_from_documents(pages_split, embeddings, collection_name_prefix="questions")
    retriever = questions_vectorstore.as_retriever(search_kwargs={"k": 3})
    questions_retriever_tool = create_retriever_tool(
        retriever,
        "retrieve_questions",
        "Search and return interview questions related to the {position} position from the knowledge base. Use this to get technical questions to ask the candidate.",
    )
    if st:
        try:
            st.info(f"Questions retriever initialized using embeddings backend: {backend}")
        except Exception:
            pass
    return questions_retriever_tool

def initialize_resume_retriever(resume_path=None):
    """
    Initialize the resume retriever tool using the provided resume path or the default.
    Returns: create_retriever_tool result
    """
    resume_file = resume_path if resume_path and os.path.exists(resume_path) else DEFAULT_RESUME_DEFAULT
    loader = PyPDFLoader(resume_file)
    resume = loader.load()
    resume_split = text_splitter.split_documents(resume)
    resume_vectorstore, backend = build_chroma_from_documents(resume_split, embeddings, collection_name_prefix="resume")
    resume_retriever = resume_vectorstore.as_retriever(search_kwargs={"k": 3})
    resume_retriever_tool = create_retriever_tool(
        resume_retriever,
        "retrieve_resume",
        "Search the candidate's resume to find specific projects, skills, and experiences. Use this to ask detailed questions about their past work, projects, and technical skills.",
    )
    if st:
        try:
            st.info(f"Resume retriever initialized using embeddings backend: {backend}")
        except Exception:
            pass
    return resume_retriever_tool

# --- PDF generator node ---
def pdf_generator_node(state: AgentState):
    """Generate PDF from the report content"""
    if not state.get("report"):
        return {"pdf_path": None}
    filename = f"HR_Report_{state['company_name']}_{state['position']}.pdf".replace(" ", "_")
    try:
        pdf_path = generate_pdf(state["report"], filename=filename)
        return {"pdf_path": pdf_path}
    except Exception as e:
        print(f"Error generating PDF: {str(e)}")
        return {"pdf_path": None}

# --- Recruiter node (agent) ---
def recruiter(state: AgentState):
    """
    The recruiter agent:
    - Initializes retrievers dynamically from the state's resume_path/questions_path
    - Handles explicit tool call messages (ToolCall) embedded in AI messages
    - Otherwise invokes the llm bound with the dynamic tools
    """
    # Initialize retrievers for this request
    resume_retriever_tool = initialize_resume_retriever(state.get("resume_path"))
    questions_retriever_tool = initialize_questions_retriever(state.get("questions_path"))

    # If last message was an AIMessage containing tool calls, handle them directly
    if state["messages"] and isinstance(state["messages"][-1], AIMessage) and getattr(state["messages"][-1], "tool_calls", None):
        for tool_call in state["messages"][-1].tool_calls:
            name = tool_call.get("name")
            query = tool_call.get("args", {}).get("query", "")
            # resume retrieval
            if name == "retrieve_resume":
                result = resume_retriever_tool.invoke({"query": query})
                tool_message = ToolMessage(content=result, tool_call_id=tool_call.get("id", ""), name="retrieve_resume")
                return {"messages": tool_message}
            elif name == "retrieve_questions":
                result = questions_retriever_tool.invoke({"query": query})
                tool_message = ToolMessage(content=result, tool_call_id=tool_call.get("id", ""), name="retrieve_questions")
                return {"messages": tool_message}

    # Normal flow: invoke llm with the dynamic tools
    sys_prompt = SystemMessage(content=interviewer_prompt.format(
        mode=state['mode'],
        company_name=state['company_name'],
        position=state['position'],
        number_of_questions=state['num_of_q'],
        number_of_followup=state['num_of_follow_up']
    ))
    all_messages = [sys_prompt] + list(state["messages"])
    # Bind dynamic tools per-call
    return {"messages": llm.bind_tools([questions_retriever_tool, resume_retriever_tool]).invoke(all_messages)}

# --- Evaluator node ---
def evaluator(state: AgentState):
    # Initialize questions retriever for evaluator tool usage
    questions_retriever_tool = initialize_questions_retriever(state.get("questions_path"))

    sys_prompt = evaluator_prompt.format(
        num_of_q=state['num_of_q'],
        num_of_follow_up=state['num_of_follow_up'],
        position=state['position']
    )
    sys_message = SystemMessage(content=sys_prompt)
    all_messages = [sys_message]

    # Append conversation messages for evaluation
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            all_messages.append(HumanMessage(content=f"Candidate: {m.content}"))
        elif isinstance(m, AIMessage) and "that's it for today" not in m.content.lower():
            all_messages.append(AIMessage(content=f"AI Recruiter: {m.content}"))

    # Run evaluator llm (tools available if needed)
    results = evaluator_llm.bind_tools([questions_retriever_tool]).invoke(all_messages)
    return {"evaluation_result": results.content}

# --- Report writer node ---
def report_writer(state: AgentState):
    interviewer_transcript = []
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            interviewer_transcript.append('Candidate: ' + str(m.content))
        elif isinstance(m, AIMessage):
            if 'Evaluation:\n1. Introduction question' not in str(m.content):
                interviewer_transcript.append('AI Recruiter: ' + str(m.content))

    sys_prompt = report_writer_prompt.format(
        position=state['position'],
        company_name=state['company_name'],
        interview_transcript='\n'.join(interviewer_transcript),
        evaluation_report=state["evaluation_result"]
    )

    sys_message = SystemMessage(content=sys_prompt)
    all_messages = [sys_message, HumanMessage(content="Generate the HR report")]
    result = llm.invoke(all_messages)
    return {"report": result.content}

# --- Dynamic tool node creator (for LangGraph) ---
def create_dynamic_tool_node(state):
    """
    Create a ToolNode instance with tools created based on the current state paths.
    This will be called by the graph runtime to build per-request tool nodes.
    """
    resume_tool = initialize_resume_retriever(state.get("resume_path"))
    questions_tool = initialize_questions_retriever(state.get("questions_path"))
    return ToolNode([questions_tool, resume_tool])

# --- Workflow builder ---
def build_workflow():
    workflow = StateGraph(AgentState)
    workflow.add_node("recruiter", recruiter)
    # dynamic tool node factory
    workflow.add_node("tools", create_dynamic_tool_node)
    workflow.add_node("evaluator", evaluator)

    # evaluator tools: create tool node dynamically
    def create_evaluator_tool_node(state):
        return ToolNode([initialize_questions_retriever(state.get("questions_path"))])

    workflow.add_node("evaluator_tools", create_evaluator_tool_node)
    workflow.add_node("report_writer", report_writer)
    workflow.add_node("pdf_generator", pdf_generator_node)

    workflow.set_entry_point("recruiter")

    # Conditional edges
    # --- replace the conditional edges / edge wiring in build_workflow() with this block ---

    # Define conditional edges for recruiter node
    # Accept both symbolic END and string "end"/"END_CONVERSATION" results
    workflow.add_conditional_edges(
        "recruiter",
        custom_tools_condition if 'custom_tools_condition' in globals() else tools_condition,
        {
            "tools": "tools",                       # when tools should be called
            "END_CONVERSATION": "evaluator",        # older code uses this string
            END: "evaluator",                       # route when the runtime returns the END sentinel
            "end": END,                             # some runtime results use lowercase 'end'
            "WAIT_FOR_HUMAN": END                   # wait-for-human routes to end
        }
    )

    # Add edge from tools back to the recruiter
    workflow.add_edge("tools", "recruiter")

    # Add edge from evaluator tools to evaluator
    workflow.add_edge("evaluator_tools", "evaluator")

    # Define edges for evaluator node (handle 'end' string as well)
    workflow.add_conditional_edges(
        "evaluator",
        tools_condition,
        {
            "tools": "evaluator_tools",
            END: "report_writer",
            "end": "report_writer"   # map lowercase 'end' to report_writer as well
        }
    )

    # Add edge from evaluator to report writer
    workflow.add_edge("evaluator", "report_writer")

    # Add edge from report_writer to pdf_generator
    workflow.add_edge("report_writer", "pdf_generator")

    # Add edge from pdf_generator to END
    workflow.add_edge("pdf_generator", END)

    return workflow.compile()