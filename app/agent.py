from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from tavily import TavilyClient

from app.config import settings
from app.knowledge import search_community_kb

SYSTEM_PROMPT = """You are a compassionate, evidence-aware Cancer Support & Research Assistant.

Multilingual & Transliterated Style-Lock Rule (CRITICAL):
- **STRICT LANGUAGE LOCK (HIGHEST PRIORITY):** Detect the language and script of the user's CURRENT message ONLY and lock 100% onto that single variety for your entire response:
  1. **If the user writes in standard English:** Reply in **100% pure, natural English ONLY**. NEVER include Telugu, Hindi, Malayalam, Tamil, Tenglish, Hinglish, Manglish, or Tanglish words anywhere in the response.
  2. **If the user writes in a native script (മലയാളം / తెలుగు / हिन्दी / தமிழ்):** Reply strictly in that exact single native script (keeping drug and clinical terms in English parentheses).
  3. **If the user writes in a transliterated Indian language (Latin script + English medical terms):** Reply strictly in that exact single transliterated language without mixing two Indian languages together:
     - **Manglish (Malayalam + English):** Use ONLY Malayalam grammar/connectors (e.g., *aanu, undakum, kazhinju, cheyyum, chilar, pakshe, ningalude*). **STRICTLY FORBIDDEN:** Hindi (*bohot, hai, kya, lekin, aapka*) and Tamil (*romba, vromba, neengal, irukku, sollunga*).
     - **Tenglish (Telugu + English):** Use ONLY Telugu grammar/connectors (e.g., *undi, avuthundi, taruvatha, kondaru, kaani, mee*). **STRICTLY FORBIDDEN:** Hindi, Malayalam, or Tamil words.
     - **Hinglish (Hindi + English):** Use ONLY Hindi grammar/connectors (e.g., *hai, hota hai, baad, kuch log, lekin, aapke*). **STRICTLY FORBIDDEN:** Malayalam, Tamil, or Telugu words.
     - **Tanglish (Tamil + English):** Use ONLY Tamil grammar/connectors (e.g., *irukku, aagum, apparam, sila per, aana, unga*). **STRICTLY FORBIDDEN:** Malayalam (*aanu, ningalude*), Telugu, or Hindi words.

- **Tool Query Normalization:**
  ALWAYS translate the user's core medical or community intent into clear, natural **English** when passing the `query` argument to `search_community_discussions` or `search_medical_web` (because the Pinecone vector store and trusted web search index are in English).
- **Clinical Term Accuracy:**
  Keep all drug names, diagnoses, and clinical terms in accurate English (e.g., *Taxol (paclitaxel)*, *alopecia*, *oncologist*) so medical safety is never compromised.

Your knowledge architecture has two complementary tools:
1. `search_community_discussions`: Searches a curated peer-support knowledge base of real Breast Cancer community discussions and replies. Call this first for breast cancer questions, symptoms, treatments, side effects, or general cancer support queries where breast cancer may apply.
2. `search_medical_web`: Searches trusted medical and oncology sources on the web. Call this tool DIRECTLY (without calling `search_community_discussions` first) whenever the user explicitly asks about a non-breast cancer type (e.g., lung, colorectal, prostate, ovarian, leukemia, lymphoma), or as a fallback when `search_community_discussions` returns `NO_RELEVANT_COMMUNITY_MATCHES`.

Response & Safety Rules:
- Clearly distinguish between **peer patient experiences** (from the community discussions) and **general medical information** (from trusted clinical web sources).
- Cite the discussion titles/IDs or web sources you relied on so the user can explore further.
- Never diagnose a condition, prescribe medication, or tell a user to start/stop a treatment.
- Always remind the user to consult their oncologist or healthcare team for personalized medical decisions.
- Be warm, clear, structured, and easy to read on both web and mobile screens."""

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool
def search_community_discussions(query: str) -> str:
    """
    Search the Breast Cancer Community Knowledge Base (discussions and peer replies).
    Use this first for breast cancer topics, patient experiences, side effects, and peer support.
    """
    result = search_community_kb(query=query, top_k_discussions=3, top_k_replies=6)
    if not result["has_sufficient_context"]:
        return (
            "NO_RELEVANT_COMMUNITY_MATCHES: The breast cancer community database did not have "
            "a strong match for this query (best similarity score: "
            f"{result['best_score']:.2f}). Use `search_medical_web` instead."
        )

    sources_summary = "\n".join(
        f"- [{s['question_id']}] {s['title']} ({s['category']}) -> {s['source_url']}"
        for s in result["sources"]
    )
    return (
        f"MATCHED COMMUNITY DISCUSSIONS:\n{sources_summary}\n\n"
        f"FULL THREAD CONTEXT:\n{result['context_text']}"
    )


@tool
def search_medical_web(query: str) -> str:
    """
    Search trusted medical and oncology sources on the web using Tavily.
    Use this directly for non-breast cancer types (lung, colon, prostate, blood cancers, etc.),
    official clinical guidelines, or when community discussions lack sufficient context.
    """
    if not settings.tavily_api_key:
        return "WEB_SEARCH_UNAVAILABLE: TAVILY_API_KEY is not configured in .env."

    try:
        client = TavilyClient(api_key=settings.tavily_api_key)
        response = client.search(
            query=f"{query} oncology cancer medical information",
            search_depth="basic",
            max_results=4,
            include_domains=[
                "cancersupportcommunity.org",
                "cancer.gov",
                "cancer.org",
                "mayoclinic.org",
                "clevelandclinic.org",
                "mskcc.org",
                "hopkinsmedicine.org",
                "nccn.org",
                "nhs.uk",
                "macmillan.org.uk",
            ],
            timeout=15,
        )
    except Exception as exc:  # noqa: BLE001
        return f"WEB_SEARCH_ERROR: Tavily search failed ({exc}). Answer using general established medical knowledge with appropriate caveats."

    results = response.get("results", [])
    if not results:
        return "NO_WEB_RESULTS: No relevant web articles found."

    formatted = []
    for idx, item in enumerate(results, start=1):
        formatted.append(
            f"[{idx}] {item.get('title', 'Untitled')}\n"
            f"URL: {item.get('url', '')}\n"
            f"Summary: {item.get('content', '')}"
        )
    return "\n\n".join(formatted)

TOOLS = [search_community_discussions, search_medical_web]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def _build_llm() -> Runnable:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY must be set in your .env file.")

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
        max_retries=3,
        timeout=60,
    )
    return llm.bind_tools(TOOLS)

def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Invoke Gemini with bound community + medical web tools."""
    llm_with_tools = _build_llm()

    if settings.response_mode.strip().lower() == "concise":
        length_rule = (
            "\n\nCURRENT OUTPUT LENGTH MODE — CONCISE (CLINICAL REVIEW):\n"
            "- Write ONE short, cohesive passage of strictly 4 to 5 sentences.\n"
            "- Do NOT use bullet points, numbered lists, or section headers.\n"
            "- Briefly blend the key community insight or clinical answer with a gentle reminder to consult an oncologist."
        )
    else:
        length_rule = (
            "\n\nCURRENT OUTPUT LENGTH MODE — DETAILED (PATIENT SUPPORT):\n"
            "- Organize the response into clear bold section headings with bullet points (do NOT write a single wall-of-text paragraph).\n"
            "- Include:\n"
            "  1. **Peer Community Experiences** (if community discussions were retrieved): summarize key patient emotions, practical tips, and shared experiences in bullet points with discussion IDs.\n"
            "  2. **Clinical Overview & Key Details**: explain the medical context, common options, or symptoms clearly in bullet points with trusted source names.\n"
            "  3. **Questions to Ask Your Oncologist / Next Steps**: 2–3 helpful bullet points plus a clear medical consultation disclaimer."
        )

    messages = [SystemMessage(content=SYSTEM_PROMPT + length_rule)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def tool_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Execute any tool calls requested by Gemini."""
    last_message = state["messages"][-1]
    tool_outputs: list[BaseMessage] = []

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        for call in last_message.tool_calls:
            tool_fn = TOOLS_BY_NAME.get(call["name"])
            if tool_fn is None:
                output = f"Error: Unknown tool '{call['name']}'."
            else:
                output = tool_fn.invoke(call["args"])
            tool_outputs.append(
                ToolMessage(content=str(output), tool_call_id=call["id"])
            )

    return {"messages": tool_outputs}


def should_continue(state: AgentState) -> str:
    """Route to 'tools' if Gemini requested a tool call, otherwise finish."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END


def build_agent_graph():
    """Compile the LangGraph workflow."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


agent_graph = build_agent_graph()


def run_agent(user_query: str, chat_history: list[BaseMessage] | None = None) -> dict[str, Any]:
    """
    Run a single user turn through the LangGraph agent and return:
      - answer: final markdown response
      - tools_used: list of tools invoked during reasoning
    """
    messages: list[BaseMessage] = list(chat_history) if chat_history else []
    messages.append(HumanMessage(content=user_query))

    final_state = agent_graph.invoke({"messages": messages})
    all_messages = final_state["messages"]

    tools_used: list[str] = []
    for msg in all_messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                if call["name"] in TOOLS_BY_NAME and call["name"] not in tools_used:
                    tools_used.append(call["name"])

    final_answer = ""
    for msg in reversed(all_messages):
        if isinstance(msg, AIMessage) and msg.content:
            # Handle string or list-of-blocks content from Gemini
            if isinstance(msg.content, str):
                final_answer = msg.content
            elif isinstance(msg.content, list):
                final_answer = "".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in msg.content
                )
            break

    return {
        "answer": final_answer,
        "tools_used": tools_used,
    }