"""
MindMap LangGraph Agent
Agentic AI for generating, expanding, and modifying mind maps
"""
import os
import json
from typing import Literal
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from schemas import AgentState, MindMapStructure, AgentResponse

load_dotenv()


# System prompts for different agent tasks
SYSTEM_PROMPT = """You are an expert mind map architect. Your role is to create well-structured, 
hierarchical mind maps in Markdown format that help users visualize and organize information.

Guidelines for creating mind maps:
1. Use # for the main title (root node)
2. Use ## for main branches (level 1)
3. Use - for sub-items (level 2+)
4. Use indentation (2 spaces) for nested sub-items
5. Keep node text concise but descriptive (3-7 words ideal)
6. Create balanced trees with 3-6 main branches
7. Go 2-4 levels deep depending on complexity
8. Group related concepts together
9. Use parallel structure for sibling nodes

Example format:
# Main Topic

## Branch 1
- Sub-item 1.1
- Sub-item 1.2
  - Detail 1.2.1
  - Detail 1.2.2

## Branch 2
- Sub-item 2.1
- Sub-item 2.2
"""

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + """

Your task is to generate a comprehensive mind map based on the user's request.
Create a well-organized hierarchical structure that covers the topic thoroughly.
Output ONLY the markdown, no explanations or additional text."""),
    ("human", "{prompt}")
])

EXPAND_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + """

Your task is to expand a specific node in an existing mind map.
Add {depth} levels of meaningful sub-items to the specified node.
Maintain consistency with the existing structure and style.

Current mind map:
{current_markdown}

Output the COMPLETE updated markdown with the expansion, not just the new parts."""),
    ("human", "Expand the node: '{node_text}' with more detailed sub-items.")
])

MODIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT + """

Your task is to modify an existing mind map based on the user's instruction.
Make the requested changes while maintaining the overall structure and style.

Current mind map:
{current_markdown}

Output the COMPLETE updated markdown, not just the changes."""),
    ("human", "{instruction}")
])

EXPLAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant explaining mind map structures.
Provide a brief explanation of what you created or modified and suggest 
2-3 ways the user could further develop the mind map."""),
    ("human", """Based on this mind map:
{markdown}

And this user request: {prompt}

Provide a brief explanation and suggestions.""")
])


def get_llm():
    """Get the LLM instance - supports Groq (cloud) or Ollama (local)"""
    
    # Priority 1: Groq (free cloud API - best for deployment)
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            temperature=0.7,
            max_tokens=4096
        )
    
    # Priority 2: OpenAI
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.7,
            max_tokens=4096
        )
    
    # Priority 3: Ollama (local)
    from langchain_ollama import ChatOllama
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.7,
        num_predict=4096
    )


# ============ LangGraph Nodes ============

def route_action(state: AgentState) -> Literal["generate", "expand", "modify"]:
    """Route to the appropriate action based on state"""
    action = state.get("action", {})
    action_type = action.get("action_type", "generate")
    
    if action_type == "expand":
        return "expand"
    elif action_type == "modify":
        return "modify"
    else:
        return "generate"


def analyze_request(state: AgentState) -> AgentState:
    """Analyze the user request and determine the action"""
    prompt = state["user_prompt"].lower()
    current_md = state.get("current_markdown", "")
    
    # Determine action type based on keywords and context
    if current_md and any(kw in prompt for kw in ["expand", "more detail", "elaborate", "add to"]):
        action_type = "expand"
    elif current_md and any(kw in prompt for kw in ["change", "modify", "update", "remove", "add", "rename"]):
        action_type = "modify"
    else:
        action_type = "generate"
    
    state["action"] = {"action_type": action_type}
    return state


def generate_mindmap(state: AgentState) -> AgentState:
    """Generate a new mind map from scratch"""
    try:
        llm = get_llm()
        chain = GENERATE_PROMPT | llm
        
        result = chain.invoke({"prompt": state["user_prompt"]})
        markdown = result.content.strip()
        
        # Clean up any markdown code blocks
        if markdown.startswith("```"):
            lines = markdown.split("\n")
            markdown = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        
        state["current_markdown"] = markdown
        state["response"] = markdown
        state["error"] = None
        
    except Exception as e:
        state["error"] = str(e)
        state["response"] = ""
    
    return state


def expand_node(state: AgentState) -> AgentState:
    """Expand a specific node in the mind map"""
    try:
        llm = get_llm()
        action = state.get("action", {})
        params = action.get("parameters", {})
        
        chain = EXPAND_PROMPT | llm
        
        result = chain.invoke({
            "current_markdown": state["current_markdown"],
            "node_text": params.get("node_text", state["user_prompt"]),
            "depth": params.get("depth", 2)
        })
        
        markdown = result.content.strip()
        if markdown.startswith("```"):
            lines = markdown.split("\n")
            markdown = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        
        state["current_markdown"] = markdown
        state["response"] = markdown
        state["error"] = None
        
    except Exception as e:
        state["error"] = str(e)
        state["response"] = state["current_markdown"]
    
    return state


def modify_mindmap(state: AgentState) -> AgentState:
    """Modify the existing mind map"""
    try:
        llm = get_llm()
        chain = MODIFY_PROMPT | llm
        
        result = chain.invoke({
            "current_markdown": state["current_markdown"],
            "instruction": state["user_prompt"]
        })
        
        markdown = result.content.strip()
        if markdown.startswith("```"):
            lines = markdown.split("\n")
            markdown = "\n".join(lines[1:-1] if lines[-1] == "```" else lines[1:])
        
        state["current_markdown"] = markdown
        state["response"] = markdown
        state["error"] = None
        
    except Exception as e:
        state["error"] = str(e)
        state["response"] = state["current_markdown"]
    
    return state


def generate_explanation(state: AgentState) -> AgentState:
    """Generate explanation and suggestions"""
    if state.get("error"):
        return state
    
    try:
        llm = get_llm()
        chain = EXPLAIN_PROMPT | llm
        
        result = chain.invoke({
            "markdown": state["response"],
            "prompt": state["user_prompt"]
        })
        
        # Add explanation to messages
        state["messages"] = state.get("messages", []) + [
            AIMessage(content=result.content)
        ]
        
    except Exception as e:
        # Non-critical, just skip explanation
        pass
    
    return state


# ============ Build the Graph ============

def create_mindmap_agent():
    """Create the LangGraph agent for mind map operations"""
    
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("analyze", analyze_request)
    workflow.add_node("generate", generate_mindmap)
    workflow.add_node("expand", expand_node)
    workflow.add_node("modify", modify_mindmap)
    workflow.add_node("explain", generate_explanation)
    
    # Set entry point
    workflow.set_entry_point("analyze")
    
    # Add conditional routing after analysis
    workflow.add_conditional_edges(
        "analyze",
        route_action,
        {
            "generate": "generate",
            "expand": "expand",
            "modify": "modify"
        }
    )
    
    # All action nodes go to explain
    workflow.add_edge("generate", "explain")
    workflow.add_edge("expand", "explain")
    workflow.add_edge("modify", "explain")
    
    # Explain goes to end
    workflow.add_edge("explain", END)
    
    return workflow.compile()


# Create the agent instance
agent = create_mindmap_agent()


async def run_agent(
    prompt: str,
    current_markdown: str = "",
    action_type: str = None,
    action_params: dict = None
) -> AgentResponse:
    """Run the agent with the given prompt and context"""
    
    initial_state: AgentState = {
        "messages": [HumanMessage(content=prompt)],
        "user_prompt": prompt,
        "current_markdown": current_markdown,
        "mindmap_structure": None,
        "action": {
            "action_type": action_type,
            "parameters": action_params or {}
        } if action_type else None,
        "response": "",
        "error": None
    }
    
    # Run the agent
    result = await agent.ainvoke(initial_state)
    
    if result.get("error"):
        raise Exception(result["error"])
    
    # Extract explanation and suggestions from messages
    explanation = ""
    suggestions = []
    
    for msg in result.get("messages", []):
        if isinstance(msg, AIMessage):
            content = msg.content
            explanation = content
            # Parse suggestions if present
            if "suggestion" in content.lower():
                lines = content.split("\n")
                for line in lines:
                    if line.strip().startswith(("-", "•", "*", "1", "2", "3")):
                        suggestions.append(line.strip().lstrip("-•*0123456789. "))
    
    return AgentResponse(
        markdown=result["response"],
        explanation=explanation or "Mind map generated successfully!",
        suggestions=suggestions[:3] if suggestions else [
            "Expand a specific branch for more detail",
            "Add examples or use cases",
            "Reorganize or merge related concepts"
        ]
    )
