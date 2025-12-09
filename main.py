"""
FastAPI Server for MindMap Agent
Provides REST API endpoints for the LangGraph agent
"""
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from agent import run_agent
from schemas import GenerateRequest, ExpandRequest, ModifyRequest, AgentResponse

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    print("🧠 MindMap Agent Server starting...")
    print(f"   Groq API Key: {'✓ Set' if os.getenv('GROQ_API_KEY') else '✗ Not set'}")
    print(f"   OpenAI API Key: {'✓ Set' if os.getenv('OPENAI_API_KEY') else '✗ Not set'}")
    print(f"   Ollama: {'✓ Fallback' if not os.getenv('GROQ_API_KEY') and not os.getenv('OPENAI_API_KEY') else '✗ Not used'}")
    yield
    print("MindMap Agent Server shutting down...")


app = FastAPI(
    title="MindMap Agent API",
    description="Agentic AI for generating and modifying mind maps using LangGraph",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "ok",
        "service": "MindMap Agent",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Detailed health check"""
    has_openai = bool(os.getenv("OPENAI_API_KEY"))
    has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
    
    return {
        "status": "healthy" if (has_openai or has_anthropic) else "degraded",
        "llm_available": has_openai or has_anthropic,
        "providers": {
            "openai": has_openai,
            "anthropic": has_anthropic
        }
    }


@app.post("/api/generate", response_model=AgentResponse)
async def generate_mindmap(request: GenerateRequest):
    """
    Generate a new mind map from a prompt.
    
    If current_markdown is provided, it will be used as context
    and the agent may expand or modify it based on the prompt.
    """
    try:
        result = await run_agent(
            prompt=request.prompt,
            current_markdown=request.current_markdown or ""
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/expand", response_model=AgentResponse)
async def expand_node(request: ExpandRequest):
    """
    Expand a specific node in the mind map with more detail.
    """
    try:
        result = await run_agent(
            prompt=f"Expand the node: {request.node_text}",
            current_markdown=request.current_markdown,
            action_type="expand",
            action_params={
                "node_text": request.node_text,
                "depth": request.depth
            }
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/modify", response_model=AgentResponse)
async def modify_mindmap(request: ModifyRequest):
    """
    Modify an existing mind map based on instructions.
    """
    try:
        result = await run_agent(
            prompt=request.instruction,
            current_markdown=request.current_markdown,
            action_type="modify"
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ChatRequest(BaseModel):
    """Conversational request for the agent"""
    message: str
    current_markdown: Optional[str] = None
    conversation_history: Optional[list] = None


@app.post("/api/chat", response_model=AgentResponse)
async def chat(request: ChatRequest):
    """
    Conversational interface to the mind map agent.
    Automatically detects intent and performs the appropriate action.
    """
    try:
        result = await run_agent(
            prompt=request.message,
            current_markdown=request.current_markdown or ""
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============ Templates & Examples ============

TEMPLATES = {
    "project_planning": """# Project Name

## Goals & Objectives
- Primary Goal
- Secondary Goals
- Success Metrics

## Timeline & Milestones
- Phase 1: Planning
- Phase 2: Development
- Phase 3: Launch

## Resources
- Team Members
- Budget
- Tools & Technology

## Risks & Mitigation
- Identified Risks
- Mitigation Strategies""",

    "learning_topic": """# Topic Name

## Core Concepts
- Fundamental Idea 1
- Fundamental Idea 2
- Key Principles

## Applications
- Real-world Use Case 1
- Real-world Use Case 2

## Resources
- Books & Articles
- Online Courses
- Practice Projects

## Related Topics
- Connected Field 1
- Connected Field 2""",

    "brainstorm": """# Main Idea

## Aspect 1
- Sub-idea 1.1
- Sub-idea 1.2

## Aspect 2
- Sub-idea 2.1
- Sub-idea 2.2

## Aspect 3
- Sub-idea 3.1
- Sub-idea 3.2

## Next Steps
- Action Item 1
- Action Item 2"""
}


@app.get("/api/templates")
async def get_templates():
    """Get available mind map templates"""
    return {
        "templates": [
            {"id": "project_planning", "name": "Project Planning", "description": "Plan a project with goals, timeline, and resources"},
            {"id": "learning_topic", "name": "Learning Topic", "description": "Organize learning materials for a new topic"},
            {"id": "brainstorm", "name": "Brainstorm", "description": "Brainstorm ideas around a central concept"},
        ]
    }


@app.get("/api/templates/{template_id}")
async def get_template(template_id: str):
    """Get a specific template"""
    if template_id not in TEMPLATES:
        raise HTTPException(status_code=404, detail="Template not found")
    
    return {
        "id": template_id,
        "markdown": TEMPLATES[template_id]
    }


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    
    uvicorn.run(app, host=host, port=port)
