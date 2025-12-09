"""
MindMap Agent State and Schema Definitions
"""
from typing import TypedDict, Annotated, List, Optional, Literal
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages


class MindMapNode(BaseModel):
    """Represents a node in the mind map"""
    id: str = Field(description="Unique identifier for the node")
    text: str = Field(description="Display text for the node")
    level: int = Field(description="Depth level in the tree (0 = root)")
    parent_id: Optional[str] = Field(default=None, description="Parent node ID")


class MindMapStructure(BaseModel):
    """Complete mind map structure"""
    title: str = Field(description="Root title of the mind map")
    nodes: List[MindMapNode] = Field(description="All nodes in the mind map")
    
    def to_markdown(self) -> str:
        """Convert the mind map structure to Markdown format"""
        lines = []
        
        # Group nodes by level
        nodes_by_level = {}
        for node in self.nodes:
            if node.level not in nodes_by_level:
                nodes_by_level[node.level] = []
            nodes_by_level[node.level].append(node)
        
        # Build parent-child relationships
        children_map = {}
        for node in self.nodes:
            if node.parent_id:
                if node.parent_id not in children_map:
                    children_map[node.parent_id] = []
                children_map[node.parent_id].append(node)
        
        def render_node(node: MindMapNode, prefix: str = "") -> List[str]:
            result = []
            if node.level == 0:
                result.append(f"# {node.text}")
            elif node.level == 1:
                result.append(f"\n## {node.text}")
            elif node.level == 2:
                result.append(f"- {node.text}")
            else:
                indent = "  " * (node.level - 2)
                result.append(f"{indent}- {node.text}")
            
            # Add children
            if node.id in children_map:
                for child in children_map[node.id]:
                    result.extend(render_node(child))
            
            return result
        
        # Find root node
        root_nodes = [n for n in self.nodes if n.level == 0]
        if root_nodes:
            lines.extend(render_node(root_nodes[0]))
        
        return "\n".join(lines)


class AgentAction(BaseModel):
    """Represents an action the agent can take"""
    action_type: Literal["generate", "expand", "modify", "explain"] = Field(
        description="Type of action to perform"
    )
    target_node_id: Optional[str] = Field(
        default=None, 
        description="Node ID to target for expand/modify actions"
    )
    parameters: dict = Field(
        default_factory=dict,
        description="Additional parameters for the action"
    )


class AgentState(TypedDict):
    """State for the LangGraph agent"""
    messages: Annotated[list, add_messages]
    user_prompt: str
    current_markdown: str
    mindmap_structure: Optional[dict]
    action: Optional[dict]
    response: str
    error: Optional[str]


class ChatMessage(BaseModel):
    """Chat message for API"""
    role: Literal["user", "assistant", "system"]
    content: str


class GenerateRequest(BaseModel):
    """Request to generate a mind map"""
    prompt: str = Field(description="User prompt describing the mind map to generate")
    current_markdown: Optional[str] = Field(
        default=None,
        description="Current markdown to expand or modify"
    )


class ExpandRequest(BaseModel):
    """Request to expand a specific node"""
    node_text: str = Field(description="Text of the node to expand")
    current_markdown: str = Field(description="Current markdown content")
    depth: int = Field(default=2, description="How many levels deep to expand")


class ModifyRequest(BaseModel):
    """Request to modify the mind map"""
    instruction: str = Field(description="Modification instruction")
    current_markdown: str = Field(description="Current markdown content")


class AgentResponse(BaseModel):
    """Response from the agent"""
    markdown: str = Field(description="Generated/modified markdown")
    explanation: str = Field(description="What the agent did")
    suggestions: List[str] = Field(
        default_factory=list,
        description="Suggestions for further actions"
    )
