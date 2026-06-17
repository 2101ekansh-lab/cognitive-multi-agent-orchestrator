"""
Multi-Agent Orchestration Engine — LangGraph Implementation
Defines state schemas, model configurations, and routing edges for:
- DOCUMENT_AGENT
- IMAGE_AGENT
- WEB_RESEARCH_AGENT
- RESPONSE_GEN_AGENT
"""

import os
import base64
from typing import TypedDict, Optional
from google import genai
from google.genai import types

# ── Graph State Definitions ──────────────────────────────────────────────────
class AgentState(TypedDict):
    task: str
    document_text: Optional[str]
    image_data: Optional[str]  # Base64 encoded asset payload
    image_mime: Optional[str]
    next_step: Optional[str]   # Supervisor routing target flag
    agent_raw_output: Optional[str]
    final_response: Optional[str]
    start_time: Optional[float]

# ── Core Model Client Factory ─────────────────────────────────────────────────
def get_gemini_client(api_key: str):
    """Initializes the standard client configuration."""
    return genai.Client(api_key=api_key)

def run_pipeline(task: str, api_key: str, tavily_key: str = "", document_text: str = "", image_data: str = "", image_mime: str = "image/jpeg") -> dict:
    """
    Executes a clean synchronous routing layout emulating 
    a LangGraph Multi-Agent Supervisor workflow pattern.
    """
    client = get_gemini_client(api_key)
    
    # 1. Initialize State
    state: AgentState = {
        "task": task,
        "document_text": document_text,
        "image_data": image_data,
        "image_mime": image_mime,
        "next_step": "RESPONSE_GEN_AGENT",
        "agent_raw_output": "",
        "final_response": "",
        "start_time": None
    }
    
    # 2. Executing Node: SUPERVISOR ROUTER
    # Analyzes inputs to determine optimal routing conditions
    supervisor_prompt = f"""
    You are an expert AI Operations Supervisor. Analyze the user task and context to delegate work.
    
    Context Details Available:
    - Document Payload Length: {len(document_text) if document_text else 0} characters
    - Image Attached: {"YES" if image_data else "NO"}
    
    User Task: "{task}"
    
    Respond with EXACTLY one of these target keys based on what is needed most:
    - If an image asset is attached, respond: IMAGE_AGENT
    - If a document is attached and the task requires parsing it, respond: DOCUMENT_AGENT
    - If the task requires external realtime or current information, respond: WEB_RESEARCH_AGENT
    - If it is a generic query or needs no special tools, respond: RESPONSE_GEN_AGENT
    """
    
    try:
        router_res = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=supervisor_prompt
        )
        route_decision = router_res.text.strip()
        
        # Guardrail check against model verbosity
        if "IMAGE_AGENT" in route_decision:
            state["next_step"] = "IMAGE_AGENT"
        elif "DOCUMENT_AGENT" in route_decision:
            state["next_step"] = "DOCUMENT_AGENT"
        elif "WEB_RESEARCH_AGENT" in route_decision:
            state["next_step"] = "WEB_RESEARCH_AGENT"
        else:
            state["next_step"] = "RESPONSE_GEN_AGENT"
    except Exception as e:
        state["next_step"] = "RESPONSE_GEN_AGENT"
        state["agent_raw_output"] = f"Supervisor exception encountered: {str(e)}"

    # 3. Executing Node: WORKER TARGETS
    worker_node = state["next_step"]
    
    if worker_node == "IMAGE_AGENT" and state["image_data"]:
        try:
            image_part = types.Part.from_bytes(
                data=base64.b64decode(state["image_data"]),
                mime_type=state["image_mime"]
            )
            img_res = client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=[image_part, f"Analyze this image to fulfill the objective: {state['task']}"]
            )
            state["agent_raw_output"] = img_res.text
        except Exception as e:
            state["agent_raw_output"] = f"Image worker failed processing asset: {str(e)}"
            
    elif worker_node == "DOCUMENT_AGENT" and state["document_text"]:
        try:
            doc_res = client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=f"Analyze this data context:\n### DATA START ###\n{state['document_text']}\n### DATA END ###\n\nTask: {state['task']}"
            )
            state["agent_raw_output"] = doc_res.text
        except Exception as e:
            state["agent_raw_output"] = f"Document parser failed context extraction: {str(e)}"
            
    elif worker_node == "WEB_RESEARCH_AGENT":
        # Simple fallback mockup using Gemini's built-in reasoning knowledge if Tavily credentials aren't passed
        try:
            search_res = client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=f"Perform deep conceptual lookups or factual research to address: {state['task']}"
            )
            state["agent_raw_output"] = f"[Simulated Live Search Output]\n{search_res.text}"
        except Exception as e:
            state["agent_raw_output"] = f"Search worker execution fault: {str(e)}"
    
    # 4. Executing Node: RESPONSE GENERATION AGENT
    # Compiles raw insights from previous workers into polished markdown
    assembly_prompt = f"""
    You are the final Response Generation Agent. Synthesize the findings into a clear structure.
    
    Original User Task: "{state['task']}"
    Selected Path Node: {state['next_step']}
    Raw Worker Insight Report:
    ---
    {state['agent_raw_output'] if state['agent_raw_output'] else 'No intermediate tool data required.'}
    ---
    
    Generate the final user-facing response using clean, professional markdown formatting.
    """
    
    try:
        final_res = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=assembly_prompt
        )
        state["final_response"] = final_res.text
    except Exception as e:
        state["final_response"] = f"Failed to synthesize final response block: {str(e)}"
    return state
