# backend.py

# Step 1: Setup Pydantic Model (Schema Validation)
from pydantic import BaseModel
from typing import List
from fastapi import FastAPI
from agentic import get_response_from_ai_agent  # Import from your previous file

# Allowed model names to prevent invalid requests
ALLOWED_MODEL_NAMES = [
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
    "llama-3.3-70b-versatile",
    "gpt-4o-mini"
]

# Initialize FastAPI App
app = FastAPI(title="LangGraph AI Agent API", description="Hybrid AI Agent using Groq, OpenAI & Tavily")

# Define request schema for API validation
class RequestState(BaseModel):
    model_name: str
    model_provider: str  # "Groq" or "OpenAI"
    system_prompt: str
    messages: List[str]
    allow_search: bool

# Step 2: Chat Endpoint
@app.post("/chat")
def chat_endpoint(request: RequestState):
    """
    API Endpoint to interact with the Chatbot using LangGraph and optional Tavily search tools.
    Dynamically selects the model (Groq or OpenAI) based on request payload.
    """

    # Validate model name
    if request.model_name not in ALLOWED_MODEL_NAMES:
        return {"error": "Invalid model name. Kindly select a valid AI model."}

    # Extract request data
    llm_id = request.model_name
    query = request.messages[0] if isinstance(request.messages, list) else request.messages
    allow_search = request.allow_search
    system_prompt = request.system_prompt
    provider = request.model_provider

    # Get AI response from Agentic Logic
    try:
        response = get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider)
        return {"response": response}
    except Exception as e:
        return {"error": str(e)}

# Step 3: Run FastAPI Server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9999)