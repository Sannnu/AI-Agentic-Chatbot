# agentic.py

import os
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage


def get_response_from_ai_agent(llm_id, query, allow_search, system_prompt, provider):
    """
    Returns AI response using either Groq or OpenAI model with optional Tavily search.
    """

    # Step 1: Select LLM provider
    if provider == "Groq":
        llm = ChatGroq(model=llm_id)
    elif provider == "OpenAI":
        llm = ChatOpenAI(model=llm_id)
    else:
        raise ValueError("Provider must be either 'Groq' or 'OpenAI'.")

    # Step 2: Add Tavily Search if enabled
    tools = [TavilySearch(max_results=2)] if allow_search else []

    # Step 3: Create the agent (state_modifier is deprecated)
    agent = create_react_agent(
        model=llm,
        tools=tools
    )

    # Step 4: Add system + user messages to the state
    state = {
        "messages": [
            SystemMessage(content=system_prompt or "You are a helpful AI assistant."),
            HumanMessage(content=query)
        ]
    }

    # Step 5: Get AI response
    response = agent.invoke(state)

    # Step 6: Extract the final AI message
    messages = response.get("messages", [])
    ai_messages = [m.content for m in messages if isinstance(m, AIMessage)]

    return ai_messages[-1] if ai_messages else "No response generated."
