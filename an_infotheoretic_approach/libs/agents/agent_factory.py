from .base_agent import BaseAgent
from .openai_agent import OpenAIAgent
from .gemini_agent import GeminiAgent

def create_agent(provider_name:str, **kwargs) -> BaseAgent:
    if provider_name.lower() == "openai":
        return OpenAIAgent(**kwargs)
    elif provider_name.lower() == "gemini":
        return GeminiAgent(**kwargs)
    else:
        raise ValueError(f"Unkown provider: {provider_name}")