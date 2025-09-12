import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from typing import Optional
from libs.agents.base_agent import BaseAgent

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
if not openai_key:
    raise EnvironmentError("No API key found. Set OPENAI_API_KEY in the environment.")

client = OpenAI(api_key=openai_key)


class OpenAIAgent(BaseAgent):
    def __init__(self, model="gpt-3.5-turbo"):
        self.model = model

    def __call__(self, messages, functions=[]):
        if not functions:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
            )
        else:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                functions=functions,
                tool_choice="auto",
                temperature=0.1,
            )
        return response.choices[0].message


    def query(self, prompt: str, system: Optional[str] = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response_msg = self(messages)
        return response_msg.content.strip() if response_msg.content else ""

if __name__ == "__main__":
    agent = OpenAIAgent()
    response = agent(
        [{"role": "user", "content": "Hi"}]
    )
    
    print(json.dumps(response.model_dump(), indent=2))
