import google.genai as genai
from libs.agents.base_agent import BaseAgent
import os,json
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

class GeminiAgent(BaseAgent):
    def __init__(self,model = "gemini-1.5-flash"):
        self.model = model
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if gemini_api_key:
            print("Using GEMINI_API_KEY")
            api_key = gemini_api_key
        elif google_api_key:
            print("Using GOOGLE_API_KEY")
            api_key = google_api_key
        else:
            raise EnvironmentError("No Gemini API key set. Use GEMINI_API_KEY or GOOGLE_API_KEY.")
        self.client = genai.Client(api_key=api_key) 


    #TODO: Add function capability using config
    #low level, returns an entire GenerateContentResponse object
    def __call__(self, messages,functions=[]):
        response = self.client.models.generate_content(
            model = self.model,
          contents=messages
        )

        return response
    

    def query(self, prompt: str, system: Optional[str] = None):
        contents = []
        if system:
            contents.append({"role": "system", "parts": [{"text": system}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents
        )
        
        return response.text
        


if __name__ == "__main__":
    agent = GeminiAgent(model="gemini-2.5-flash-lite")
    
    #uses __call__
    print(agent("What are functions in gemini sdk?"))


    print("-----------------------------------------------")

    #uses query
    print(agent.query("What are functions in gemini api?"))


    # quick test call
    # response = agent.client.responses.create(
    #     model=agent._model,
    #     input="Hello Gemini, are you working?"
    # )

    # response = agent.client.models.generate_content(
    #     model = "gemini-2.5-flash",
    #     contents= "How does concept Blending work?",
    # )
    #
    # try:
    #     print(json.dumps(response.to_dict(), indent=2))
    # except AttributeError:
    #     if hasattr(response, "model_dump"):
    #         print(json.dumps(response.model_dump(), indent=2))
    #     else:
    #         print(json.dumps(response.__dict__, indent=2, default=str))
