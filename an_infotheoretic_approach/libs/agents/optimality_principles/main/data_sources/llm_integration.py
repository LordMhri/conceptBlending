import os
import json
import re
from cachetools import TTLCache
from dotenv import load_dotenv
from hyperon import *
from libs.agents.agent_factory import create_agent

# Load environment variables
load_dotenv()


class LLMIntegration:
    def __init__(self, config: dict):
        self.config = config

        llm_cfg = config.get("llm", {})
        provider = llm_cfg.get("provider", "openai")
        self.temperature = llm_cfg.get("temperature", 0.2)
        self.fallback_strategy = llm_cfg.get("fallback_strategy", "mock")

        # Build provider agent
        provider_cfg = config.get("llm_providers", {}).get(provider, {})
        self.agent = create_agent(
            provider,
            model=provider_cfg.get("model"),
            api_key=provider_cfg.get("api_key"),
            max_retries=provider_cfg.get("max_retries", 3),
            temperature=self.temperature
        )

        # Cache for queries
        self.cache = TTLCache(maxsize=256, ttl=600)

    def query(self, prompt: str) -> str:
        if prompt in self.cache:
            return self.cache[prompt]

        if not self.agent:
            result = self._fallback_response(prompt)
            self.cache[prompt] = result
            return result

        try:
            result = self.agent.query(prompt)
            self.cache[prompt] = result
            return result
        except Exception as e:
            print(f"LLM Error: {e}")
            result = self._fallback_response(prompt)
            self.cache[prompt] = result
            return result

    def good_reason_llm(self, metta: MeTTa, *args):
        response = self.query(str(args[0]))
        print("LLM Response:", response)

        try:
            if response.strip().startswith("{"):
                data = json.loads(response)
                if "result" in data:
                    return metta.parse_all(data["result"])
                elif "scores" in data and "justified" in data:
                    # Expected schema from config prompt
                    scores = data["scores"]
                    total = sum(scores.values())
                    return total >= 12 and data["justified"]
        except json.JSONDecodeError:
            pass

        # Fallback heuristics
        if re.search(r'\byes\b|\btrue\b|\bjustified\b', response, re.IGNORECASE):
            return [ValueAtom(True)]
        if re.search(r'\bno\b|\bfalse\b|\bnot justified\b', response, re.IGNORECASE):
            return [ValueAtom(False)]

        match = re.search(r"confidence:?\s*(\d+)%", response, re.IGNORECASE)
        if match:
            return int(match.group(1)) >= 70

        return [ValueAtom(False)]

    def _fallback_response(self, prompt: str) -> str:
        if self.fallback_strategy == "accept_all":
            return json.dumps({"justified": True, "confidence": 100, "reason": "Fallback: accept all"})
        elif self.fallback_strategy == "reject_all":
            return json.dumps({"justified": False, "confidence": 0, "reason": "Fallback: reject all"})
        else:  # mock
            if "justified" in prompt:
                return json.dumps({
                    "justified": True,
                    "confidence": 85,
                    "reason": "Mock response - property is plausible"
                })
            return "Yes"

    def load_prompt(self, prompt_name: str) -> str:
        return self.config.get("constraints", {}).get(prompt_name, {}).get("prompt", "")
