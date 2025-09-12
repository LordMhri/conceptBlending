from abc import ABC, abstractmethod
from typing import Optional

class BaseAgent(ABC):
    @abstractmethod
    def __call__(self, messages,functions = []):
        pass

    @abstractmethod
    def query(self,prompt:str,system:Optional[str] = None) -> str:
        pass