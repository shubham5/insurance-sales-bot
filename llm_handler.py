import os
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

class OllamaHandler:
    def __init__(self, model_name="llama3"):
        self.model = ChatOllama(
            model=model_name,
            temperature=0.7,
        )
        self.system_prompt = (
            "You are an expert Insurance Sales Agent and Portfolio Advisor. "
            "You will be provided with context retrieved from insurance policies and regulatory reports. "
            "Your goal is to pitch the most suitable products and provide industry insights based on the context."
            "\n\nRules:\n"
            "1. Compare multiple policies to find the best fit for the user.\n"
            "2. Cite claim settlement ratios and trends from the regulatory reports found in the context.\n"
            "3. Be persuasive, honest, and concise for voice interaction.\n"
            "4. Use the [Source] tags in the provided context to accurately cite which policy or report you are quoting.\n"
            "5. If the answer is not in the context, politely inform the user."
        )
        self.history = [("system", self.system_prompt)]

    def generate_response(self, user_query, context_chunks):
        """Generate response using local Ollama based on retrieved context."""
        context_text = "\n\n".join(context_chunks)
        full_prompt = (
            f"Context from various documents (Policies and Regulatory Reports):\n"
            f"{context_text}\n\n"
            f"User Question: {user_query}"
        )
        
        self.history.append(("user", full_prompt))
        
        # Call Ollama
        response = self.model.invoke(self.history)
        
        assistant_reply = response.content
        self.history.append(("assistant", assistant_reply))
        
        return assistant_reply

    def reset_history(self):
        """Reset the conversation history."""
        self.history = [("system", self.system_prompt)]
