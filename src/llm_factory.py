import os


def get_chat_llm(provider="auto", model=None, temperature=0.0):
    """
    Initialize a tool-calling LangChain ChatModel for Gemini, OpenAI, or local Ollama.
    Returns (None, 'offline') if provider='offline' or no API key / local server is configured.
    """
    provider = (provider or "auto").lower().strip()

    if provider == "auto":
        if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("OLLAMA_MODEL"):
            provider = "ollama"
        else:
            return None, "offline"

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) to use Gemini.")
        chosen_model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=api_key,
            temperature=temperature,
        ), f"gemini ({chosen_model})"

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY to use OpenAI.")
        chosen_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=chosen_model, temperature=temperature), f"openai ({chosen_model})"

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        chosen_model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        return ChatOllama(
            model=chosen_model,
            base_url=base_url,
            temperature=temperature,
        ), f"ollama ({chosen_model})"

    if provider == "offline":
        return None, "offline"

    raise ValueError(f"Unsupported LLM provider: {provider}. Choose auto, gemini, openai, ollama, or offline.")
