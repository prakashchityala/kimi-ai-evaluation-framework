import traceback
import sys

try:
    from agents.local_Ollama_llm_agent import LocalLLMAgent
    print("Import successful")
    print(f"LocalLLMAgent: {LocalLLMAgent}")
except Exception as e:
    print("Error during import:")
    traceback.print_exc()
    print("\n\nTrying to import module directly...")
    try:
        import agents.local_Ollama_llm_agent
        print(f"Module loaded. Contents: {dir(agents.local_Ollama_llm_agent)}")
    except Exception as e2:
        print(f"Direct import failed: {e2}")
        traceback.print_exc()
