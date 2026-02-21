import sys
import importlib.util

# Load the module file directly
spec = importlib.util.spec_from_file_location("local_ollama", "agents/local_Ollama_llm_agent.py")
module = importlib.util.module_from_spec(spec)

try:
    spec.loader.exec_module(module)
    print("Module loaded successfully!")
    print(f"Module contents: {dir(module)}")
except Exception as e:
    print(f"Error loading module: {e}")
    import traceback
    traceback.print_exc()
