import os
import subprocess
import time
import webbrowser
import sys
from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
# Configure API Key and Model
# os.environ["GROQ_API_KEY"] = "your_groq_api_key_here"
# os.environ["LLM_MODEL"] = "llama-3.3-70b-versatile"

# List of services to launch: (Name, Script Path, Local Port)
services = [
    ("Agent 1 (Case)", "services/agent-case/main.py", 8001),
    ("Agent 2 (Legal)", "services/agent-legal/main.py", 8002),
    ("Agent 4 (Procedure)", "services/agent-procedure/main.py", 8004),
    ("Agent 8 (Escalation)", "services/agent-escalation/main.py", 8008),
    ("API Gateway (Gateway)", "services/gateway/main.py", 8000),
]

processes = []

try:
    print("🚀 Starting VoxLegal AI Legal Operating System...")
    for name, script_path, port in services:
        print(f"Starting {name} on port {port}...")
        abs_path = os.path.abspath(script_path)
        
        # Start the service in a background process
        proc = subprocess.Popen(
            [sys.executable, abs_path],
            cwd=os.path.dirname(abs_path),
            stdout=subprocess.DEVNULL, # Suppress stdout to keep console clean
            stderr=subprocess.DEVNULL,
        )
        processes.append((name, proc))
        time.sleep(1.5)  # Wait for startup

    print("\n✅ All 5 microservices started successfully!")
    print("Opening dashboard in your browser...")
    
    # Open the static dashboard in default browser
    dashboard_path = os.path.abspath("dashboard/index.html")
    webbrowser.open(f"file:///{dashboard_path}")
    
    print("\n💡 Press Ctrl+C in this terminal to stop all services.")
    while True:
        # Keep running and check for failures
        for name, proc in processes:
            if proc.poll() is not None:
                print(f"⚠️ Warning: {name} stopped running (Code: {proc.poll()})")
        time.sleep(2)

except KeyboardInterrupt:
    print("\nStopping all services...")
    for name, proc in processes:
        print(f"Terminating {name}...")
        proc.terminate()
        proc.wait()
    print("👋 All services stopped. Goodbye!")
