#!/usr/bin/env python3
"""
eDNA Dashboard Launcher
Starts the Streamlit dashboard for eDNA analysis
"""

import subprocess
import sys
from pathlib import Path

def main():
    """Launch the eDNA dashboard"""
    
    # Get the current directory
    current_dir = Path(__file__).parent
    dashboard_path = current_dir / "dashboard.py"
    
    print("🧬 Starting eDNA AI Pipeline Dashboard...")
    print(f"📁 Dashboard location: {dashboard_path}")
    print("🌐 Opening browser...")
    print("\n" + "="*50)
    print("🎯 Dashboard will open at: http://localhost:8501")
    print("🛑 Press Ctrl+C to stop the dashboard")
    print("="*50 + "\n")
    
    try:
        # Launch Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(dashboard_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\n🛑 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error starting dashboard: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
