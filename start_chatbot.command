#!/bin/bash
# Double-click this file to set up (first time only) and start the PDF tutor chatbot.
cd "$(dirname "$0")"

# 1. Python virtual environment (created only the first time)
if [ ! -d venv ]; then
  echo "First run: creating virtual environment and installing packages (takes a few minutes)..."
  python3 -m venv venv || { echo "Python 3 not found. Install it from python.org"; read -p "Press Enter to close"; exit 1; }
  source venv/bin/activate
  pip install --upgrade pip -q
  pip install -r requirements.txt || { read -p "Install failed. Press Enter to close"; exit 1; }
else
  source venv/bin/activate
fi

# 2. Gemini API key (asked once, saved in .gemini_key)
if [ -z "$GOOGLE_API_KEY" ]; then
  if [ -f .gemini_key ]; then
    export GOOGLE_API_KEY="$(cat .gemini_key)"
  else
    echo "Paste your Gemini API key (from aistudio.google.com) and press Enter:"
    read -r KEY
    echo "$KEY" > .gemini_key
    export GOOGLE_API_KEY="$KEY"
  fi
fi

# 3. PDF check
if [ ! -f notes.pdf ]; then
  echo "notes.pdf not found. Put your study PDF in this folder and rename it to notes.pdf"
  read -p "Press Enter to close"; exit 1
fi

# 4. Choose mode
echo ""
echo "1) Chat in Terminal"
echo "2) Website (opens index.html in your browser)"
read -p "Choose 1 or 2: " MODE
if [ "$MODE" = "2" ]; then
  export PDF_PATH="notes.pdf"
  (sleep 15 && open index.html) &
  uvicorn server:app --port 8000
else
  python tutor_bot.py notes.pdf
fi
