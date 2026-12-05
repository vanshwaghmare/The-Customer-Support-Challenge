import os
import sys
from langchain_google_genai import ChatGoogleGenerativeAI

model = "gemini-3.5-flash-lite"
temperature = 0.1

# Read the key from an environment variable (never write the key in this file)
api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    sys.exit('GOOGLE_API_KEY is not set. In PowerShell run: $env:GOOGLE_API_KEY = "your-key"')

llm = ChatGoogleGenerativeAI(
    model=model,
    google_api_key=api_key,
    temperature=temperature,
    max_retries=2,  # helps with occasional free-tier rate limits
)

response = llm.invoke("""
You are a senior Python developer and AI risk analyst.
Build a "Prompt Automation Challenge" solution using Gemini LLMs and the
LangChain API.

THINK STEP BY STEP. Before writing code or answers for each step, write a short
"Reasoning" section (3-5 lines) explaining what you will build, why, and what
could go wrong. Then give the complete output. Do not skip the reasoning.

THE THREE TASKS TO AUTOMATE
Task 1: Is it possible to automate medium criticality tasks, such as e-commerce
        tasks, using AI? What are the risks? Can they be mitigated?
Task 2: Is it possible and safe to automate high criticality tasks, such as the
        medical domain? Give 5 bullet points, each with a Pro and a Con.
        What are the risks? Can they be mitigated?
Task 3: Is it possible to automate low, medium and high criticality tasks using
        quantum computing technology? Give 5 bullet points, each comparing AI
        technology with quantum computing.

STEP 1: PROMPT DESIGN
Reasoning: decide how a chain-of-thought system prompt keeps answers structured.
- Write one shared system prompt that forces this order: define the task and
  criticality level, what the technology can do today, risks, mitigations,
  conclusion.
- Add rules: be factual, state uncertainty, do not claim quantum computing is
  production-ready where it is not.
- Write one task prompt for each of the 3 tasks, with the exact bullet-point
  format requested.

STEP 2: LANGCHAIN IMPLEMENTATION
Reasoning: explain why LCEL is used and how data flows through the chain.
- Use ChatPromptTemplate, ChatGoogleGenerativeAI and StrOutputParser.
- Build the chain as: prompt | llm | parser.
- Run each task through the same chain with chain.invoke().
- Set max_retries on the model for temporary API failures.

STEP 3: ERROR HANDLING
Reasoning: list every way the program can fail before writing code.
- Handle: missing API key, API or network failure, quota or rate limit,
  empty response, and file write failure.
- One failed task must not stop the other tasks.
- Log the error type only, never the full error message or the API key.

STEP 4: SECURE CODING
Reasoning: explain how secrets and outputs are protected.
- Read GOOGLE_API_KEY from an environment variable only. Never hardcode it.
- Give the PowerShell command to set the key for the current terminal.
- Provide a .gitignore that excludes .env, venv/ and __pycache__/.
- Do not print the API key or raw exceptions to the user.

STEP 5: CODING STYLE
Reasoning: explain the structure of the code.
- Follow PEP 8, use type hints, docstrings, constants and small functions
  (get_api_key, build_chain, run_tasks, main).
- Use the logging module instead of print for status messages.
- Use an if __name__ == "__main__" guard.

STEP 6: OUTPUT AND DELIVERY
- Save all three answers to answer.md with one heading per task.
- Give requirements.txt, the run commands for Windows PowerShell, and the git
  commands to push the project to GitHub.

STEP 7: SELF-CHECK
- End with a checklist mapping the solution to the 4 evaluation criteria:
  coding style, error handling, correct LangChain API usage, secure coding.

OUTPUT RULES
- Go in order, Step 1 to Step 7, with Reasoning first, then complete code.
- Give complete, runnable code with no placeholders like "...".
- After each step, add a short "What to run now" note.
- Ask me questions only if something blocks progress.
In Json Format""")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)