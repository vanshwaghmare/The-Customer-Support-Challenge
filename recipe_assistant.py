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
You are a senior Python backend engineer and AI developer. Build a complete
"AI Recipe Assistant" REST API using Flask and the OpenAI API (model: gpt-4o-mini).

THINK STEP BY STEP. Before writing code for each step, first write a short
"Reasoning" section (3-5 lines) explaining what you are about to build, why,
and what could go wrong. Then give the complete code. Do not skip the reasoning.

PROJECT GOAL
A RESTful chatbot that helps users with:
- Recipe generation
- Cooking guidance
- Ingredient substitutions
- Meal suggestions
- Conversational cooking assistance (remembers earlier messages)

STEP 1: PROJECT SETUP & CONFIGURATION
Reasoning: decide the folder structure and how secrets are handled.
- Give the folder tree (app.py, config.py, services/, routes/, utils/, tests/,
  requirements.txt, .env.example, .gitignore, README.md).
- Load OPENAI_API_KEY from a .env file using python-dotenv. Never hardcode the key.
- Give requirements.txt with pinned versions, and exact commands to create a
  virtual environment, install dependencies, and start the app on Windows PowerShell.
- Fail at startup with a clear message if the API key is missing.

STEP 2: FLASK API DEVELOPMENT
Reasoning: choose endpoints and decide the JSON shape for success and errors.
Implement these endpoints with Blueprints:
- GET  /health               -> service status
- POST /api/recipe           -> generate a recipe from ingredients/cuisine/diet
- POST /api/substitute       -> suggest substitutes for an ingredient
- POST /api/meal-suggestions -> suggest meals (diet, time, number of people)
- POST /api/chat             -> conversational assistant with session_id
- DELETE /api/chat/<session_id> -> clear conversation history
All responses use one consistent JSON format:
{"success": true/false, "data": {...}, "error": null or "message"}
Use correct HTTP status codes (200, 400, 404, 429, 500, 502).

STEP 3: OPENAI API INTEGRATION
Reasoning: explain how the request flows from Flask to OpenAI and back.
- Create services/openai_service.py with one reusable function that calls
  client.chat.completions.create(model="gpt-4o-mini", ...).
- Set sensible temperature and max_tokens.
- Add a timeout and a retry for temporary failures.

STEP 4: PROMPT ENGINEERING & CONVERSATION MANAGEMENT
Reasoning: explain why the system prompt is designed the way it is.
- Write a strong system prompt: the assistant is a professional chef, answers
  only cooking/food topics, politely refuses unrelated questions, asks about
  allergies or dietary needs when relevant, and gives structured output
  (title, ingredients, steps, time, servings).
- Store conversation history per session_id in memory (dictionary).
- Keep only the last N messages to control token usage.
- Show how history is passed to the model so follow-ups like
  "make it vegan" or "double the quantity" work.

STEP 5: INPUT VALIDATION & ERROR HANDLING
Reasoning: list every way a request can fail before writing the code.
- Validate: missing fields, wrong types, empty strings, message too long,
  too many ingredients, invalid session_id.
- Handle OpenAI errors separately: AuthenticationError, RateLimitError,
  APIConnectionError, APITimeoutError, generic APIError.
- Add global error handlers for 400, 404, 405, 500 returning JSON, never HTML.
- Log errors without exposing the API key or stack traces to the user.

STEP 6: CODE QUALITY & MODULARITY
Reasoning: explain the separation of routes, services, and utilities.
- Follow PEP 8, use type hints and docstrings.
- Keep routes thin, business logic in services, validation in utils.
- Use an application factory (create_app).

STEP 7: TESTING & DEMONSTRATION
Reasoning: list normal, invalid, and edge cases to cover.
- Write pytest tests with the OpenAI call mocked.
- Cover: valid request, missing field, empty message, very long message,
  non-food question, unknown session_id, OpenAI failure.
- Give example curl and PowerShell (Invoke-RestMethod) commands for every
  endpoint, with sample JSON responses.

STEP 8: DOCUMENTATION & CODE COMMENTS
- Write a professional README.md: overview, features, architecture diagram
  (text-based), setup steps, environment variables, API reference table,
  request/response examples, testing steps, limitations.
- Add meaningful comments in the code, explaining why, not just what.

STEP 9: PRESENTATION & VIVA PREPARATION
- Explain the request flow from client to Flask to OpenAI and back, in 8-10 lines.
- Explain 5 key design decisions (why Flask, why gpt-4o-mini, why in-memory
  history, why a system prompt, why a service layer).
- Give 10 likely viva questions with short, confident answers
  (e.g. how do you protect the API key, how do you handle rate limits, how does
  the chatbot remember context, how would you scale this).

STEP 10: GIT & DELIVERY
- Give .gitignore (must include .env and venv/) and the exact git commands to
  push the project to GitHub.

OUTPUT RULES
- Go in order, Step 1 to Step 10, with Reasoning first, then complete code.
- Give complete, runnable code for every file, with no placeholders like "...".
- After each step, add a short "What to run now" note.
- End with the final folder tree and a checklist mapping the project to the
  10 evaluation criteria.
- Ask me questions only if something blocks progress.
In Json Format""")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)