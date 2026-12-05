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
You are a senior ML engineer. Build a complete end-to-end solution for the Kaggle
"Customer Support Ticket Dataset" (suraj520/customer-support-ticket-dataset, CSV attached).

GOAL
Three ML models plus a single-page frontend deployed on GitHub Pages (static hosting
only, no backend). Code goes in a GitHub repo.

STEP 1: PREPARE DATA (01_prepare.py)
- Load the CSV, print shape, dtypes and missing values.
- Parse dates (Date of Purchase, First Response Time, Time to Resolution).
- Satisfaction Rating and Time to Resolution exist only for closed tickets, so
  filter closed tickets for those targets.
- Compute resolution time in hours; drop negative or invalid values.
- Add features: description length, word count, customer age group, product age.
- Save data/clean.csv and 3 EDA charts (ticket types, satisfaction distribution,
  resolution time distribution).

STEP 2: TRAIN MODELS (02_train.py)
Use sklearn Pipelines (one-hot encoding + scaling) and cross-validation.
a) Satisfaction (1-5, plus binary >=4): Logistic Regression vs Random Forest.
   Report accuracy, macro F1, confusion matrix.
b) Resolution time (hours): Ridge vs Random Forest vs a mean-predictor baseline.
   Report MAE, RMSE, R2.
c) Customer segmentation: customer-level features (ticket count, common ticket type,
   avg satisfaction, avg resolution time, priority mix, age). KMeans with k chosen
   by silhouette score. Name each cluster by business meaning.
- Avoid target leakage and explain your decision in one line.
- The dataset is synthetic, so if the signal is weak, say so honestly in the output.
- Prefer models that export cleanly to JSON (linear or small trees).
- Save metrics to models/metrics.json.

STEP 3: EXPORT FOR BROWSER (03_export.py + docs/predict.js)
- Save docs/model/model.json with: one-hot category lists, scaler means/stds,
  feature order, coefficients/intercepts, KMeans centroids, cluster names,
  dropdown options, and metrics.
- Write docs/predict.js in pure JavaScript that reproduces the sklearn predictions
  exactly, plus a small test comparing JS output with Python output.

STEP 4: SINGLE-PAGE FRONTEND (docs/index.html, style.css, app.js)
Vanilla HTML/CSS/JS plus Chart.js via CDN. One scrolling page with:
1. Hero: title and one-line description
2. Prediction form (product, ticket type, priority, channel, age, gender,
   description) -> cards showing predicted satisfaction, resolution time, segment
3. Insights: 3 charts
4. Model performance table with baseline comparison
5. About and limitations footer
Requirements: input validation, loading state, mobile responsive, relative paths
only (must work at github.io/repo-name/), no backend calls.

STEP 5: DEPLOY AND SUBMIT
Provide: .gitignore, requirements.txt, a professional README.md (overview, results
table, run steps, live-demo placeholder, limitations), exact git commands to push and
enable GitHub Pages from the /docs folder, a 6-point checklist to verify the live URL,
and a 5-line submission summary.

OUTPUT RULES
Deliver the steps in order, with complete code for every file, a short note on what to
run after each step, and a final repo tree. Ask me only if something blocks progress.

if i hace to make new filr so guide me step by step
In Json Format""")

print("Type of response :", type(response).__name__)  # AIMessage
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)