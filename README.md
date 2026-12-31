# Aref | عارف

**AI-Powered Policy Review & Conflict Detection**

An intelligent assistant designed to help HR and compliance teams
review policies, identify contradictions, and make informed decisions
before policy approval.

## Features

- **Policy Audit:** Detect conflicts between existing HR policies.
- **Policy Review:** Evaluate new or modified policies before approval.
- **Policy Library:** Search and explore 20 Arabic HR policies.
- **Ask Aref:** Answer policy-related questions with referenced sources.

## Technical Overview

Aref uses Gemini, Google embeddings, Pydantic, Python, and Gradio.

The agent has two tools:

- `search_documents` — semantic search across HR policies.
- `get_policy_by_id` — retrieve a specific policy by its ID.

The final agent response follows a structured JSON schema
with `answer`, `sources`, and `needs_person`.

## Project Structure

| File / Directory | Description |
| --- | --- |
| `project.ipynb` | Course implementation and five test prompts |
| `documents/` | 20 fictional Arabic HR policies |
| `src/` | Backend logic and Gradio interface |
| `assets/` | User interface images |
| `evaluation/` | Evaluation cases and results |
| `tests/` | Automated tests |
| `requirements.txt` | Project dependencies |

## Getting Started

1. Open `project.ipynb` in Google Colab.
2. Make the project files available in the runtime.
3. Add your `GEMINI_API_KEY` in Colab Secrets.
4. Run the notebook cells from top to bottom.
5. Open the generated Gradio interface.

## Team

- Danya Mohammed Altowairqi
- Norah Abdulaziz Alhaqbani
- Bodour Alnasser
- Allolo Albasri

---

Developed as part of the LLM Applications course at [SDAIA Academy](https://github.com/SDAIAAcademy).
This project uses fictional HR policies for educational purposes.
All AI-generated findings require human review.
