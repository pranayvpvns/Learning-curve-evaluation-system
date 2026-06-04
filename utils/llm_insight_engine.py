# utils/llm_insight_engine.py
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_llm_insight(x, y):

    prompt = f"""
You are an educational data analyst.

Analyze the following learning curve where:
x = practice attempts
y = error rate (0 = perfect, 1 = incorrect)

Attempts: {x}
Error rates: {y}

Analyze the student's performance curve across sequential attempts. 
Lower values represent better performance (lower error rate).

Briefly describe the student's learning behaviour, identifying patterns such as improvement, instability, plateau, or struggle.

Provide a concise educational insight in no more than 3 sentences and end with a short suggestion.
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # ✅ safest working model
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    return response.choices[0].message.content



# from openai import OpenAI
# from dotenv import load_dotenv
# import os
# load_dotenv()
# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# def generate_llm_insight(x, y):

#     prompt = f"""
# You are an educational data analyst.

# Analyze the following learning curve where:
# x = practice attempts
# y = error rate (0 = perfect, 1 = incorrect)

# Attempts: {x}
# Error rates: {y}

# Analyze the student's performance curve across sequential attempts. 
# Lower values represent better performance (lower error rate).

# Briefly describe the student's learning behaviour, identifying patterns such as improvement, instability, plateau, or struggle.

# Provide a concise educational insight in no more than 3 sentences and end with a short suggestion that could help the student improve or maintain their learning progress.
# """

#     response = client.chat.completions.create(
#         model="gpt-4.1-mini",
#         messages=[{"role": "user", "content": prompt}],
#         temperature=0.3
#     )

#     return response.choices[0].message.content
# import requests

# HF_TOKEN = ""
# API_URL = "https://api-inference.huggingface.co/models/HuggingFaceH4/zephyr-7b-beta"

# headers = {
#     "Authorization": f"Bearer {HF_TOKEN}"
# }

# def generate_llm_insight(x, y):

#     prompt = f"""
# You are an educational data analyst.

# Analyze this learning curve.

# Attempts: {x}
# Error rate: {y}

# Provide a short insight about the student's learning behaviour.
# """

#     payload = {
#         "inputs": prompt,
#         "parameters": {
#             "max_new_tokens": 80,
#             "temperature": 0.3
#         }
#     }

#     response = requests.post(API_URL, headers=headers, json=payload)
#     result = response.json()

# # If model is still loading
#     if "error" in result:
#         return "Insight unavailable: Model is loading or request limit reached."

#     # Normal case
#     if isinstance(result, list) and "generated_text" in result[0]:
#         return result[0]["generated_text"]

#     # Fallback
#     return "Insight could not be generated at this moment."

# import requests

# OLLAMA_URL = "http://localhost:11434/api/generate"

# def generate_llm_insight(x, y):

#     prompt = f"""
# You are an educational data analyst.

# Analyze the following learning curve data.

# Practice attempts: {x}
# Error rates: {y}

# Provide a short insight about student learning behaviour.
# """

#     response = requests.post(
#         OLLAMA_URL,
#         json={
#             "model": "mistral",
#             "prompt": prompt,
#             "stream": False
#         }
#     )

#     result = response.json()

#     return result.get("response", "Insight unavailable.")