

import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from google import genai

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🤖",
    layout="wide"
)

# Initialize Gemini
api_key = os.getenv("GEMINI_API_KEY")

# Application title
st.title("🤖 AI Resume Analyzer")
st.write("Analyze your resume using Artificial Intelligence.")
st.divider()

# Resume upload
st.subheader("Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose your resume PDF",
    type=["pdf"]
)

# Job role input
st.subheader("Enter Your Target Job Role")

job_role = st.text_input(
    "Target Job Role",
    placeholder="Example: Python Developer"
)

# Function to extract PDF text
def extract_resume_text(pdf_file):
    reader = PdfReader(pdf_file)
    resume_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            resume_text += text + "\n"

    return resume_text


# Analyze button
if st.button("Analyze My Resume", type="primary"):

    if not uploaded_file:
        st.warning("Please upload your resume PDF.")

    elif not job_role.strip():
        st.warning("Please enter your target job role.")

    elif not api_key:
        st.error(
            "Gemini API key not found. Check your .env file."
        )

    else:
        try:
            with st.spinner("AI is analyzing your resume..."):

                # Extract resume text
                resume_text = extract_resume_text(uploaded_file)

                if not resume_text.strip():
                    st.error(
                        "No readable text found. "
                        "Please upload a text-based PDF."
                    )
                    st.stop()

                # Connect to Gemini
                client = genai.Client(api_key=api_key)

                # Prepare prompt
                prompt = f"""
You are an expert ATS resume analyzer and career advisor.

Analyze the following resume for the target job role:
{job_role}

RESUME:
{resume_text}

Provide your analysis using these sections:

1. RESUME MATCH SCORE
Give a score from 0 to 100 based on the resume's
alignment with the target job role. Explain briefly.

2. RESUME SUMMARY
Summarize the candidate's profile.

3. MATCHING SKILLS
Identify skills relevant to the target job role.

4. MISSING SKILLS
Identify important skills missing from the resume.

5. EXPERIENCE AND PROJECT ANALYSIS
Evaluate the candidate's projects and experience.

6. RESUME IMPROVEMENTS
Give specific, actionable suggestions.

7. RECOMMENDED LEARNING
Suggest skills and technologies the candidate
should learn for this role.

Be honest and do not invent qualifications,
experience, or achievements.
Use clear headings and bullet points.
"""

                # Generate AI response
                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

                # Display results
                st.success("Resume Analysis Completed!")

                st.divider()

                st.header("📊 Resume Analysis Results")

                st.markdown(response.text)

                st.divider()

                st.info(
                    "This analysis is AI-generated. "
                    "Review suggestions before updating your resume."
                )

        except Exception as e:
            st.error(f"Something went wrong: {e}")
