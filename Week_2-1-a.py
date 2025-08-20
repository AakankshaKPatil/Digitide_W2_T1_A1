import streamlit as st
from transformers import pipeline

# Load Hugging Face sentiment analysis model
classifier = pipeline("sentiment-analysis")

st.title("Zero-shot vs Few-shot Prompting Demo")
st.write("Enter a sentence below and see how the outputs differ with zero-shot and few-shot prompting.")

# User input
user_input = st.text_input("Enter a sentence for sentiment analysis:")

if user_input:
    # -------------------------------
    # Zero-shot Prompt
    # -------------------------------
    zero_shot_prompt = f"Determine if the following sentence is positive or negative: '{user_input}'"
    result_zero = classifier(user_input)

    st.subheader("Zero-shot Prompting")
    st.write(f"**Prompt:** {zero_shot_prompt}")
    st.write("**Output:**", result_zero)

    # -------------------------------
    # Few-shot Prompt
    # -------------------------------
    few_shot_prompt = f"""Example 1: "I am happy today." → Positive  
Example 2: "I am sad today." → Negative  

Now classify: "{user_input}"
"""

    result_few = classifier(user_input)

    st.subheader("Few-shot Prompting")
    st.write("**Prompt:**")
    st.code(few_shot_prompt, language="text")
    st.write("**Output:**", result_few)
