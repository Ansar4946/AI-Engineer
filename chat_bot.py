
import os
from dotenv import load_dotenv
from openai import OpenAI

# 1. Load environment variables from .env
load_dotenv()

# 2. Get Groq API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# 3. Connect to Groq API using OpenAI SDK
llm = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)


# 4. Create chatbot function
def bot(message):

    response = llm.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": message
            }
        ]
    )

    # 5. Extract AI response
    answer = response.choices[0].message.content

    return answer


# 6. Main function
def main():

    print("===== AI CHATBOT =====")
    print("Type 'exit' to stop the chatbot.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower().strip() == "exit":
            print("Bot: Goodbye!")
            break

        if not user_input.strip():
            continue

        try:
            bot_answer = bot(user_input)
            print(f"Bot: {bot_answer}\n")

        except Exception as error:
            print(f"Error: {error}")


# 7. Program entry point
if __name__ == "__main__":
    main()
