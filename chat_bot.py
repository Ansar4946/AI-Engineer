
import os
from dotenv import load_dotenv
from openai import OpenAI


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")


# ==========================================
# 2. CONNECT TO GROQ API
# ==========================================

llm = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)


# ==========================================
# 3. CONVERSATION HISTORY
# ==========================================

messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. Give clear, friendly and informative answers."
    }
]


# ==========================================
# 4. BOT FUNCTION
# ==========================================

def bot(message):

    # Add user message to conversation history
    messages.append({
        "role": "user",
        "content": message
    })

    try:

        # Send complete conversation to Groq
        response = llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages
        )

        # Extract AI response
        response_text = response.choices[0].message.content

        if not response_text:
            raise ValueError("The AI returned an empty response.")

        # Save AI response in conversation history
        messages.append({
            "role": "assistant",
            "content": response_text
        })

        return response_text

    except Exception:
        # Remove failed user message from history
        messages.pop()
        raise


# ==========================================
# 5. SHOW CONVERSATION HISTORY
# ==========================================

def show_history():

    print("\n========== CHAT HISTORY ==========\n")

    # Skip system instructions
    conversation = messages[1:]

    if not conversation:
        print("No conversation history found.")

    else:
        for msg in conversation:

            role = msg["role"].upper()
            content = msg["content"]

            print(f"{role}: {content}\n")

    print("==================================\n")


# ==========================================
# 6. CLEAR CONVERSATION HISTORY
# ==========================================

def clear_history():

    # Keep system instructions
    messages[:] = messages[:1]

    print("Conversation history cleared!\n")


# ==========================================
# 7. CHAT FUNCTION
# ==========================================

def chat():

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Bot: Goodbye!")
            break

        elif user_input.lower() == "history":
            show_history()
            continue

        elif user_input.lower() == "clear":
            clear_history()
            continue

        elif not user_input:
            continue

        try:

            bot_answer = bot(user_input)

            print(f"\nBot: {bot_answer}\n")

        except Exception as error:

            print(f"\nError: {error}\n")


# ==========================================
# 8. MAIN FUNCTION
# ==========================================

def main():

    print("\n================================")
    print("       AI CHATBOT")
    print("================================")
    print("Commands:")
    print("history  - View previous messages")
    print("clear    - Clear conversation")
    print("exit     - Exit chatbot")
    print("================================\n")

    chat()


# ==========================================
# 9. PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
