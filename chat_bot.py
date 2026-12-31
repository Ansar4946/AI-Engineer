
import os
from dotenv import load_dotenv
from openai import OpenAI
import tiktoken




# ==========================================
# 1. CHATBOT CLASS
# ==========================================

class ChatBot:

    # ======================================
    # 2. CONSTRUCTOR
    # ======================================

    def __init__(self):

        # Load environment variables
        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file")

        # Initialize Groq API client
        self.llm = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        # Initialize conversation history
        self.messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "Your name is Neon_bot. "
                    "Introduce yourself in the first message. "
                    "Give short and helpful answers."
                )
            }
        ]

        # Initialize token counter
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        

    # ======================================
    # 3. BOT METHOD
    # ======================================

    def bot(self, message):

        # Add user message to history
        self.messages.append({
            "role": "user",
            "content": message
        })

        try:

            # Send conversation to Groq API
            response = self.llm.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=self.messages
            )

            # Extract AI response
            response_text = response.choices[0].message.content

            if not response_text:
                raise ValueError("AI returned an empty response.")

            # Save AI response in history
            self.messages.append({
                "role": "assistant",
                "content": response_text
            })
            
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
            self.total_tokens += response.usage.total_tokens

            return response_text

        except Exception:

            # Remove failed user message
            self.messages.pop()

            raise

    # ======================================
    # 4. SHOW CONVERSATION HISTORY
    # ======================================

    def show_history(self):

        print("\n========== CHAT HISTORY ==========\n")

        conversation = self.messages[1:]

        if not conversation:

            print("No conversation history found.")

        else:

            for msg in conversation:

                role = msg["role"].upper()
                content = msg["content"]

                print(f"{role}: {content}\n")

        print("==================================\n")

    # ======================================
    # 5. CLEAR CONVERSATION HISTORY
    # ======================================

    def clear_history(self):

        # Keep system instructions
        self.messages = self.messages[:1]

        print("\nConversation history cleared!\n")

    # ======================================
    # 6. SHOW TOKEN USAGE
    # ======================================

    def show_tokens(self):

        print("\n========== TOKEN USAGE ==========")

        print(f"Total tokens used: {self.total_tokens}")
        print(f"Input tokens: {self.input_tokens}")
        print(f"Output tokens: {self.output_tokens}")
    
        print("=================================\n")

    # ======================================
    # 7. CHAT METHOD
    # ======================================

    def chat(self):

        print("\n================================")
        print("       NEON AI CHATBOT")
        print("================================")

        print("Commands:")
        print("history  - View conversation history")
        print("clear    - Clear conversation history")
        print("tokens   - View total tokens used")
        print("exit     - Exit chatbot")

        print("================================\n")
        
        encoding = tiktoken.get_encoding("cl100k_base")
        while True:

            user_input = input("You: ").strip()

            # Exit chatbot
            if user_input.lower() == "exit":

                print("\nNeon_bot: Goodbye!")

                break

            # Show history
            elif user_input.lower() == "history":

                self.show_history()
                continue

            # Clear history
            elif user_input.lower() == "clear":

                self.clear_history()
                continue

            # Show token usage
            elif user_input.lower() == "tokens":

                self.show_tokens()
                continue

            # Ignore empty messages
            elif not user_input:

                continue

            try:
                print(encoding.encode(user_input))
                bot_answer = self.bot(user_input)

                print(f"\nNeon_bot: {bot_answer}\n")

            except Exception as error:

                print(f"\nError: {error}\n")

        # Display final token usage
        self.show_tokens()


# ==========================================
# 8. CREATE CHATBOT OBJECT
# ==========================================

if __name__ == "__main__":

    chatbot = ChatBot()

    chatbot.chat()
