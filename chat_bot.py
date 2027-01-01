
import os
from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoTokenizer
import time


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

        # Initialize token counters
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        # Initialize Hugging Face tokenizer
        print("\nLoading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.1-8B"
        )

        print("Tokenizer loaded successfully!\n")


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
                stream : True
            )
            
            response_text =''
            # Extract AI response
            for chunk in response:
                 if chunk.choices:
                    delta = chunk.choices[0].delta.content
                 if delta:
                     print(delta , end='' , flush = True) 
                     
                     response_text +=delta 
                     time.sleep(0.05) 
                      
                 if chunk.usage: 
                     self.input_tokens += chunk.prompt_tokens
                     self.output_tokens += chunk.completion_tokens
                     self.total_tokens += chunk.total_tokens
                     
            # response_text = response.choices[0].message.content

            # if not response_text:
            #     raise ValueError("AI returned an empty response.")

            # # Get API token usage
            # usage = response.usage

            # if usage:

                # self.input_tokens += usage.prompt_tokens
                # self.output_tokens += usage.completion_tokens
                # self.total_tokens += usage.total_tokens

            # Save AI response in conversation history
            # self.messages.append({
            #     "role": "assistant",
            #     "content": response_text
            # })

            return response_text

        except Exception:

            # Remove failed user message
            self.messages.pop()

            raise


    # ======================================
    # 4. TOKENIZATION METHOD
    # ======================================

    def tokenize_text(self, text):

        # Convert text into token IDs
        tokens = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        print("\n========== TOKENIZATION ==========")

        print("Original Text:", text)

        print("Token IDs:", tokens)

        print("Total Tokens:", len(tokens))

        print("\nToken Pieces:")

        for token in tokens:

            token_piece = self.tokenizer.decode(
                [token],
                clean_up_tokenization_spaces=False
            )

            print(f"{token} = {repr(token_piece)}")

        print("==================================\n")

        return len(tokens)


    # ======================================
    # 5. SHOW CONVERSATION HISTORY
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
    # 6. CLEAR CONVERSATION HISTORY
    # ======================================

    def clear_history(self):

        # Keep system instructions
        self.messages = self.messages[:1]

        print("\nConversation history cleared!\n")


    # ======================================
    # 7. SHOW TOKEN USAGE
    # ======================================

    def show_tokens(self):

        print("\n========== API TOKEN USAGE ==========")

        print(f"Total tokens used: {self.total_tokens}")
        print(f"Input tokens: {self.input_tokens}")
        print(f"Output tokens: {self.output_tokens}")

        print("=====================================\n")


    # ======================================
    # 8. CHAT METHOD
    # ======================================

    def chat(self):

        print("\n================================")
        print("       NEON AI CHATBOT")
        print("================================")

        print("Commands:")
        print("history  - View conversation history")
        print("clear    - Clear conversation history")
        print("tokens   - View total API tokens used")
        print("exit     - Exit chatbot")

        print("================================\n")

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

                # Count user input tokens locally
                token_count = self.tokenize_text(user_input)

                print(f"Local input token count: {token_count}")

                # Get AI response
                bot_answer = self.bot(user_input)

                print(f"\nNeon_bot: {bot_answer}\n")

            except Exception as error:

                print(f"\nError: {error}\n")

        # Display final token usage
        self.show_tokens()


# ==========================================
# 9. CREATE CHATBOT OBJECT
# ==========================================

if __name__ == "__main__":

    chatbot = ChatBot()

    chatbot.chat()
