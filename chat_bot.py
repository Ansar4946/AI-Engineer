
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
from transformers import AutoTokenizer


class ChatBot:

    # ==========================================
    # 1. CONSTRUCTOR
    # ==========================================

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in .env file"
            )

        # Initialize Groq API client
        self.llm = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

        self.model = "openai/gpt-oss-20b"

        # System instructions
        self.system_message = {
            "role": "system",
            "content": (
                "You are a helpful assistant. "
                "Your name is Neon_bot. "
                "Introduce yourself in your first message. "
                "Give short and helpful answers."
            )
        }

        # Initialize conversation history
        self.messages = [self.system_message.copy()]

        # Token counters
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

        # Conversation iteration
        self.iteration = 0

        # Memory configuration
        self.summary_interval = 5
        self.keep_recent_messages = 8
        self.max_history_messages = 12

        # Initialize Hugging Face tokenizer
        print("\nLoading Hugging Face tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            "openai/gpt-oss-20b"
        )

        print("Tokenizer loaded successfully!\n")

    # ==========================================
    # 2. TOKEN USAGE TRACKING
    # ==========================================

    def update_token_usage(self, usage):

        if usage is None:
            return

        self.input_tokens += usage.prompt_tokens or 0
        self.output_tokens += usage.completion_tokens or 0
        self.total_tokens += usage.total_tokens or 0

    # ==========================================
    # 3. TRIM CONVERSATION HISTORY
    # ==========================================

    def trim_messages(self, max_number=8):

        system_messages = [
            msg for msg in self.messages
            if msg["role"] == "system"
        ]

        conversation_messages = [
            msg for msg in self.messages
            if msg["role"] != "system"
        ]

        trimmed_messages = conversation_messages[-max_number:]

        self.messages = [
            *system_messages,
            *trimmed_messages
        ]

    # ==========================================
    # 4. SUMMARIZE CONVERSATION
    # ==========================================

    def summarize_messages(self):

        # Summarize every 5 successful iterations
        if self.iteration % self.summary_interval != 0:
            return

        system_messages = [
            msg for msg in self.messages
            if msg["role"] == "system"
        ]

        conversation_messages = [
            msg for msg in self.messages
            if msg["role"] != "system"
        ]

        # Check conversation length
        if len(conversation_messages) <= self.max_history_messages:
            return

        # Separate old and recent messages
        early_messages = conversation_messages[
            :-self.keep_recent_messages
        ]

        recent_messages = conversation_messages[
            -self.keep_recent_messages:
        ]

        print("\n[Memory] Summarizing older messages...")

        try:

            # Generate conversation summary
            response = self.llm.chat.completions.create(

                model=self.model,

                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Summarize the conversation concisely. "
                            "Preserve important facts, user preferences, "
                            "decisions and technical context. "
                            "Do not invent information."
                        )
                    },

                    # Include previous summaries if available
                    *system_messages[1:],

                    *early_messages
                ]
            )

            summary_text = response.choices[
                0
            ].message.content

            if not summary_text:
                return

            # Track summarization token usage
            self.update_token_usage(response.usage)

            # Create updated summary
            summary_message = {
                "role": "system",
                "content": (
                    "Summary of earlier conversation:\n"
                    + summary_text
                )
            }

            # Rebuild conversation history
            self.messages = [
                system_messages[0],
                summary_message,
                *recent_messages
            ]

            print("[Memory] Summary created successfully!\n")

        except Exception as error:

            print(
                f"\n[Memory] Summarization error: {error}\n"
            )

    # ==========================================
    # 5. BOT METHOD - STREAMING RESPONSE
    # ==========================================

    def bot(self, message):

        # Add user message
        self.messages.append({
            "role": "user",
            "content": message
        })

        response_text = ""

        try:

            # Request streaming response
            stream = self.llm.chat.completions.create(

                model=self.model,

                messages=self.messages,

                stream=True,

                stream_options={
                    "include_usage": True
                }
            )

            print("\nNeon_bot: ", end="", flush=True)

            # Process streaming chunks
            for chunk in stream:

                # Extract API token usage
                if chunk.usage is not None:

                    self.update_token_usage(
                        chunk.usage
                    )

                # Check if chunk contains choices
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta.content

                if delta:

                    print(
                        delta,
                        end="",
                        flush=True
                    )

                    response_text += delta

                    time.sleep(0.02)

            print()

            if not response_text:
                raise ValueError(
                    "AI returned an empty response."
                )

            # Save assistant response
            self.messages.append({
                "role": "assistant",
                "content": response_text
            })

            # Increase successful conversation iterations
            self.iteration += 1

            # Summarize conversation when required
            self.summarize_messages()

            return response_text

        except Exception:

            # Remove failed user message
            if (
                self.messages
                and self.messages[-1]["role"] == "user"
            ):
                self.messages.pop()

            raise

    # ==========================================
    # 6. TOKENIZATION METHOD
    # ==========================================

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

            print(
                f"{token} = {repr(token_piece)}"
            )

        print("==================================\n")

        return len(tokens)

    # ==========================================
    # 7. SHOW CONVERSATION HISTORY
    # ==========================================

    def show_history(self):

        print("\n========== CHAT HISTORY ==========\n")

        conversation = [
            msg for msg in self.messages
            if msg["role"] != "system"
        ]

        if not conversation:

            print("No conversation history found.")

        else:

            for msg in conversation:

                role = msg["role"].upper()
                content = msg["content"]

                print(f"{role}: {content}\n")

        print("==================================\n")

    # ==========================================
    # 8. CLEAR CONVERSATION HISTORY
    # ==========================================

    def clear_history(self):

        self.messages = [
            self.system_message.copy()
        ]

        self.iteration = 0

        print("\nConversation history cleared!\n")

    # ==========================================
    # 9. SHOW TOKEN USAGE
    # ==========================================

    def show_tokens(self):

        print("\n========== API TOKEN USAGE ==========")

        print(f"Total tokens used: {self.total_tokens}")

        print(f"Input tokens: {self.input_tokens}")

        print(f"Output tokens: {self.output_tokens}")

        print("=====================================\n")

    # ==========================================
    # 10. CHAT METHOD
    # ==========================================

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

            if user_input.lower() == "exit":

                print("\nNeon_bot: Goodbye!")
                break

            elif user_input.lower() == "history":

                self.show_history()
                continue

            elif user_input.lower() == "clear":

                self.clear_history()
                continue

            elif user_input.lower() == "tokens":

                self.show_tokens()
                continue

            elif not user_input:

                continue

            try:

                # Count local Hugging Face tokens
                token_count = self.tokenize_text(
                    user_input
                )

                print(
                    f"Local input token count: {token_count}"
                )

                # Get AI response
                self.bot(user_input)

                print()

            except Exception as error:

                print(f"\nError: {error}\n")

        self.show_tokens()


# ==========================================
# 11. CREATE CHATBOT OBJECT
# ==========================================

if __name__ == "__main__":

    chatbot = ChatBot()

    chatbot.chat()
