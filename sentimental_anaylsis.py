import dotenv 
import os
from openai import OpenAI


dotenv.load_dotenv()

class SentimentAnalysis:
    
    def __init__(self):
          
          self.llm = OpenAI(
             api_key=os.getenv("GPT_API_KEY"),
                            
             base_url="https://api.groq.com/openai/v1",
            )
          
          self.messages = [
            {"role": "system", "content": "You are a helpful assistant that performs sentiment analysis on text."},
            {"role": "user", "content": "Analyze the sentiment of the following text:       "},
        ]
     
      
 
 
def main():

    
    
 if __name__ == "__main__":
    main()     