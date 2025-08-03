from transformers import pipeline, Conversation, AutoTokenizer, AutoModelForCausalLM
import gradio as gr
import json
import re
import random
from langdetect import detect

# conversational and sentiment analysis models
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium", padding_side="left")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
chatbot = pipeline("conversational", model=model, tokenizer=tokenizer)
sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
emotion_analyzer = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
emotion_labels = ["happy", "sad", "angry", "surprised"]

conversation_history = []

try:
    with open("memory.json", "r") as file:
        persistent_memory = json.load(file)
except FileNotFoundError:
    persistent_memory = {}

# language detection function
def detect_language(text):
    try:
        return detect(text)  
    except:
        return "en"  

def respond(user_input):
    global conversation_history, persistent_memory

    sentiment = sentiment_analyzer(user_input)[0]
    label = sentiment['label']
    score = sentiment['score']

  # Sentiment Analysis 
    if label == "POSITIVE":
        sentiment_response = "Great to hear you're feeling good! How can I make your day even better?"
    elif label == "NEGATIVE":
        sentiment_response = "I'm really sorry you're feeling down. Would you like to talk about it?"
    else:
        sentiment_response = "That's interesting! What can I help you with today?"


    # Jokes
    jokes = [
        "Why don’t skeletons fight each other? They don’t have the guts!",
        "What do you call fake spaghetti? An impasta!",
        "Why don’t some couples go to the gym? Because some relationships don’t work out!"
    ]
    if "joke" in user_input.lower():
        bot_response = random.choice(jokes)
        user_html = f"<div class='user-message'>User: {user_input}</div>"
        bot_html = f"<div class='bot-message'>Bot: {bot_response}</div>"
        conversation_history.append(user_html)
        conversation_history.append(bot_html)
        return "<br>".join(conversation_history) 

    # Feedback
    if "rate" in user_input.lower():
        bot_response = "Please rate this chat on a scale of 1-5!"
        user_html = f"<div class='user-message'>User: {user_input}</div>"
        bot_html = f"<div class='bot-message'>Bot: {bot_response}</div>"
        conversation_history.append(user_html)
        conversation_history.append(bot_html)
        return "<br>".join(conversation_history) 
    
    if re.match(r"^[1-5]$", user_input.strip()):  
        bot_response = f"Thank you for your rating of {user_input}! I appreciate your feedback."
        user_html = f"<div class='user-message'>User: {user_input}</div>"
        bot_html = f"<div class='bot-message'>Bot: {bot_response}</div>"
        conversation_history.append(user_html)
        conversation_history.append(bot_html)
        return "<br>".join(conversation_history)

    # Sentiment Analysis II
    if "praise me" in user_input.lower():
        bot_response = "You're amazing, and everyone around you must think the same!"
    elif "remember my name" in user_input.lower():
        name_match = re.search(r"remember my name is (\w+)", user_input.lower())
        if name_match:
            name = name_match.group(1).capitalize()
            persistent_memory["name"] = name
            bot_response = f"Got it! Nice to meet you, {name}!"
        else:
            bot_response = "Could you tell me your name again in this format: 'remember my name is [Your Name]'?"
    else:
        conversation = Conversation(user_input)
        bot_output = chatbot(conversation)
        bot_response = bot_output.generated_responses[-1]

        if bot_response.strip().lower() == user_input.strip().lower():
            bot_response = sentiment_response 

    # Reset
    if "reset" in user_input.lower():
        conversation_history = [] 
        bot_response = "Let's start fresh! How can I assist you today?"

    # conversation history
    user_html = f"<div class='user-message'>User: {user_input}</div>"
    bot_html = f"<div class='bot-message'>Bot: {bot_response}</div>"
    conversation_history.append(user_html)
    conversation_history.append(bot_html)

    with open("memory.json", "w") as file:
        json.dump(persistent_memory, file)

    return "<br>".join(conversation_history)

background_image_url = "https://img.freepik.com/premium-photo/digital-avatar-advanced-ai-program-projecting-holographic-image-with-glowing-circuits_928211-2679.jpg"
custom_css = f"""
body {{
    background-color: #E8F5E9;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}}

.gradio-container {{
    background: linear-gradient(rgba(0, 0, 0, 0.7), rgba(0, 0, 0, 0.7)), 
                url("{background_image_url}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
    margin: 0;
    padding: 0;
    height: 100vh;
    padding: 20px;

}}

div,.gradio-inputs[type="text"] {{
    border: 2px solid #c7a3d4;
    padding: 12px;
    font-size: 16px;
    color: white;
}}

.user-message, .bot-message {{
    border-radius: 10px;
    padding: 12px;
    margin: 8px;
    max-width: 70%;
    display: inline-block;
    line-height: 1.5;
}}

.user-message {{
    background-color: #D0E7FF;
    color: #0D47A1;
    text-align: right;
}}

.bot-message {{
    background-color: #662087;
    color: white;
    text-align: left;
}}

button {{
    background-color: #c7a3d4;
    color: white;
    border: none;
    border-radius: 5px;
    padding: 12px 20px;
    font-size: 16px;
    cursor: pointer;
    transition: background-color 0.3s, transform 0.2s;
}}

button:hover {{
    background-color: #7a5c8d;
    transform: scale(1.05);
}}
h1, .gradio-title {{
    color: white;
}}


p,.gradio-description {{
    color: white;
}}
"""

# Gradio Interface
interface = gr.Interface(
    fn=respond,
    inputs=gr.Textbox(placeholder="Type your message here...", lines=2),
    outputs=gr.HTML(),
    title="AI Chatbot By SK",
    description="Chat with me! I’m an advanced AI chatbot that adapts to your mood using sentiment analysis, remembers your preferences, and engages you with personalized responses. From lighthearted jokes to insightful conversations, I’m here to assist you. Plus, I keep track of your name and past interactions for a more tailored experience. Let’s chat!",
    css=custom_css
)

# Launch interface
interface.launch(share=True)
