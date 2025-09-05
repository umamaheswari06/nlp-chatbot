from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
training_data = [
    ("hi", "Hello! How can I help you?"),
    ("hello", "Hi there! What can I do for you?"),
    ("how are you", "I'm doing great, thanks for asking!"),
    ("what is your name", "I am a simple chatbot created for NLP demo."),
    ("bye", "Goodbye! Have a great day!"),
    ("thank you", "You're welcome!"),
    ("who created you", "I was created as part of an NLP project."),
    ("what can you do", "I can chat with you and answer simple questions."),
    ("good morning", "Good morning! Hope you have a nice day."),
    ("good night", "Good night! Sleep well."),
    ("what is python","Python is a programming language used for AI, web dev, and more."),
    ("Explain recursion","Recursion is a method where a function calls itself to solve smaller instances of a problem."),
    ("What is a linked list?","A linked list is a linear data structure where elements (nodes) are connected using pointers."),
    ("Difference between stack and queue?","A stack follows LIFO (Last In, First Out), while a queue follows FIFO (First In, First Out).")
]
X_texts = [x[0] for x in training_data]
y = [x[1] for x in training_data]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X_texts)
model = LogisticRegression()
model.fit(X, y)
def chatbot_response(user_input):
    X_test = vectorizer.transform([user_input])
    prediction = model.predict(X_test)
    return prediction[0]
print("🤖 Chatbot is ready! (type 'exit' to quit)\n")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Chatbot: Bye! See you later 👋")
        break
    response = chatbot_response(user_input)
    print("Chatbot:", response)
