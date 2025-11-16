from transformers import pipeline

class NLP_AI:
    def __init__(self):
        self.generator = pipeline("text-generation", model="gpt2")
    
    def ask(self, question, max_length=100):
        response = self.generator(question, max_length=max_length)
        return response[0]['generated_text']
