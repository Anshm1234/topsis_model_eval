import time
import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from nltk.translate.bleu_score import sentence_bleu
import nltk

nltk.download('punkt')

models = [
    "microsoft/DialoGPT-small",
    "distilgpt2",
    "gpt2",
    "sshleifer/tiny-gpt2"
]

sample_input = "Hello, how are you?"
reference_response = "I am fine, how can I help you?"

results = []

for model_name in models:
    print("Evaluating:", model_name)

    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    load_time = time.time() - start_time

    inputs = tokenizer(sample_input, return_tensors="pt")

    start = time.time()
    outputs = model.generate(**inputs, max_length=50)
    response_time = time.time() - start

    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    bleu = sentence_bleu([reference_response.split()], output_text.split())

    model_size = sum(p.numel() for p in model.parameters()) / 1e6

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        perplexity = torch.exp(loss).item()



    results.append([
        model_name,
        round(bleu,4),
        round(response_time,4),
        round(model_size,2),
        round(perplexity,2)
    ])

df = pd.DataFrame(results, columns=[
    "Model", "BLEU", "ResponseTime", "ModelSize(M)", "Perplexity"
])

df.to_csv("decision_matrix.csv", index=False)
print("Decision matrix saved.")
