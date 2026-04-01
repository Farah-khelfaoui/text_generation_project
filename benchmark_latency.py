import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import time
import numpy as np

def benchmark_inference(model, tokenizer, prompt, max_new_tokens=50, num_runs=5):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    latencies = []
    
    # Warmup
    _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, top_p=0.9)
    
    print(f"Benchmarking {num_runs} runs for 50 tokens...")
    
    for i in range(num_runs):
        start_time = time.time()
        with torch.no_grad():
            _ = model.generate(
                **inputs, 
                max_new_tokens=max_new_tokens, 
                do_sample=True, 
                top_p=0.9, 
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )
        latency = (time.time() - start_time) * 1000
        latencies.append(latency)
        print(f"Run {i+1}: {latency:.2f} ms")
    
    avg_latency = np.mean(latencies)
    ms_per_token = avg_latency / max_new_tokens
    
    print(f"\nAverage Latency: {avg_latency:.2f} ms")
    print(f"Latency per token: {ms_per_token:.2f} ms/token")
    
    return avg_latency, ms_per_token

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model_name = "gpt2" # Using base gpt2 for demonstration
    tokenizer = GPT2Tokenizer.from_tokenizer("gpt2")
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
    
    prompt = "Once upon a time, there was a little"
    
    benchmark_inference(model, tokenizer, prompt)
