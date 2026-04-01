import os
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import onnx
import onnxruntime as ort

def export_to_onnx(model_path, output_path="model.onnx"):
    print(f"Exporting model from {model_path} to {output_path}...")
    
    # Load model and tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path, torchscript=True)
    model.eval()
    
    # Dummy input
    prompt = "Hello, world!"
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Export to ONNX
    # GPT-2 has multiple inputs: input_ids and potentially attention_mask
    torch.onnx.export(
        model,
        (inputs["input_ids"], None, inputs["attention_mask"]),
        output_path,
        input_names=["input_ids", "past_key_values", "attention_mask"],
        output_names=["output", "present_key_values"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "output": {0: "batch", 1: "sequence"}
        },
        opset_version=14,
        do_constant_folding=True
    )
    
    print(f"Model exported successfully to {output_path}")

def verify_onnx(onnx_path):
    print(f"Verifying ONNX model at {onnx_path}...")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model is valid.")

if __name__ == "__main__":
    # For demonstration, use base gpt2 if fine-tuned model path isn't local
    # In production, point this to './models/gpt2-stories-final'
    model_name = "gpt2"
    export_to_onnx(model_name, "gpt2_production.onnx")
    verify_onnx("gpt2_production.onnx")
