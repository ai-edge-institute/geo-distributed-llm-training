#!/usr/bin/env python3
"""
Concise Llama model sampling script
"""
import argparse
import torch
from transformers import LlamaConfig, AutoTokenizer
from client.model.llama import Llama

def main():
    parser = argparse.ArgumentParser(description="Sample from a trained Llama model")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--model_size', type=str, choices=['1b', '8b'], default='1b', help='Model size')
    parser.add_argument('--prompt', type=str, default="The quick brown fox", help='Input prompt')
    parser.add_argument('--max_tokens', type=int, default=500, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    
    args = parser.parse_args()
    
    # Load model configuration based on size
    if args.model_size == '1b':
        config = LlamaConfig.from_pretrained("meta-llama/Llama-3.2-1B")
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
    else:  # 8b
        config = LlamaConfig.from_pretrained("meta-llama/Llama-3.1-8B")
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
    
    # Initialize model and load checkpoint
    model = Llama(config)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model.to(args.device)
    model.eval()
    
    # Tokenize prompt
    inputs = tokenizer(args.prompt, return_tensors='pt').to(args.device)
    attention_mask = torch.ones_like(inputs.input_ids)
    
    # Generate text
    print(f"Prompt: {args.prompt}")
    print("Generated text:")
    print("-" * 50)
    
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            attention_mask=attention_mask
        )

    # Decode and print
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(generated_text)

if __name__ == "__main__":
    main() 