#!/usr/bin/env python3
"""
Concise Llama model sampling script
"""
import argparse
import torch
import threading
import queue
import time
import random
import numpy as np
from transformers import LlamaConfig, AutoTokenizer, DynamicCache
from termcolor import colored
from client.model.llama import Llama

def safe_decode(token_ids, tokenizer):
    """Safely decode tokens, handling potential encoding issues."""
    try:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    except Exception:
        return ""

def is_word_complete(text):
    """Check if the text ends with a space or punctuation, indicating a complete word."""
    return text.endswith((' ', '\n', '.', ',', '!', '?', ':', ';', '"', "'"))

def printer_thread(print_queue, stop_event):
    """Thread function to print text from the queue."""
    while not stop_event.is_set():
        try:
            text = print_queue.get(timeout=0.1)
            print(colored(text, 'cyan'), end='', flush=True)
            print_queue.task_done()
        except queue.Empty:
            continue

def print_separator():
    """Print a separator line."""
    print("\n" + "-" * 50)

def set_seed(seed):
    """Set random seed for reproducible generation."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        # Ensure deterministic behavior
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="Sample from a trained Llama model")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--model_size', type=str, choices=['1b', '8b'], default='1b', help='Model size')
    parser.add_argument('--prompt', type=str, default="The quick brown fox", help='Input prompt')
    parser.add_argument('--max_tokens', type=int, default=2000, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=500, help='Top-k sampling parameter')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    parser.add_argument('--interactive', action='store_true', help='Enable interactive token-by-token generation')
    parser.add_argument('--seed', type=int, default=424242, help='Random seed for reproducible generation')
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    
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
        if args.interactive:
            # Interactive generation - one token at a time
            print(colored(args.prompt, 'yellow'), end='', flush=True)
            
            buffer = []
            print_queue = queue.Queue()
            stop_event = threading.Event()
            
            # Start the printer thread
            printer = threading.Thread(target=printer_thread, args=(print_queue, stop_event))
            printer.start()
            
            try:
                input_ids = inputs.input_ids
                cache = DynamicCache()
                current_attention_mask = attention_mask
                
                for i in range(args.max_tokens):
                    # Generate one token at a time using DynamicCache
                    with torch.no_grad():
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=current_attention_mask,
                            past_key_values=cache,
                            use_cache=True
                        )
                        logits = outputs.logits[:, -1, :] / args.temperature
                        cache = outputs.past_key_values
                        
                        # Apply top-k filtering
                        if args.top_k > 0:
                            top_k_logits, top_k_indices = torch.topk(logits, args.top_k)
                            logits_filtered = torch.full_like(logits, float('-inf'))
                            logits_filtered.scatter_(1, top_k_indices, top_k_logits)
                            logits = logits_filtered
                        
                        probs = torch.softmax(logits, dim=-1)
                        next_token = torch.multinomial(probs, num_samples=1)
                    
                    buffer.append(next_token.item())
                    
                    # Decode buffer and check if word is complete
                    decoded = safe_decode(buffer, tokenizer)
                    if is_word_complete(decoded):
                        print_queue.put(decoded)
                        buffer = []
                    
                    # Update input for next iteration (only the new token after first iteration)
                    input_ids = next_token
                    current_attention_mask = torch.cat([current_attention_mask, torch.ones((1, 1), device=args.device)], dim=1)
                
                # Print any remaining text
                if buffer:
                    print_queue.put(safe_decode(buffer, tokenizer))
            
            finally:
                # Signal the printer thread to stop and wait for it to finish
                stop_event.set()
                printer.join()
            
            print_separator()
        
        else:
            # Non-interactive generation - all at once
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