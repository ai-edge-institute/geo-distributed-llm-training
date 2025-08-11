import argparse
import torch
from transformers import AutoTokenizer
from peft import PeftModel, PeftConfig
from utils.utils import load_yaml_config, update_default_configs, print_color
from utils.training_utils import DEFAULT_CONFIG, initialize_model
from transformers import GPT2ForQuestionAnswering
from peft import LoraConfig, get_peft_model

def parse_arguments():
    parser = argparse.ArgumentParser(description="Perform Q&A testing with a trained model.")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the checkpoint file.')
    return parser.parse_args()

def load_model_with_lora(checkpoint_path):
    # Initialize the base model
    base_model = GPT2ForQuestionAnswering.from_pretrained("gpt2")
                
    # Load the PEFT config
    lora_config = LoraConfig(
        r=8,  # Low-rank dimension
        lora_alpha=32,  # Scaling factor #8? 
        lora_dropout=0.1,  # Dropout probability
        
        target_modules=['attn.c_attn', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'],  # Target layers to apply LoRA
    )
    
    # Load the model with PEFT
    model = get_peft_model(base_model, lora_config)

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    state_dict = checkpoint['model']
    model.load_state_dict(state_dict)

    model.to("cuda")
    model.eval()
    
    return model

def get_answer(model, tokenizer, context, question, device):
    # Tokenize input
    inputs = tokenizer(question, context, return_tensors="pt", max_length=512, truncation=True, padding="max_length")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Get model outputs
    with torch.no_grad():
        outputs = model(**inputs)

    # Get start and end logits
    start_logits = outputs.start_logits
    end_logits = outputs.end_logits

    # Get the most likely beginning and end of answer
    start_index = torch.argmax(start_logits)
    end_index = torch.argmax(end_logits)

    # Convert indices to actual text
    all_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    answer = tokenizer.convert_tokens_to_string(all_tokens[start_index:end_index+1])

    return answer

def main():
    args = parse_arguments()

    # Load the model with LoRA adapter
    model = load_model_with_lora(args.checkpoint)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Q&A loop
    print_color("Enter your context and questions (type 'quit' to exit):", 'cyan')
    while True:
        context = input("Context: ")
        if context.lower() == 'quit':
            break
        
        question = input("Question: ")
        if question.lower() == 'quit':
            break

        # Get answer
        answer = get_answer(model, tokenizer, context, question, 'cuda')

        print_color(f"Answer: {answer}", 'green')

if __name__ == '__main__':
    main()