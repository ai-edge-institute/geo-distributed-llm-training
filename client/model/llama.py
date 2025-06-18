from transformers import LlamaForCausalLM, LlamaConfig

class Llama(LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())