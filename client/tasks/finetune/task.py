"""Finetuning task (issue #12, 3b.2): LoRA, RAVAN and hybrid LoRA on GPT-2 / LLaMA, text generation or
extractive question answering.

The behaviour is the one of the finetuning branch's ``client/train.py`` (refactor-phase2 before the
merge with main), moved behind ``BaseTask``. Where that loop differed from the pretraining loop of
``client/main.py`` the task overrides a hook (see ``client/tasks/base_task.py``):

* seeds: ``RANDOM_SEED * rpc_worker_rank + dist_rank`` without a run-specific term; ``--seed`` /
  ``GDLT_SEED`` replace the time term of the dataloader seed with ``--restore_from_failure`` only;
* determinism (``--deterministic`` / ``GDLT_DETERMINISTIC=1``) also restricts attention to the math SDPA
  kernel (the memory-efficient and flash backward passes are nondeterministic);
* no first-batch print; the train loss is printed every ``log_interval`` iterations from iteration 0
  when the YAML sets ``log_interval``, otherwise every 50;
* evaluation also runs the test-accuracy pass over the validation split and prints the epoch summary;
  question answering adds ``val f1`` / ``val em``;
* sync: ``Gradients`` with names (lora, hybrid_lora: ``global_sync_model - local`` of the parameters that
  currently have ``requires_grad``; only those are loaded back) or ``State`` (ravan: the products
  ``s_i * R_i``, loaded back into R with the scaling reset to 1); the summary line ``Synchronized with
  parameter server ...`` instead of the parameter sample; the ``--save_on_sync`` checkpoint of the last
  round is written;
* hybrid LoRA: two optimizers (``HybridOptimizer``); after every sync ``lora_phase_iters`` big steps of
  the LoRA phase, then the LLM phase until the next sync, switched in ``on_step``.
"""

import os

import torch
import torch.cuda.nccl as nccl

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
)
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
import torch.distributed.checkpoint.state_dict as dcp_state_dict

from client.model.gpt2 import GPT, GPTConfig, CausalSelfAttention, MLP
from client.model.llama import Llama
from client.tasks.base_task import BaseTask, Gradients, State
from client.tasks.finetune.adapters import (
    setup_adaptation,
    calculate_adaptation_parameters,
    build_hybrid_optimizer,
    hybrid_lora_phase_iters,
    set_requires_grad,
    sync_optimizer_with_model_parameters,
    is_llama,
)
from client.tasks.finetune.data import init_finetune_dataloader
from client.tasks.finetune.evaluation import (
    batch_to,
    model_loss,
    estimate_loss,
    calculate_test_accuracy,
    log_epoch_metrics,
)
from client.utils.config import (
    AdaptationConfig,
    AdaptationEnum,
    FinetuneTaskEnum,
    InitFromEnum,
    ModelTypeEnum,
)
from client.utils.fsdp_utils import bfloat_support, MixedPrecisionPolicies
from client.utils.ravan_integration import (
    print_ravan_parameters,
    get_ravan_state_dict,
    load_ravan_state_dict,
)
from client.utils.training_utils import (
    configure_optimizers,
    gpt_args_from_checkpoint,
    resume_checkpoint_path,
    seed_term,
)
from client.utils.utils import print_color

HF_MODEL_IDS = {
    ModelTypeEnum.gpt2: "gpt2",
    ModelTypeEnum.llama_1b: "meta-llama/Llama-3.2-1B",
    ModelTypeEnum.llama_8b: "meta-llama/Llama-3.1-8B",
}


def initialize_finetune_model(config, device):
    """Return ``(model, checkpoint or None)`` for a finetuning run, on ``device``.

    ``init_from`` (``config.init_from``):

    * text generation, GPT-2: ``gpt2`` / ``hf`` = the nanoGPT-style ``GPT`` of ``client/model/gpt2.py`` with
      the Hugging Face GPT-2 weights; ``scratch`` = random weights; ``resume`` = ``<out_dir>/ckpt.pt``;
    * text generation, LLaMA: ``hf`` = ``meta-llama`` weights (``client/model/llama.py``); ``scratch``;
    * question answering: ``hf`` = ``GPT2ForQuestionAnswering`` / ``LlamaForQuestionAnswering`` with the
      pretrained weights (the QA head is new). ``scratch`` is accepted for GPT-2 as the old spelling of
      ``hf`` (the finetuning branch loaded the pretrained model for it).
    """
    init_from = config.init_from
    model_config = config.model
    hf_id = config.hf_model_id or HF_MODEL_IDS[model_config.name]
    model_args = model_config.model_dump()
    checkpoint = None
    if config.finetune_task == FinetuneTaskEnum.text_generation:
        if is_llama(config):
            from transformers import LlamaConfig

            if init_from == InitFromEnum.hf:
                print_color(f"Initializing from Hugging Face weights: {hf_id}", "yellow")
                model = Llama.from_pretrained(hf_id)
            elif init_from == InitFromEnum.scratch:
                model = Llama(LlamaConfig.from_pretrained(HF_MODEL_IDS[model_config.name]))
            else:
                raise ValueError(f"init_from {init_from.value} is not supported for LLaMA finetuning (use hf or scratch)")
            model.to(device)
            return model, None
        if init_from == InitFromEnum.scratch:
            if model_args['vocab_size'] is None:
                model_args['vocab_size'] = 50304
            gptconf = GPTConfig(**model_args)
            model = GPT(gptconf)
        elif init_from == InitFromEnum.resume:
            ckpt_path = resume_checkpoint_path(config.out_dir)
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            # force these config attributes to be equal otherwise we can't even resume training
            model_args = gpt_args_from_checkpoint(checkpoint, model_args)
            gptconf = GPTConfig(**model_args)
            model = GPT(gptconf)
            # the checkpoint holds the adapted model (LoRA / RAVAN parameter names): FinetuneTask.build_model
            # loads it after setup_adaptation (load_resumed_state)
        elif init_from in (InitFromEnum.gpt2, InitFromEnum.hf):
            print_color(f"Initializing from OpenAI GPT-2 weights: gpt2", 'yellow')
            override_args = dict(dropout=model_args['dropout'])
            model = GPT.from_pretrained("gpt2", override_args)
            # read off the created config params, so we can store them into checkpoint correctly
            for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
                model_args[k] = getattr(model.config, k)
        else:
            raise ValueError(f"Unknown value for init_from: {init_from}")
        # crop down the block size (i.e., context length) if necessary. As on the finetuning branch the
        # comparison is with the configured block size after model_args took the loaded model's value, so
        # a model loaded with the GPT-2 weights keeps its 1024 positions.
        block_size = model_args['block_size']
        if block_size < model_config.block_size:
            model.crop_block_size(block_size)
            model_args['block_size'] = block_size
        model.to(device)
        return model, checkpoint

    if config.finetune_task == FinetuneTaskEnum.question_answering:
        if init_from == InitFromEnum.resume:
            raise NotImplementedError("Resume from checkpoint is not implemented for question answering task")
        if init_from == InitFromEnum.scratch and not is_llama(config):
            print_color("init_from: scratch loads the pretrained GPT-2 for question answering "
                        "(old spelling of init_from: hf)", "yellow")
        elif init_from != InitFromEnum.hf:
            raise ValueError(f"init_from {init_from.value} is not supported for question answering (use hf)")
        if is_llama(config):
            from transformers import LlamaForQuestionAnswering
            model = LlamaForQuestionAnswering.from_pretrained(hf_id)
        elif model_config.name == ModelTypeEnum.gpt2:
            from transformers import GPT2ForQuestionAnswering
            model = GPT2ForQuestionAnswering.from_pretrained(hf_id)
        else:
            raise ValueError("Unknown model name")
        model.to(device)
        return model, None

    raise ValueError(f"Unknown finetune_task: {config.finetune_task}")


def load_resumed_state(model, checkpoint):
    """init_from: resume: load the checkpoint's model state (written from the adapted model) into the adapted
    model built from the same configuration."""
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)


def resolve_adaptation(config):
    """``config.adaptation``, else the deprecated ``ADAPTATION_METHOD`` environment variable, else lora."""
    if config.adaptation is not None:
        return config.adaptation
    env = os.getenv('ADAPTATION_METHOD')
    if env:
        print_color(
            f"ADAPTATION_METHOD={env} from the environment (deprecated: set `adaptation: {env.lower()}` in the YAML)",
            "yellow",
        )
        return AdaptationConfig(method=env.lower())
    return AdaptationConfig()


class FinetuneTask(BaseTask):
    """Parameter-efficient finetuning (``task_type: finetune``) keyed by ``adaptation.method`` and
    ``finetune_task``. See the module docstring for where it differs from pretraining."""

    measurement = "finetuning"
    log_params_after_sync = False
    log_sync_summary = True
    checkpoint_last_sync_round = True

    def __init__(self, config, *, logger, dist_training, master_process, device,
                 rpc_worker_rank=0, rpc_num_workers=1):
        self.logger = logger
        self.dist_training = dist_training
        self.master_process = master_process
        self.device = device
        self.rpc_worker_rank = rpc_worker_rank
        self.rpc_num_workers = rpc_num_workers
        self.config = config
        self.adaptation = resolve_adaptation(config)
        self.method = self.adaptation.method
        self.param_info = None
        self.optimizer = None
        self._model = None
        self._sync_names = None
        self._last_loss = None
        # hybrid LoRA phase state
        self.lora_phase_iters = hybrid_lora_phase_iters(config)
        self.hybrid_phase_iter = 0  # big steps since the last PS sync
        self._last_sync_round = 0

    # ---------------------------------------------------------------- seeds and set-up

    def seed_term(self, cli_seed, *, purpose, restore_from_failure):
        if purpose == "data" and restore_from_failure:
            return seed_term(cli_seed)
        return 0

    def on_determinism(self):
        # math SDPA only: the memory-efficient (and flash) attention backward is nondeterministic
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)

    def build_dataloaders(self, config, rank, world_size, seed):
        # data_shard none: the data is split across the RPC workers (rank / world_size of torchrun are not
        # used); client: the global shard across RPC workers and FSDP ranks (client/utils/data_shard.py)
        return init_finetune_dataloader(config, seed, self.rpc_worker_rank, self.rpc_num_workers, self.logger,
                                        rank=rank, world_size=world_size)

    def build_model(self, config):
        self.config = config
        model, checkpoint = initialize_finetune_model(config, self.device)
        print_color(f"Using adaptation method: {self.method.value}", "yellow")
        model = setup_adaptation(model, self.adaptation, config)
        if self.dist_training and self.method == AdaptationEnum.ravan:
            # FSDP refuses 0-dim parameters: under torchrun the RAVAN scalings are 1-element tensors (same values;
            # the products s * R broadcast). Single-process runs keep the scalar parameters.
            for module in model.modules():
                for name, param in list(module.named_parameters(recurse=False)):
                    if name.startswith('lora_scaling_') and param.dim() == 0:
                        setattr(module, name, torch.nn.Parameter(param.data.reshape(1), requires_grad=param.requires_grad))
        if checkpoint is not None:
            load_resumed_state(model, checkpoint)
        self.param_info = calculate_adaptation_parameters(model, self.method.value)
        return model, checkpoint

    def on_initial_model(self, model):
        # the received model is on the CPU (the PS loads it there); the finetuning lineage moves it to the
        # device right away, before the global copy and the parameter print
        return model.to(self.device)

    def place_model(self, model, device):
        # Kept from the finetuning lineage: the model is already where build_model / on_initial_model put it,
        # and it is not moved again. On worker 0 with ravan this leaves the RAVAN A/R/B/scaling parameters on
        # the CPU (RavanLayer creates them there; its forward copies them to the input's device) until the
        # first sync moves them (sync_optimizer_with_model_parameters). Moving them earlier changes the R
        # updates at the 1e-7 level (CPU vs CUDA AdamW); see the P3b report.
        return model

    def describe_model(self, model):
        if self.method in (AdaptationEnum.lora, AdaptationEnum.hybrid_lora):
            model.print_trainable_parameters()
        else:
            print_ravan_parameters(model)

    def fsdp_policy(self, config):
        if config.sharding_strategy == "full_shard":
            model_sharding_strategy = ShardingStrategy.FULL_SHARD
        elif config.sharding_strategy == "no_shard":
            model_sharding_strategy = ShardingStrategy.NO_SHARD
        else:
            raise ValueError("Unknown sharding strategy")

        bf16_ready = bfloat_support()
        if bf16_ready:
            print_color(
                f"bf16 ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}) for FSDP",
                "yellow",
            )
            mp_policy = MixedPrecisionPolicies.bfSixteen
        else:
            print_color(
                f"bf16 not ready (CUDA: {torch.version.cuda}, NCCL: {nccl.version()}), falling back to float32",
                "yellow",
            )
            mp_policy = MixedPrecisionPolicies.bfSixteen_working

        if is_llama(config):
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer
            wrapping_policy = ModuleWrapPolicy({LlamaDecoderLayer})
        elif config.finetune_task == FinetuneTaskEnum.question_answering:
            from transformers.models.gpt2.modeling_gpt2 import GPT2Block
            wrapping_policy = ModuleWrapPolicy({GPT2Block})
        else:
            wrapping_policy = ModuleWrapPolicy({CausalSelfAttention, MLP})
        return model_sharding_strategy, mp_policy, wrapping_policy

    def fsdp_kwargs(self, config):
        # adapters and frozen backbone weights share flat parameters
        return {"use_orig_params": True}

    def build_optimizer(self, model, config, device_type):
        if self.method == AdaptationEnum.hybrid_lora:
            if self.dist_training:
                raise NotImplementedError(
                    "hybrid_lora toggles requires_grad between parameter groups and has not been "
                    "validated with FSDP (torchrun); run it with one process per client"
                )
            # Hybrid LoRA: one optimizer per parameter group. The LoRA phase trains the
            # adapters (and the QA head) with the backbone frozen; the LLM phase trains
            # the backbone with the adapters frozen.
            optimizer = build_hybrid_optimizer(model, config, device_type)
            print_color(
                f"Hybrid LoRA: {self.lora_phase_iters} big steps of LoRA phase after every sync, then LLM phase",
                "yellow",
            )
            # the first big step starts the LoRA phase (the model is in it already)
            if self.master_process:
                print_color(f"Hybrid LoRA phase: lora (adapters train, backbone frozen) at iter 0", "cyan")
                self.logger.info(f"Hybrid LoRA phase: lora at iter 0")
        else:
            optimizer = configure_optimizers(
                model,
                config.weight_decay,
                config.learning_rate,
                (config.beta1, config.beta2),
                device_type,
                print_info=True,
            )
        self.optimizer = optimizer
        self._model = model
        return optimizer

    # ---------------------------------------------------------------- training step

    def trainable_params(self, model):
        return model.parameters()

    def log_first_batch(self, batch, logger):
        return None

    def batch_to_device(self, batch, device, device_type):
        return batch_to(batch, device, non_blocking=(device_type == "cuda"))

    def forward_and_backward(self, model, batch, config, scale):
        loss, _ = model_loss(model, batch, config)
        if scale is not None:
            loss = loss / scale  # scale the loss to account for gradient accumulation
        loss.backward()
        self._last_loss = (loss.detach(), scale)  # for the epoch summary line only
        return loss

    def log_step_now(self, iter_num, config):
        # every `log_interval` iterations (from iteration 0) when the YAML sets it, else every 50
        interval = config.log_interval if "log_interval" in config.model_fields_set else 50
        return iter_num % interval == 0

    def on_step(self, iter_num, sync_round):
        """Hybrid LoRA: count big steps since the last sync and pick the phase of the next big step."""
        if self.method != AdaptationEnum.hybrid_lora:
            return None
        gas = self.config.gradient_accumulation_steps
        if (iter_num + 1) % gas != 0:
            return None
        self.hybrid_phase_iter += 1  # a big step (optimizer step) ended this iteration
        if sync_round != self._last_sync_round:
            # A new LoRA phase starts after every PS sync
            self._last_sync_round = sync_round
            self.hybrid_phase_iter = 0
        next_iter = iter_num + 1
        if self.hybrid_phase_iter == 0:
            set_requires_grad(self._model, lora=True, llm=False)
            self.optimizer.use("lora")
            if self.master_process:
                print_color(f"Hybrid LoRA phase: lora (adapters train, backbone frozen) at iter {next_iter}", "cyan")
                self.logger.info(f"Hybrid LoRA phase: lora at iter {next_iter}")
        elif self.hybrid_phase_iter == self.lora_phase_iters:
            set_requires_grad(self._model, lora=False, llm=True)
            self.optimizer.use("llm")
            if self.master_process:
                print_color(f"Hybrid LoRA phase: llm (backbone trains, adapters frozen) at iter {next_iter}", "cyan")
                self.logger.info(f"Hybrid LoRA phase: llm at iter {next_iter}")
        return None

    # ---------------------------------------------------------------- evaluation

    def evaluate(self, model, val_loader, config):
        qa = config.finetune_task == FinetuneTaskEnum.question_answering
        qa_metrics = {} if qa else None
        val_loss = estimate_loss(
            model, config.eval_iters, config, val_loader, self.dist_training,
            qa_metrics=qa_metrics,
        )
        results = {"val_loss": val_loss}
        if qa_metrics:
            results["f1"] = qa_metrics["f1"]
            results["exact_match"] = qa_metrics["exact_match"]
        test_accuracy_info = calculate_test_accuracy(model, val_loader, config, self.device)
        results["test_accuracy"] = test_accuracy_info["test_accuracy"]
        return results

    def log_eval(self, results, epoch, iter_num, logger):
        if "f1" in results:
            for line in (
                f"epoch {epoch:05d} | step {iter_num:010d} | val f1 {results['f1']:.2f}",
                f"epoch {epoch:05d} | step {iter_num:010d} | val em {results['exact_match']:.2f}",
            ):
                print(line)
                logger.info(line)
        train_loss = 0.0
        if self._last_loss is not None:
            last, scale = self._last_loss
            train_loss = float(last) * (scale if scale is not None else 1)
        log_epoch_metrics(epoch, train_loss, results["val_loss"], results["test_accuracy"], self.param_info, None)

    # ---------------------------------------------------------------- sync

    def _full_cpu_state(self, model):
        """FSDP: the full state dict on the master (offloaded to the CPU); a collective on every rank."""
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            return model.state_dict()

    def sync_payload(self, model, global_sync_model):
        if self.method == AdaptationEnum.ravan:
            print_color("Extracting RAVAN state for synchronization...", "cyan")
            if self.dist_training:
                cpu_state = self._full_cpu_state(model)
                if not self.master_process:
                    return None
                ravan_state = {}
                for name, param in global_sync_model.named_parameters():
                    if param.requires_grad and 'lora_R_' in name:
                        scaling_name = name.replace('lora_R_', 'lora_scaling_')
                        if scaling_name in cpu_state:
                            ravan_state[name] = (cpu_state[scaling_name] * cpu_state[name]).detach().clone()
                        else:
                            ravan_state[name] = cpu_state[name].detach().clone()
            else:
                ravan_state = get_ravan_state_dict(model)
                ravan_state = {k: v.to(self.device) for k, v in ravan_state.items()}
            if not ravan_state:
                raise RuntimeError("No RAVAN state extracted (no trainable lora_R_ parameters)")
            return State(ravan_state)

        # lora / hybrid_lora: pseudo-gradients of the parameters that currently have requires_grad
        # (LoRA: the adapters and the QA head; hybrid LoRA: the parameters of the current phase)
        #   delta = global_sync_model.param - local.param
        # The PS averages the deltas of all workers and applies them to its copy (SGD, lr 1.0), i.e.
        # the new global value is the mean of the workers' local values.
        if self.dist_training:
            cpu_state = self._full_cpu_state(model)
            if not self.master_process:
                return None
            names, grads = [], []
            for name, param in global_sync_model.named_parameters():
                if param.requires_grad:
                    names.append(name)
                    grads.append(param.data.detach().clone() - cpu_state[name].detach().to("cpu"))
        else:
            global_params = dict(global_sync_model.named_parameters())
            names, grads = [], []
            for name, param in model.named_parameters():
                if param.requires_grad:
                    names.append(name)
                    grads.append(
                        global_params[name].data.detach().clone() - param.data.detach().to("cpu")
                    )
        self._sync_names = names
        return Gradients(grads, names=names)

    def apply_sync(self, model, global_sync_model, update):
        if self.method == AdaptationEnum.ravan:
            self._apply_ravan(model, global_sync_model, update)
        else:
            self._apply_gradients_update(model, global_sync_model, update)

    def _apply_gradients_update(self, model, global_sync_model, update):
        """Copy the synchronized parameters into the local model and into global_sync_model; every
        other parameter stays local."""
        if self.dist_training:
            if self.master_process:
                synced = {n: update[n] for n in self._sync_names if n in update}
                dcp_state_dict.set_model_state_dict(
                    model=model,
                    model_state_dict=dict(synced),  # a copy: set_model_state_dict fills the dict with every key
                    options=dcp_state_dict.StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
                )
                global_params = dict(global_sync_model.named_parameters())
                for name, value in synced.items():
                    global_params[name].data.copy_(value.to(global_params[name].device))
            else:
                dcp_state_dict.set_model_state_dict(
                    model=model,
                    model_state_dict={},
                    options=dcp_state_dict.StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
                )
            return
        global_params = dict(global_sync_model.named_parameters())
        synced = set(self._sync_names)
        for name, param in model.named_parameters():
            if name in synced and name in update:
                param.data.copy_(update[name].to(param.device))
                global_params[name].data.copy_(update[name].to(global_params[name].device))

    def _apply_ravan(self, model, global_sync_model, update):
        if self.dist_training:
            if self.master_process:
                new_state = {}
                for name, product in update.items():
                    if 'lora_R_' not in name:
                        continue
                    new_state[name] = product.float()
                    new_state[name.replace('lora_R_', 'lora_scaling_')] = None
                full = {}
                params = dict(global_sync_model.named_parameters())
                for name, value in new_state.items():
                    if value is None:
                        full[name] = torch.ones_like(params[name].data)  # scaling reset to 1 (shape of the model's)
                    else:
                        full[name] = value
                dcp_state_dict.set_model_state_dict(
                    model=model,
                    model_state_dict=dict(full),  # a copy: set_model_state_dict fills the dict with every key
                    options=dcp_state_dict.StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
                )
                load_ravan_state_dict(global_sync_model, update)
            else:
                dcp_state_dict.set_model_state_dict(
                    model=model,
                    model_state_dict={},
                    options=dcp_state_dict.StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
                )
            print_color(f"✅ RAVAN state synchronized on {self.device}", "green")
            return
        global_ravan_state = {k: v.to(self.device) for k, v in update.items()}
        # Sync optimizer state with model before parameter update (as on the finetuning branch)
        print_color("🔧 Syncing optimizer state with model parameters", "yellow")
        sync_optimizer_with_model_parameters(self.optimizer, model, self.device)
        load_ravan_state_dict(model, global_ravan_state)
        print_color(f"✅ RAVAN state synchronized on {self.device}", "green")
