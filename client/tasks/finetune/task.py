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
  the LoRA phase, then the LLM phase until the next sync, switched in ``on_step``. A checkpoint holds both
  optimizers, the phase and the big steps since the last sync (``hybrid_lora``); a resumed run restores them.
"""

import os

import torch
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from client.model.gpt2 import CausalSelfAttention, MLP
from client.tasks.base_task import BaseTask, Gradients, State
from client.tasks.finetune.adapters import (
    setup_adaptation,
    calculate_adaptation_parameters,
    build_hybrid_optimizer,
    hybrid_lora_phase_iters,
    set_requires_grad,
    sync_optimizer_with_model_parameters,
)
from client.tasks.finetune.data import init_finetune_dataloader
from client.tasks.finetune.evaluation import calculate_test_accuracy, log_epoch_metrics
from client.utils.evaluation import batch_to, model_loss, estimate_loss
from client.utils.config import (
    AdaptationConfig,
    AdaptationEnum,
    FinetuneTaskEnum,
    InitFromEnum,
    ModelTypeEnum,
    HF_MODEL_IDS,
    is_llama,
)
from client.utils.fsdp_utils import fsdp_policy, full_state_dict, load_state_from_rank0
from client.utils.ravan_integration import (
    print_ravan_parameters,
    get_ravan_state_dict,
    load_ravan_state_dict,
)
from client.utils.training_utils import (
    configure_optimizers,
    initialize_model,
    load_model_state,
    seed_term,
)
from client.utils.utils import print_color

def initialize_finetune_model(config, device):
    """Return ``(model, checkpoint or None)`` for a finetuning run, on ``device``.

    ``init_from`` (``config.init_from``):

    * text generation: the model factory of both tasks (``initialize_model`` in
      ``client/utils/training_utils.py``) with the finetuning crop rule (never crop): GPT-2 ``hf``
      = the nanoGPT-style ``GPT`` of ``client/model/gpt2.py`` with the Hugging Face GPT-2 weights, ``scratch`` =
      random weights, ``resume`` = the shape of ``<out_dir>/ckpt.pt`` (its weights are loaded by
      ``FinetuneTask.build_model`` after the adapter is in place); LLaMA ``hf`` = ``meta-llama`` weights
      (``client/model/llama.py``), ``scratch``;
    * question answering: ``hf`` = ``GPT2ForQuestionAnswering`` / ``LlamaForQuestionAnswering`` with the
      pretrained weights (the QA head is new). ``scratch`` is accepted for GPT-2 as the old spelling of
      ``hf`` (the finetuning branch loaded the pretrained model for it).
    """
    init_from = config.init_from
    model_config = config.model
    hf_id = config.hf_model_id or HF_MODEL_IDS[model_config.name]
    if config.finetune_task == FinetuneTaskEnum.text_generation:
        if is_llama(config) and init_from not in (InitFromEnum.hf, InitFromEnum.scratch):
            raise ValueError(f"init_from {init_from.value} is not supported for LLaMA finetuning (use hf or scratch)")
        return initialize_model(
            init_from, model_config, crop_to_config=False, out_dir=config.out_dir, hf_model_id=hf_id,
            load_resumed_state=False, map_location=device, device=device,
        )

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
    load_model_state(model, checkpoint['model'])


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
        if is_llama(config):
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer
            wrapping_policy = ModuleWrapPolicy({LlamaDecoderLayer})
        elif config.finetune_task == FinetuneTaskEnum.question_answering:
            from transformers.models.gpt2.modeling_gpt2 import GPT2Block
            wrapping_policy = ModuleWrapPolicy({GPT2Block})
        else:
            wrapping_policy = ModuleWrapPolicy({CausalSelfAttention, MLP})
        return fsdp_policy(config, wrapping_policy)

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

    # ---------------------------------------------------------------- checkpoints (hybrid LoRA: both optimizers)

    def optimizer_checkpoint(self, model, optimizer, *, sync):
        entries = super().optimizer_checkpoint(model, optimizer, sync=sync)
        if self.method == AdaptationEnum.hybrid_lora:
            # where the resumed run continues: a regular checkpoint is written at the top of an iteration (the phase
            # and the count as they are); a sync checkpoint right after a sync, before on_step starts the LoRA phase
            # that follows every sync
            phase, phase_iter = ("lora", 0) if sync else (optimizer.phase, self.hybrid_phase_iter)
            entries["hybrid_lora"] = {
                "phase": phase,
                "phase_iter": int(phase_iter),
                "lora_phase_iters": int(self.lora_phase_iters),
                "lora_optimizer": optimizer.lora_optimizer.state_dict(),
                "llm_optimizer": optimizer.llm_optimizer.state_dict(),
            }
        return entries

    def restore_optimizer(self, model, optimizer, checkpoint):
        if self.method != AdaptationEnum.hybrid_lora:
            return super().restore_optimizer(model, optimizer, checkpoint)
        hybrid = checkpoint.get("hybrid_lora")
        if hybrid is not None:
            optimizer.lora_optimizer.load_state_dict(hybrid["lora_optimizer"])
            optimizer.llm_optimizer.load_state_dict(hybrid["llm_optimizer"])
            phase, self.hybrid_phase_iter = hybrid["phase"], int(hybrid["phase_iter"])
            how = "both hybrid LoRA optimizers"
        else:
            # a checkpoint of an older version: the optimizer of the phase that was active, told apart by its groups
            phase = optimizer.which(checkpoint["optimizer"])
            if phase is None:
                raise RuntimeError("init_from: resume: the checkpoint's optimizer state fits neither hybrid LoRA "
                                   "optimizer (was it written with another adaptation or model?)")
            (optimizer.lora_optimizer if phase == "lora" else optimizer.llm_optimizer).load_state_dict(
                checkpoint["optimizer"])
            self.hybrid_phase_iter = 0 if phase == "lora" else self.lora_phase_iters
            how = (f"the {phase} optimizer only (a checkpoint of an older version holds the active one; the other "
                   f"starts fresh, the phase position is approximate)")
        self._enter_phase(phase)
        message = (f"Hybrid LoRA phase: {phase} (resumed, {self.hybrid_phase_iter} big steps since the last sync)")
        if self.master_process:
            print_color(message, "cyan")
        self.logger.info(message)
        return how

    def _enter_phase(self, phase):
        set_requires_grad(self._model, lora=(phase == "lora"), llm=(phase != "lora"))
        self.optimizer.use(phase)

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
            self._enter_phase("lora")
            if self.master_process:
                print_color(f"Hybrid LoRA phase: lora (adapters train, backbone frozen) at iter {next_iter}", "cyan")
                self.logger.info(f"Hybrid LoRA phase: lora at iter {next_iter}")
        elif self.hybrid_phase_iter == self.lora_phase_iters:
            self._enter_phase("llm")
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
        log_epoch_metrics(epoch, train_loss, results["val_loss"], results["test_accuracy"], self.param_info)

    # ---------------------------------------------------------------- sync

    def sync_payload(self, model, global_sync_model):
        if self.method == AdaptationEnum.ravan:
            print_color("Extracting RAVAN state for synchronization...", "cyan")
            if self.dist_training:
                cpu_state = full_state_dict(model)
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
            cpu_state = full_state_dict(model)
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

    def _check_update(self, update):
        """The PS sends the global values of the parameters the round's uploads named (issue #59): every
        parameter this client uploaded must be in it; nothing falls back to a whole global state."""
        missing = [n for n in self._sync_names if n not in update]
        if missing:
            raise RuntimeError(
                f"the update from the parameter server lacks {len(missing)} of the {len(self._sync_names)} "
                f"parameters this client synchronises (first: {missing[:3]}): the client and the parameter server "
                f"disagree on the trained parameters")

    def _apply_gradients_update(self, model, global_sync_model, update):
        """Copy the synchronized parameters (the ones this client uploaded; the update holds them and possibly
        others that other clients trained) into the local model and into global_sync_model; every other
        parameter stays local."""
        if self.master_process:
            self._check_update(update)
        if self.dist_training:
            synced = {n: update[n] for n in self._sync_names if n in update} if self.master_process else None
            # a copy: set_model_state_dict fills the dict with every key
            load_state_from_rank0(model, dict(synced) if self.master_process else None,
                                  master_process=self.master_process, strict=False)
            if self.master_process:
                global_params = dict(global_sync_model.named_parameters())
                for name, value in synced.items():
                    global_params[name].data.copy_(value.to(global_params[name].device))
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
                # a copy: set_model_state_dict fills the dict with every key
                load_state_from_rank0(model, dict(full), master_process=True, strict=False)
                load_ravan_state_dict(global_sync_model, update)
            else:
                load_state_from_rank0(model, None, master_process=False)
            print_color(f"✅ RAVAN state synchronized on {self.device}", "green")
            return
        global_ravan_state = {k: v.to(self.device) for k, v in update.items()}
        # Sync optimizer state with model before parameter update (as on the finetuning branch)
        print_color("🔧 Syncing optimizer state with model parameters", "yellow")
        sync_optimizer_with_model_parameters(self.optimizer, model, self.device)
        load_ravan_state_dict(model, global_ravan_state)
        print_color(f"✅ RAVAN state synchronized on {self.device}", "green")
