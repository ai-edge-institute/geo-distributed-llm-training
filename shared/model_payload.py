"""The initial-model payload of the client <-> parameter-server protocol (version 2), without pickled objects.

The bootstrap client sends ``initial_model_payload(model, version, model_args)`` with ``torch.save``; the parameter
server and the downloading clients read it with ``load_payload`` (``torch.load(..., weights_only=True)``: tensors,
dicts, lists, strings and numbers only, never a pickled module) and check it with ``check_initial_payload``:

* ``state``: the model's ``state_dict()`` (``torch.save`` stores a storage shared by several keys once);
* ``param_names``: the names of ``model.parameters()`` in order, the order of the pretraining pseudo-gradients;
* ``tied``: ``{alias: canonical}`` for parameters registered under several names (GPT-2's ``lm_head.weight`` is
  ``transformer.wte.weight``); ``retie`` makes every alias share its canonical tensor again;
* ``version``: the model version (0 for a new run; the last global version when a client re-bootstraps a restarted
  parameter server with ``--ps_reconnect``);
* ``model_args``: the YAML ``model`` section of the bootstrap client (informational: every client builds its model
  from its own configuration and loads ``state`` into it).
"""
import io

import torch

INITIAL_PAYLOAD_KEYS = ("version", "model_args", "state", "param_names", "tied")


def load_payload(buffer):
    """``torch.load`` of a network payload (a file-like object or bytes) on the CPU, ``weights_only=True``."""
    if isinstance(buffer, (bytes, bytearray)):
        buffer = io.BytesIO(buffer)
    return torch.load(buffer, map_location="cpu", weights_only=True)


def tied_parameters(model):
    """``{alias: canonical}`` of the parameters registered under more than one name (the first name in
    ``named_parameters()`` order is the canonical one)."""
    first, tied = {}, {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in first:
            tied[name] = first[id(param)]
        else:
            first[id(param)] = name
    return tied


def initial_model_payload(model, version, model_args=None):
    """The payload of ``ReceiveInitialModel`` for ``model`` (a module on any device; the state is taken as it is)."""
    return {
        "version": int(version),
        "model_args": model_args,
        "state": model.state_dict(),
        "param_names": [name for name, _ in model.named_parameters()],
        "tied": tied_parameters(model),
    }


def check_initial_payload(payload):
    """``payload`` if it is a well-formed initial-model payload, else ``ValueError`` naming what is wrong."""
    if not isinstance(payload, dict):
        raise ValueError(f"initial model payload: a dict expected, got {type(payload).__name__} "
                         f"(a client of protocol version 1 sends a pickled module)")
    missing = [k for k in INITIAL_PAYLOAD_KEYS if k not in payload]
    if missing:
        raise ValueError(f"initial model payload: missing {missing}")
    state, names, tied = payload["state"], payload["param_names"], payload["tied"]
    if not isinstance(state, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError("initial model payload: 'state' must map names to tensors")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("initial model payload: 'param_names' must be a list of names")
    unknown = [n for n in names if n not in state]
    if unknown:
        raise ValueError(f"initial model payload: parameters without a tensor in 'state': {unknown[:5]}")
    if not isinstance(tied, dict) or any(a not in state or c not in state for a, c in tied.items()):
        raise ValueError("initial model payload: 'tied' must map state names to state names")
    if not isinstance(payload["version"], int) or payload["version"] < 0:
        raise ValueError(f"initial model payload: bad version {payload['version']!r}")
    return payload


def retie(state, tied):
    """Make every alias of ``tied`` a view of its canonical tensor (same storage), in place; returns ``state``."""
    for alias, canonical in tied.items():
        state[alias] = state[canonical].detach()
    return state
