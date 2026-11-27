# Third-party code

Parts of this repository came from other projects and keep their licences and headers; the Business Source
License of the repository (`LICENSE`) does not apply to them:

- `client/model/gpt2.py` (the GPT-2 model: `LayerNorm`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`) and the data
  preparation scripts it came with, `client/data/shakespeare_char/prepare.py` and
  `client/data/openwebtext_gpt/prepare.py` (the LLaMA variant `client/data/openwebtext_llama/prepare.py` derives
  from the latter), come from [nanoGPT](https://github.com/karpathy/nanoGPT), Copyright (c) 2022 Andrej Karpathy,
  MIT License: [`nanoGPT/LICENSE`](nanoGPT/LICENSE).
- `client.Dockerfile` (header, lines 1-15) started from a container definition for the Colosseum testbed,
  Copyright (c) 2023 Northeastern University, Apache License 2.0: [`colosseum/LICENSE`](colosseum/LICENSE).
- `bfloat_support()` in `client/utils/fsdp_utils.py` comes from `distributed/FSDP/utils/environment.py` of
  [pytorch/examples](https://github.com/pytorch/examples) (commit a38cbfc), Copyright (c) 2022 Meta Platforms, Inc.
  and affiliates. Its header refers to "the LICENSE file in the root directory of this source tree": the root
  LICENSE of pytorch/examples, a BSD 3-Clause licence, copied to [`pytorch-examples/LICENSE`](pytorch-examples/LICENSE).
