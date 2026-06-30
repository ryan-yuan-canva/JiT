# AGENTS.md

## Cursor Cloud specific instructions

### What this repo is
JiT is a PyTorch/GPU research codebase for pixel-space diffusion (training + FID/IS
evaluation on ImageNet). Entry points: `main_jit.py` (train/evaluate, launched via
`torchrun`), `prepare_ref.py` (build FID reference images). See `README.md` for the
exact training/eval commands. There are **no unit tests and no lint config** in this repo.

### Environment (already set up by the startup update script)
- Python dependencies live in a virtualenv at `$HOME/jit-venv` (Python 3.12). Run code
  with `$HOME/jit-venv/bin/python` (or `source $HOME/jit-venv/bin/activate`). Always run
  from the repo root so local modules (`util/`, `model_jit.py`, ...) import.
- `torch`/`torchvision` are installed from **PyPI** (the `cu124` wheels) because
  `download.pytorch.org` and the Anaconda repos are network-blocked here, so the
  conda flow in `README.md` does **not** work in this VM. `numpy` is pinned to `1.26.4`;
  `scipy`/`tensorboard` use current releases because the versions pinned in
  `environment.yaml` have no Python 3.12 wheels.

### Key constraint: no GPU
- This VM has **no NVIDIA GPU** (`torch.cuda.is_available()` is `False`).
- The model hardcodes `.cuda()` during *construction* (`util/model_util.py`
  `VisionRotaryEmbeddingFast.__init__`) and in attention (`model_jit.py`
  `scaled_dot_product_attention`). So even building a model raises
  "Found no NVIDIA driver" on CPU — you cannot construct/run the network on CPU
  without a GPU or a temporary `torch.Tensor.cuda` no-op shim.
- Full training/evaluation additionally needs the ImageNet dataset and (for eval) the
  pretrained checkpoints linked in `README.md`. None of this is runnable end-to-end here;
  it requires a multi-GPU host.
- To smoke-test core model logic on this CPU VM, monkeypatch `torch.Tensor.cuda` to a
  no-op and set `TORCHDYNAMO_DISABLE=1` (so the `@torch.compile` decorators become
  pass-throughs). With that, model build + a training loss/backward + the diffusion
  `generate()` sampling loop run on CPU.
