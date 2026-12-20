## GPT2

Implementation of GPT 2 from scratch using PyTorch by hand (no agents/no autocomplete).

- Implementation in [gpt.py](gpt.py)
- Benchmarks / Notes in [notes.md](notes.md)
- Distributed GPU benchmarks [ddp.md](ddp.md)

Compatible with Mac MPS and NVIDIA GPUs.

## How to Run

```torchrun --standalone --nproc_per_node=<num_gpus> gpt.py```

This run training on the tinyshakespeare dataset (for now) for a few steps.
Feel free to play with the dataloader params.

### Status

- [x] Transformer
- [x] Data Loader
- [x] Training Loop
- [x] Training Optimizations
- [x] Training hparams
- [x] Distributed Training (DDP)
- [x] Loading Fineweb 10B
- [ ] Eval metrics
- [ ] Full run

**Compatible with Mac MPS and NVIDIA GPUs.**

Inspiration: [Let's reproduce GPT-2](https://www.youtube.com/watch?v=l8pRSuU81PU) from @karpathy