## GPT2

Implementation of GPT 2 from scratch using PyTorch by hand (no agents/autocomplete).

- Implementation in [gpt.py](gpt.py)
- Benchmarks / Notes in [notes.md](notes.md)
- Distributed GPU benchmarks [ddp.md](ddp.md)

Compatible with Mac MPS and NVIDIA GPUs.

### Status

- [x] Transformer
- [x] Data Loader
- [x] Training Loop
- [x] Training Optimizations
- [x] Training hparams
- [x] Distributed Training (DDP)
- [ ] Eval metrics
- [ ] Full run

**Compatible with Mac MPS and NVIDIA GPUs.**

Inspiration: [Let's reproduce GPT-2](https://www.youtube.com/watch?v=l8pRSuU81PU) from @karpathy