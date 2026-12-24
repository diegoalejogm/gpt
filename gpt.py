import inspect
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import tiktoken
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import accelerator, nn
from torch.distributed import (
    destroy_process_group,
    get_default_backend_for_device,
    get_rank,
    get_world_size,
    init_process_group,
)
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass
class Config:
    vocab_size: int = 50_304  # 50_257  # Vocab.
    block_size: int = 1024  # Context size.
    n_head: int = 12  # Number of attention heads in multi-head attention.
    n_layer: int = 12  # Number of transformer layers.
    n_embd: int = 768  # Embedding size.


class CausalSelfAttention(nn.Module):
    bias: torch.Tensor

    def __init__(self, config: Config) -> None:
        super().__init__()

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.GPT2_SCALE_INIT = 1

        self.register_buffer(
            "bias",
            torch.tril(
                torch.ones(config.block_size, config.block_size).view(
                    1, config.block_size, config.block_size
                )
            ),
        )

    def forward(self, x):
        B, T, E = x.size()  # Batch, Tokens, Embeddings

        qkv = self.c_attn(x)  # [B, T, 3E]
        Q, K, V = qkv.split(self.n_embd, dim=-1)  # [B, T, E] each

        Q = Q.view(B, T, self.n_head, E // self.n_head)  # [B,T,nh,E']
        Q = Q.transpose(1, 2)  # [B,nh, T, E']
        K = K.view(B, T, self.n_head, E // self.n_head)  # [B,T,nh,E']
        K = K.transpose(1, 2)  # [B,nh, T, E']
        V = V.view(B, T, self.n_head, E // self.n_head)  # [B,T,nh,E']
        V = V.transpose(1, 2)  # [B,nh, T, E']

        # A = (Q @ K.transpose(-2, -1)) * (1 / math.sqrt(K.size(-1)))
        # A = A.masked_fill(self.bias[:, :T, :T] == 0, float("-inf"))
        # A = F.softmax(A, dim=-1)  # [B, nh, T, T]
        # y = A @ V  # [B, nh, T, E']

        y = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, E)  # [B, T, E]
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.GPT2_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),
                "wpe": nn.Embedding(config.block_size, config.n_embd),
                "h": nn.ModuleList(
                    [TransformerBlock(config) for _ in range(config.n_layer)],
                ),
                "ln_f": nn.LayerNorm(config.n_embd),
            }
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # Init weights std=0.02 and bias=0.
        # Divide std by sqrt(n_layers) to account for residual stream variance.
        # No need to update layer norm. Defaults are offset=0 and scale=1.
        if isinstance(module, nn.Linear):
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
            std = 0.02
            if hasattr(module, "GPT2_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, targets=None):
        B, T = x.size()
        assert T <= self.config.block_size

        pos = torch.arange(0, T, dtype=torch.long, device=x.device)

        x = self.transformer.wte(x) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_type):
        """Loads pretrained GPT-2 model weights from huggingface"""
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        from transformers import GPT2LMHeadModel

        print("loading weights from pretrained gpt: {}".format(model_type))

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M params
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),  # 774M params
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M params
        }[model_type]
        config_args["vocab_size"] = 50257  # always 50257 for GPT model checkpoints
        config_args["block_size"] = 1024  # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        config = Config(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [
            k for k in sd_keys if not k.endswith(".attn.bias")
        ]  # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.masked_bias")
        ]  # ignore these, just a buffer
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.bias")
        ]  # same, just the mask (buffer)
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), (
            f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        )
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, device):
        """Sets up optimizer which applies weight decay to non 1d tensors."""

        # All of the candidate parameters (that require grad).
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # Any parameters that is 2D will be weight decayed.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        # Create AdamW optimizer and use the fused version if it is available.
        use_fused = (
            "fused" in inspect.signature(torch.optim.AdamW).parameters
            and "cuda" in device
        )
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )

        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} params"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} params"
        )
        print(f"using fused AdamW: {use_fused}")

        return optimizer


class DataLoaderBase:
    B: int
    T: int
    process_rank: int
    num_processes: int

    def __init__(self, B: int, T: int, process_rank: int, num_processes: int):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes

    def start_pos(self):
        return self.B * self.T * self.process_rank

    def step_size(self):
        return self.B * self.T * self.num_processes


class ShardedDataLoader(DataLoaderBase):
    def _load_tokens(self, filename: str):
        return torch.tensor(np.load(filename), dtype=torch.long)

    def __init__(
        self, B: int, T: int, process_rank: int, num_processes: int, split: str
    ) -> None:
        super().__init__(B, T, process_rank, num_processes)
        self.split = split

        data_root = "edu_fineweb10B"
        self.shards = sorted(
            os.path.join(data_root, s) for s in os.listdir(data_root) if split in s
        )
        assert len(self.shards) > 0, f"No shards found for split {self.split}"
        if process_rank == 0:
            print(f"found {len(self.shards)} shards for split  {self.split}")

        self.current_shard = None
        self.reset()

    def next_batch(self):
        B, T = self.B, self.T
        buffer = self.tokens[self.current_pos : self.current_pos + (B * T) + 1]
        x = buffer[:-1].view(B, T)
        y = buffer[1:].view(B, T)
        self.current_pos += self.step_size()

        # Reset current_pos when it overflows.
        if self.current_pos + (self.step_size() + 1) >= len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = self._load_tokens(self.shards[self.current_shard])
            self.current_pos = self.start_pos()

        return x, y

    def reset(self):
        self.current_pos = self.start_pos()
        if self.current_shard != 0:
            self.current_shard = 0
            self.tokens = self._load_tokens(self.shards[self.current_shard])


class DataLoader(DataLoaderBase):
    def __init__(self, B: int, T: int, process_rank: int, num_processes: int) -> None:
        super().__init__(B, T, process_rank, num_processes)

        with open("tinyshakespeare.txt", "r") as f:
            text = f.read()
        enc = tiktoken.get_encoding("gpt2")
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)

        if process_rank == 0:
            print(f"Loaded {len(tokens)} tokens")
            print(f"1 epoch = {len(tokens) // self.step_size()} batches")

        self.reset()

    def next_batch(self):
        B, T = self.B, self.T
        buffer = self.tokens[self.current_pos : self.current_pos + (B * T) + 1]
        x = buffer[:-1].view(B, T)
        y = buffer[1:].view(B, T)
        self.current_pos += self.step_size()

        # Reset current_pos when it overflows.
        if self.current_pos + (self.step_size() + 1) >= len(self.tokens):
            self.current_pos = self.start_pos()

        return x, y

    def reset(self):
        self.current_pos = self.start_pos()


# ---
# Environment Setup
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(s: int):
    torch.manual_seed(s)
    torch.cuda.manual_seed(s)
    torch.mps.manual_seed(s)


device = get_device()
print(f"Using device: {device}")


# ################
# # INFERENCE
# ################
def run_inference(model=None) -> list[str]:
    # Use a separate generator so sampling doesn't disturb the training RNG state.
    generator = torch.Generator(device=device).manual_seed(42)

    tokenizer = tiktoken.get_encoding("gpt2")
    tokens = tokenizer.encode("Hello, I'm a language model,")

    ### Generate Text Loop
    max_output_length = 30
    num_return_sequences = 5
    tokens = torch.tensor(tokens, dtype=torch.long)  # [4]
    tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)  # [5,4]
    x = tokens.to(device)

    # Load model
    if model is None:
        # model = GPT.from_pretrained("gpt2")
        model = GPT(Config(vocab_size=50_304)).to(device)
    model.eval()

    # Run inference.
    with torch.no_grad():
        while x.size(1) < max_output_length:
            logits, _ = model(x)
            logits = logits[:, -1, :]
            logits[:, 50257:] = float("-inf")  # FIX: never sample padding ids
            probs = F.softmax(logits, dim=-1)
            x_next = torch.multinomial(probs, num_samples=1, generator=generator)
            x = torch.cat([x, x_next], dim=1)

    samples = [tokenizer.decode(row) for row in x.tolist()]
    for sample in samples:
        print(sample)
    return samples


################
# Checkpoint
################
def checkpoint(model, samples, ckpt_dir, run_id):
    saved_at = datetime.now().isoformat(timespec="seconds")

    # Log samples before the checkpoint so they survive a failed save.
    with open(os.path.join(ckpt_dir, "samples.jsonl"), "a", encoding="utf-8") as f:
        record = {"step": step, "saved_at": saved_at, "samples": samples}
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    ckpt = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': model.config,
        'step': step,
        'run_id': run_id,
        'saved_at': saved_at,
        'samples': samples,
        'loader': {'shard': dataloader.current_shard,
                'pos': dataloader.current_pos - dataloader.start_pos()},
        'rng': {'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all()},
    }
    path = os.path.join(ckpt_dir, f"model_{step:05d}.pt")
    torch.save({'model': ckpt['model'], 'config': ckpt['config'], 'step': step}, path)
    latest = os.path.join(ckpt_dir, "latest.pt")
    torch.save(ckpt, latest + ".tmp")
    os.replace(latest + ".tmp", latest)

# run_inference()

################
# DDP
################

is_ddp = "RANK" in os.environ
if is_ddp:
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    accelerator.set_device_index(ddp_local_rank)
    backend = get_default_backend_for_device(accelerator.current_accelerator() or "")
    init_process_group(backend)
    ddp_rank = get_rank()
    ddp_world_size = get_world_size()
    master_process = ddp_rank == 0
else:
    ddp_local_rank = 0
    ddp_rank = 0
    ddp_world_size = 1
    master_process = True

# import sys; sys.exit();


################
# TRAINING
################


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


# Load dataloader.
total_batch_size = 524_288  # Approx 0.5M tokens.
B = 64  # micro batch size.
T = 1024  # sequence length.
assert total_batch_size % (B * T * ddp_world_size) == 0
grad_accum_steps = total_batch_size // (B * T * ddp_world_size)

if master_process:
    print(f"Total batch size: {total_batch_size}")
    print(f"Gradient accum. steps: {grad_accum_steps}")

dataloader = ShardedDataLoader(B, T, ddp_rank, ddp_world_size, "train")
val_dataloader = ShardedDataLoader(B, T, ddp_rank, ddp_world_size, "val")
torch.set_float32_matmul_precision("high")

# Load model.
orig_model = GPT(Config(vocab_size=50_304)).to(device)
model = torch.compile(orig_model)
if is_ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)#, betas=[0.9, 0.95], eps=1e-8)
learning_rate = 6e-4
optimizer = orig_model.configure_optimizers(
    weight_decay=0.1, learning_rate=learning_rate, device=device
)


num_steps = 19073  # 10
warmup_steps = 715  # None

val_every = 250
ckpt_every = 250

sum_tokens_per_sec = 0
sum_dt = 0


def get_lr(it, max_steps, max_lr, warmup_steps):
    """Cosine with warmup."""

    min_lr = max_lr * 0.1
    warmup_steps = warmup_steps if warmup_steps else max_steps * 0.1

    # Warmup.
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # Min LR.
    if it > max_steps:
        return min_lr
    # Cosine.
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 + 0.5 * (math.cos(math.pi * decay_ratio))  # [0,1]
    return coeff * (max_lr - min_lr) + min_lr


ckpt_root = "./.ckpt"
run_id = datetime.now().strftime("%Y%m%d_%H%M")

ckpt_dir = os.path.join(ckpt_root, run_id)
log_path = os.path.join(ckpt_dir, "log.txt")

if master_process:
    os.makedirs(ckpt_dir, exist_ok=True)

for step in range(num_steps):
    # Inference Loop.
    if master_process and step > 0 and step % ckpt_every == 0:
        samples = run_inference(orig_model)
        checkpoint(orig_model, samples, ckpt_dir, run_id)

    # Validation Loop.
    if step % val_every == 0 or step == num_steps - 1:
        model.eval()
        val_dataloader.reset()
        with torch.no_grad():
            val_loss_steps = 20
            val_loss_accum = 0.0
            for _ in range(val_loss_steps):
                x, y = val_dataloader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    logits, loss = model(x, y)
                loss /= val_loss_steps
                val_loss_accum += loss.detach()
            if is_ddp:
                # All-reduce the loss to get the accum. loss across all GPUs.
                dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
            if master_process:
                msg = f"Step {step}, val {val_loss_accum.item():.4f}"
                print(msg)
                with open(log_path, "a") as f:
                    f.write(msg + "\n")

    # Training Loop.
    t0 = time.time()
    optimizer.zero_grad()
    loss_accum = 0
    model.train()
    for micro_step in range(grad_accum_steps):
        x, y = dataloader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits, loss = model(x, y)
        loss /= grad_accum_steps
        loss_accum += loss.detach()
        if is_ddp:
            # Only sync GPUs on last micro-step.
            model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
        loss.backward()
    if is_ddp:
        # All-reduce the loss to get the accum. loss across all GPUs.
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
    if not math.isfinite(loss_accum.item()):
        raise SystemExit(f"non-finite loss at step {step}")
    norm = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), 1.0)
    lr = get_lr(step, num_steps, learning_rate, warmup_steps)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()

    # Logging.
    synchronize(device)
    t1 = time.time()
    dt = (t1 - t0) * 1000
    tokens_per_sec = (
        grad_accum_steps * dataloader.B * dataloader.T * ddp_world_size / (t1 - t0)
    )
    if master_process:
        msg = f"Step {step}, loss {loss_accum.item():.6f}, lr: {lr:.4e} norm: {norm:.4f} dt: {dt:.2f} ms, tok.sec: {tokens_per_sec:.2f}"
        print(msg)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    if step == 0:
        continue
    sum_dt += dt
    sum_tokens_per_sec += tokens_per_sec

# Save the final weights, after the last training step.
if master_process:
    step = num_steps  # checkpoint() reads this global
    checkpoint(orig_model, run_inference(orig_model), ckpt_dir, run_id)

if master_process:
    print(
        f"avg_dt: {sum_dt / (num_steps - 1):.2f} ms, tok.sec: {sum_tokens_per_sec / (num_steps - 1):.2f}"
    )

if is_ddp:
    destroy_process_group()
