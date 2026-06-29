"""
attention_capture.py

Utilities for capturing attention maps during training of a nanoGPT-style
transformer and visualizing them post-hoc.

Usage:
    1. Modify your CausalSelfAttention forward() to accept a return_attn flag
       (see `patched_attention_forward` below for the pattern).
    2. Thread a `return_attn` flag through your GPT.forward() and block.forward().
    3. In your training script, call capture_attention() every N steps during
       your evaluation block.
    4. Use the visualize_*() functions in a separate notebook to inspect.

Storage layout:
    attn_dir/
        step_00500/
            L00_H00.npy
            L00_H01.npy
            ...
            L11_H11.npy
            prompt.txt
        step_01000/
            ...
"""

import os
import math
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path


# ============================================================================
# Patched attention forward — the pattern to apply to your CausalSelfAttention
# ============================================================================

def patched_attention_forward(self, x, return_attn=False):
    """
    Drop-in replacement for the forward() of a nanoGPT-style CausalSelfAttention.

    When return_attn=False, behaves identically to standard nanoGPT (uses fused
    scaled_dot_product_attention for speed).

    When return_attn=True, uses a manual implementation that exposes the
    attention weight matrix. Slower, but only called during evaluation.

    Assumes your attention block has:
        self.n_head: int
        self.n_embd: int
        self.c_attn: linear projection from n_embd to 3*n_embd
        self.c_proj: linear projection from n_embd back to n_embd
        self.attn_dropout, self.resid_dropout: nn.Dropout layers (or Identity)
        self.bias: causal mask buffer (lower-triangular)

    If your structure differs, adapt the QKV-extraction and masking lines.
    """
    B, T, C = x.size()
    head_dim = C // self.n_head

    # Compute Q, K, V
    q, k, v = self.c_attn(x).split(C, dim=2)
    q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)  # (B, nh, T, hd)
    k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
    v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

    if not return_attn:
        # Fast path: fused attention, no weights returned
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=self.attn_dropout.p if self.training else 0,
            is_causal=True
        )
        attn_weights = None
    else:
        # Slow path: manual attention, return weights
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        # Don't apply dropout during eval (attention capture is always eval-time)
        attn_weights = att  # (B, nh, T, T)
        y = att @ v

    y = y.transpose(1, 2).contiguous().view(B, T, C)
    y = self.resid_dropout(self.c_proj(y))

    if return_attn:
        return y, attn_weights
    return y


# ============================================================================
# Capture during training
# ============================================================================

def capture_attention(model, prompt_tokens, step, attn_dir, prompt_text=None):
    """
    Run a forward pass with attention capture enabled, save all attention
    weights to disk organized by layer and head.

    Args:
        model: your GPT model (must support return_attn=True through forward)
        prompt_tokens: torch.LongTensor of shape (1, T), the prompt to analyze
        step: int, current training step (used in output filenames)
        attn_dir: str or Path, directory to save into
        prompt_text: optional str, the human-readable prompt for reference

    Returns:
        Dict with metadata about what was captured.
    """
    attn_dir = Path(attn_dir)
    step_dir = attn_dir / f"step_{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    was_training = model.training
    device = next(model.parameters()).device
    prompt_tokens = prompt_tokens.to(device)

    # Forward pass with attention capture
    # This assumes your GPT.forward() returns (logits, loss, attn_list)
    # where attn_list is a list of per-layer attention tensors when return_attn=True
    with torch.no_grad():
        outputs = model(prompt_tokens, return_attn=True)
        # Adjust based on your model's return signature:
        if isinstance(outputs, tuple) and len(outputs) >= 3:
            attn_list = outputs[-1]
        else:
            raise RuntimeError(
                "Model didn't return attention list. Check that return_attn=True "
                "is being threaded through GPT.forward() and the block.forward()."
            )

    # Save each (layer, head) attention matrix
    saved_count = 0
    for layer_idx, layer_attn in enumerate(attn_list):
        # layer_attn shape: (B, nh, T, T)
        for head_idx in range(layer_attn.shape[1]):
            weights = layer_attn[0, head_idx].cpu().numpy().astype(np.float32)
            np.save(step_dir / f"L{layer_idx:02d}_H{head_idx:02d}.npy", weights)
            saved_count += 1

    # Save the prompt for reference
    if prompt_text is not None:
        with open(step_dir / "prompt.txt", "w", encoding="utf-8") as f:
            f.write(prompt_text)

    # Save token IDs too, in case you want to map positions back to tokens
    np.save(step_dir / "prompt_tokens.npy", prompt_tokens[0].cpu().numpy())

    if was_training:
        model.train()

    return {
        "step": step,
        "n_layers": len(attn_list),
        "n_heads": attn_list[0].shape[1] if attn_list else 0,
        "seq_len": attn_list[0].shape[-1] if attn_list else 0,
        "files_saved": saved_count,
    }


# ============================================================================
# Visualization (use in a Jupyter notebook or separate script)
# ============================================================================

def visualize_single_head(weights_path, tokens=None, ax=None, title=None):
    """
    Plot a single attention map.

    Args:
        weights_path: Path to a .npy file containing (T, T) attention weights.
        tokens: optional list of token strings to use as axis labels.
        ax: optional matplotlib axis to plot into.
        title: optional title for the subplot.
    """
    import matplotlib.pyplot as plt

    weights = np.load(weights_path)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))

    im = ax.imshow(weights, cmap='viridis', aspect='auto', vmin=0, vmax=weights.max())

    if tokens is not None:
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=6)
        ax.set_yticklabels(tokens, fontsize=6)
    else:
        ax.set_xlabel('Attended-to position')
        ax.set_ylabel('Querying position')

    if title:
        ax.set_title(title, fontsize=10)

    return im


def visualize_all_heads(step_dir, n_layers, n_heads, tokens=None, figsize_per_head=1.2):
    """
    Plot all attention heads for a checkpoint as a grid of subplots.

    Layers are rows, heads are columns. The result is a comprehensive view of
    what every attention head in the model is doing at this checkpoint.

    Args:
        step_dir: Path to the directory containing L{L}_H{H}.npy files.
        n_layers: number of layers in the model.
        n_heads: number of heads per layer.
        tokens: optional list of token strings (passed to visualize_single_head).
        figsize_per_head: size in inches of each subplot.

    Returns:
        The matplotlib figure.
    """
    import matplotlib.pyplot as plt

    step_dir = Path(step_dir)
    fig, axes = plt.subplots(
        n_layers, n_heads,
        figsize=(figsize_per_head * n_heads, figsize_per_head * n_layers),
        squeeze=False
    )

    for L in range(n_layers):
        for H in range(n_heads):
            weights_path = step_dir / f"L{L:02d}_H{H:02d}.npy"
            ax = axes[L, H]
            if weights_path.exists():
                visualize_single_head(weights_path, tokens=None, ax=ax,
                                      title=f"L{L} H{H}")
            ax.set_xticks([])
            ax.set_yticks([])

    step_label = step_dir.name
    fig.suptitle(f"Attention maps — {step_label}", fontsize=14)
    fig.tight_layout()
    return fig


def make_training_timelapse(attn_dir, layer, head, output_path, fps=4):
    """
    Make an animated GIF of how a specific (layer, head) attention map develops
    across training checkpoints.

    Requires `imageio` and `matplotlib`. Watching a single head specialize over
    training is one of the more visually striking ML phenomena.

    Args:
        attn_dir: directory containing step_XXXXXX subdirectories.
        layer: layer index.
        head: head index.
        output_path: where to save the GIF.
        fps: frames per second.
    """
    import matplotlib.pyplot as plt
    import imageio.v2 as imageio

    attn_dir = Path(attn_dir)
    step_dirs = sorted([d for d in attn_dir.iterdir() if d.is_dir() and d.name.startswith("step_")])

    frames = []
    for step_dir in step_dirs:
        weights_path = step_dir / f"L{layer:02d}_H{head:02d}.npy"
        if not weights_path.exists():
            continue
        weights = np.load(weights_path)
        step_num = int(step_dir.name.split("_")[1])

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(weights, cmap='viridis', vmin=0, vmax=weights.max())
        ax.set_title(f"Layer {layer}, Head {head} — Step {step_num}")
        ax.set_xticks([])
        ax.set_yticks([])

        # Render to numpy array
        fig.canvas.draw()
        frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(output_path, frames, fps=fps)
    print(f"Saved {len(frames)}-frame timelapse to {output_path}")


# ============================================================================
# Suggested integration into your training loop
# ============================================================================

INTEGRATION_NOTES = """
# In your training script, after defining the model and tokenizer:

# Choose a fixed prompt to analyze across training. Keep it short (32-64 tokens)
# and diverse enough to elicit varied attention patterns.
analysis_prompt = "The quick brown fox jumps over the lazy dog near the river."
analysis_tokens = torch.tensor(tokenizer.encode(analysis_prompt)).unsqueeze(0)

# In your training loop, periodically:
if step % 500 == 0 and step > 0:
    info = capture_attention(
        model=model,
        prompt_tokens=analysis_tokens,
        step=step,
        attn_dir="./attn_captures",
        prompt_text=analysis_prompt,
    )
    print(f"Captured {info['files_saved']} attention maps at step {step}")

# After training (or in a separate notebook), visualize:
# from attention_capture import visualize_all_heads, make_training_timelapse
# visualize_all_heads("./attn_captures/step_010000", n_layers=12, n_heads=12)
# make_training_timelapse("./attn_captures", layer=6, head=3, output_path="head_6_3.gif")
"""

if __name__ == "__main__":
    print(INTEGRATION_NOTES)
