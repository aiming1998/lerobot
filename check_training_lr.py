#!/usr/bin/env python
"""Quick script to check learning rate configuration and suggest adjustments."""

import argparse
from pathlib import Path

from lerobot.policies.sarm.configuration_sarm import SARMUDRMConfig


def check_lr_config(steps: int = 100):
    """Check learning rate configuration for given training steps."""
    config = SARMUDRMConfig()
    
    opt_config = config.get_optimizer_preset()
    sched_config = config.get_scheduler_preset()
    
    print("=" * 60)
    print("Current SARM-UDRM Learning Rate Configuration")
    print("=" * 60)
    print(f"\nOptimizer:")
    print(f"  Initial LR: {opt_config.lr:.2e}")
    print(f"  Weight Decay: {opt_config.weight_decay:.2e}")
    
    print(f"\nScheduler (CosineDecayWithWarmup):")
    print(f"  Peak LR: {sched_config.peak_lr:.2e}")
    print(f"  Decay LR: {sched_config.decay_lr:.2e}")
    print(f"  Warmup Steps: {sched_config.num_warmup_steps}")
    print(f"  Decay Steps: {sched_config.num_decay_steps}")
    
    # Calculate LR at different steps
    print(f"\nLearning Rate Schedule (for {steps} steps):")
    
    if steps <= sched_config.num_warmup_steps:
        # Linear warmup
        lr = sched_config.peak_lr * (steps / sched_config.num_warmup_steps)
        print(f"  Step {steps}: {lr:.2e} (WARMUP phase)")
        print(f"  → Still in warmup! LR is gradually increasing.")
    else:
        # Cosine decay
        import math
        progress = (steps - sched_config.num_warmup_steps) / sched_config.num_decay_steps
        progress = min(progress, 1.0)
        lr = sched_config.decay_lr + (sched_config.peak_lr - sched_config.decay_lr) * 0.5 * (1 + math.cos(math.pi * progress))
        print(f"  Step {steps}: {lr:.2e} (DECAY phase)")
    
    print(f"\n  Step 0: {0:.2e} (start)")
    print(f"  Step {sched_config.num_warmup_steps}: {sched_config.peak_lr:.2e} (end of warmup)")
    print(f"  Step {sched_config.num_warmup_steps + sched_config.num_decay_steps}: {sched_config.decay_lr:.2e} (end of decay)")
    
    # Recommendations
    print("\n" + "=" * 60)
    print("Recommendations:")
    print("=" * 60)
    
    if steps < sched_config.num_warmup_steps:
        print(f"⚠️  You're only at step {steps}, still in WARMUP phase!")
        print(f"   LR is gradually increasing from 0 to {sched_config.peak_lr:.2e}")
        print(f"   Wait until step {sched_config.num_warmup_steps} to see full LR effect.")
    
    if opt_config.lr < 1e-4:
        print(f"⚠️  Learning rate ({opt_config.lr:.2e}) might be too small.")
        print(f"   Consider increasing to 1e-4 or 5e-4 for faster convergence.")
    
    if steps < 1000:
        print(f"⚠️  Only {steps} steps might not be enough to see convergence.")
        print(f"   Consider training for at least 1000-5000 steps.")
    
    print("\nTo adjust learning rate, modify SARMUDRMConfig.get_optimizer_preset()")
    print("or pass --optimizer.lr=1e-4 in training command.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100, help="Current training step")
    args = parser.parse_args()
    
    check_lr_config(args.steps)
