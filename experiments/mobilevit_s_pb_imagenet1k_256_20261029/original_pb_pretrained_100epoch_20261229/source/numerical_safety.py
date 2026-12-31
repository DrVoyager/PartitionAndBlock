"""Fail before an invalid update or checkpoint can replace recoverable state."""
import math

import torch


def require_finite(value, name):
    if torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
            raise FloatingPointError(f"Non-finite tensor: {name}")
    elif isinstance(value, dict):
        for key, item in value.items():
            require_finite(item, f"{name}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            require_finite(item, f"{name}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError(f"Non-finite scalar: {name}")


def check_checkpoint(checkpoint):
    if checkpoint.get('checkpoint_kind') == 'calibrated_inference':
        raise ValueError('Inference-only checkpoint cannot resume training')
    if checkpoint.get('checkpoint_kind') not in (None, 'training_resume'):
        raise ValueError('Unknown training checkpoint kind')
    # RNG metadata can contain non-PyTorch objects; these are the numerical states
    # that must be valid before restoring any model or optimizer.
    for key in ("model_state_dict", "ema_state_dict", "optimizer_state_dict"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint is missing {key}")
        require_finite(checkpoint[key], key)
    for key in ("model_state_dict", "ema_state_dict"):
        for name, tensor in checkpoint[key].items():
            if name.endswith("running_var") and (tensor < 0).any().item():
                raise FloatingPointError(f"Negative BatchNorm variance: {key}.{name}")


def check_numerical_policy(saved_config, amp, max_grad_norm):
    # Legacy clean checkpoints can seed recovery. New recovery checkpoints must
    # retain the policy under which their optimizer state was produced.
    version = saved_config.get("numerics_version")
    if version is None:
        return
    if version != 1:
        raise ValueError(f"Unsupported checkpoint numerics_version: {version}")
    for key, expected in (("amp", amp), ("max_grad_norm", max_grad_norm)):
        if saved_config.get(key) != expected:
            raise ValueError(f"Incompatible checkpoint numerical policy {key}: "
                             f"saved={saved_config.get(key)!r}, expected={expected!r}")


def safe_optimizer_step(model, optimizer, max_grad_norm):
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    # Parameters/Adam moments remain untouched if backward produced NaN or Inf.
    try:
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_grad_norm, error_if_nonfinite=True)
    except RuntimeError as error:
        bad = [name for name, parameter in model.named_parameters()
               if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item()]
        raise FloatingPointError(f"Non-finite gradient norm; bad parameters: {bad[:8]}") from error
    optimizer.step()
    require_finite(model.state_dict(), "model after optimizer step")
    require_finite(optimizer.state_dict()["state"], "optimizer after step")
    return float(norm)
