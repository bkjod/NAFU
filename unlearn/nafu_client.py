import argparse
import copy
import json
import math
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn


def _finite_float(value, name):
    result = float(value.item()) if isinstance(value, torch.Tensor) else float(value)
    if not math.isfinite(result):
        raise ValueError("{} must be finite.".format(name))
    return result


def _validate_probability(value, name):
    result = _finite_float(value, name)
    if result < 0.0 or result > 1.0:
        raise ValueError("{} must be in [0, 1].".format(name))
    return result


def _editable_layers(model):
    if any(isinstance(module, nn.LSTM) for module in model.modules()):
        raise NotImplementedError(
            "NAFU currently supports only Conv2d and Linear editable operators; LSTM is not supported."
        )
    layers = OrderedDict(
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    )
    if not layers:
        raise RuntimeError("The model has no editable Conv2d or Linear layers.")
    return layers


def _batch_inputs(batch):
    if isinstance(batch, (list, tuple)):
        if not batch:
            raise ValueError("A data-loader batch is empty.")
        inputs = batch[0]
    else:
        inputs = batch
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("Data-loader inputs must be tensors.")
    if inputs.ndim == 0:
        raise ValueError("Data-loader inputs must include a batch dimension.")
    return inputs


def _batch_inputs_targets(batch):
    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
        raise ValueError("The loader must yield input-target pairs.")
    inputs, targets = batch[0], batch[1]
    if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError("Data-loader inputs and targets must be tensors.")
    if inputs.ndim == 0 or targets.ndim == 0:
        raise ValueError("Inputs and targets must include a batch dimension.")
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("Input and target batch sizes do not match.")
    return inputs, targets


def find_final_classifier(model):
    _editable_layers(model)
    classifiers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    ]
    if not classifiers:
        raise RuntimeError("Unable to identify a final nn.Linear classifier.")
    final_name, final_classifier = classifiers[-1]
    if not final_name:
        raise RuntimeError("Unable to uniquely identify the final classifier.")
    return final_classifier


def _collect_penultimate_embeddings(model, loader, device, allow_empty):
    if loader is None:
        if allow_empty:
            return None
        raise ValueError("The data loader is unavailable.")
    classifier = find_final_classifier(model)
    captured = []

    def capture_input(module, inputs):
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            raise RuntimeError("The final classifier did not receive a tensor input.")
        embedding = inputs[0]
        if embedding.ndim < 2:
            raise RuntimeError("Penultimate embeddings must include batch and feature dimensions.")
        captured.append(embedding.detach().reshape(embedding.shape[0], -1).cpu())

    handle = classifier.register_forward_pre_hook(capture_input)
    model.to(device)
    model.eval()
    batch_count = 0
    try:
        with torch.no_grad():
            for batch in loader:
                inputs = _batch_inputs(batch).to(device)
                captured_before = len(captured)
                model(inputs)
                if len(captured) != captured_before + 1:
                    raise RuntimeError(
                        "The final classifier must execute exactly once per model forward."
                    )
                batch_count += 1
    finally:
        handle.remove()
    if batch_count == 0:
        if allow_empty:
            return None
        raise ValueError("The data loader is empty.")
    embeddings = torch.cat(captured, dim=0)
    if embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("No penultimate embeddings were collected.")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Penultimate embeddings contain NaN or Inf.")
    return embeddings


def collect_penultimate_embeddings(model, loader, device):
    return _collect_penultimate_embeddings(model, loader, device, False)


def compute_dataset_complexity(
    model,
    forget_loader,
    retain_loader,
    device,
    numerical_eps=1e-12,
):
    numerical_eps = _finite_float(numerical_eps, "numerical_eps")
    if numerical_eps <= 0.0:
        raise ValueError("numerical_eps must be positive.")
    forget_embeddings = _collect_penultimate_embeddings(
        model, forget_loader, device, False
    )
    retain_embeddings = _collect_penultimate_embeddings(
        model, retain_loader, device, True
    )
    if retain_embeddings is None:
        return 1.0
    if forget_embeddings.shape[1] != retain_embeddings.shape[1]:
        raise RuntimeError("Forget and retain embedding dimensions do not match.")
    forget_mean = forget_embeddings.mean(dim=0)
    retain_mean = retain_embeddings.mean(dim=0)
    forget_to_forget = torch.linalg.vector_norm(
        forget_embeddings - forget_mean, dim=1
    )
    forget_to_retain = torch.linalg.vector_norm(
        forget_embeddings - retain_mean, dim=1
    )
    retain_to_retain = torch.linalg.vector_norm(
        retain_embeddings - retain_mean, dim=1
    )
    retain_to_forget = torch.linalg.vector_norm(
        retain_embeddings - forget_mean, dim=1
    )
    forget_denominator = torch.maximum(forget_to_retain, forget_to_forget)
    retain_denominator = torch.maximum(retain_to_forget, retain_to_retain)
    if (
        torch.any(forget_denominator <= numerical_eps)
        or torch.any(retain_denominator <= numerical_eps)
    ):
        return 1.0
    forget_interference = (
        forget_to_retain - forget_to_forget
    ) / forget_denominator
    retain_interference = (
        retain_to_forget - retain_to_retain
    ) / retain_denominator
    total_samples = forget_embeddings.shape[0] + retain_embeddings.shape[0]
    average_interference = (
        forget_interference.sum() + retain_interference.sum()
    ) / total_samples
    complexity = (1.0 - average_interference) / 2.0
    result = _finite_float(complexity, "DC")
    return min(max(result, 0.0), 1.0)


def _validate_matching_states(global_model, requester_upload):
    global_state = global_model.state_dict()
    requester_state = requester_upload.state_dict()
    global_keys = set(global_state)
    requester_keys = set(requester_state)
    if global_keys != requester_keys:
        missing = sorted(global_keys - requester_keys)
        unexpected = sorted(requester_keys - global_keys)
        raise RuntimeError(
            "Model state_dict keys do not match; missing={}, unexpected={}.".format(
                missing, unexpected
            )
        )
    for name, global_tensor in global_state.items():
        requester_tensor = requester_state[name]
        if global_tensor.shape != requester_tensor.shape:
            raise RuntimeError(
                "State tensor shape mismatch for '{}': {} versus {}.".format(
                    name, tuple(global_tensor.shape), tuple(requester_tensor.shape)
                )
            )
        if torch.is_floating_point(global_tensor) != torch.is_floating_point(
            requester_tensor
        ):
            raise RuntimeError(
                "State tensor floating-point category mismatch for '{}'.".format(name)
            )
    return global_state, requester_state


def build_weighted_removal_probe(
    global_model,
    requester_upload,
    aggregation_weight,
):
    aggregation_weight = _finite_float(
        aggregation_weight, "aggregation_weight"
    )
    if not 0.0 < aggregation_weight < 1.0:
        raise ValueError("aggregation_weight must satisfy 0 < p_i < 1.")
    global_state, requester_state = _validate_matching_states(
        global_model, requester_upload
    )
    gamma = aggregation_weight / (1.0 - aggregation_weight)
    probe_state = OrderedDict()
    for name, global_tensor in global_state.items():
        requester_tensor = requester_state[name].to(
            device=global_tensor.device, dtype=global_tensor.dtype
        )
        if torch.is_floating_point(global_tensor):
            probe_state[name] = global_tensor - gamma * (
                requester_tensor - global_tensor
            )
        else:
            probe_state[name] = global_tensor.clone()
    probe = copy.deepcopy(global_model)
    probe.load_state_dict(probe_state, strict=True)
    probe.eval()
    return probe


def _average_cross_entropy(model, loader, device):
    if loader is None:
        raise ValueError("The forget loader is unavailable.")
    model.to(device)
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in loader:
            inputs, targets = _batch_inputs_targets(batch)
            inputs = inputs.to(device)
            targets = targets.to(device)
            output = model(inputs)
            if not isinstance(output, torch.Tensor):
                raise TypeError("The model output must be a tensor.")
            batch_size = inputs.shape[0]
            total_loss += F.cross_entropy(
                output, targets, reduction="sum"
            ).item()
            total_samples += batch_size
    if total_samples == 0:
        raise ValueError("The forget loader is empty.")
    average = total_loss / total_samples
    return _finite_float(average, "average cross entropy")


def compute_attribution_sensitivity(
    global_model,
    removal_probe,
    forget_loader,
    device,
    numerical_eps=1e-12,
):
    if removal_probe is None:
        return 0.0
    numerical_eps = _finite_float(numerical_eps, "numerical_eps")
    if numerical_eps <= 0.0:
        raise ValueError("numerical_eps must be positive.")
    global_loss = _average_cross_entropy(global_model, forget_loader, device)
    probe_loss = _average_cross_entropy(removal_probe, forget_loader, device)
    score = abs(probe_loss - global_loss) / max(probe_loss, numerical_eps)
    result = _finite_float(score, "AS")
    return min(max(result, 0.0), 1.0)


def compute_difficulty(as_score, dc_score, lambda_value):
    as_score = _validate_probability(as_score, "AS")
    dc_score = _validate_probability(dc_score, "DC")
    lambda_value = _validate_probability(lambda_value, "lambda")
    difficulty = (
        lambda_value * (1.0 - as_score)
        + (1.0 - lambda_value) * dc_score
    )
    result = _finite_float(difficulty, "diff")
    return min(max(result, 0.0), 1.0)


def extract_output_unit_frequency_masks(model, loader, rho, device):
    rho = _validate_probability(rho, "rho")
    layers = _editable_layers(model)
    accumulators = OrderedDict()
    observed_samples = OrderedDict((name, 0) for name in layers)
    top_k_by_layer = OrderedDict()
    for name, layer in layers.items():
        output_units = (
            layer.out_channels if isinstance(layer, nn.Conv2d) else layer.out_features
        )
        top_k_by_layer[name] = min(
            output_units, max(0, math.ceil(rho * output_units))
        )
        accumulators[name] = torch.zeros(output_units, dtype=torch.float32)

    def make_hook(layer_name, layer):
        def capture_output(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    "Editable layer '{}' did not return a tensor.".format(layer_name)
                )
            output_units = accumulators[layer_name].numel()
            if isinstance(layer, nn.Conv2d):
                if output.ndim < 3 or output.shape[1] != output_units:
                    raise RuntimeError(
                        "Conv2d output shape is incompatible with output-unit masking for '{}'.".format(
                            layer_name
                        )
                    )
                reduce_dimensions = tuple(range(2, output.ndim))
                scores = output.detach().abs().mean(dim=reduce_dimensions)
            else:
                if output.ndim < 2 or output.shape[-1] != output_units:
                    raise RuntimeError(
                        "Linear output shape is incompatible with output-unit masking for '{}'.".format(
                            layer_name
                        )
                    )
                scores = output.detach().abs()
                if output.ndim > 2:
                    scores = scores.mean(dim=tuple(range(1, output.ndim - 1)))
            if scores.ndim != 2 or scores.shape[1] != output_units:
                raise RuntimeError(
                    "Output-unit scores for '{}' must have shape [batch, P_l].".format(
                        layer_name
                    )
                )
            batch_size = scores.shape[0]
            top_k = top_k_by_layer[layer_name]
            sample_masks = torch.zeros_like(scores, dtype=torch.float32)
            if top_k > 0:
                indices = torch.topk(
                    scores, k=top_k, dim=1, largest=True, sorted=False
                ).indices
                sample_masks.scatter_(1, indices, 1.0)
            accumulators[layer_name].add_(sample_masks.sum(dim=0).cpu())
            observed_samples[layer_name] += batch_size

        return capture_output

    handles = [
        layer.register_forward_hook(make_hook(name, layer))
        for name, layer in layers.items()
    ]
    model.to(device)
    model.eval()
    total_samples = 0
    try:
        with torch.no_grad():
            for batch in loader:
                inputs = _batch_inputs(batch).to(device)
                model(inputs)
                total_samples += inputs.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    if total_samples == 0:
        raise ValueError("The data loader is empty.")
    masks = OrderedDict()
    for name, layer in layers.items():
        if observed_samples[name] != total_samples:
            raise RuntimeError(
                "Editable layer '{}' must execute exactly once per sample.".format(name)
            )
        mask = accumulators[name] / total_samples
        output_units = accumulators[name].numel()
        if tuple(mask.shape) != (output_units,):
            raise RuntimeError(
                "Mask '{}' must have shape [{}].".format(name, output_units)
            )
        if not torch.isfinite(mask).all():
            raise ValueError("Mask '{}' contains NaN or Inf.".format(name))
        if torch.any(mask < 0.0) or torch.any(mask > 1.0):
            raise ValueError("Mask '{}' is outside [0, 1].".format(name))
        if mask.sum().item() > top_k_by_layer[name] + 1e-5:
            raise RuntimeError(
                "Mask '{}' exceeds its Top-K soft budget.".format(name)
            )
        masks[name] = mask
    return masks


def build_dual_scaling_masks(mask_plus, mask_minus):
    if set(mask_plus) != set(mask_minus):
        raise RuntimeError("M_plus and M_minus layer keys do not match.")
    scaling_masks = OrderedDict()
    for name, plus in mask_plus.items():
        minus = mask_minus[name].to(device=plus.device, dtype=plus.dtype)
        if plus.shape != minus.shape or plus.ndim != 1:
            raise RuntimeError(
                "M_plus and M_minus for '{}' must have the same [P_l] shape.".format(
                    name
                )
            )
        if (
            not torch.isfinite(plus).all()
            or not torch.isfinite(minus).all()
            or torch.any(plus < 0.0)
            or torch.any(plus > 1.0)
            or torch.any(minus < 0.0)
            or torch.any(minus > 1.0)
        ):
            raise ValueError(
                "Frequency masks for '{}' must be finite and in [0, 1].".format(name)
            )
        attenuation = F.relu(plus - minus)
        if attenuation.sum().item() > plus.sum().item() + 1e-5:
            raise RuntimeError(
                "Attenuation for '{}' exceeds the M_plus soft budget.".format(name)
            )
        scaling = 1.0 - attenuation
        if torch.any(scaling < 0.0) or torch.any(scaling > 1.0):
            raise RuntimeError(
                "Scaling mask '{}' is outside [0, 1].".format(name)
            )
        scaling_masks[name] = scaling
    return scaling_masks


def apply_weight_modulation(model, scaling_masks):
    layers = _editable_layers(model)
    if set(layers) != set(scaling_masks):
        raise RuntimeError("Scaling-mask keys do not match editable model layers.")
    with torch.no_grad():
        for name, layer in layers.items():
            mask = scaling_masks[name].to(
                device=layer.weight.device, dtype=layer.weight.dtype
            )
            output_units = (
                layer.out_channels
                if isinstance(layer, nn.Conv2d)
                else layer.out_features
            )
            if tuple(mask.shape) != (output_units,):
                raise RuntimeError(
                    "Scaling mask '{}' must have shape [{}].".format(
                        name, output_units
                    )
                )
            if isinstance(layer, nn.Conv2d):
                weight_mask = mask.reshape(output_units, 1, 1, 1)
            else:
                weight_mask = mask.reshape(output_units, 1)
            layer.weight.mul_(weight_mask)
    return model


def _validate_reference_layers(model_layers, reference_layers):
    if set(model_layers) != set(reference_layers):
        raise RuntimeError("Current and reference editable-layer keys do not match.")
    for name, layer in model_layers.items():
        reference_layer = reference_layers[name]
        if type(layer) is not type(reference_layer):
            raise RuntimeError(
                "Current and reference layer types differ for '{}'.".format(name)
            )
        if layer.weight.shape != reference_layer.weight.shape:
            raise RuntimeError(
                "Current and reference weight shapes differ for '{}'.".format(name)
            )
        if (layer.bias is None) != (reference_layer.bias is None):
            raise RuntimeError(
                "Current and reference bias availability differs for '{}'.".format(
                    name
                )
            )


def one_step_block_local_refinement(
    model,
    reference_global_model,
    forget_loader,
    mask_plus,
    device,
    eta_s=5e-6,
    epsilon=1.0,
):
    eta_s = _finite_float(eta_s, "eta_s")
    epsilon = _finite_float(epsilon, "epsilon")
    if eta_s < 0.0:
        raise ValueError("eta_s must be non-negative.")
    if epsilon < 0.0:
        raise ValueError("epsilon must be non-negative.")
    layers = _editable_layers(model)
    reference_layers = _editable_layers(reference_global_model)
    _validate_reference_layers(layers, reference_layers)
    if set(mask_plus) != set(layers):
        raise RuntimeError("M_plus keys do not match editable model layers.")
    model.to(device)
    reference_global_model.to(device)
    model.eval()
    reference_global_model.eval()
    features = {}
    gradient_sums = OrderedDict()
    for name, layer in layers.items():
        if not layer.weight.requires_grad:
            raise RuntimeError(
                "Editable weight '{}' must require gradients.".format(name)
            )
        gradient_sums[name] = {
            "weight": torch.zeros_like(layer.weight),
            "bias": torch.zeros_like(layer.bias) if layer.bias is not None else None,
        }

    def make_hook(layer_name):
        def capture_input(module, inputs, output):
            if layer_name in features:
                raise RuntimeError(
                    "Editable layer '{}' executed more than once in one forward.".format(
                        layer_name
                    )
                )
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise RuntimeError(
                    "Editable layer '{}' did not receive a tensor input.".format(
                        layer_name
                    )
                )
            features[layer_name] = inputs[0].detach()

        return capture_input

    handles = [
        layer.register_forward_hook(make_hook(name))
        for name, layer in layers.items()
    ]
    total_samples = 0
    try:
        for batch in forget_loader:
            inputs = _batch_inputs(batch).to(device)
            features.clear()
            with torch.no_grad():
                model(inputs)
            if set(features) != set(layers):
                missing = sorted(set(layers) - set(features))
                raise RuntimeError(
                    "Editable layers were not executed during refinement: {}.".format(
                        missing
                    )
                )
            batch_size = inputs.shape[0]
            total_samples += batch_size
            for name, layer in layers.items():
                reference_layer = reference_layers[name]
                layer_input = features[name]
                if isinstance(layer, nn.Conv2d):
                    if layer.padding_mode != "zeros":
                        raise NotImplementedError(
                            "Only zero-padded Conv2d layers are supported in NAFU refinement."
                        )
                    current_output = F.conv2d(
                        layer_input,
                        layer.weight,
                        layer.bias,
                        layer.stride,
                        layer.padding,
                        layer.dilation,
                        layer.groups,
                    )
                    reference_output = F.conv2d(
                        layer_input,
                        reference_layer.weight.detach(),
                        reference_layer.bias.detach()
                        if reference_layer.bias is not None
                        else None,
                        layer.stride,
                        layer.padding,
                        layer.dilation,
                        layer.groups,
                    )
                    broadcast_mask = mask_plus[name].to(
                        device=current_output.device,
                        dtype=current_output.dtype,
                    ).reshape(1, layer.out_channels, 1, 1)
                else:
                    current_output = F.linear(
                        layer_input, layer.weight, layer.bias
                    )
                    reference_output = F.linear(
                        layer_input,
                        reference_layer.weight.detach(),
                        reference_layer.bias.detach()
                        if reference_layer.bias is not None
                        else None,
                    )
                    broadcast_shape = [1] * (current_output.ndim - 1) + [
                        layer.out_features
                    ]
                    broadcast_mask = mask_plus[name].to(
                        device=current_output.device,
                        dtype=current_output.dtype,
                    ).reshape(broadcast_shape)
                expected_units = (
                    layer.out_channels
                    if isinstance(layer, nn.Conv2d)
                    else layer.out_features
                )
                if tuple(mask_plus[name].shape) != (expected_units,):
                    raise RuntimeError(
                        "M_plus '{}' must have shape [{}].".format(
                            name, expected_units
                        )
                    )
                suppression = (
                    (current_output * broadcast_mask)
                    .abs()
                    .reshape(batch_size, -1)
                    .sum(dim=1)
                )
                proximity = (
                    (
                        (current_output - reference_output)
                        * (1.0 - broadcast_mask)
                    )
                    .square()
                    .reshape(batch_size, -1)
                    .sum(dim=1)
                )
                local_loss = (suppression + epsilon * proximity).sum()
                parameters = [layer.weight]
                if layer.bias is not None:
                    if not layer.bias.requires_grad:
                        raise RuntimeError(
                            "Editable bias '{}' must require gradients.".format(name)
                        )
                    parameters.append(layer.bias)
                gradients = torch.autograd.grad(
                    local_loss,
                    parameters,
                    retain_graph=False,
                    create_graph=False,
                )
                if not all(torch.isfinite(gradient).all() for gradient in gradients):
                    raise ValueError(
                        "Refinement gradients for '{}' contain NaN or Inf.".format(
                            name
                        )
                    )
                gradient_sums[name]["weight"].add_(gradients[0].detach())
                if layer.bias is not None:
                    gradient_sums[name]["bias"].add_(gradients[1].detach())
    finally:
        for handle in handles:
            handle.remove()
    if total_samples == 0:
        raise ValueError("The forget loader is empty.")
    with torch.no_grad():
        for name, layer in layers.items():
            layer.weight.add_(
                gradient_sums[name]["weight"],
                alpha=-eta_s / total_samples,
            )
            if layer.bias is not None:
                layer.bias.add_(
                    gradient_sums[name]["bias"],
                    alpha=-eta_s / total_samples,
                )
            if (
                not torch.isfinite(layer.weight).all()
                or layer.bias is not None
                and not torch.isfinite(layer.bias).all()
            ):
                raise ValueError(
                    "Refined parameters for '{}' contain NaN or Inf.".format(name)
                )
    return model


def compute_model_delta(unlearned_model, reference_global_model):
    reference_state, unlearned_state = _validate_matching_states(
        reference_global_model, unlearned_model
    )
    delta = OrderedDict()
    for name, reference_tensor in reference_state.items():
        unlearned_tensor = unlearned_state[name].to(
            device=reference_tensor.device, dtype=reference_tensor.dtype
        )
        if torch.is_floating_point(reference_tensor):
            delta[name] = unlearned_tensor - reference_tensor
        else:
            delta[name] = torch.zeros_like(reference_tensor)
    return delta


def verify_model_delta(
    reference_global_model,
    unlearned_model,
    delta,
    rtol=1e-5,
    atol=1e-7,
):
    reference_state, unlearned_state = _validate_matching_states(
        reference_global_model, unlearned_model
    )
    if set(delta) != set(reference_state):
        raise RuntimeError("Delta keys do not match the model state_dict.")
    for name, reference_tensor in reference_state.items():
        delta_tensor = delta[name].to(
            device=reference_tensor.device, dtype=reference_tensor.dtype
        )
        unlearned_tensor = unlearned_state[name].to(
            device=reference_tensor.device, dtype=reference_tensor.dtype
        )
        if torch.is_floating_point(reference_tensor):
            refreshed = reference_tensor + delta_tensor
            if not torch.allclose(
                refreshed, unlearned_tensor, rtol=rtol, atol=atol
            ):
                raise RuntimeError(
                    "Server refresh verification failed for '{}'.".format(name)
                )
        else:
            if torch.any(delta_tensor != 0):
                raise RuntimeError(
                    "Non-floating delta '{}' must be zero.".format(name)
                )
            if not torch.equal(reference_tensor, unlearned_tensor):
                raise RuntimeError(
                    "Non-floating state '{}' changed unexpectedly.".format(name)
                )
    return True


def _delta_l2_norm(delta):
    squared_norm = 0.0
    for tensor in delta.values():
        if torch.is_floating_point(tensor):
            squared_norm += tensor.detach().double().square().sum().item()
    return math.sqrt(squared_norm)


def _layer_diagnostics(mask_plus, mask_minus, rho):
    diagnostics = OrderedDict()
    for name, plus in mask_plus.items():
        minus = mask_minus[name]
        output_units = plus.numel()
        top_k = min(output_units, max(0, math.ceil(rho * output_units)))
        attenuation = F.relu(plus - minus)
        diagnostics[name] = {
            "P_l": int(output_units),
            "K_l": int(top_k),
            "M_plus_l1": float(plus.sum().item()),
            "M_minus_l1": float(minus.sum().item()),
            "attenuation_l1": float(attenuation.sum().item()),
        }
    return diagnostics


def run_nafu_unlearning(
    global_model,
    requester_upload,
    aggregation_weight,
    forget_loader,
    retain_loader,
    device,
    client_unlearning,
    alpha=0.05,
    lambda_value=0.5,
    eta_s=5e-6,
    epsilon=1.0,
    numerical_eps=1e-12,
    uniform_fallback_used=False,
    aggregation_weight_source=None,
):
    start_time = time.time()
    _editable_layers(global_model)
    alpha = _finite_float(alpha, "alpha")
    eta_s = _finite_float(eta_s, "eta_s")
    epsilon = _finite_float(epsilon, "epsilon")
    numerical_eps = _finite_float(numerical_eps, "numerical_eps")
    lambda_value = _validate_probability(lambda_value, "lambda")
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative.")
    if eta_s < 0.0:
        raise ValueError("eta_s must be non-negative.")
    if epsilon < 0.0:
        raise ValueError("epsilon must be non-negative.")
    if numerical_eps <= 0.0:
        raise ValueError("numerical_eps must be positive.")
    global_model.to(device)
    global_model.eval()
    if requester_upload is None or aggregation_weight is None:
        print(
            "WARNING: requester local_model or aggregation weight is unavailable; AS is set to 0."
        )
        as_score = 0.0
    else:
        removal_probe = build_weighted_removal_probe(
            global_model, requester_upload, aggregation_weight
        )
        as_score = compute_attribution_sensitivity(
            global_model,
            removal_probe,
            forget_loader,
            device,
            numerical_eps,
        )
    if client_unlearning:
        dc_score = 1.0
    else:
        dc_score = compute_dataset_complexity(
            global_model,
            forget_loader,
            retain_loader,
            device,
            numerical_eps,
        )
    difficulty = compute_difficulty(as_score, dc_score, lambda_value)
    rho = min(1.0, alpha * difficulty)
    rho = _validate_probability(rho, "rho")
    reference_global_model = copy.deepcopy(global_model).to(device)
    reference_global_model.eval()
    mask_plus = extract_output_unit_frequency_masks(
        global_model, forget_loader, rho, device
    )
    retain_is_empty = False
    if retain_loader is not None:
        try:
            retain_is_empty = len(retain_loader) == 0
        except TypeError:
            retain_is_empty = False
    if client_unlearning or retain_loader is None or retain_is_empty:
        mask_minus = OrderedDict(
            (name, torch.zeros_like(mask)) for name, mask in mask_plus.items()
        )
    else:
        mask_minus = extract_output_unit_frequency_masks(
            global_model, retain_loader, rho, device
        )
    scaling_masks = build_dual_scaling_masks(mask_plus, mask_minus)
    unlearned_model = copy.deepcopy(global_model).to(device)
    apply_weight_modulation(unlearned_model, scaling_masks)
    one_step_block_local_refinement(
        unlearned_model,
        reference_global_model,
        forget_loader,
        mask_plus,
        device,
        eta_s,
        epsilon,
    )
    delta = compute_model_delta(unlearned_model, reference_global_model)
    verify_model_delta(reference_global_model, unlearned_model, delta)
    diagnostics = {
        "AS": float(as_score),
        "DC": float(dc_score),
        "diff": float(difficulty),
        "lambda": float(lambda_value),
        "alpha": float(alpha),
        "rho": float(rho),
        "eta_s": float(eta_s),
        "epsilon": float(epsilon),
        "numerical_eps": float(numerical_eps),
        "aggregation_weight": (
            float(aggregation_weight)
            if aggregation_weight is not None
            else None
        ),
        "aggregation_weight_source": aggregation_weight_source,
        "whether_uniform_fallback_was_used": bool(uniform_fallback_used),
        "fallback_information": {
            "allow_uniform_weight_fallback": bool(uniform_fallback_used),
            "used": bool(uniform_fallback_used),
        },
        "layers": _layer_diagnostics(mask_plus, mask_minus, rho),
        "delta_l2_norm": float(_delta_l2_norm(delta)),
        "runtime": float(time.time() - start_time),
    }
    return unlearned_model, reference_global_model, delta, diagnostics


def eval_model(model, data_loader, device=None):
    print("Start evaluating the model!")
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    total_loss = 0.0
    correct = 0
    dataset_size = 0
    with torch.no_grad():
        for batch in data_loader:
            data, target = _batch_inputs_targets(batch)
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            total_loss += F.cross_entropy(
                output, target, reduction="sum"
            ).item()
            prediction = output.argmax(dim=1)
            correct += prediction.eq(target.view_as(prediction)).sum().item()
            dataset_size += data.shape[0]
    if dataset_size == 0:
        raise ValueError("The evaluation data loader is empty.")
    accuracy = 100.0 * correct / dataset_size
    average_loss = total_loss / dataset_size
    return float(accuracy), float(average_loss)


def save_nafu_artifacts(
    output_dir,
    reference_global_model,
    unlearned_model,
    delta,
    diagnostics,
):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(
        reference_global_model.state_dict(),
        os.path.join(output_dir, "global_model_reference.pt"),
    )
    torch.save(
        unlearned_model.state_dict(),
        os.path.join(output_dir, "nafu_unlearned_model.pt"),
    )
    torch.save(delta, os.path.join(output_dir, "nafu_delta.pt"))
    with open(
        os.path.join(output_dir, "nafu_diagnostics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(diagnostics, file, ensure_ascii=False, indent=2)


def _single_scalar(conf, key, default):
    value = conf.get(key, default)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                "Configuration '{}' must be a scalar or a one-element list.".format(
                    key
                )
            )
        value = value[0]
    return _finite_float(value, key)


def _resolve_aggregation_weight(conf, command_line_weight):
    if command_line_weight is not None:
        weight = _finite_float(command_line_weight, "aggregation_weight")
        source = "command_line"
    else:
        weight = None
        source = None
        for key in (
            "requester_aggregation_weight",
            "aggregation_weight",
            "p_t_prime",
        ):
            if key in conf and conf[key] is not None:
                weight = _finite_float(conf[key], key)
                source = key
                break
    fallback_used = False
    if weight is None and conf.get("allow_uniform_weight_fallback") is True:
        if "k" not in conf or "no_models" not in conf:
            raise ValueError(
                "Uniform fallback requires both 'k' and 'no_models'."
            )
        participant_count = round(
            _finite_float(conf["k"], "k")
            * _finite_float(conf["no_models"], "no_models")
        )
        if participant_count <= 1:
            raise ValueError(
                "Uniform fallback requires round(k * no_models) greater than one."
            )
        weight = 1.0 / participant_count
        source = "explicit_uniform_fallback"
        fallback_used = True
        print("Using explicitly enabled uniform aggregation-weight fallback.")
    if weight is not None and not 0.0 < weight < 1.0:
        raise ValueError("aggregation_weight must satisfy 0 < p_i < 1.")
    return weight, fallback_used, source


def _parse_single_requester(conf):
    if "unlearning_seq" not in conf:
        raise KeyError("Configuration is missing 'unlearning_seq'.")
    raw_value = conf["unlearning_seq"]
    if isinstance(raw_value, str):
        requesters = [
            int(value.strip())
            for value in raw_value.split(",")
            if value.strip()
        ]
    elif isinstance(raw_value, (list, tuple)):
        requesters = [int(value) for value in raw_value]
    else:
        requesters = [int(raw_value)]
    if len(requesters) != 1:
        raise RuntimeError(
            "This entry point handles exactly one requester; multiple requesters must be handled by the concurrent-request driver."
        )
    return requesters[0]


def _build_model(conf, device):
    model_name = conf.get("model_name")
    if model_name == "LSTM":
        raise NotImplementedError(
            "NAFU currently supports only Conv2d and Linear editable operators; LSTM is not supported."
        )
    parent_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_directory not in sys.path:
        sys.path.insert(0, parent_directory)
    import resnet_model

    class_count = conf["CLASS_NUM"]
    if model_name == "resnet18":
        model = resnet_model.ResNet18(num=class_count)
    elif model_name == "vgg16":
        model = resnet_model.Vgg16(num=class_count)
    elif model_name == "CNN":
        model = resnet_model.CNN(num=class_count)
    else:
        raise ValueError("Unsupported model_name '{}'.".format(model_name))
    return model.to(device)


def _load_model_state(model, path, device, role):
    if not path:
        raise ValueError("{} model path is unavailable.".format(role))
    payload = torch.load(path, map_location=device)
    if not isinstance(payload, Mapping):
        raise TypeError("{} model file must contain a state_dict.".format(role))
    expected_keys = set(model.state_dict())
    payload_keys = set(payload)
    if expected_keys != payload_keys:
        missing = sorted(expected_keys - payload_keys)
        unexpected = sorted(payload_keys - expected_keys)
        raise RuntimeError(
            "{} model state_dict keys do not match; missing={}, unexpected={}.".format(
                role, missing, unexpected
            )
        )
    try:
        model.load_state_dict(payload, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "{} model state_dict is incompatible: {}".format(role, error)
        ) from error
    return model


def _runtime_dependencies():
    parent_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_directory not in sys.path:
        sys.path.insert(0, parent_directory)
    from data_pre import get_dataset

    return get_dataset


def run_entry(mode, argv=None):
    if mode not in {"client", "sample"}:
        raise ValueError("mode must be 'client' or 'sample'.")
    parser = argparse.ArgumentParser(description="Federated Learning")
    parser.add_argument("-c", "--conf", dest="conf", required=True)
    parser.add_argument("-s", "--start_model", dest="start_model", required=True)
    parser.add_argument(
        "-l",
        "--local_model",
        dest="local_model",
        help="Requester upload from its latest participating round, w_i^{t_prime}.",
    )
    parser.add_argument(
        "--aggregation_weight", dest="aggregation_weight", type=float
    )
    args = parser.parse_args(argv)
    with open(args.conf, "r", encoding="utf-8") as file:
        conf = json.load(file)
    requester = _parse_single_requester(conf)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global_model = _build_model(conf, device)
    _load_model_state(
        global_model, args.start_model, device, "deployed global"
    )
    requester_upload = None
    if args.local_model:
        requester_upload = copy.deepcopy(global_model)
        _load_model_state(
            requester_upload,
            args.local_model,
            device,
            "requester latest upload",
        )
    get_dataset = _runtime_dependencies()
    eval_loader, _ = get_dataset(
        "../data/", conf["type"], "s", conf, -1
    )
    if mode == "client":
        forget_loader, forget_size = get_dataset(
            "../data/", conf["type"], "c", conf, requester
        )
        retain_loader = None
        retain_size = None
    else:
        if __package__:
            from . import data_process
        else:
            import data_process

        (
            retain_loader,
            retain_size,
            forget_loader,
            forget_size,
        ) = data_process.proc_dataset(
            "../data/", conf["type"], conf, requester
        )
    (
        aggregation_weight,
        fallback_used,
        aggregation_weight_source,
    ) = _resolve_aggregation_weight(conf, args.aggregation_weight)
    alpha = _single_scalar(conf, "alpha", 0.05)
    lambda_value = _single_scalar(conf, "lambda", 0.5)
    eta_s = _single_scalar(conf, "eta_s", 5e-6)
    epsilon = _single_scalar(conf, "epsilon", 1.0)
    numerical_eps = _single_scalar(conf, "numerical_eps", 1e-12)
    print(
        "alpha: {:.12g}, lambda: {:.12g}, eta_s: {:.12g}, epsilon: {:.12g}".format(
            alpha, lambda_value, eta_s, epsilon
        )
    )
    print("Start Module 1")
    entry_start = time.time()
    (
        unlearned_model,
        reference_global_model,
        delta,
        diagnostics,
    ) = run_nafu_unlearning(
        global_model,
        requester_upload,
        aggregation_weight,
        forget_loader,
        retain_loader,
        device,
        mode == "client",
        alpha,
        lambda_value,
        eta_s,
        epsilon,
        numerical_eps,
        fallback_used,
        aggregation_weight_source,
    )
    diagnostics["requester"] = int(requester)
    diagnostics["forget_size"] = int(forget_size)
    diagnostics["retain_size"] = (
        int(retain_size) if retain_size is not None else None
    )
    print(
        "AS: {:.12g}, DC: {:.12g}, diff: {:.12g}".format(
            diagnostics["AS"], diagnostics["DC"], diagnostics["diff"]
        )
    )
    print("Start Module 2")
    print("Start Module 3")
    evaluation_accuracy, evaluation_loss = eval_model(
        unlearned_model, eval_loader, device
    )
    forget_accuracy, forget_loss = eval_model(
        unlearned_model, forget_loader, device
    )
    diagnostics["evaluation_accuracy"] = evaluation_accuracy
    diagnostics["evaluation_loss"] = evaluation_loss
    diagnostics["forget_accuracy"] = forget_accuracy
    diagnostics["forget_loss"] = forget_loss
    diagnostics["runtime"] = float(time.time() - entry_start)
    output_dir = conf.get("output_dir", "./our/0")
    save_nafu_artifacts(
        output_dir,
        reference_global_model,
        unlearned_model,
        delta,
        diagnostics,
    )
    print("\t", evaluation_accuracy, evaluation_loss)
    print("\t", forget_accuracy, forget_loss)
    return unlearned_model, delta, diagnostics


def main():
    run_entry("client")


if __name__ == "__main__":
    main()

