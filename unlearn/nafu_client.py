import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pre import get_dataset
from pretrain.pre_training import eval_model
from resnet_model import build_model


def editable_layers(model):
    return {
        name: layer for name, layer in model.named_modules()
        if isinstance(layer, (nn.Conv2d, nn.Linear))
    }


def find_final_classifier(model):
    return [layer for layer in model.modules() if isinstance(layer, nn.Linear)][-1]


@torch.no_grad()
def collect_penultimate_embeddings(model, loader, device):
    model.eval()
    embeddings = []

    def capture(_, inputs):
        embeddings.append(inputs[0].flatten(1).cpu())

    handle = find_final_classifier(model).register_forward_pre_hook(capture)
    try:
        for images, _ in loader:
            model(images.to(device))
    finally:
        handle.remove()
    return torch.cat(embeddings)


def compute_dataset_complexity(model, forget_loader, retain_loader, device, numerical_eps=1e-12):
    forget = collect_penultimate_embeddings(model, forget_loader, device)
    retain = collect_penultimate_embeddings(model, retain_loader, device)
    forget_center, retain_center = forget.mean(0), retain.mean(0)
    within = torch.cat([
        (forget - forget_center).norm(dim=1),
        (retain - retain_center).norm(dim=1),
    ])
    cross = torch.cat([
        (forget - retain_center).norm(dim=1),
        (retain - forget_center).norm(dim=1),
    ])
    denominator = torch.maximum(within, cross)
    if (denominator <= numerical_eps).any():
        return 1.0
    return (1.0 - ((cross - within) / denominator).mean().item()) / 2.0


@torch.no_grad()
def build_weighted_removal_probe(global_model, requester_upload, aggregation_weight):
    upload = requester_upload.state_dict() if isinstance(requester_upload, nn.Module) else requester_upload
    gamma = aggregation_weight / (1.0 - aggregation_weight)
    probe = copy.deepcopy(global_model)
    for name, tensor in probe.state_dict().items():
        if torch.is_floating_point(tensor):
            local_tensor = upload[name].to(tensor)
            tensor.sub_(gamma * (local_tensor - tensor))
    return probe.eval()


def compute_attribution_sensitivity(global_model, removal_probe, forget_loader, device, numerical_eps=1e-12):
    _, global_loss = eval_model(global_model, forget_loader, device)
    _, probe_loss = eval_model(removal_probe, forget_loader, device)
    return min(1.0, abs(probe_loss - global_loss) / max(probe_loss, numerical_eps))


def compute_difficulty(as_score, dc_score, lambda_value):
    return lambda_value * (1.0 - as_score) + (1.0 - lambda_value) * dc_score


@torch.no_grad()
def extract_output_unit_frequency_masks(model, loader, rho, device):
    model.eval()
    layers = editable_layers(model)
    counts = {name: torch.zeros(layer.weight.shape[0], device=device) for name, layer in layers.items()}
    budgets = {name: math.ceil(rho * count.numel()) for name, count in counts.items()}

    def capture(name):
        def hook(layer, _, output):
            scores = output.abs()
            if isinstance(layer, nn.Conv2d):
                scores = scores.mean(dim=(2, 3))
            elif scores.ndim > 2:
                scores = scores.flatten(1, -2).mean(dim=1)
            indices = scores.topk(budgets[name], dim=1, sorted=False).indices
            selected = torch.zeros_like(scores).scatter_(1, indices, 1.0)
            counts[name].add_(selected.sum(0))
        return hook

    handles = [
        layer.register_forward_hook(capture(name)) for name, layer in layers.items()
    ]
    samples = 0
    try:
        for images, _ in loader:
            model(images.to(device))
            samples += images.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    return {name: count / samples for name, count in counts.items()}


def build_dual_scaling_masks(mask_plus, mask_minus):
    return {name: 1.0 - (plus - mask_minus[name]).relu() for name, plus in mask_plus.items()}


@torch.no_grad()
def apply_weight_modulation(model, scaling_masks):
    for name, layer in editable_layers(model).items():
        mask = scaling_masks[name].to(layer.weight)
        layer.weight.mul_(mask.reshape(-1, *([1] * (layer.weight.ndim - 1))))
    return model


@torch.no_grad()
def one_step_block_local_refinement(model, reference_global_model, forget_loader, mask_plus, device, eta_s=5e-6, epsilon=1.0):
    model.eval()
    reference_global_model.eval()
    layers = editable_layers(model)
    references = editable_layers(reference_global_model)
    parameters = {
        name: (layer.weight,) if layer.bias is None else (layer.weight, layer.bias)
        for name, layer in layers.items()
    }
    sums = {
        name: [torch.zeros_like(parameter) for parameter in params]
        for name, params in parameters.items()
    }

    def refine(name):
        def hook(layer, inputs, output):
            features = inputs[0].detach()
            reference = references[name].forward(features)
            mask = mask_plus[name].to(output)
            if isinstance(layer, nn.Conv2d):
                mask = mask.view(1, -1, 1, 1)
            with torch.enable_grad():
                local_output = layer.forward(features)
                suppression = (local_output * mask).abs().flatten(1).sum(dim=1)
                proximity = ((local_output - reference) * (1.0 - mask)).square().flatten(1).sum(dim=1)
                loss = (suppression + epsilon * proximity).sum()
                gradients = torch.autograd.grad(loss, parameters[name])
            for total, gradient in zip(sums[name], gradients):
                total.add_(gradient)
        return hook

    handles = [layer.register_forward_hook(refine(name)) for name, layer in layers.items()]
    samples = 0
    try:
        for images, _ in forget_loader:
            model(images.to(device))
            samples += images.shape[0]
    finally:
        for handle in handles:
            handle.remove()
    for name, params in parameters.items():
        for parameter, total in zip(params, sums[name]):
            parameter.add_(total, alpha=-eta_s / samples)
    return model


@torch.no_grad()
def compute_model_delta(unlearned_model, reference_global_model):
    state = unlearned_model.state_dict()
    return {
        name: state[name] - reference if torch.is_floating_point(reference) else torch.zeros_like(reference)
        for name, reference in reference_global_model.state_dict().items()
    }


def run_nafu_unlearning(global_model, requester_upload, aggregation_weight, forget_loader, retain_loader, device, client_unlearning, alpha=0.05, lambda_value=0.5, eta_s=5e-6, epsilon=1.0, numerical_eps=1e-12):
    global_model.to(device).eval()
    as_score = 0.0
    if requester_upload is not None and aggregation_weight is not None:
        probe = build_weighted_removal_probe(global_model, requester_upload, aggregation_weight)
        as_score = compute_attribution_sensitivity(global_model, probe, forget_loader, device, numerical_eps)
        del probe

    dc_score = 1.0 if client_unlearning else compute_dataset_complexity(
        global_model, forget_loader, retain_loader, device, numerical_eps
    )
    difficulty = compute_difficulty(as_score, dc_score, lambda_value)
    rho = min(1.0, alpha * difficulty)
    mask_plus = extract_output_unit_frequency_masks(global_model, forget_loader, rho, device)
    if client_unlearning:
        mask_minus = {name: torch.zeros_like(mask) for name, mask in mask_plus.items()}
    else:
        mask_minus = extract_output_unit_frequency_masks(global_model, retain_loader, rho, device)

    unlearned_model = copy.deepcopy(global_model)
    apply_weight_modulation(unlearned_model, build_dual_scaling_masks(mask_plus, mask_minus))
    one_step_block_local_refinement(
        unlearned_model, global_model, forget_loader, mask_plus, device, eta_s, epsilon
    )
    delta = compute_model_delta(unlearned_model, global_model)
    return unlearned_model, global_model, delta, {
        "AS": as_score,
        "DC": dc_score,
        "diff": difficulty,
        "rho": rho,
        "aggregation_weight": aggregation_weight,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf", required=True)
    parser.add_argument("-s", "--start_model", required=True)
    parser.add_argument("-l", "--local_model")
    parser.add_argument("--aggregation_weight", type=float)
    args = parser.parse_args()
    with open(args.conf, encoding="utf-8") as file:
        conf = json.load(file)
    seed = conf.get("seed", 0)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_model = build_model(conf).to(device)
    global_model.load_state_dict(torch.load(args.start_model, map_location=device))
    upload = torch.load(args.local_model, map_location="cpu") if args.local_model else None
    weight = args.aggregation_weight
    if upload is not None and "state_dict" in upload:
        if weight is None:
            weight = upload["aggregation_weight"]
        upload = upload["state_dict"]

    dataset_args = (conf.get("data_root", "../data/"), conf["type"])
    requester = int(conf["unlearning_seq"])
    forget_loader, _ = get_dataset(*dataset_args, "c", conf, requester)
    eval_loader, _ = get_dataset(*dataset_args, "s", conf, -1)
    start = time.perf_counter()
    edited, _, delta, metrics = run_nafu_unlearning(
        global_model, upload, weight, forget_loader, None, device, client_unlearning=True,
        alpha=conf.get("nafu_alpha", 0.05),
        lambda_value=conf.get("lambda", 0.5),
        eta_s=conf.get("eta_s", 5e-6),
        epsilon=conf.get("epsilon", 1.0),
    )
    metrics["runtime"] = time.perf_counter() - start
    metrics["evaluation_accuracy"], metrics["evaluation_loss"] = eval_model(edited, eval_loader, device)
    metrics["forget_accuracy"], metrics["forget_loss"] = eval_model(edited, forget_loader, device)
    directory = Path(conf.get("output_dir", "our/0"))
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(edited.state_dict(), directory / "nafu_unlearned_model.pt")
    torch.save(delta, directory / "nafu_delta.pt")
    (directory / "nafu_diagnostics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
