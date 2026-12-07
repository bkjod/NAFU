import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pre import get_dataset, prepare_imagenet_partition
from resnet_model import build_model


@torch.no_grad()
def eval_model(model, data_loader, device):
    model.eval()
    correct = 0
    samples = 0
    loss = 0.0
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        loss += F.cross_entropy(output, labels, reduction="sum").item()
        correct += output.argmax(1).eq(labels).sum().item()
        samples += labels.numel()
    return 100.0 * correct / samples, loss / samples


def learning_rate(conf, round_index):
    base = conf["local_lr"]
    warmup = conf.get("warmup_epochs", 0)
    if warmup > 1 and round_index < warmup:
        first = conf["warmup_start_lr"]
        return first + (base - first) * round_index / (warmup - 1)
    drops = sum(round_index >= milestone for milestone in conf.get("lr_milestones", ()))
    return max(base * conf.get("lr_gamma", 0.1) ** drops, conf.get("min_lr", 0.0))


def train_model(model, optimizer, data_loader, conf, device):
    model.train()
    for _ in range(conf["local_epochs"]):
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(images), labels).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), conf["clip"])
            optimizer.step()


@torch.no_grad()
def add_client_state(aggregate, state, weight, imagenet):
    for name, tensor in state.items():
        if imagenet and name.endswith("num_batches_tracked"):
            torch.maximum(aggregate[name], tensor, out=aggregate[name])
        else:
            aggregate[name].add_(tensor, alpha=weight)


@torch.no_grad()
def apply_aggregate(model, aggregate):
    for name, tensor in model.state_dict().items():
        value = aggregate[name]
        tensor.copy_(value if torch.is_floating_point(tensor) else value.round())


def run_training(conf, start_model=None):
    seed = conf.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imagenet = conf["type"] == "imagenet-1k"
    recovery = start_model is not None
    if imagenet and not recovery:
        prepare_imagenet_partition(conf)

    requester = int(conf["unlearning_seq"])
    clients = list(range(conf["no_models"]))
    if recovery:
        clients.remove(requester)
    dataset_args = (conf.get("data_root", "../data/"), conf["type"])
    eval_loader, _ = get_dataset(*dataset_args, "s", conf, -1)
    loaders = {client: get_dataset(*dataset_args, "c", conf, client) for client in clients}

    global_model = build_model(conf).to(device)
    if recovery:
        global_model.load_state_dict(torch.load(start_model, map_location=device))
    local_model = copy.deepcopy(global_model)
    global_state = global_model.state_dict()
    fraction = conf.get("post_k", conf["k"]) if recovery else conf["k"]
    active_count = max(1, int(fraction * len(clients)))
    rounds = conf["post_train_epochs"] if recovery else conf["global_epochs"]
    target_accuracy = conf.get("target_accuracy", float("inf")) if recovery else float("inf")
    weight_decay = conf.get("weight_decay", 0.0 if recovery else 0.01)
    directory = Path("post_train" if recovery else "pre_train")
    directory.mkdir(exist_ok=True)

    requester_upload = None
    start = time.perf_counter()
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        metrics = csv.writer(file)
        metrics.writerow(("round", "accuracy", "loss", "seconds"))
        if recovery:
            accuracy, loss = eval_model(global_model, eval_loader, device)
            metrics.writerow((0, accuracy, loss, time.perf_counter() - start))
            if accuracy >= target_accuracy:
                rounds = 0
        for round_index in range(rounds):
            active = sorted(random.sample(clients, active_count))
            total_size = sum(loaders[client][1] for client in active)
            lr = learning_rate(conf, round_index)
            aggregate = {
                name: torch.zeros_like(tensor, dtype=torch.float32)
                for name, tensor in global_state.items()
            }
            for client in active:
                loader, size = loaders[client]
                local_model.load_state_dict(global_state)
                optimizer = torch.optim.SGD(
                    local_model.parameters(),
                    lr=lr,
                    momentum=conf["local_momentum"],
                    weight_decay=weight_decay,
                )
                train_model(local_model, optimizer, loader, conf, device)
                weight = size / total_size
                state = local_model.state_dict()
                add_client_state(aggregate, state, weight, imagenet)
                if client == requester:
                    requester_upload = {
                        "state_dict": {
                            name: tensor.detach().cpu().clone() for name, tensor in state.items()
                        },
                        "aggregation_weight": weight,
                        "round": round_index + 1,
                    }
            apply_aggregate(global_model, aggregate)
            accuracy, loss = eval_model(global_model, eval_loader, device)
            metrics.writerow((round_index + 1, accuracy, loss, time.perf_counter() - start))
            file.flush()
            print(f"Round {round_index + 1}: accuracy {accuracy:.2f}%, loss {loss:.4f}")
            if accuracy >= target_accuracy:
                break

    torch.save(global_state, directory / "global_model.pt")
    if not recovery:
        torch.save(requester_upload, directory / "requester_upload.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--conf", required=True)
    args = parser.parse_args()
    with open(args.conf, encoding="utf-8") as file:
        run_training(json.load(file))


if __name__ == "__main__":
    main()
