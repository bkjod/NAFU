import sys
import time
import resnet_model
import torch
import argparse
import json
import random
from data_pre import get_dataset
import data_process
import os
import numpy as np
import csv
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import copy
from datetime import datetime


def eval_model(model, data_loader):
    print("Start evaluating the model!")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    total_loss = 0.0
    correct = 0
    dataset_size = 0

    for batch_id, batch in enumerate(data_loader):
        data, target = batch
        dataset_size += data.size()[0]
        if torch.cuda.is_available():
            data = data.to(device)
            target = target.to(device)
        output = model(data)

        total_loss += torch.nn.functional.cross_entropy(
              output,
              target,
              reduction='sum'
            ).item()

        pred = output.data.max(1)[1]
        correct += pred.eq(target.data.view_as(pred)).cpu().sum().item()

    acc = 100.0 * (float(correct) / float(dataset_size))
    total_l = total_loss / dataset_size

    return acc, total_l


def local_unlearning(client_model, data_loader, conf, delta, prev_client_model, reference_model):
    early_stop_threshold = conf["tau"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    client_model.train()
    optimizer = torch.optim.SGD(client_model.parameters(), lr=conf['unlearn_lr'], momentum=conf['unlearn_momentum'])
    csv_file_name = folder_name+ "/unlearning_results.csv"
    with open(csv_file_name, mode='w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        for epoch in range(conf["unlearning_epochs"]):
            print(f"-----------epoch {epoch} -----------")
            csv_writer.writerow([f"-----------epoch {epoch} -----------"])
            should_stop = False
            for batch_id, batch in enumerate(data_loader):
                data, target = batch
                if torch.cuda.is_available():
                    data = data.to(device)
                    target = target.to(device)

                optimizer.zero_grad()
                output = client_model(data)
                loss = -torch.nn.functional.cross_entropy(output, target)
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    client_params = parameters_to_vector(client_model.parameters())
                    ref_params = parameters_to_vector(reference_model.parameters())
                    flat_diff = client_params - ref_params
                    global_norm = torch.norm(flat_diff)
                    if global_norm > delta:
                        projected_params = ref_params + (flat_diff / global_norm) * delta
                        vector_to_parameters(projected_params, client_model.parameters())

                with torch.no_grad():
                    client_params = parameters_to_vector(client_model.parameters())
                    prev_client_params = parameters_to_vector(prev_client_model.parameters())
                    flat_diff = client_params - prev_client_params
                    current_diff_norm = torch.norm(flat_diff).item()
                    print(f"Distance from prev_client: {current_diff_norm}")
                    csv_writer.writerow([
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                        f"Batch_{batch_id}",
                        "Distance from prev_client: ",
                        current_diff_norm
                    ])
                if current_diff_norm > early_stop_threshold:
                    print(f"[Unlearning] Early stopping at epoch {epoch}, distance {current_diff_norm}")
                    csv_writer.writerow([f"[Unlearning] Early stopping at epoch {epoch}, distance {current_diff_norm}"])
                    should_stop = True
                    break
            if should_stop:
                break
    return client_model

def compute_reference_model(global_model_state, unlearned_client_prev_state, N):
    ref_state = {}
    for key in global_model_state:
        ref_state[key] = (N * global_model_state[key] - unlearned_client_prev_state[key]) / (N - 1)
    return ref_state

def main():
    global folder_name

    parser = argparse.ArgumentParser(description='Federated Learning')
    parser.add_argument('-c', '--conf', dest='conf')
    parser.add_argument('-s', '--start_model', dest='start_model')

    args = parser.parse_args()
    with open(args.conf, 'r', encoding='utf-8') as f:
        conf = json.load(f)
    unlearned_model = args.start_model
    unlearned_local_model = args.local_model


    niid = conf["non_iid"]

    ulrate = conf["unlearn_sample_rate"]


    folder_name = f"./RPGD_sample_{niid}_{ulrate}"
    os.makedirs(folder_name, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ulindex=conf["unlearning_seq"]

    if conf["model_name"] == "resnet18":
        global_model = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "CNN":
        global_model = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "vgg16":
        global_model = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "LSTM":
        global_model = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
    else:
        raise ValueError("Unsupported model type")

    global_model_path = unlearned_model
    global_model.load_state_dict(torch.load(global_model_path))

    prev_client_model_path = unlearned_local_model
    unlearn_client_idx = int(conf["unlearning_seq"])
    prev_client_model = copy.deepcopy(global_model)
    prev_client_model.load_state_dict(torch.load(prev_client_model_path))


    N = conf["no_models"]
    reference_state = compute_reference_model(
        global_model.state_dict(),
        prev_client_model.state_dict(),
        N
    )
    reference_model = copy.deepcopy(global_model)
    reference_model.load_state_dict(reference_state)

    dist_ref_random_lst = []
    for _ in range(10):

        random_model = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
        random_params = parameters_to_vector(random_model.parameters())
        ref_params = parameters_to_vector(reference_model.parameters())
        flat_diff = random_params - ref_params
        global_norm = torch.norm(flat_diff).cpu().item()
        dist_ref_random_lst.append(global_norm)
    print(dist_ref_random_lst)
    delta = np.mean(dist_ref_random_lst) / 3


    train_loader, train_len, unlearn_loader, unlearn_len = data_process.proc_dataset("../data/", conf["type"], conf, unlearn_client_idx)

    client_model = copy.deepcopy(global_model)


    unlearned_model = local_unlearning(
        client_model=client_model,
        data_loader=unlearn_loader,
        conf=conf,
        delta=delta,
        prev_client_model = prev_client_model,
        reference_model=reference_model,
    )


    output_path = folder_name + "/unlearned_global_model.pt"
    torch.save(unlearned_model.state_dict(), output_path)
    print("Unlearned global model saved to:", output_path)
    acc, loss = eval_model(unlearned_model, unlearn_loader)
    csv_file_name = folder_name + f"/unlearning_sample_{niid}_{ulrate}.csv"
    t = conf["tau"]
    with open(csv_file_name, mode='a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow([f"[Evaluation] Unlearned model performance on client {unlearn_client_idx}'s data: Accuracy: {acc:.4f}, Loss: {loss:.4f}, tau: {t}"])
        print(f"[Evaluation] Unlearned model performance on client {unlearn_client_idx}'s data: Accuracy: {acc:.4f}, Loss: {loss:.4f}")
    eval_loader, eval_loader_list = get_dataset("../data/", conf["type"], "s", conf, -1)
    test_file_name = folder_name+ f"/test_{niid}_{ulrate}.csv"
    total_acc, total_loss = eval_model(unlearned_model, eval_loader)
    with open(test_file_name, mode='a', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),f"[Evaluation] Unlearned model performance on test data: Accuracy: {total_acc:.4f}, Loss: {total_loss:.4f}, tau: {t}"])
        print(f"[Evaluation] Unlearned model performance on test data: Accuracy: {total_acc:.4f}, Loss: {total_loss:.4f}")

if __name__ == "__main__":
    main()
