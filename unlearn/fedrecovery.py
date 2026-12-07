import sys
import time
import resnet_model
import torch
import argparse
import json
import random
from data_pre import get_dataset
from data_process import proc_dataset
import os
import numpy as np
import torchvision
import torch
from torch import nn
import csv
import copy

ETA =0.05
def mkdir(path):

	folder = os.path.exists(path)

	if not folder:
		os.makedirs(path)


global folder_name
folder_name = "./fedrecovery/0"
mkdir(folder_name)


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


def aggregate_model(global_model, recieved_model, conf, unlearn_worker):

    global folder_name
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    global_gradient = global_model.state_dict()
    if conf["model_name"] == "resnet18":
        gra = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
        unlearn_gradient = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "vgg16":
        gra = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
        unlearn_gradient = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "CNN":
        gra = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
        unlearn_gradient = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "LSTM":
        gra = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
        unlearn_gradient = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
    else:
        pass

    gra_1 = copy.deepcopy(gra)
    gra_2 = copy.deepcopy(gra)

    total_norm = 0
    weight = []
    for epoch in range(conf["global_epochs"]-1):
        print("Calculate the aggregation weight of \t", epoch, "\t epoch.")
        gra_1.load_state_dict(torch.load("./test_pretrain/tmp/pre_train_alpha_0.15_iid_batch_64_lr_0.01/"+str(epoch)+"/global_model_"+str(epoch)+".pt"))
        gra_2.load_state_dict(torch.load("./test_pretrain/tmp/pre_train_alpha_0.15_iid_batch_64_lr_0.01/"+str(epoch+1)+"/global_model_"+str(epoch+1)+".pt"))
        for name, data in global_model.state_dict().items():
            gra.state_dict()[name].copy_(gra_2.state_dict()[name]-gra_1.state_dict()[name])
        global_gradient = copy.deepcopy(gra.state_dict())
        current_norm = 0
        for name, data in global_model.state_dict().items():
            if len(global_gradient[name].shape) > 1:
                current_norm += torch.norm(global_gradient[name], dim=1, keepdim=False).sum()
        total_norm += current_norm
        weight.append(current_norm/total_norm)

    name = "./test_pretrain/results_alpha/PreTrain_resnet18_cifar10_clientidx_with_alpha_0.15iid.csv"
    csv_reader = csv.reader(open(name))
    client_idx = {}
    for row in csv_reader:
        epochs=int(row[0])
        client_str = row[1].replace("[","").replace("]","").strip().split(",")
        client_list = []
        for s in client_str:
            client_id = int(s)
            client_list.append(client_id)
        client_idx[epochs]=client_list


    for epoch in range(conf["global_epochs"]):
        activate_amount = len(client_idx[epoch])
        print("Calculate the global residual of \t", epoch, "\t epoch.")
        if unlearn_worker in client_idx[epoch]:
            gra_1.load_state_dict(torch.load("./test_pretrain/tmp/pre_train_alpha_0.15_iid_batch_64_lr_0.01/"+str(epoch)+"/local_model_"+str(unlearn_worker)+".pt"))
            gra_2.load_state_dict(torch.load("./test_pretrain/tmp/pre_train_alpha_0.15_iid_batch_64_lr_0.01/"+str(epoch)+"/global_model_"+str(epoch)+".pt"))
            for name, data in global_model.state_dict().items():
                unlearn_gradient.state_dict()[name].copy_(gra_2.state_dict()[name]-gra_1.state_dict()[name])

            unlearn_gra = unlearn_gradient.state_dict()
        else:
            unlearn_gra = copy.deepcopy(unlearn_gradient.state_dict())
            for name, data in unlearn_gra.items():
                unlearn_gra[name] = torch.zeros_like(data).to(device).float()

        for name, data in global_model.state_dict().items():
            global_gradient[name] = torch.zeros_like(data).to(device).float()
            for client in client_idx[epoch]:
                if client != unlearn_worker:

                    gra_1.load_state_dict(torch.load("./test_pretrain/tmp/pre_train_alpha_0.15_iid_batch_64_lr_0.01/"+str(epoch)+"/local_model_"+str(client)+".pt"))
                    gra_2.load_state_dict(torch.load("./test_pretrain/tmp/pre_train_alpha_0.15_iid_batch_64_lr_0.01/"+str(epoch)+"/global_model_"+str(epoch)+".pt"))
                    for name, data in global_model.state_dict().items():
                        gra.state_dict()[name].copy_(gra_2.state_dict()[name]-gra_1.state_dict()[name])
                    gra_state = gra.state_dict()
                    update_layer = gra_state[name]/(activate_amount-1)
                    global_gradient[name] = update_layer + global_gradient[name]

                if data.type() != global_gradient[name].type():
                    global_gradient[name] = torch.round(global_gradient[name]).to(torch.int64)
                else:
                    pass

            global_gradient[name] -= unlearn_gra[name]
            global_gradient[name] = global_gradient[name] * (ETA/(activate_amount))
        torch.save(global_gradient, "./fedrecovery/global_residual_" + str(epoch) + ".pt")

    for epoch in range(len(weight)):
        print("Subtract a weighted sum of global residual to get a new global model of \t", epoch, "\t epoch.")
        gra.load_state_dict(torch.load("./fedrecovery/global_residual_" + str(epoch) + ".pt"))
        gra_state = gra.state_dict()
        for name, data in global_model.state_dict().items():
            global_gradient[name] = weight[epoch] * gra_state[name]
            if data.type() != global_gradient[name].type():
                global_gradient[name] = torch.round(global_gradient[name]).to(torch.int64)
            else:
                pass
            data.add_(global_gradient[name])

    return global_model


def main():
    global activate_amount
    global folder_name

    parser = argparse.ArgumentParser(description='Federated Learning')
    parser.add_argument('-c', '--conf', dest='conf')
    parser.add_argument('-s', '--start_model', dest='start_model')
    args = parser.parse_args()
    with open(args.conf, 'r', encoding='utf-8') as f:
        conf = json.load(f)
    unlearned_model = args.start_model

    eval_loader, eval_loader_list = get_dataset("../data/", conf["type"], "s", conf, -1)


    unlearn_loader_list = {}
    unlearn_workers = conf["unlearning_seq"].split(",")
    for i in range(len(unlearn_workers)):
        unlearn_workers[i] = int(unlearn_workers[i])
        unlearn_loader, unlearn_len = get_dataset("../data/", conf["type"], "c", conf, unlearn_workers[i])
        unlearn_loader_list[unlearn_workers[i]] = [unlearn_loader, unlearn_len]

    remain_workers = list(range(conf["no_models"]))

    wait_for_remove = []
    for i in range(len(remain_workers)):
        if remain_workers[i] in unlearn_workers:
            wait_for_remove.append(remain_workers[i])
        else:
            remain_workers[i] = int(remain_workers[i])
    for deleted in wait_for_remove:
        remain_workers.remove(deleted)


    global_epoch = 0
    have_recieved_model = []
    time_clock = 0
    uploaded_model = 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


    if conf["model_name"] == "resnet18":
        global_model = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "vgg16":
        global_model = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "CNN":
        global_model = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "LSTM":
        global_model = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
    else:
        pass
    global_model.load_state_dict(torch.load(unlearned_model))
    torch.save(global_model.state_dict(), folder_name + "/global_model_0.pt")


    start_time = time.time()


    for unlearn_worker in unlearn_workers:

        global_model = aggregate_model(global_model, have_recieved_model, conf, unlearn_worker)
        global_epoch += 1
        total_acc, total_loss = eval_model(global_model, eval_loader)
        this_time = time.time()
        print("Global Epoch ", global_epoch, "\t total loss: ", total_loss, " \t total acc: ", total_acc)
        with open('FedRecovery_'+conf["model_name"]+'_'+conf["type"]+'_acc_with'+'_alpha_'+str(conf["alpha"])+'.csv', mode='a+', newline='') as file:
            writer = csv.writer(file)

            writer.writerow([global_epoch, total_acc, total_loss, this_time - start_time])

        for unlearn_client_idx, unlearn_loader_set in unlearn_loader_list.items():
            total_acc, total_loss = eval_model(global_model, unlearn_loader_set[0])
            with open('FedRecovery_'+conf["model_name"]+'_'+conf["type"]+'_unlearn_acc_with'+'_alpha_'+str(conf["alpha"])+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)

                writer.writerow([unlearn_client_idx, global_epoch, total_acc, total_loss])

        torch.save(global_model.state_dict(), folder_name + "/global_model_"+str(global_epoch)+".pt")


if __name__ == "__main__":
    main()
