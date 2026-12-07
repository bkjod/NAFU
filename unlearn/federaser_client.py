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

def mkdir(path):

	folder = os.path.exists(path)

	if not folder:
		os.makedirs(path)


global folder_name


global activate_amount
activate_amount = 1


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


def aggregate_model(global_model, recieved_model, conf, e):
    global activate_amount
    global folder_name
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    active_recieved = recieved_model[:activate_amount]

    niid=conf["non_iid"]
    ulindex=conf["unlearning_seq"]


    global_gradient = global_model.state_dict()
    for name, data in global_gradient.items():
        global_gradient[name] = torch.zeros_like(data).to(device).float()
    if conf["model_name"] == "resnet18":
        gra = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
        history_gradient = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "vgg16":
        gra = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
        history_gradient = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "CNN":
        gra = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
        history_gradient = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "LSTM":
        gra = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
        history_gradient = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
    else:
        pass

    total_agg_size = 0
    for gra_way in active_recieved:
        total_agg_size += gra_way[2]

    for name, data in global_model.state_dict().items():
        for gra_way in active_recieved:
            history_gradient.load_state_dict(torch.load(gra_way[1].replace(f"./federaser_{niid}_{ulindex}",f"./pre_train_{niid}/"+str(e))))
            gra.load_state_dict(torch.load(gra_way[1]))
            gra_state = gra.state_dict()
            scale_norm = 0
            direction = 0
            if len(gra_state[name].shape) > 1:
                direction = torch.norm(gra_state[name], dim=1, keepdim=True)
                direction = gra_state[name]/direction
                scale_norm = torch.norm(history_gradient.state_dict()[name], dim=1, keepdim=True)
                update_layer = scale_norm * direction
            else:
                update_layer = gra_state[name]
            update_layer = update_layer * (gra_way[2]/total_agg_size)
            global_gradient[name] += update_layer
        if data.type() != global_gradient[name].type():
            global_gradient[name] = torch.round(global_gradient[name]).to(torch.int64)
        else:
            pass

        data.copy_(global_gradient[name])

    return global_model


def train_model(model, optimizer, data_loader, conf, seq):
    global folder_name
    niid=conf["non_iid"]
    ulindex=conf["unlearning_seq"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train()
    gra_dict = {}
    for name, data in model.state_dict().items():
        gra_dict[name] = model.state_dict()[name].clone()

    for e in range(conf["local_epochs"]):
        for batch_id, batch in enumerate(data_loader):
            data, target = batch
            if torch.cuda.is_available():
                data = data.to(device)
                target = target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = torch.nn.functional.cross_entropy(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=conf["clip"])
            optimizer.step()

            if batch_id % 10 == 0:
                print("\t \t Finish ", batch_id, "/", len(data_loader), "batches.")

        print("\t Client", seq, " finsh ", e, " epoches train! ")

    torch.save(model.state_dict(), f"./federaser_{niid}_{ulindex}/local_model_" + str(seq) + ".pt")

    return model


def main():
    global activate_amount
    global folder_name


    parser = argparse.ArgumentParser(description='Federated Learning')
    parser.add_argument('-c', '--conf', dest='conf')
    parser.add_argument('-s', '--start_model', dest='start_model')
    args = parser.parse_args()
    with open(args.conf, 'r', encoding='utf-8') as f:
        conf = json.load(f)

    niid=conf["non_iid"]
    ulindex=conf["unlearning_seq"]
    folder_name = f"./federaser_{niid}_{ulindex}/0"
    os.makedirs(folder_name, exist_ok=True)

    unlearned_model = f"./{niid}_global_model_0.pt"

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

    worker_conf = {}

    for i in range(len(remain_workers)):
        resource = 1
        print("Client ", remain_workers[i], " has ", resource, " resource.")
        time.sleep(0.1)
        train_loader, train_len = get_dataset("../data/", conf["type"], "c", conf, remain_workers[i])
        worker_conf[remain_workers[i]] = [resource, train_loader, 0, 0, folder_name + "/global_model_0.pt", train_len]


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


    if niid=="iid":
        name = f"PreTrain_resnet18_cifar10_clientidx_with_alpha_0.15{niid}.csv"
    else:
        name = f"PreTrain_resnet18_cifar10_clientidx_with_alpha_0.1{niid}.csv"

    csv_reader = csv.reader(open(name))
    client_idx = {}
    for row in csv_reader:
        epochs=int(row[0])
        client_str = row[1].replace("[","").replace("]","").strip().split(",")
        client_list = []
        for s in client_str:
            client_id = int(s)
            if client_id not in unlearn_workers:
                client_list.append(client_id)
        client_idx[epochs]=client_list


    start_time = time.time()
    while global_epoch < conf["retrain_epochs"]:
        folder_name = f"./federaser_{niid}_{ulindex}/"+str(global_epoch)
        mkdir(folder_name)

        print("\nGlobal Epoch ", global_epoch, " Starts! \n")


        active_client = client_idx[global_epoch]
        activate_amount = len(client_idx[global_epoch])


        for client_seq_number in remain_workers:

            if client_seq_number in active_client:

                print("\t Client ", client_seq_number, "start train!")

                train_loader = worker_conf[client_seq_number][1]
                using_train_model =  worker_conf[client_seq_number][4]
                if conf["model_name"] == "resnet18":
                    local_model = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
                elif conf["model_name"] == "vgg16":
                    local_model = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
                elif conf["model_name"] == "CNN":
                    local_model = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
                elif conf["model_name"] == "LSTM":
                    local_model = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
                else:
                    pass
                local_model.load_state_dict(torch.load(using_train_model))


                optimizer = torch.optim.SGD(local_model.parameters(), lr=conf['local_lr'], momentum=conf['local_momentum'])
                local_model = train_model(local_model, optimizer, train_loader, conf, client_seq_number)

                print("Client ", client_seq_number, "finish train and upload gradient!")
                gra =  f"./federaser_{niid}_{ulindex}/local_model_" + str(client_seq_number) + ".pt"
                have_recieved_model.append([client_seq_number, gra, worker_conf[client_seq_number][5]])
                uploaded_model += 1

            else:
                print("Client ", client_seq_number, "keep training!")

        recieved_amount = len(have_recieved_model)
        print("\nUsing ", time_clock, " time clocks and recieve ", recieved_amount, " models! \n")

        time.sleep(0.1)

        if recieved_amount < activate_amount:
            print("Waiting for enough models! Need ", activate_amount, ", but recieved ", recieved_amount)
        else:
            print("Having recieved enough models. Need ", activate_amount, ", and recieved ", recieved_amount)

            global_model = aggregate_model(global_model, have_recieved_model, conf, global_epoch)


            total_acc, total_loss = eval_model(global_model, eval_loader)
            this_time = time.time()
            print("Global Epoch ", global_epoch, "\t total loss: ", total_loss, " \t total acc: ", total_acc)
            with open('FedEraser_'+conf["model_name"]+'_'+conf["type"]+'_acc_with'+'_alpha_'+str(conf["alpha"])+conf["non_iid"]+"_ulclient_"+ulindex+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)

                writer.writerow([global_epoch, total_acc, total_loss, this_time - start_time])

            with open('FedEraser_'+conf["model_name"]+'_'+conf["type"]+'_clientidx_with'+'_alpha_'+str(conf["alpha"])+conf["non_iid"]+"_ulclient_"+ulindex+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)

                writer.writerow([global_epoch, active_client])

            for unlearn_client_idx, unlearn_loader_set in unlearn_loader_list.items():
                total_acc, total_loss = eval_model(global_model, unlearn_loader_set[0])
                with open('FedEraser_'+conf["model_name"]+'_'+conf["type"]+'_unlearn_acc_with'+'_alpha_'+str(conf["alpha"])+conf["non_iid"]+"_ulclient_"+ulindex+'.csv', mode='a+', newline='') as file:
                    writer = csv.writer(file)

                    writer.writerow([unlearn_client_idx, global_epoch, total_acc, total_loss])

            have_recieved_model = have_recieved_model[activate_amount:]
            torch.save(global_model.state_dict(), folder_name + "/global_model_"+str(global_epoch)+".pt")


            for client_seq_number in remain_workers:
                worker_conf[client_seq_number][4] = folder_name + '/global_model_'+str(global_epoch)+'.pt'

        global_epoch += 1
        time.sleep(0.1)

if __name__ == "__main__":
    main()
