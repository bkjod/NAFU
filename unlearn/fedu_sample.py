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
import torchvision
import torch
from torch import nn
import csv

def mkdir(path):

	folder = os.path.exists(path)

	if not folder:
		os.makedirs(path)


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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    active_recieved = recieved_model[:activate_amount]

    global_gradient = global_model.state_dict()
    for name, data in global_gradient.items():
        global_gradient[name] = torch.zeros_like(data).to(device).float()
    if conf["model_name"] == "resnet18":
        gra = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "vgg16":
        gra = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "CNN":
        gra = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
    elif conf["model_name"] == "LSTM":
        gra = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)
    else:
        pass

    total_agg_size = 0
    for gra_way in active_recieved:
        total_agg_size += gra_way[2]

    for name, data in global_model.state_dict().items():
        for gra_way in active_recieved:
            gra.load_state_dict(torch.load(gra_way[1]))
            gra_state = gra.state_dict()
            update_layer = gra_state[name] * (gra_way[2]/total_agg_size)
            global_gradient[name] += update_layer

        if data.type() != global_gradient[name].type():
            global_gradient[name] = torch.round(global_gradient[name]).to(torch.int64)
        else:
            pass
        data.copy_(global_gradient[name])

    return global_model


def train_model(model, optimizer, data_loader, conf, seq):
    global folder_name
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

    torch.save(model.state_dict(), "./fedu/"+str(conf["unlearn_sample_rate"])+"/local_model_" + str(seq) + ".pt")


    return model


def iaf_u(model, data_loader, unlearn_loader, conf, seq):
    global folder_name

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005*conf['local_lr'])
    gra_dict = {}
    for name, data in model.state_dict().items():
        gra_dict[name] = model.state_dict()[name].clone()

    criterion_ce = torch.nn.CrossEntropyLoss()
    for e in range(conf["local_epochs"]):
        for batch_id, (batch1, batch2) in enumerate(zip(data_loader, unlearn_loader)):
            remain_data, remain_target = batch1
            unlearn_data, unlearn_target = batch2
            if torch.cuda.is_available():
                remain_data = remain_data.to(device)
                unlearn_data = unlearn_data.to(device)
                remain_target = remain_target.to(device)
                unlearn_target = unlearn_target.to(device)

            local_unlearn_logits = model(unlearn_data)
            local_remain_logits  = model(remain_data)

            loss_remain = criterion_ce(local_remain_logits, remain_target)

            loss_unlearn = -criterion_ce(local_unlearn_logits, unlearn_target)

            prob_unlearn = torch.softmax(local_unlearn_logits, dim=1)
            log_prob_unlearn = torch.log_softmax(local_unlearn_logits, dim=1)
            entropy_unlearn = -torch.mean(torch.sum(prob_unlearn * log_prob_unlearn, dim=1))

            prob_remain = torch.softmax(local_remain_logits, dim=1)
            kl_unlearn_remain = torch.nn.functional.kl_div(
                log_prob_unlearn, prob_remain, reduction='batchmean'
            )

            loss = 0.001 * loss_remain + 0.001 * loss_unlearn + 0.001 * entropy_unlearn

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_id % 10 == 0:
                print("\t \t Finish ", batch_id, "/", len(data_loader), "batches.")

        print("\t Client", seq, " finsh ", e, " epoches train! ")

    torch.save(model.state_dict(), "./fedu/"+str(conf["unlearn_sample_rate"])+"/local_model_" + str(seq) + ".pt")

    acc, loss = eval_model(model, unlearn_loader)

    return model, acc


def iaf_u_test(model, data_loader, unlearn_loader, conf, seq):
    global folder_name

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train()
    gra_dict = {}
    for name, data in model.state_dict().items():
        gra_dict[name] = model.state_dict()[name].clone()

    criterion_ce = torch.nn.CrossEntropyLoss()
    for e in range(conf["local_epochs"]):
        for batch_id, batch in enumerate(data_loader):
            data, target = batch
            if torch.cuda.is_available():
                data = data.to(device)
                target = target.to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=conf['local_lr'])
            optimizer.zero_grad()
            output = model(data)
            loss = torch.nn.functional.cross_entropy(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=conf["clip"])
            optimizer.step()

            if batch_id % 10 == 0:
                print("\t \t Finish ", batch_id, "/", len(data_loader), "batches.")

        print("\t Client", seq, " finsh ", e, " epoches train! ")

    torch.save(model.state_dict(), "./fedu/"+str(conf["unlearn_sample_rate"])+"/local_model_" + str(seq) + ".pt")

    torch.save(model.state_dict(), "./fedu/"+str(conf["unlearn_sample_rate"])+"/local_model_" + str(seq) + ".pt")

    acc, loss = eval_model(model, unlearn_loader)

    return model, acc


def verification(unlearn_list, c):
    unlearn_acc = unlearn_list[c][0]
    if np.mean(unlearn_acc) < 0.1:
        unlearn_list[c][1] += 1
    if unlearn_list[c][1] >= 8:
        return 1
    else:
        return 0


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

    global folder_name
    folder_name = "./fedu/"+str(conf["unlearn_sample_rate"])+"/0"
    mkdir(folder_name)


    unlearn_loader_list = {}
    unlearn_verify = {}
    unlearn_workers = conf["unlearning_seq"].split(",")
    for i in range(len(unlearn_workers)):
        unlearn_workers[i] = int(unlearn_workers[i])
        unlearn_verify[unlearn_workers[i]] = [[],0]
    remain_workers = range(conf["no_models"])
    worker_conf = {}

    for i in range(len(remain_workers)):
        resource = 1
        print("Client", remain_workers[i], " has ", resource, " resource.")
        time.sleep(0.1)
        if remain_workers[i] in unlearn_workers:
            train_loader, train_len, unlearn_loader, unlearn_size = data_process.proc_dataset("../data/", conf["type"], conf, remain_workers[i])
            unlearn_loader_list[remain_workers[i]] = [unlearn_loader, unlearn_size]
        else:
            train_loader, train_len = get_dataset("../data/", conf["type"], "c", conf, remain_workers[i])
        worker_conf[remain_workers[i]] = [resource, train_loader, 0, 0, folder_name + "/global_model_0.pt", train_len]


    activate_amount = int(len(remain_workers))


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

    while global_epoch < conf["retrain_epochs"]:
        folder_name = "./fedu/"+str(conf["unlearn_sample_rate"])+"/"+str(global_epoch)
        mkdir(folder_name)

        active_client = random.sample(remain_workers, activate_amount)

        print("\nGlobal Epoch ", global_epoch, " Starts! \n", activate_amount, active_client)

        for client_seq_number in active_client:

            if client_seq_number in unlearn_workers:

                print("\t Client ", client_seq_number, "start unlearning!")

                train_loader = worker_conf[client_seq_number][1]
                using_train_model =  worker_conf[client_seq_number][4]
                using_unlearn_loader = unlearn_loader_list[client_seq_number][0]
                using_unlearn_size = unlearn_loader_list[client_seq_number][1]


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


                local_model, unlearn_acc = iaf_u(local_model, train_loader, using_unlearn_loader, conf, client_seq_number)

                unlearn_verify[client_seq_number][0].append(unlearn_acc)

                print("Client ", client_seq_number, "finish train and upload gradient!")
                gra =   "./fedu/"+str(conf["unlearn_sample_rate"])+"/local_model_" + str(client_seq_number) + ".pt"
                have_recieved_model.append([client_seq_number, gra, worker_conf[client_seq_number][5]])
                uploaded_model += 1

            else:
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


                optimizer = torch.optim.SGD(local_model.parameters(), lr=0.1*conf['local_lr'], momentum=conf['local_momentum'])
                local_model = train_model(local_model, optimizer, train_loader, conf, client_seq_number)

                print("Client ", client_seq_number, "finish train and upload gradient!")
                gra =   "./fedu/"+str(conf["unlearn_sample_rate"])+"/local_model_" + str(client_seq_number) + ".pt"
                have_recieved_model.append([client_seq_number, gra, worker_conf[client_seq_number][5]])
                uploaded_model += 1

        recieved_amount = len(have_recieved_model)
        print("\nUsing ", time_clock, " time clocks and recieve ", recieved_amount, " models! \n")

        time.sleep(0.1)

        if recieved_amount < activate_amount:
            print("Waiting for enough models! Need ", activate_amount, ", but recieved ", recieved_amount)
        else:
            print("Having recieved enough models. Need ", activate_amount, ", and recieved ", recieved_amount)

            global_model = aggregate_model(global_model, have_recieved_model, conf, global_epoch)

            for client_seq_number in remain_workers:
                if client_seq_number in unlearn_workers:
                    if verification(unlearn_verify, client_seq_number) == 1:
                        unlearn_workers.remove(client_seq_number)


            total_acc, total_loss = eval_model(global_model, eval_loader)
            this_time = time.time()
            print("Global Epoch ", global_epoch, "\t total loss: ", total_loss, " \t total acc: ", total_acc)
            with open('FedU_Sample_'+conf["model_name"]+'_'+conf["type"]+'_'+str(conf["unlearn_sample_rate"])+'_acc_with'+'_alpha_'+str(conf["alpha"])+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)

                writer.writerow([global_epoch, total_acc, total_loss, this_time - start_time])

            with open('FedU_Sample_'+conf["model_name"]+'_'+conf["type"]+'_'+str(conf["unlearn_sample_rate"])+'_clientidx_with'+'_alpha_'+str(conf["alpha"])+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)

                writer.writerow([global_epoch, active_client])

            for unlearn_client_idx, unlearn_loader_set in unlearn_loader_list.items():
                print("\n Test the unlearned model on unlearned data: ", unlearn_client_idx, len(unlearn_loader_set[0]))
                total_acc, total_loss = eval_model(global_model, unlearn_loader_set[0])
                with open('FedU_Sample_'+conf["model_name"]+'_'+conf["type"]+'_'+str(conf["unlearn_sample_rate"])+'_unlearn_acc_with'+'_alpha_'+str(conf["alpha"])+'.csv', mode='a+', newline='') as file:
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
