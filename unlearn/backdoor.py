import torch
import random
import time
import os
import json
import csv
from data_pre import get_dataset
import resnet_model
import argparse

global activate_amount, folder_name, result_name
activate_amount = 1
backdoor_trigger = torch.zeros((3, 5, 5))
backdoor_trigger[0, -2:, -2:] = 1.0
backdoor_trigger[1, -2:, -2:] = -1.0
backdoor_trigger[2, -2:, -2:] = -1.0
target_label = 6
poison_ratio = 0.5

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

    print("activate_amount:", activate_amount)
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

global global_poisoned_cache, has_saved_first_epoch
global_poisoned_cache = {
    'original_data': [],
    'poisoned_data': [],
    'original_labels': [],
    'poisoned_labels': [],
    'indices': []
}
has_saved_first_epoch = False

def inject_backdoor_samples(data, target, trigger, target_label, poison_ratio = 0.5):
    global global_poisoned_cache, has_saved_first_epoch
    device = data.device
    num_poison = int(poison_ratio * len(data))
    indices = torch.randperm(len(data))[:num_poison]
    poisoned_data = data.clone()
    poisoned_target = target.clone()
    for idx in indices:
        poisoned_data[idx, :, -5:, -5:] = trigger.to(device)
        poisoned_target[idx] = target_label

    if not has_saved_first_epoch:
        global_poisoned_cache['original_data'].append(data[indices].cpu())
        global_poisoned_cache['poisoned_data'].append(poisoned_data[indices].cpu())
        global_poisoned_cache['original_labels'].append(target[indices].cpu())
        global_poisoned_cache['poisoned_labels'].append(poisoned_target[indices].cpu())
        global_poisoned_cache['indices'].append(indices.cpu())

    return poisoned_data, poisoned_target

def replace_with_poisoned(data, target, poisoned_data, poisoned_labels):
    poisoned_batch = data.clone()
    poisoned_target = target.clone()
    for i in range(len(data)):
        for j in range(len(poisoned_data)):
            if torch.allclose(data[i].cpu(), poisoned_data[j]):
                poisoned_batch[i] = poisoned_data[j].to(data.device)
                poisoned_target[i] = poisoned_labels[j].to(target.device)
                break
    return poisoned_batch, poisoned_target

def train_model_with_backdoor(model, optimizer, data_loader, conf, seq, backdoor_trigger, target_label, is_attacker):
    global folder_name, global_poisoned_cache, has_saved_first_epoch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train()
    for e in range(conf["local_epochs"]):


        for batch_id, (data, target) in enumerate(data_loader):
            if is_attacker:

                data, target = inject_backdoor_samples(
                    data, target, backdoor_trigger, target_label, poison_ratio
                )


            else:
                pass
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = torch.nn.functional.cross_entropy(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=conf["clip"])
            optimizer.step()
            if batch_id % 10 == 0:
                print("\t \t Finish ", batch_id, "/", len(data_loader), "batches.")
        print("\t Client", seq, " finsh ", e, " epoches train! ")

        if e == 0 and is_attacker and not has_saved_first_epoch:
            for key in global_poisoned_cache:
                if isinstance(global_poisoned_cache[key], list):
                    global_poisoned_cache[key] = torch.cat(global_poisoned_cache[key])
            global_poisoned_cache.update({
                'trigger': backdoor_trigger.cpu(),
                'target_label': target_label,
                'poison_ratio': poison_ratio
            })
            torch.save(global_poisoned_cache, f'{result_name}/poisoned_samples.pt')
            total_saved = len(global_poisoned_cache['original_data'])
            print(f"Saved first epoch poisoned samples to '{result_name}/poisoned_samples.pt'")
            print(f"Total poisoned samples saved: {total_saved}")

            has_saved_first_epoch = True

    torch.save(model.state_dict(), folder_name + "/local_model_" + str(seq) + ".pt")

    return model

def test_backdoor_effectiveness(model, eval_loader, backdoor_trigger, target_label):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, _ in eval_loader:
            data = data.to(device)
            data[:, :, -5:, -5:] = backdoor_trigger.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += data.size(0)
            correct += (predicted == target_label).sum().item()

    backdoor_success_rate = 100 * correct / total
    print(f'Backdoor success rate: {backdoor_success_rate:.2f}%')
    return backdoor_success_rate

def main():
    global folder_name,result_name
    global activate_amount
    bs = 64
    llr = 0.01
    folder_name = f"./tmp/backdoor5_client_iid/0"
    os.makedirs(folder_name, exist_ok=True)
    result_name = f"./results5_client_iid"
    os.makedirs(result_name, exist_ok=True)


    parser = argparse.ArgumentParser(description='Federated Learning')
    args = parser.parse_args()
    with open(args.conf, 'r', encoding='utf-8') as f:
        conf = json.load(f)

    eval_loader, eval_loader_list = get_dataset("../data/", conf["type"], "s", conf, -1)
    workers = conf["no_models"]
    worker_conf = {}
    for i in range(workers):
        resource = 1
        print("Client ", i, " has ", resource, " resource.")
        time.sleep(0.1)
        train_loader, train_len, unused_loader = get_dataset("../data/", conf["type"], "c", conf, i)
        worker_conf[i] = [resource, train_loader, 0, 0, folder_name + "/global_model_0.pt", train_len]

    remain_clients = list(range(workers))
    activate_amount = int(conf["k"] * len(remain_clients))

    global_epoch = 0
    have_recieved_model = []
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
    torch.save(global_model.state_dict(), folder_name + "/global_model_0.pt")

    start_time = time.time()
    while global_epoch < conf["global_epochs"]:

        folder_name = f"./tmp/backdoor5_client_iid/"+str(global_epoch)
        os.makedirs(folder_name, exist_ok=True)

        active_client = [1]
        candidates = [0] + list(range(2, 10))
        active_client += random.sample(candidates, 4)
        for client_seq_number in remain_clients:
            if client_seq_number in active_client:
                print("\t Client ", client_seq_number, "start train!")
                train_loader = worker_conf[client_seq_number][1]
                using_train_model = worker_conf[client_seq_number][4]

                local_model = None
                if conf["model_name"] == "resnet18":
                    local_model = resnet_model.ResNet18(num=conf["CLASS_NUM"]).to(device)
                elif conf["model_name"] == "vgg16":
                    local_model = resnet_model.Vgg16(num=conf["CLASS_NUM"]).to(device)
                elif conf["model_name"] == "CNN":
                    local_model = resnet_model.CNN(num=conf["CLASS_NUM"]).to(device)
                elif conf["model_name"] == "LSTM":
                    local_model = resnet_model.LSTM(num=conf["CLASS_NUM"]).to(device)

                if local_model is not None:
                    local_model.load_state_dict(torch.load(using_train_model))
                    optimizer = torch.optim.SGD(local_model.parameters(), lr=conf['local_lr'], momentum=conf['local_momentum'], weight_decay=0.01)
                    is_attacker = (client_seq_number == 1)
                    local_model = train_model_with_backdoor(
                        local_model, optimizer, train_loader, conf, client_seq_number,
                        backdoor_trigger, target_label, is_attacker
                    )
                    gra = folder_name + "/local_model_" + str(client_seq_number) + ".pt"
                    have_recieved_model.append([client_seq_number, gra, worker_conf[client_seq_number][5]])
                    uploaded_model += 1

            else:
                print("Client ", client_seq_number, "keep training!")

        recieved_amount = len(have_recieved_model)
        print("Recieve ", recieved_amount, " models! \n")

        if recieved_amount < activate_amount:
            print("Waiting for enough models!")
        else:
            global_model = aggregate_model(global_model, have_recieved_model, conf, global_epoch)
            total_acc, total_loss = eval_model(global_model, eval_loader)
            this_time = time.time()
            print("Global Epoch ", global_epoch, "\t total loss: ", total_loss, " \t total acc: ", total_acc)
            with open(result_name+'/backdoor_'+conf["model_name"]+'_'+conf["type"]+'_acc_with'+'_alpha_'+str(conf["alpha"])+'_batch_'+str(bs)+'_lr_'+ str(llr) +'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([global_epoch, total_acc, total_loss, this_time - start_time])
            with open(result_name+'/backdoor_'+conf["model_name"]+'_'+conf["type"]+'_clientidx_with'+'_alpha_'+str(conf["alpha"])+'_batch_'+str(bs)+'_lr_'+ str(llr)+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([global_epoch, active_client])
            backdoor_success_rate = test_backdoor_effectiveness(global_model, eval_loader, backdoor_trigger, target_label)
            with open(result_name+'/backdoor_'+conf["model_name"]+'_'+conf["type"]+'_backdoor_success_rate_with'+'_alpha_'+str(conf["alpha"])+'_batch_'+str(bs)+'_lr_'+ str(llr)+'.csv', mode='a+', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([global_epoch, backdoor_success_rate])
            have_recieved_model = have_recieved_model[activate_amount:]
            torch.save(global_model.state_dict(), folder_name + "/global_model_"+str(global_epoch)+".pt")
            for client_seq_number in range(workers):
                worker_conf[client_seq_number][4] = folder_name + '/global_model_'+str(global_epoch)+'.pt'
        global_epoch += 1


if __name__ == "__main__":
    main()
