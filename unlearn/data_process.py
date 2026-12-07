from torchvision import datasets, transforms
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import json
import os
from PIL import Image
from collections import defaultdict
import resnet_model

def collect_layer_outputs_and_gradients(model, data, target):
    """
    return:
    {
        'layer1.conv': {
            'output': tensor,
            'gradient': tensor
        },
        ...
    }
    """
    layer_info = defaultdict(dict)
    hooks = []

    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).float()
    if isinstance(target, (int, np.integer)):
        target = torch.tensor([target], dtype=torch.long)

    if data.dim() == 3:
        data = data.unsqueeze(0)
    data = data.to(next(model.parameters()).device)
    target = target.to(next(model.parameters()).device)

    def forward_hook(name):
        def hook(module, input, output):
            layer_info[name]['output'] = output.detach()
        return hook

    def backward_hook(name):
        def hook(module, grad_input, grad_output):
            if grad_output[0] is not None:
                layer_info[name]['gradient'] = grad_output[0].detach().clone()
            else:
                layer_info[name]['gradient'] = torch.zeros_like(module.weight)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(forward_hook(name)))
            hooks.append(module.register_full_backward_hook(backward_hook(name)))

    output = model(data)
    loss = torch.nn.functional.cross_entropy(output, target)

    model.zero_grad()
    if loss.requires_grad:
        loss.backward(retain_graph=True)

    for hook in hooks:
        hook.remove()

    return layer_info, output, loss.item()

def mkdir(path):

	folder = os.path.exists(path)

	if not folder:
		os.makedirs(path)


def proc_dataset(dir, name, conf, user_id):
    mkdir("./unlearning_idx")
    if torch.cuda.is_available():
        pin = True
    else:
        pin = False

    resample_unlearnig_data = conf["resample"]


    if name == 'mnist':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_dataset = datasets.EMNIST(dir, train=True, download=True, transform=transform_train,split = 'byclass' )
        eval_dataset = datasets.EMNIST(dir, train=False, transform=transform_test,split = 'byclass' )
    elif name == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_dataset = datasets.CIFAR10(dir, train=True, download=True, transform=transform_train)
        eval_dataset = datasets.CIFAR10(dir, train=False, transform=transform_test)
    elif name == 'cifar100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_dataset = datasets.CIFAR100(dir, train=True, download=True, transform=transform_train)
        eval_dataset = datasets.CIFAR100(dir, train=False, transform=transform_test)

    Data_partition = torch.load("./data_partition_with_"+conf["non_iid"]+"_dataset_"+str(conf["type"])+"_"+str(conf["alpha"])+"_and_"+str(conf["no_models"])+"_models.pt")

    train_indices = []
    if conf["non_iid"] == "HeteroDiri":
        for label, indices in Data_partition.items():
            train_indices += indices[user_id]
    elif conf["non_iid"] == "Shards":
        train_indices = Data_partition[user_id]
    elif conf["non_iid"] == "QuanSkew":
        train_indices = Data_partition[user_id]
    elif conf["non_iid"] == "Unbalance_Diri":
        train_indices = Data_partition[user_id]
    elif conf["non_iid"] == "iid":
        train_indices = Data_partition[user_id]
    else:
        pass

    if resample_unlearnig_data == "y":
        remain_indices = random.sample(train_indices, int((1-conf["unlearn_sample_rate"])*len(train_indices)))
        torch.save(remain_indices, "./unlearning_idx/remain_indices_"+str(user_id)+".pt")

    remain_indices = torch.load("./unlearning_idx/remain_indices_"+str(user_id)+".pt")
    temp_remain = remain_indices.copy()
    unlearn_indices = [x for x in train_indices if x not in temp_remain or temp_remain.remove(x)]
    torch.save(unlearn_indices, "./unlearning_idx/unlearn_indices_"+str(user_id)+".pt")
    remain_loader = torch.utils.data.DataLoader(train_dataset, batch_size=conf["batch_size"], pin_memory = pin,drop_last=True,
                                    sampler=torch.utils.data.sampler.SubsetRandomSampler(remain_indices))
    unlearn_loader = torch.utils.data.DataLoader(train_dataset, batch_size=conf["batch_size"], pin_memory = pin,drop_last=True,
                                    sampler=torch.utils.data.sampler.SubsetRandomSampler(unlearn_indices))
    return remain_loader, len(remain_indices), unlearn_loader, len(unlearn_indices)

def proc_dataset_class(dir, name, conf, user_id):

    mkdir("./unlearning_idx")
    if torch.cuda.is_available():
        pin = True
    else:
        pin = False

    resample_unlearnig_data = conf["resample"]

    if resample_unlearnig_data == "y":
        if name == 'mnist':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_test = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])

            train_dataset = datasets.EMNIST(dir, train=True, download=True, transform=transform_train,split = 'byclass' )
            eval_dataset = datasets.EMNIST(dir, train=False, transform=transform_test,split = 'byclass' )
        elif name == 'cifar10':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])

            train_dataset = datasets.CIFAR10(dir, train=True, download=True, transform=transform_train)
            eval_dataset = datasets.CIFAR10(dir, train=False, transform=transform_test)
        elif name == 'cifar100':
            transform_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])

            train_dataset = datasets.CIFAR100(dir, train=True, download=True, transform=transform_train)
            eval_dataset = datasets.CIFAR100(dir, train=False, transform=transform_test)

        Data_partition = torch.load("./data_partition_with_"+conf["non_iid"]+"_dataset_"+str(conf["type"])+"_"+str(conf["alpha"])+"_and_"+str(conf["no_models"])+"_models.pt")

        train_indices = []
        if conf["non_iid"] == "HeteroDiri":
            for label, indices in Data_partition.items():
                train_indices += indices[user_id]
        elif conf["non_iid"] == "Shards":
            train_indices = Data_partition[user_id]
        elif conf["non_iid"] == "QuanSkew":
            train_indices = Data_partition[user_id]
        elif conf["non_iid"] == "Unbalance_Diri":
            train_indices = Data_partition[user_id]
        elif conf["non_iid"] == "iid":
            train_indices = Data_partition[user_id]
        else:
            pass

        label_to_indices = {}
        remain_indices = []
        unlearn_indices = []
        for i in train_indices:
            label = int(train_dataset.targets[i])
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(i)

        unlearn_class = conf["unlearn_class"].split(",")
        for i in range(len(unlearn_class)):
            unlearn_class[i] = int(unlearn_class[i])
        for l, idx in label_to_indices.items():
            if l in unlearn_class:
                unlearn_indices += idx
            else:
                remain_indices += idx
        torch.save(remain_indices, "./unlearning_idx/remain_indices_"+str(user_id)+".pt")
        torch.save(unlearn_indices, "./unlearning_idx/unlearn_indices_"+str(user_id)+".pt")
    remain_indices = torch.load("./unlearning_idx/remain_indices_"+str(user_id)+".pt")

    remain_loader = torch.utils.data.DataLoader(train_dataset, batch_size=conf["batch_size"], pin_memory = pin,drop_last=True,
                                    sampler=torch.utils.data.sampler.SubsetRandomSampler(remain_indices))
    unlearn_loader = torch.utils.data.DataLoader(train_dataset, batch_size=len(unlearn_indices), pin_memory = pin,drop_last=True,
                                    sampler=torch.utils.data.sampler.SubsetRandomSampler(unlearn_indices))
    return remain_loader, len(remain_indices), unlearn_loader, len(unlearn_indices)

class Mydataset(torch.utils.data.Dataset):
    def __init__(self, gradients, parameters, output, loss,label,target):
        self.gradients = gradients
        self.parameters = parameters
        self.loss = loss
        self.label = label
        self.output = output
        self.target = target
        self.idx = list()
        for item in range(len(gradients)):
            self.idx.append(item)
        pass

    def __getitem__(self, index):
        gradients = self.gradients[index]
        parameters = self.parameters[index]
        loss = self.loss[index]
        label = self.label[index]
        output = self.output[index]
        target = self.target[index]

        return gradients, parameters, loss, label, output, target

    def __len__(self):
        return len(self.idx)

def generate_overlap_dataset(model, dir, name, conf, user_id, target_user_id, T=20):
    mkdir("./unlearning_idx")
    if torch.cuda.is_available():
        pin = True
    else:
        pin = False

    if name == 'mnist':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_dataset = datasets.EMNIST(dir, train=True, download=True, transform=transform_train,split = 'byclass' )
        eval_dataset = datasets.EMNIST(dir, train=False, transform=transform_test,split = 'byclass' )
    elif name == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_dataset = datasets.CIFAR10(dir, train=True, download=True, transform=transform_train)
        eval_dataset = datasets.CIFAR10(dir, train=False, transform=transform_test)
    elif name == 'cifar100':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_dataset = datasets.CIFAR100(dir, train=True, download=True, transform=transform_train)
        eval_dataset = datasets.CIFAR100(dir, train=False, transform=transform_test)

    Data_partition = torch.load("./data_partition_with_"+conf["non_iid"]+"_dataset_"+str(conf["type"])+"_"+str(conf["alpha"])+"_and_"+str(conf["no_models"])+"_models.pt")
    unlearn_indices = torch.load("./unlearning_idx/unlearn_indices_"+str(target_user_id)+".pt")
    train_indices_owned = []
    train_indices_target = []

    if conf["non_iid"] == "HeteroDiri":
        for label, indices in Data_partition.items():
            indices_owned += indices[user_id]
            indices_target += indices[target_user_id]
    elif conf["non_iid"] == "Shards":
        indices_owned = Data_partition[user_id]
        indices_target = Data_partition[target_user_id]
    elif conf["non_iid"] == "QuanSkew":
        indices_owned = Data_partition[user_id]
        indices_target = Data_partition[target_user_id]
    elif conf["non_iid"] == "Unbalance_Diri":
        indices_owned = Data_partition[user_id]
        indices_target = Data_partition[target_user_id]
    elif conf["non_iid"] == "iid":
        indices_owned = Data_partition[user_id]
        indices_target = Data_partition[target_user_id]
    else:
        pass

    train_indices_owned = random.sample(indices_owned, int(2*conf["overlap_size"]*len(indices_owned)))
    train_indices_target = random.sample(indices_target, int(conf["overlap_size"]*len(indices_target)))
    print(len(train_indices_owned), len(train_indices_target))
    eval_indices = list(range(len(eval_dataset)))
    eval_indices = random.sample(eval_indices, int(conf["overlap_size"]*len(eval_indices)))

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

    print("Load Attack Dataset")
    attack_dataset = torch.load("./attack_dataset.pth")

    train_loader = torch.utils.data.DataLoader(attack_dataset,
        batch_size=10, drop_last=True,shuffle=True)

    print("Prepare For Evaluation Dataset")
    train_indices_owned = random.sample(indices_owned, 50)
    train_indices_target = random.sample(unlearn_indices, 50)
    print(len(train_indices_owned), len(train_indices_target))
    test_gradients = []
    test_parameters = []
    test_loss = []
    test_label = []
    test_output = []
    test_data_y = []
    total_sample_account = 0

    for idx in train_indices_owned:
        total_sample_account += 1
        data_x, target = train_dataset[idx]
        model_path = model

        if isinstance(data_x, torch.Tensor):
            data_x = data_x.unsqueeze(0).to(device)
        else:
            data_x = transform_train(data_x).unsqueeze(0).to(device)
        print("\t Sampling Evaluation Data in Existed Dataset: ", total_sample_account, idx, "of ", len(train_indices_owned))
        for i in range(100, 200, T):
            if i + T < 200:
                model_path = model_path.replace(str(i), str(i+T))
            else:
                model_path = model_path.replace(str(180), str(199))
            global_model.load_state_dict(torch.load(model_path))
            layer_info, output, loss = collect_layer_outputs_and_gradients(global_model, data_x, target)
            gradients = []
            parameters = []
            for name in layer_info.keys():
                grad = layer_info[name]['gradient'].to(device)
                param = layer_info[name]['output'].to(device)
                gradients.append(grad)
                parameters.append(param)

            test_gradients.append(gradients)
            test_parameters.append(parameters)
            test_output.append(output.cpu().detach())
            test_loss.append(loss)
            test_label.append(train_dataset.targets[idx])
            test_data_y.append(0)

    for idx in train_indices_target:
        data_x, target = train_dataset[idx]
        model_path = model

        if isinstance(data_x, torch.Tensor):
            data_x = data_x.unsqueeze(0).to(device)
        else:
            data_x = transform_train(data_x).unsqueeze(0).to(device)
        print("\t Sampling Evaluation Data in Not Existed Dataset: ", idx, "of ", len(train_indices_target))
        for i in range(100, 200, T):
            if i + T < 200:
                model_path = model_path.replace(str(i), str(i+T))
            else:
                model_path = model_path.replace(str(180), str(199))
            global_model.load_state_dict(torch.load(model_path))
            layer_info, output, loss = collect_layer_outputs_and_gradients(global_model, data_x, target)
            gradients = []
            parameters = []
            for name in layer_info.keys():
                grad = layer_info[name]['gradient'].to(device)
                param = layer_info[name]['output'].to(device)
                gradients.append(grad)
                parameters.append(param)

            test_gradients.append(gradients)
            test_parameters.append(parameters)
            test_output.append(output.cpu().detach())
            test_loss.append(loss)
            test_label.append(train_dataset.targets[idx])
            test_data_y.append(1)

    test_output = torch.stack([t.squeeze(0) for t in test_output], dim=0)
    test_loss = torch.tensor(test_loss, dtype=torch.float32).unsqueeze(1)
    test_label = torch.tensor(test_label, dtype=torch.long)
    test_data_y = torch.tensor(test_data_y, dtype=torch.long)


    eval_dataset = Mydataset(test_gradients,
        test_parameters, test_output, test_loss,test_label,test_data_y)

    print("Save Evaluation Dataset")
    torch.save(eval_dataset, "./eval_dataset.pth")

    print("Load Evaluation Dataset")
    eval_dataset = torch.load("./eval_dataset.pth")

    test_loader = torch.utils.data.DataLoader(eval_dataset,
        batch_size=10, drop_last=True,shuffle=True)

    return train_loader, test_loader

if __name__ == "__main__":
    import json
    import time
    with open("conf.json", 'r', encoding='utf-8') as f:
        conf = json.load(f)

