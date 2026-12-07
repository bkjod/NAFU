from torchvision import datasets, transforms
import numpy as np
import torch
import random
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from torch.utils.data import DataLoader, SubsetRandomSampler


class NumericImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        classes = [entry.name for entry in os.scandir(directory) if entry.is_dir()]
        classes.sort(key=int if all(name.isdecimal() for name in classes) else str)
        return classes, {name: index for index, name in enumerate(classes)}


@lru_cache(maxsize=1)
def imagenet_datasets(root):
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.ToTensor(),
        normalize,
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    return (
        NumericImageFolder(root / "train", train_transform),
        NumericImageFolder(root / "val", val_transform),
    )


def dirichlet_partition(label_to_indices, conf):
    proportions = np.random.dirichlet(
        [conf["alpha"]] * conf["no_models"], len(label_to_indices)
    )
    partition = {}
    for label, indices in label_to_indices.items():
        counts = np.rint(proportions[label] * len(indices)).astype(int)
        cuts = counts.cumsum()[:-1]
        partition[label] = [chunk.tolist() for chunk in np.split(indices, cuts)]
    return partition


def imagenet_partition_path(conf):
    filename = (
        f"data_partition_with_HeteroDiri_dataset_{conf['type']}_"
        f"{conf['alpha']}_and_{conf['no_models']}_models.pt"
    )
    return Path(conf.get("partition_file", filename)).resolve()


def prepare_imagenet_partition(conf):
    path = imagenet_partition_path(conf)
    if not path.exists():
        train_dataset, _ = imagenet_datasets(Path(conf["imagenet_root"]).resolve())
        label_to_indices = defaultdict(list)
        for index, label in enumerate(train_dataset.targets):
            label_to_indices[label].append(index)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dirichlet_partition(label_to_indices, conf), path)


@lru_cache(maxsize=1)
def load_imagenet_partition(path):
    return torch.load(path, map_location="cpu")


def get_imagenet_dataset(conf, roll, user_id):
    train_dataset, val_dataset = imagenet_datasets(Path(conf["imagenet_root"]).resolve())
    loader_options = {
        "num_workers": conf.get("num_workers", 0),
        "pin_memory": torch.cuda.is_available(),
    }
    if roll == "s":
        return DataLoader(val_dataset, batch_size=conf["eval_batch_size"], **loader_options), {}
    partition = load_imagenet_partition(imagenet_partition_path(conf))
    indices = [index for clients in partition.values() for index in clients[user_id]]
    train_loader = DataLoader(
        train_dataset,
        batch_size=conf["batch_size"],
        sampler=SubsetRandomSampler(indices),
        drop_last=True,
        **loader_options,
    )
    return train_loader, len(indices)


def get_dataset(dir, name, roll, conf, user_id):
    if name == "imagenet-1k":
        return get_imagenet_dataset(conf, roll, user_id)

    pin = torch.cuda.is_available()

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


    if roll == "s":
        label_to_indices = {}
        eval_loader_list = {}

        for i in range(len(eval_dataset)):
            label = eval_dataset.targets[i]
            if label not in label_to_indices:
                label_to_indices[label] = []
            if len(label_to_indices[label]) < conf.get("server_eval_size", 1):
                label_to_indices[label].append(i)


        for label, indices in label_to_indices.items():
            eval_loader_label = torch.utils.data.DataLoader(eval_dataset,batch_size=conf["batch_size"],pin_memory = pin,
                                sampler=torch.utils.data.sampler.SubsetRandomSampler(indices))
            eval_loader_list[label] = eval_loader_label
        eval_loader = torch.utils.data.DataLoader(eval_dataset,batch_size=conf["batch_size"],shuffle=True, drop_last=True,pin_memory = pin)
        return eval_loader, eval_loader_list
    else:
        if user_id == 0:
            if conf["redistribution"] == "y":
                unused_label_to_indices = []
                label_to_indices = {}
                eval_loader_list = {}

                for i in range(len(train_dataset)):
                    label = int(train_dataset.targets[i])
                    if label not in label_to_indices:
                        label_to_indices[label] = []
                    label_to_indices[label].append(i)

                Data_partition = {}
                if conf["non_iid"] == "HeteroDiri":
                    Data_partition = dirichlet_partition(label_to_indices, conf)
                elif conf["non_iid"] == "Shards":
                    squence_indeices = []
                    for label, indices in label_to_indices.items():
                        for i in indices:
                            squence_indeices.append(i)

                    squence = list(range(len(squence_indeices)))

                    step = int(len(squence)/(conf["no_models"] * conf["alpha"]))
                    shards = [squence[i:i+step] for i in range(0,len(squence),step)]

                    len_shards = list(range(len(shards)))

                    for i in range(conf["no_models"]):
                        id = random.sample(len_shards, conf["alpha"])
                        i_data = []
                        for j in range(conf["alpha"]):
                            i_data += shards[id[j]]
                            len_shards.remove(id[j])
                        s_data = []
                        for s in i_data:
                            s_data.append(squence_indeices[s])
                        Data_partition[i] = s_data

                elif conf["non_iid"] == "QuanSkew":
                    labels = list(range(len(label_to_indices)))

                    for i in range(conf["no_models"]):
                        client_labels = random.sample(labels, int(conf["alpha"]*len(labels)))
                        client_data = []
                        for cl in client_labels:
                            client_data += label_to_indices[cl]

                        Data_partition[i] = client_data
                elif conf["non_iid"] == "Unbalance_Diri":
                    n_class = conf["CLASS_NUM"]
                    partition = np.random.dirichlet([1]*n_class, 1)
                    a = partition[0]
                    ma = max(a)
                    diri_data = []
                    for i in range(n_class):
                        diri_data.append(int((a[i]/ma)*len(label_to_indices[i])))
                    y0 = np.random.lognormal(0, conf["alpha"], conf["no_models"])
                    s = sum(diri_data)/sum(y0)
                    y = y0*s

                    point_indices = [0]*n_class
                    Data_partition = []
                    for i in range(conf["no_models"]):
                        n_label = []
                        c_partition = []
                        data_indices = []
                        for j in range(n_class):
                            n = int(a[j]*y[i])
                            n_label.append(n)
                            c_partition.append([point_indices[j],point_indices[j]+n])
                            point_indices[j] += n
                            data_indices += label_to_indices[j][c_partition[j][0]: c_partition[j][1]]
                        Data_partition.append(data_indices)

                elif conf["non_iid"] == "iid":
                    Data_partition = []
                    for i in range(conf["no_models"]):
                        labels = list(range(len(label_to_indices)))
                        data_indices = []
                        for cl in labels:
                            data_indices += random.sample(list(range(0, len(label_to_indices[label]))), int(conf["alpha"]*len(label_to_indices[label])))
                        Data_partition.append(data_indices)
                    else:
                        pass

                torch.save(Data_partition, "./data_partition_with_"+conf["non_iid"]+"_dataset_"+str(conf["type"])+"_"+str(conf["alpha"])+"_and_"+str(conf["no_models"])+"_models.pt")
            else:

                Data_partition = torch.load("./data_partition_with_"+conf["non_iid"]+"_dataset_"+str(conf["type"])+"_"+str(conf["alpha"])+"_and_"+str(conf["no_models"])+"_models.pt")
        else:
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

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=conf["batch_size"], pin_memory = pin,drop_last=True,
                                    sampler=torch.utils.data.sampler.SubsetRandomSampler(train_indices))


        return train_loader, len(train_indices)
