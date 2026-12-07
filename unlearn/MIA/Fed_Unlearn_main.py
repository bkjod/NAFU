import torch
import torch.functional as F
import torch.nn as nn
import torch.optim as optim
import argparse
from torch.utils.data import DataLoader, Dataset
import copy
from sklearn.metrics import accuracy_score
import numpy as np
import time
import json

from model_initiation import model_init
from data_preprocess import data_init, data_init_with_shadow
from FL_base import global_train_once
from FL_base import fedavg
from FL_base import test

from FL_base import FL_Train, FL_Retrain
from Fed_Unlearn_base import unlearning, unlearning_without_cali, federated_learning_unlearning
from membership_inference import train_attack_model, attack

import resnet_model
from data_pre import get_dataset
import data_process


class Arguments():
    def __init__(self):

        self.N_total_client = 10
        self.N_client = 3
        self.data_name = 'cifar10'
        self.global_epoch = 20

        self.local_epoch = 10


        self.local_batch_size = 64
        self.local_lr = 0.005

        self.test_batch_size = 64
        self.seed = 1
        self.save_all_model = True
        self.cuda_state = torch.cuda.is_available()
        self.use_gpu = True
        self.train_with_test = False


        self.unlearn_interval= 1
        self.forget_client_idx = 1
        self.if_retrain = False
        self.if_unlearning = False
        self.forget_local_epoch_ratio = 0.5
        self.forget_loader = 0

def Federated_Unlearning():
    """Step 1.Set the parameters for Federated Unlearning"""
    FL_params = Arguments()
    torch.manual_seed(FL_params.seed)
    print(60*'=')
    print("Step1. Federated Learning Settings \n We use dataset: "+FL_params.data_name+(" for our Federated Unlearning experiment.\n"))


    print(60*'=')
    print("Step2. Client data loaded, testing data loaded!!!\n       Initial Model loaded!!!")
    client_all_loaders, test_loader = data_init(FL_params)
    parser = argparse.ArgumentParser(description='Federated Learning')
    parser.add_argument('-c', '--conf', dest='conf')

    selected_clients=np.random.choice(range(FL_params.N_total_client),size=FL_params.N_client, replace=False)
    client_loaders = list()
    args = parser.parse_args()
    with open(args.conf, 'r', encoding='utf-8') as f:
        conf = json.load(f)

    for idx in selected_clients:
        print(idx)
        if idx != FL_params.forget_client_idx:
            train_loader, train_len, _ = get_dataset("../data/", "cifar10", "c", conf, idx)
        else:
            continue
        client_loaders.append(train_loader)
    unlearn_loader, train_len, _ = get_dataset("../data/", "cifar10", "c", conf, FL_params.forget_client_idx)
    FL_params.forget_loader = unlearn_loader


    print(60*'=')
    print("Step3. Fedearated Learning and Unlearning Training...")


    print(60*'=')
    print("Step4. Membership Inference Attack aganist GM...")

    T_epoch = -1

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    old_GM = resnet_model.ResNet18(num=10).to(device)
    old_GM.load_state_dict(torch.load("./global_model_rpgd_niid_199.pt"))

    attack_model = train_attack_model(old_GM, client_loaders, test_loader, FL_params)

    print("\nEpoch  = {}".format(T_epoch))
    print("Attacking against FL Standard  ")

    target_model = old_GM
    (ACC_old, PRE_old) = attack(target_model, attack_model, client_loaders, test_loader, FL_params)


if __name__=='__main__':
    Federated_Unlearning()


