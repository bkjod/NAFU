import numpy as np
from numpy import random
import numpy as np
import torch
import random
from torch.utils.data import Subset


np.random.seed(1)

def wm_iid(dataset, num_users, num_back):
    """
    Sample I.I.D. client data from watermark dataset
    """
    num_items = min(num_back, int(len(dataset)/num_users))
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def cifar_iid_ul(dataset, num_users, UL_clients, ul_mode):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    """
    num_items = int(len(dataset.final_train_list)/num_users)

    print('each clients data num:', num_items)

    ul_idxs=dataset.ul_sample_idxs
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    all_idx0=dataset.final_train_list
    train_idxs=[]

    val_idxs=[]
    common_idxs=list(set(all_idx0)-set(ul_idxs))

    for i in range(num_users):
        if (i in UL_clients) == False:
            dict_users[i] = set(np.random.choice(common_idxs, num_items, replace=False))


            train_idxs.append(list(dict_users[i] ))
            random.shuffle(train_idxs[i])


            common_idxs = list(set(common_idxs) - dict_users[i])
            val_idxs.append(list(set(all_idx0)-dict_users[i]))
            print('client{}, dataset_len{}'.format(i, len(dict_users[i])))
        else:
            num_per_ul=int(len(ul_idxs)/len(UL_clients))
            ul_samples=set(np.random.choice(ul_idxs, num_per_ul, replace=False))
            num_else=num_items-num_per_ul

            if i !=num_users -1:
                dict_users[i] = set(np.random.choice(common_idxs, num_else, replace=False))
            else:
                dict_users[i]=set(common_idxs)
            common_idxs = list(set(common_idxs) - dict_users[i])
            if 'retrain' in ul_mode :
                dict_users[i]=dict_users[i]


            else:
                dict_users[i]=dict_users[i].union(ul_samples)

            train_idxs.append(list(dict_users[i] ))
            random.shuffle(train_idxs[i])
            print('ul_client {}, dataset_len {}, ul_samples_len {}'.format(i, len(dict_users[i]),len(ul_samples)))

            val_idxs.append(list(set(all_idx0)-dict_users[i]))

    return dict_users, train_idxs, val_idxs


def cifar_beta(dataset, beta, n_clients):

    label_distributions = []
    for y in range(len(dataset.classes)):

        label_distributions.append(np.random.dirichlet(np.repeat(beta, n_clients)))

    labels = np.array(dataset.targets).astype(np.int32)

    client_idx_map = {i:{} for i in range(n_clients)}
    client_size_map = {i:{} for i in range(n_clients)}

    for y in range(len(dataset.classes)):

        label_y_idx = np.where(labels == y)[0]
        label_y_size = len(label_y_idx)


        sample_size = (label_distributions[y]*label_y_size).astype(np.int32)

        sample_size[n_clients-1] += label_y_size - np.sum(sample_size)

        for i in range(n_clients):
            client_size_map[i][y] = sample_size[i]

        np.random.shuffle(label_y_idx)
        sample_interval = np.cumsum(sample_size)
        for i in range(n_clients):
            client_idx_map[i][y] = label_y_idx[(sample_interval[i-1] if i>0 else 0):sample_interval[i]]

    train_idxs=[]
    val_idxs=[]
    dict_users = {}
    all_idxs=[i for i in range(len(dataset))]
    for i in range(n_clients):
        client_i_idx = np.concatenate(list(client_idx_map[i].values()))
        np.random.shuffle(client_i_idx)
        dict_users[i]=set(client_i_idx)
        train_idxs.append(client_i_idx)
        val_idxs.append(list(set(all_idxs)-set(client_i_idx)))

    return dict_users, train_idxs, val_idxs

def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

