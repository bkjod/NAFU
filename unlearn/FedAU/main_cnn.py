import os
from utils.args import parser_args
from utils.datasets import *
import copy
import random
import dill
import datetime
from tqdm import tqdm
import numpy as np
import math
from scipy import spatial
import torch
from torch.utils.data import DataLoader
import torch.multiprocessing as mp
import time
import torch.optim as optim

import torch.nn as nn
import torch.nn.functional as F
import models as models
import resnet_model


from experiments.base import Experiment
from experiments.trainer_private import TrainerPrivate, TesterPrivate
from dataset import CIFAR10, CIFAR100
from baselines.federaser_base import eraser_unlearning

from data_pre import get_dataset
import data_process


class FederatedLearning(Experiment):


    def __init__(self, args):
        super().__init__(args)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.in_channels = 3
        self.optim=args.optim
        self.proportion=args.proportion
        if args.ul_mode=='ul_class' or args.ul_mode=='retrain_class':
            self.proportion=1.0
        self.dp = args.dp
        self.sigma = args.sigma
        self.cosine_attack =args.cosine_attack
        self.sigma_sgd = args.sigma_sgd
        self.grad_norm=args.grad_norm
        self.save_dir = args.save_dir
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        self.data_root = args.data_root

        self.ul_mode=args.ul_mode
        self.ul_class_id=args.ul_class_id

        self.ul_clients=[1]

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        print('==> Preparing data...')


        if self.args.dataset == 'cifar10':
            self.num_classes = 10
            self.in_channels=3

        elif self.args.dataset == 'cifar100':
            self.num_classes = 100
            self.in_channels=3

        elif self.args.dataset == 'mnist':
            self.num_classes = 62
            self.in_channels=3


        self.train_idxs_cos=[]
        self.testset_idx=(50000+np.arange(10000)).astype(int)
        self.testset_idx_cos=(50000+np.arange(1000)).astype(int)

        print('==> Preparing model...')

        self.logs = {'train_acc': [], 'train_sign_acc':[], 'train_loss': [],
                     'val_acc': [], 'val_loss': [],
                     'test_acc': [], 'test_loss': [],
                     'keys':[],

                     'best_test_acc': -np.inf,
                     'best_model': [],
                     'local_loss': [],
                     }

        self.construct_model()

        self.w_t = copy.deepcopy(self.model.state_dict())

        self.trainer = TrainerPrivate(self.model, self.device, self.dp, self.sigma,self.num_classes,'none')
        self.trainer_ul=TrainerPrivate(self.model_ul, self.device, self.dp, self.sigma,self.num_classes,self.ul_mode)
        self.tester = TesterPrivate(self.model, self.device)


    def construct_model(self):
        start_model = f"./cnn/tmp/pre_train_alpha_0.1_HeteroDiri_batch_64_lr_0.01/199/global_model_199.pt"

        conf_name = f"./conf_cnn_niid.json"
        with open(conf_name, 'r', encoding='utf-8') as f:
            conf = json.load(f)

        if conf["model_name"] == "resnet18":
            gra = resnet_model.ResNet18(num=self.num_classes).to(self.device)
            gra_copy = resnet_model.ResNet18_copy(num=self.num_classes).to(self.device)
        elif conf["model_name"] == "vgg16":
            gra = resnet_model.Vgg16(num=self.num_classes).to(self.device)
        elif conf["model_name"] == "CNN":
            gra = resnet_model.CNN(num=self.num_classes).to(self.device)
            gra_copy = resnet_model.CNN_copy(num=self.num_classes).to(self.device)
        elif conf["model_name"] == "LSTM":
            gra = resnet_model.LSTM(num=self.num_classes).to(self.device)
        else:
            pass
        gra.load_state_dict(torch.load(start_model))
        model = copy.deepcopy(gra)
        self.model = model.to(self.device)
        state_dict = torch.load(start_model, map_location='cpu')
        fc_weight = state_dict.pop('fc2.weight')
        fc_bias = state_dict.pop('fc2.bias')
        missing_keys, unexpected_keys = gra_copy.load_state_dict(state_dict, strict=False)

        print(f"Missing keys after backbone load: {missing_keys}")
        print(f"Unexpected keys after backbone load: {unexpected_keys}")
        with torch.no_grad():
            gra_copy.fc2.weight.copy_(fc_weight)
            gra_copy.fc2.bias.copy_(fc_bias)

        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        gra_copy.fc2_copy.apply(init_weights)

        model_ul = copy.deepcopy(gra_copy)
        self.model_ul=model_ul.to(self.device)
        print('Total params: %.2f' % (sum(p.numel() for p in model.parameters())))


    def train(self):

        conf_name = f"./conf_cnn_niid.json"
        with open(conf_name, 'r', encoding='utf-8') as f:
            conf = json.load(f)


        val_ldr, val_ldr_list = get_dataset("../data/", conf["type"], "s", conf, -1)


        if args.num_ul_users == 0:
            ldr_path='./log_test_time/ul_samples/ul_samples_backdoor/alexnet/cifar10/FedUL_dataloader_s1_10_32_0.01_1_2024_1_18.pkl'
            with open(ldr_path,'rb') as f:
                ldrs=dill.load(f)
            ul_ldr=ldrs['ul_ldr']
        local_train_ldrs = []
        local_train_size = []

        for i in range(self.num_users):
            if i in self.ul_clients:
                local_train_ldr, train_len, ul_ldr, unlearn_size = data_process.proc_dataset("../data/", conf["type"], conf, self.ul_clients[0])
            else:
                local_train_ldr, train_len, unused_loader = get_dataset("../data/", conf["type"], "c", conf, i)

            local_train_ldrs.append(local_train_ldr)
            local_train_size.append(train_len)
        loss_val_ul__mean, acc_ul_val_mean = self.trainer.test(val_ldr)

        loss_ul_mean, acc_ul_mean = self.trainer.test(ul_ldr)

        print("Acc on test set: ",acc_ul_val_mean , loss_val_ul__mean)
        print("Acc on unlearn set: ",acc_ul_mean , loss_ul_mean)

        print(self.device)


        all_indices = []
        base_dataset = None
        for i, local_train_ldr in enumerate(local_train_ldrs):
            if isinstance(local_train_ldr.sampler, torch.utils.data.SubsetRandomSampler):
                indices = list(local_train_ldr.sampler.indices)
                if base_dataset is None:
                    base_dataset = local_train_ldr.dataset
                all_indices.extend(indices)

                print(f"Client {i} has {len(indices)} samples.")
            else:
                raise ValueError("Expected SubsetRandomSampler for each client's DataLoader.")
        merged_dataset = Subset(base_dataset, all_indices)
        train_ldr = DataLoader(
            merged_dataset,
            batch_size=conf["batch_size"],
            shuffle=False,
            drop_last=True
        )

        today = datetime.date.today()
        save_dir =os.getcwd() + f'/{self.args.log_folder_name}/' + self.args.model_name +'/' + self.args.dataset
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        dataloader_pkl_name = "_".join(
                    ['FedUL_dataloader', f's{self.args.seed}', str(args.num_users), str(args.batch_size),str(args.lr), str(args.iid), f'{today.year}_{today.month}_{today.day}'])
        dataloader_pkl_name=save_dir+'/'+ dataloader_pkl_name+'.pkl'
        print("dataloader_pkl_name:",dataloader_pkl_name)

        total_time=0
        sum_learn_time=0
        sum_unlearn_time=0
        time_mark=str(time.strftime("%Y_%m_%d_%H%M%S", time.localtime()))
        file_name = "_".join(
                ['FedUL', str(args.ul_mode), f's{args.seed}',str(args.num_users), str(args.batch_size),str(args.lr), str(args.lr_up), str(args.iid), time_mark])
        log_dir=os.getcwd() + '/'+args.log_folder_name+'/'+ args.model_name +'/'+ args.dataset
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        fn=log_dir+'/'+file_name+'.log'

        print("training log saved in:",fn)
        lr_0=self.lr
        ul_state_dicts={}
        print('UL_clients:',self.ul_clients)
        for i in self.ul_clients:

            ul_state_dicts[i]=copy.deepcopy(self.model_ul.state_dict())

        if 'amnesiac_ul' in self.ul_mode:
            update_list=[]
            update_epochs={}
            for param_tensor in self.model.state_dict():
                if "weight" in param_tensor or "bias" in param_tensor:
                    update_epochs[param_tensor] = torch.zeros_like(self.model.state_dict()[param_tensor]).to(self.device)
            update_list.append(update_epochs)
            update_sum=update_list[0]

        if 'federaser' in self.ul_mode or 'amnesiac_ul_samples' in self.ul_mode:
            old_global_model_list=[]
            old_local_model_list=[]
            old_global_model_list.append(copy.deepcopy(self.model.state_dict()))

        for epoch in range(self.epochs):

            local_models_per_epoch=[]
            if 'amnesiac_ul' in self.ul_mode:
                global_update_epoch=copy.deepcopy(update_list[0])

            global_state_dict=copy.deepcopy(self.model.state_dict())

            if self.sampling_type == 'uniform':
                self.m = max(int(self.frac * self.num_users), 1)
                idxs_users = np.random.choice(range(self.num_users), self.m, replace=False)
                idxs_users=list(range(self.m ))
                print(idxs_users)

            local_ws, local_losses,= [], []

            start = time.time()


            for idx in tqdm(idxs_users, desc='Epoch:%d, lr:%f' % (self.epochs, self.lr)):

                if (idx in self.ul_clients) ==False:


                    self.model.load_state_dict(global_state_dict)
                    start_normal = time.time()
                    local_w, local_loss= self.trainer._local_update(local_train_ldrs[idx], self.local_ep, self.lr, self.optim)
                    end_normal=time.time()
                    local_ws.append(copy.deepcopy(local_w))
                    local_losses.append(local_loss)
                    if 'federaser' in self.ul_mode or 'amnesiac_ul_samples' in self.ul_mode:
                        local_models_per_epoch.append(copy.deepcopy(local_w))

                else:
                    if self.ul_mode.startswith('ul_'):
                        self.model_ul.load_state_dict(ul_state_dicts[idx])
                        self.model_ul.load_state_dict(global_state_dict,strict=False)
                        if self.ul_mode == 'ul_samples_whole_client' or (self.ul_mode=='ul_samples_backdoor' and self.dataset =='cifar100'):

                            gamma=args.ul_client_gamma
                            temp_state_dict=copy.deepcopy(self.model_ul.state_dict())
                            temp_state_dict['fc2_copy.weight']= (1-gamma) * temp_state_dict['fc2.weight'] + gamma * temp_state_dict['fc2_copy.weight']
                            temp_state_dict['fc2_copy.bias']= (1-gamma) * temp_state_dict['fc2.bias'] + gamma * temp_state_dict['fc2_copy.bias']
                            self.model_ul.load_state_dict(temp_state_dict)
                        start_ul=time.time()
                        local_w_ul, local_loss, classify_loss, normalize_loss= self.trainer_ul._local_update_ul(local_train_ldrs[idx], self.local_ep, self.lr, self.optim,self.ul_class_id)
                        end_ul=time.time()
                        ul_state_dicts[idx]=copy.deepcopy(local_w_ul)
                        self.model.load_state_dict(local_w_ul,strict=False)


                        local_ws.append(copy.deepcopy(self.model.state_dict()))


                    elif 'retrain' in self.ul_mode and self.ul_mode !='retrain_samples_client':
                        print('retrain')
                        self.model.load_state_dict(global_state_dict)

                        local_w, local_loss= self.trainer._local_update(local_train_ldrs[idx], self.local_ep, self.lr, self.optim,self.ul_mode )
                        local_ws.append(copy.deepcopy(local_w))
                        local_losses.append(local_loss)
                    elif self.ul_mode =='retrain_samples_client':
                        print('skip client')
                        local_ws.append(global_state_dict)


                    elif 'amnesiac' in self.ul_mode:
                        self.model.load_state_dict(global_state_dict)
                        local_w, local_loss, local_update_epoch= self.trainer._local_update(local_train_ldrs[idx], self.local_ep, self.lr, self.optim,self.ul_mode )
                        local_ws.append(copy.deepcopy(local_w))
                        local_losses.append(local_loss)

                        for key in local_update_epoch:
                            global_update_epoch[key]+=local_update_epoch[key] * 1/self.num_users
                        update_list.append(global_update_epoch)

                    elif 'federaser' in self.ul_mode or 'amnesiac_ul_samples' in self.ul_mode:
                        self.model.load_state_dict(global_state_dict)
                        local_w, local_loss= self.trainer._local_update(local_train_ldrs[idx], self.local_ep, self.lr, self.optim,self.ul_mode )
                        local_ws.append(copy.deepcopy(local_w))
                        local_losses.append(local_loss)
                        local_models_per_epoch.append(copy.deepcopy(local_w))

            if self.optim=="sgd":
                if self.args.lr_up=='common':
                    if self.epochs>101:
                        self.lr = self.lr * 0.99
                    else:
                        self.lr = self.lr * 0.98
                elif self.args.lr_up =='milestone':
                    if args.epochs==500:
                        milestones=[275,400]
                    elif args.epochs==300:
                        milestones=[150,225]
                    else:
                        milestones=[int(args.epochs/3), int(args.epochs/3)*2]
                    if epoch in milestones:
                        self.lr *= 0.1
                else:
                    self.lr=lr_0 * (1 + math.cos(math.pi * epoch/ self.args.epochs)) / 2
            else:
                pass

            client_weights = []

            for i in range(self.num_users):

                client_weights.append(local_train_size[i])


            sum_w=sum(client_weights)
            for i in range(len(client_weights)):
                client_weights[i]/=sum_w


            self.fed_avg(local_ws, client_weights, 1)
            self.model.load_state_dict(self.w_t)

            if 'federaser' in self.ul_mode or 'amnesiac_ul_samples' in self.ul_mode:
                old_global_model_list.append(copy.deepcopy(self.model.state_dict()))
                old_local_model_list.append(local_models_per_epoch)

            end = time.time()

            training_time_normal=end_normal-start_normal
            training_time_ul=end_ul-start_ul
            interval_time = end - start
            total_time+=interval_time
            sum_learn_time+=training_time_normal
            sum_unlearn_time+=training_time_ul


            if (epoch + 1) == self.epochs or (epoch + 1) % 1 == 0:
                loss_train_mean, acc_train_mean = self.trainer.test(train_ldr)
                loss_val_mean, acc_val_mean = self.trainer.test(val_ldr)
                loss_class_mean, acc_before_mean = self.trainer.test(ul_ldr)

                loss_test_mean, acc_test_mean = loss_val_mean, acc_val_mean
                loss_val_ul__mean, acc_ul_val_mean = 0, 0
                loss_ul_mean, acc_ul_mean = 0, 0


                if self.ul_mode != 'none':
                    if self.ul_mode.startswith('ul_samples'):
                        ul_state_dict=copy.deepcopy(self.w_t)


                        with torch.no_grad():

                            alpha=args.ul_samples_alpha
                            print("aplha:",alpha)

                            weight_ul=(1-alpha)*ul_state_dict['fc2.weight']
                            bias_ul=(1-alpha)*ul_state_dict['fc2.bias']
                            for idx in self.ul_clients:
                                weight_ul += alpha / int(len(self.ul_clients)) * ul_state_dicts[idx]['fc2_copy.weight']
                                bias_ul += alpha / int(len(self.ul_clients)) * ul_state_dicts[idx]['fc2_copy.bias']

                            ul_state_dict['fc2.weight']=copy.deepcopy(weight_ul)
                            ul_state_dict['fc2.bias']=copy.deepcopy(bias_ul)


                        self.model.load_state_dict(ul_state_dict)
                    elif self.ul_mode=='ul_class':
                        combined_state_dict=copy.deepcopy(self.w_t)

                        with torch.no_grad():
                            weight_ul=combined_state_dict['fc2.weight']
                            bias_ul=combined_state_dict['fc2.bias']
                            for idx in self.ul_clients:
                                weight_ul-= 1/int(len(self.ul_clients)) * ul_state_dicts[idx]['fc2_copy.weight']
                                bias_ul-= 1/int(len(self.ul_clients)) * ul_state_dicts[idx]['fc2_copy.bias']

                            combined_state_dict['fc2.weight']=copy.deepcopy(weight_ul)
                            combined_state_dict['fc2.bias']=copy.deepcopy(bias_ul)

                            self.model.load_state_dict(combined_state_dict)

                    elif 'amnesiac' in self.ul_mode:
                        if 'samples' in self.ul_mode and 'client' not in self.ul_mode:

                            start_epoch= self.epochs-10
                            scale=1.0
                        elif 'class' in self.ul_mode or  'client' in self.ul_mode:
                            start_epoch=int(0.5 * self.epochs)

                            scale=1.0
                        if epoch >=start_epoch:
                            for param_name in update_sum:
                                update_sum[param_name]+=update_list[epoch + 1 - start_epoch][param_name]
                            amnesiac_state_dict=copy.deepcopy(self.w_t)
                            with torch.no_grad():
                                for param_name in update_sum:
                                    amnesiac_state_dict[param_name]-=update_sum[param_name] *scale
                                self.model.load_state_dict(amnesiac_state_dict)


                    loss_val_ul__mean, acc_ul_val_mean = self.trainer.test(val_ldr)

                    loss_ul_mean, acc_ul_mean = self.trainer.test(ul_ldr)

                    self.model.load_state_dict(self.w_t)

                self.logs['train_acc'].append(acc_train_mean)
                self.logs['train_loss'].append(loss_train_mean)
                self.logs['val_acc'].append(acc_val_mean)
                self.logs['val_loss'].append(loss_val_mean)
                self.logs['local_loss'].append(np.mean(local_losses))


                if self.logs['best_test_acc'] < acc_val_mean:
                    self.logs['best_test_acc'] = acc_val_mean
                    self.logs['best_test_loss'] = loss_val_mean
                    self.logs['best_model'] = copy.deepcopy(self.model.state_dict())

                print('Epoch {}/{}  --time {:.1f} --learn time {:.2f} --unlearn time {:.2f}'.format(
                    epoch, self.epochs,
                    interval_time, training_time_normal,training_time_ul
                )
                )

                print(
                    "Train Loss {:.4f}  -- Val Loss {:.4f} --Unlearned Val Loss {:.4f}"
                    .format(loss_train_mean, loss_val_mean, loss_val_ul__mean))
                print("Train acc {:.4f} -- Val acc {:.4f} --UL set acc {:.4f} --Best acc {:.4f}".format(acc_train_mean,
                                                                                    acc_val_mean,
                                                                                    acc_before_mean,
                                                                                    self.logs['best_test_acc']
                                                                                                        )
                    )
                print("Unlearned Val acc {:.4f} -- Unlearn effect {:.4f}".format(acc_ul_val_mean,acc_ul_mean)
                    )


                with open(fn,"a") as f:
                    json.dump({"epoch":epoch,"lr":round(self.lr,4),"train_acc":round(acc_train_mean,4  ),"test_acc":round(acc_val_mean,4),\
                                "UL set acc":round(acc_before_mean,4),"UL val acc":round(acc_ul_val_mean,4),"UL effect":round(acc_ul_mean,4),\
                                "time":round(total_time,2),"learn_time":round(sum_learn_time,2),"unlearntime":round(sum_unlearn_time,2),\
                                "Train Loss":round(loss_train_mean,4),"Before Val Loss":round(loss_val_mean,4),"Unlearned Val Loss":round(loss_val_ul__mean,4)
                                ,"Unlearned data Loss":round(loss_ul_mean,4)},f)
                    f.write('\n')

            if (epoch+1) % 10==0:
                self.model_ul.load_state_dict(self.w_t,strict=False)
                save_dir =os.getcwd() + f'/{self.args.log_folder_name}/' + self.args.model_name +'/' + self.args.dataset
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                pkl_name = "_".join(
                            ['FedUL_model', f's{self.args.seed}', str(args.num_users), str(args.batch_size),str(args.lr), str(args.iid), f'{today.year}_{today.month}_{today.day}'])
                pkl_name=save_dir+'/'+ pkl_name
                print("pkl_name:",pkl_name)

                save_dict={'model_state_dict':copy.deepcopy(self.model.state_dict()),
                           'model_ul_state_dict':copy.deepcopy(self.model_ul.state_dict()),


                           }
                torch.save(save_dict, pkl_name+".pkl")

                if 'amnesiac' in self.ul_mode:
                    pkl_name = "_".join(
                            ['FedUL_updates_list', f's{self.args.seed}',f'e{epoch}', str(args.num_users), str(args.batch_size),str(args.lr), str(args.iid), f'{today.year}_{today.month}_{today.day}',time_mark])
                    pkl_name=save_dir+'/'+ pkl_name
                    torch.save(update_list, pkl_name+".pkl")

            if (epoch+1) % 10==0 and ('federaser' in self.ul_mode or 'amnesiac_ul_samples' in self.ul_mode):
                state_save_dicts={
                    "old_global_model_list":old_global_model_list,
                    "old_local_model_list":old_local_model_list

                }
                save_dir =os.getcwd() + f'/{self.args.log_folder_name}/' + self.args.model_name +'/' + self.args.dataset
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                pkl_name = "_".join(
                        ['FedUL_model_state_lists', f's{self.args.seed}', str(args.num_users), str(args.batch_size),str(args.lr), str(args.iid), f'{today.year}_{today.month}_{today.day}'])
                pkl_name=save_dir+'/'+ pkl_name+'.pkl'
                torch.save(state_save_dicts, pkl_name)


        print('------------------------------------------------------------------------')
        print('Test loss: {:.4f} --- Test acc: {:.4f}  '.format(self.logs['best_test_loss'],
                                                                                       self.logs['best_test_acc']
                                                                                       ))
        if 'fedrecovery' in self.ul_mode:
            pass

        return self.logs, interval_time, self.logs['best_test_acc'], acc_test_mean,

    def fed_avg(self, local_ws, client_weights, lr_outer):

        w_avg = copy.deepcopy(local_ws[0])


        for k in w_avg.keys():
            w_avg[k] = w_avg[k] * client_weights[0]

            for i in range(1, len(local_ws)):
                w_avg[k] += local_ws[i][k] * client_weights[i] *lr_outer

            self.w_t[k] = w_avg[k]


def main(args):
    logs = {'net_info': None,
            'arguments': {
                'frac': args.frac,
                'local_ep': args.local_ep,
                'local_bs': args.batch_size,
                'lr_outer': args.lr_outer,
                'lr_inner': args.lr,
                'iid': args.iid,
                'wd': args.wd,
                'optim': args.optim,
                'model_name': args.model_name,
                'dataset': args.dataset,
                'log_interval': args.log_interval,
                'num_classes': args.num_classes,
                'epochs': args.epochs,
                'num_users': args.num_users
            }
            }


    save_dir=args.log_folder_name
    fl = FederatedLearning(args)

    logg, time, best_test_acc, test_acc = fl.train()

    logs['net_info'] = logg
    logs['test_acc'] = test_acc
    logs['bp_local'] = True if args.bp_interval == 0 else False


    pkl_path=os.getcwd()+'/'+save_dir + '/'+args.model_name +'/' + args.dataset
    if not os.path.exists(pkl_path):
        os.makedirs(pkl_path)
    torch.save(logs,
               pkl_path + '/Final_s{}_iid{}_epoch_{}_E_{}_batch{}_lr{}_c_{}_{:.1f}_{:.4f}_{:.4f}.pkl'.format(
                   args.seed,args.iid, args.epochs, args.local_ep,args.batch_size, args.lr, args.num_users, args.frac, time, test_acc
               ))
    return

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)


if __name__ == '__main__':
    args = parser_args()
    print(args)

    setup_seed(args.seed)

    main(args)

