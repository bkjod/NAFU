# NAFU: A Principled Difficulty-Calibrated Framework for Adaptive Federated Unlearning

The repository is the implementation of the PAPER: `A Principled Difficulty-Calibrated Framework for Adaptive Federated Unlearning` (accepted at AAAI 27). 

Main functionalities include: 
1. Pre-training in FL.
2. Utilizing different unlearning methods to process different unlearning requests.
3. Post-training to recovery utility if necessary.

---

## Preparation
### Installing necessary Python libraries
1. python == 3.8.20
1. numpy == 1.24.4
1. torch == 2.0.1
1. torchvision==0.16.0

### Modify the configuration file
Change the configuration file `conf.json` based on your tasks, where:

```
"model_name": The federated model you choose. We provide four different models to choose from, including `resnet18`/`vgg16`/`CNN`/`LSTM`.
              *Remark: You can change the model structure in the file `resnet_model.py`.
"no_models": The number of clients.
"type": The datasets used for the training tasks. We provide four different datasets to choose from, including `cifar10`/`cifar100`/`mnist`/`Shakespeare`.
        *Remark 1: `mnist` refers to the FEMNIST dataset.
"CLASS_NUM": The total number of labels in the dataset used for training tasks. E.g.: `10` for `cifar10`, `100` for `cifar100`, `62` for `mnist`, and so on.
"clip": Clip bound when training models.
"global_epochs": The number of epochs required for the pre-training.
"local_epochs": The number of epochs required for local training for each client.
"k": The number of activated clients.
"batch_size": The size of batches for the dataloader.
"non_iid": The distributions used for pre-processing data. We provide four different datasets to choose from, including `HeteroDiri`/`Shards`/`Unbalance_Diri`/`iid`.
"local_lr": The local learning rate for local training.
"global_lr": The global learning rate for local training under gradient aggregation, such as FedSGD and WKAFL.
"local_momentum": The local momentum for local training.
"redistribution": Whether you want to redistribute the dataset. Please set it to "y" when you first use a specific distribution for a specific dataset.
"alpha": The distribution parameter.
"unlearning_seq": The index of the client requesting unlearning.
"resample": Whether you want to redistribute the unlearning dataset.
"unlearn_sample_rate": If sample unlearning, the proportion of the unlearned dataset,
"retrain_epochs": The number of epochs required for unlearning.
```

### Download the dataset
If you choose a dataset as `cifar10`/`cifar100`/`mnist`, you need to ensure that the parent directory of the files you run is accessible and modifiable. 

We will invoke PyTorch to create a folder named "data" in the parent directory and download the necessary training/testing data.

### Generate the data distribution
Please set the parameter "redistribution" in your configuration file to "y" when you first use a specific distribution for a specific dataset. Then you will generate a 
file named `data_partition_with_*Your distribution*_dataset_*Your dataset*_*Your parameter alpha*_and_*Your clients numbers*_models.pt`.

If you have generated a distribution file and do not want to change it, please ensure that this file is in your current directory and set the parameter "redistribution" in your configuration file to "n"

---

## Start Pre-training

Get started with:
```
python *Your Pre-training File* -c conf.json
```

---

## Start Unlearning

Get started with:
```
python *Your Unlearning File* -c conf.json -s *model_file*.pt
```

or
```
python *Your Unlearning File* -c conf.json -s *model_file*.pt -l *local_model_file*.pt
```

---

## Start Post-training

Get started with:
```
python *Your Post-training File* -c conf.json -s *model_file*.pt
```

---
## Attribution
This repository contains modified code derived from the following open-source projects. We extend our thanks to the original authors:

 - **./unlearn/MIA**: This folder is derived from [FedEraser-Code](https://github.com/Zoybzo/FedEraser-Code/blob/main/membership_inference.py).
 - **./unlearn/FedAU**: This folder is derived from [FedAU](https://github.com/Liar-Mask/FedAU).
 - **./unlearn/RPGD_client.py** and **./unlearn/RPGD_sample.py**: These files are derived from [federated-unlearning](https://github.com/IBM/federated-unlearning).
 - **./unlearn/fedu_sample.py**: This file is derived from [FedU](https://github.com/wwq5-code/FedU).
