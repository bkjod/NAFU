from PIL import Image
import os
import os.path
import random
import numpy as np
import pickle
import torch
import torchvision
from torchvision.datasets import VisionDataset
from torchvision.datasets.utils import check_integrity, download_and_extract_archive


class UL_CIFAR10(VisionDataset):

    def __init__(self, root, private_idxs, ul_class_id, proportion,train=True, transform=None, target_transform=None, ul_mode=None):
        super(UL_CIFAR10, self).__init__(root, transform=transform,
                                        target_transform=target_transform)
        self.train = train
        ds = torchvision.datasets.CIFAR10(root=root, train=self.train, download=True)
        ds.targets=np.array(ds.targets)

        self.ul_class_idxs=[]
        self.ul_sample_idxs=private_idxs

        self.final_train_list=[]

        pvt_ds_target_list=[]
        common_idxs=[]

        for pvt_id in range(len(ds.targets)):

            if 'samples' in ul_mode:
                if pvt_id in self.ul_sample_idxs:
                    if ul_mode=='ul_samples' :
                        labels=list(range(1,11))
                        labels.remove(ds.targets[pvt_id]+1)
                        f_label=random.choice(labels)
                        pvt_ds_target_list.append(ds.targets[pvt_id]+10*f_label)

                    elif ul_mode=='ul_samples_backdoor' or ul_mode=='amnesiac_ul_samples' or ul_mode=='retrain_samples' or "client" in ul_mode:
                        square_size = 15
                        image=ds.data[pvt_id]


                        image[:square_size, :square_size, :] = [1, 1, 1]

                        ds.data[pvt_id]=image

                        labels=list(range(1,11))

                        labels.remove(0+1)
                        f_label=random.choice(labels)


                        pvt_ds_target_list.append(0+10*f_label)
                else:
                    pvt_ds_target_list.append(ds.targets[pvt_id])
            elif 'class' in ul_mode:
                if ds.targets[pvt_id]==ul_class_id:
                    self.ul_class_idxs.append(pvt_id)

                else:
                    common_idxs.append(pvt_id)


        if 'class' in ul_mode:

            proportion=1.0
            self.ul_sample_idxs=random.sample(self.ul_class_idxs, int(proportion * len(self.ul_class_idxs)))
            print('self.ul_sample_idxs:',len(self.ul_sample_idxs))

            self.final_train_list=list(set(self.ul_sample_idxs).union(set(common_idxs)))


            self.data=ds.data

            self.targets=ds.targets
        else:
            self.final_train_list=[i for i in range(len(ds.targets))]
            self.data=ds.data
            self.targets=np.array(pvt_ds_target_list)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """

        img, target = self.data[index], self.targets[index]


        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def extra_repr(self):
        return "Split: {}".format("Train" if self.train is True else "Test")


class CIFAR10(VisionDataset):
    base_folder = 'cifar-10-batches-py'
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    filename = "cifar-10-python.tar.gz"
    tgz_md5 = 'c58f30108f718f92721af3b95e74349a'
    train_list = [
        ['data_batch_1', 'c99cafc152244af753f735de768cd75f'],
        ['data_batch_2', 'd4bba439e000b95fd0a9bffe97cbabec'],
        ['data_batch_3', '54ebc095f3ab1f0389bbae665268c751'],
        ['data_batch_4', '634d18415352ddfa80567beed471001a'],
        ['data_batch_5', '482c414d41f54cd18b22e5b47cb7c3cb'],
    ]
    test_list = [
        ['test_batch', '40351d587109b95175f43aff81a1287e'],
    ]
    full_list = train_list + test_list
    meta = {
        'filename': 'batches.meta',
        'key': 'label_names',
        'md5': '5ff9c542aee3614f3951f8cda6e48888',
    }

    def __init__(self, root, indices, transform=None, target_transform=None, download=False,need_index=False):
        super(CIFAR10, self).__init__(root,
                                      transform=transform,
                                      target_transform=target_transform)
        if download:
            self.download()

        if not self._check_integrity():
            raise RuntimeError('Dataset not found or corrupted.' +
                               ' You can use download=True to download it')

        self.data = []
        self.targets = []
        self.indices = indices
        self.need_index=need_index


        for file_name, checksum in self.full_list:
            file_path = os.path.join(self.root, self.base_folder, file_name)
            with open(file_path, 'rb') as f:
                entry = pickle.load(f, encoding='latin1')
                data = entry['data']
                self.data.append(entry['data'])
                if 'labels' in entry:
                    self.targets.extend(entry['labels'])
                else:
                    self.targets.extend(entry['fine_labels'])

        self.data = np.vstack(self.data).reshape(-1, 3, 32, 32)
        self.data = self.data.transpose((0, 2, 3, 1))
        self.data = self.data[self.indices]
        self.targets = np.array(self.targets)[self.indices]
        self.true_index = np.array([i for i in range(60000)])[self.indices]

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        img, target = self.data[index], self.targets[index]
        i=self.true_index[index]


        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)
        if self.need_index:
            return img, target, i
        else:
            return img, target

    def __len__(self):
        return len(self.data)

    def _check_integrity(self):
        root = self.root
        for fentry in (self.train_list + self.test_list):
            filename, md5 = fentry[0], fentry[1]
            fpath = os.path.join(root, self.base_folder, filename)
            if not check_integrity(fpath, md5):
                return False
        return True

    def download(self):
        if self._check_integrity():
            print('Files already downloaded and verified')
            return
        download_and_extract_archive(self.url, self.root, filename=self.filename, md5=self.tgz_md5)

    def extra_repr(self):
        return "Split: {}".format("Train" if self.train is True else "Test")


class CIFAR100(CIFAR10):


    base_folder = 'cifar-100-python'
    url = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
    filename = "cifar-100-python.tar.gz"
    tgz_md5 = 'eb9058c3a382ffc7106e4002c42a8d85'
    train_list = [
        ['train', '16019d7e3df5f24257cddd939b257f8d'],
    ]

    test_list = [
        ['test', 'f0ef6b0ae62326f3e7ffdfab6717acfc'],
    ]
    full_list = train_list + test_list
    meta = {
        'filename': 'meta',
        'key': 'fine_label_names',
        'md5': '7973b15100ade9c7d40fb424638fde48',
    }

class UL_CIFAR100(VisionDataset):

    def __init__(self, root, private_idxs, ul_class_id, proportion,train=True, transform=None, target_transform=None, ul_mode=None):
        super(UL_CIFAR100, self).__init__(root, transform=transform,
                                        target_transform=target_transform)
        self.train = train
        ds = torchvision.datasets.CIFAR100(root=root, train=self.train, download=True)
        ds.targets=np.array(ds.targets)

        self.ul_class_idxs=[]
        self.ul_sample_idxs=[]
        num_private_samples=int(proportion * len(ds.targets))
        class0_idxs=[]
        for idx in range(len(ds.targets)):
            if ds.targets[idx]==0:
                class0_idxs.append(idx)

        other_class_idxs= list(set(list(range(len(ds.targets))))-set(class0_idxs))
        print('other class data len:',len(other_class_idxs))

        self.ul_sample_idxs=np.random.choice(other_class_idxs, num_private_samples, replace=False)

        self.final_train_list=[]

        pvt_ds_target_list=[]
        common_idxs=[]

        for pvt_id in range(len(ds.targets)):

            if 'samples' in ul_mode:
                if pvt_id in self.ul_sample_idxs:
                    if ul_mode=='ul_samples' :
                        labels=list(range(1,101))
                        labels.remove(ds.targets[pvt_id]+1)
                        f_label=random.choice(labels)
                        pvt_ds_target_list.append(ds.targets[pvt_id]+10*f_label)

                    elif ul_mode=='ul_samples_backdoor' or ul_mode=='amnesiac_ul_samples' or ul_mode=='retrain_samples' or "client" in ul_mode:

                        square_size = 15
                        image=ds.data[pvt_id]


                        image[:square_size, :square_size, :] = [1, 1, 1]

                        ds.data[pvt_id]=image

                        labels=list(range(1,101))

                        labels.remove(0+1)
                        f_label=random.choice(labels)


                        pvt_ds_target_list.append(0+100*f_label)
                else:
                    pvt_ds_target_list.append(ds.targets[pvt_id])
            elif 'class' in ul_mode:
                if ds.targets[pvt_id]==ul_class_id:

                    self.ul_class_idxs.append(pvt_id)

                else:

                    common_idxs.append(pvt_id)


        if 'class' in ul_mode:

            proportion=1.0
            self.ul_sample_idxs=random.sample(self.ul_class_idxs, int(proportion * len(self.ul_class_idxs)))
            print('self.ul_sample_idxs:',len(self.ul_sample_idxs))

            self.final_train_list=list(set(self.ul_sample_idxs).union(set(common_idxs)))


            self.data=ds.data

            self.targets=ds.targets
        else:
            self.final_train_list=[i for i in range(len(ds.targets))]
            self.data=ds.data
            self.targets=np.array(pvt_ds_target_list)


    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """

        img, target = self.data[index], self.targets[index]


        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def extra_repr(self):
        return "Split: {}".format("Train" if self.train is True else "Test")

class UL_MNIST(VisionDataset):

    def __init__(self, root, private_idxs,ul_class_id, proportion,train=True, transform=None, target_transform=None, ul_mode=None):
        super(UL_MNIST, self).__init__(root, transform=transform,
                                        target_transform=target_transform)
        self.train = train
        ds = torchvision.datasets.MNIST(root=root, train=self.train, download=True)
        ds.targets=np.array(ds.targets)

        self.ul_class_idxs=[]
        self.ul_sample_idxs=private_idxs

        self.final_train_list=[]

        pvt_ds_target_list=[]
        common_idxs=[]

        for pvt_id in range(len(ds.targets)):

            if 'samples' in ul_mode:
                if pvt_id in self.ul_sample_idxs:
                    if ul_mode=='ul_samples':

                        labels=list(range(1,11))
                        labels.remove(ds.targets[pvt_id]+1)
                        f_label=random.choice(labels)
                        pvt_ds_target_list.append(ds.targets[pvt_id]+10*f_label)

                    elif ul_mode=='ul_samples_backdoor' or ul_mode=='amnesiac_ul_samples' or ul_mode=='retrain_samples' or  'client' in ul_mode:

                        square_size = 15
                        image=ds.data[pvt_id]

                        image = image.cpu().numpy()


                        image[:square_size, :square_size] = [1]


                        ds.data[pvt_id]=torch.from_numpy(image)

                        labels=list(range(1,11))

                        labels.remove(0+1)
                        f_label=random.choice(labels)


                        pvt_ds_target_list.append(0+10*f_label)
                else:
                    pvt_ds_target_list.append(ds.targets[pvt_id])
            elif 'class' in ul_mode:
                if ds.targets[pvt_id]==ul_class_id:
                    self.ul_class_idxs.append(pvt_id)

                else:
                    common_idxs.append(pvt_id)


        if 'class' in ul_mode:

            self.ul_sample_idxs=random.sample(self.ul_class_idxs, int(proportion * len(self.ul_class_idxs)))
            print('self.ul_sample_idxs:',len(self.ul_sample_idxs))
            self.final_train_list=list(set(self.ul_sample_idxs).union(set(common_idxs)))


            self.data=ds.data

            self.targets=ds.targets
        else:
            self.final_train_list=[i for i in range(len(ds.targets))]
            self.data=ds.data
            self.targets=np.array(pvt_ds_target_list)


    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """

        img, target = self.data[index], self.targets[index]


        img=img.cpu().numpy()
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def extra_repr(self):
        return "Split: {}".format("Train" if self.train is True else "Test")


