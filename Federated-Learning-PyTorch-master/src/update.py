#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class DatasetSplit(Dataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class.
    """

    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return torch.tensor(image), torch.tensor(label)


class LocalUpdate(object):
    def __init__(self, args, dataset, idxs, logger):
        self.args = args
        self.logger = logger
        self.trainloader = self.train_val_test(dataset, list(idxs))
        self.device = 'cuda' if args.gpu else 'cpu'
        # Default criterion set to NLL loss function
        # self.criterion = nn.NLLLoss().to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)

    def train_val_test(self, dataset, idxs):
        """
        Returns train, validation and test dataloaders for a given dataset
        and user indexes.
        """
        # split indexes for train, validation, and test (80, 10, 10)
        idxs_train = idxs[:int(1 * len(idxs))]

        trainloader = DataLoader(DatasetSplit(dataset, idxs_train),
                                 batch_size=self.args.local_bs, shuffle=True)

        return trainloader

    def get_proto(self, model):
        # Set mode to train model
        model.train()

        for iter in range(self.args.local_ep):
            agg_protos_label = {}
            k=0
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                if k>0:
                    break

                images, labels = images.to(self.device), labels.to(self.device)

                model.zero_grad()
                log_probs ,protos= model(images)
                protos_0 = 0*protos[0,:]
                for i in range(len(labels)):
                    if labels[i].item() in agg_protos_label:
                        # print(type(labels[i].item()))#int
                        agg_protos_label[labels[i].item()].append(protos[i,:])
                    else:
                        agg_protos_label[labels[i].item()] = [protos[i,:]]

                for i in range(self.args.num_classes):
                    if i not in agg_protos_label:
                        agg_protos_label[i] = [protos_0]
                k=k+1

        return agg_protos_label

    def get_margin(self, model):
        # Set mode to train model
        model.train()
        k = 0
        agg_protos_label = {}
        agg_margin_label = {}
        for iter in range(self.args.local_ep):
            if k > 0:
                break
            for batch_idx, (images, labels) in enumerate(self.trainloader):

                images, labels = images.to(self.device), labels.to(self.device)
                model.zero_grad()
                log_probs, protos = model(images)
                loss = self.criterion(log_probs, labels)
                # print(log_probs[0])
                protos_0 = 0*protos[0, :]
                for i in range(len(labels)):

                    labels_y = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
                    filtered_data = log_probs[i][labels_y != labels[i].item()]
                    margin = log_probs[i][labels[i].item()] - torch.max(filtered_data).item()
                    # print(labels[i].item(), log_probs[i][labels[i].item()], torch.max(filtered_data).item(), margin)

                    if labels[i].item() in agg_margin_label:
                        # print(type(labels[i].item()))#int
                        agg_margin_label[labels[i].item()].append(margin)
                    else:
                        agg_margin_label[labels[i].item()] = [margin]

                    if labels[i].item() in agg_protos_label:
                        # print(type(labels[i].item()))#int
                        agg_protos_label[labels[i].item()].append(protos[i,:])
                    else:
                        agg_protos_label[labels[i].item()] = [protos[i,:]]

            for i in range(self.args.num_classes):
                if i not in agg_protos_label:
                    agg_protos_label[i] = [protos_0]
                if i not in agg_margin_label:
                    agg_margin_label[i] = [0]
            k = k+1

        return agg_protos_label,agg_margin_label,loss

    def update_weights(self, model, global_round,idx_clus,idxs):
        # Set mode to train model
        model.train()
        epoch_loss = []

        # Set optimizer for the local updates
        if self.args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                        momentum=0.5)
        elif self.args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr,
                                         weight_decay=1e-4)

        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                images, labels = images.to(self.device), labels.to(self.device)
                model.zero_grad()
                log_probs ,protos= model(images)
                # log_probs = F.softmax(log_probs, dim=1)
                loss = self.criterion(log_probs, labels)
                # print(1,loss)
                loss.backward()
                optimizer.step()


                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        return model.state_dict(), sum(epoch_loss) / len(epoch_loss)

    def inference(self, model):
        """ Returns the inference accuracy and loss.
        """

        model.eval()
        loss, total, correct = 0.0, 0.0, 0.0

        for batch_idx, (images, labels) in enumerate(self.testloader):
            images, labels = images.to(self.device), labels.to(self.device)

            # Inference
            outputs,protos = model(images)
            batch_loss = self.criterion(outputs, labels)
            loss += batch_loss.item()

            # Prediction
            _, pred_labels = torch.max(outputs, 1)  # 1代表行,0代表列 不加"_"代表行中最大数,加"_"代表行中最大数的位置
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        accuracy = correct / total
        return accuracy, loss


def test_inference(args, model, test_dataset):
    """ Returns the test accuracy and loss.
    """

    model.eval()
    loss, total, correct = 0.0, 0.0, 0.0

    device = 'cuda' if args.gpu else 'cpu'
    criterion = nn.NLLLoss().to(device)
    testloader = DataLoader(test_dataset, batch_size=128,
                            shuffle=False)

    for batch_idx, (images, labels) in enumerate(testloader):
        images, labels = images.to(device), labels.to(device)

        # Inference
        outputs,protos = model(images)
        batch_loss = criterion(outputs, labels)
        loss += batch_loss.item()

        # Prediction
        _, pred_labels = torch.max(outputs, 1)
        pred_labels = pred_labels.view(-1)
        correct += torch.sum(torch.eq(pred_labels, labels)).item()
        total += len(labels)

    accuracy = correct / total
    return accuracy, loss
