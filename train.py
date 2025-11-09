# import your model from net.py
from net import my_network
import torch
import torch.nn as nn
from torch.autograd import Variable
import os
import numpy as np
import pandas as pd
import cv2
import csv

Data_Dir = "./dataset/train"
Label = "./train.csv"
Batch_size = 128
Epoch = 50
Learning_rate = 0.001
device = torch.device("cuda:0")
Num_classes = 12


class Data(torch.utils.data.Dataset):
    def __init__(self, data_dir, label_file):
        self.data_dir = data_dir
        self.label_file = pd.read_csv(label_file).values.tolist()

    def __len__(self):
        return len(self.label_file)

    def __getitem__(self, index):
        img_path = self.data_dir + '/' + self.label_file[index][0]
        #print(img_path)
        im = cv2.imread(img_path)
        img = torch.from_numpy(np.float32(im.transpose(2,0,1)))
        label = self.label_file[index][1]
        #print(label)
        return (img, label)

def create_mirror_image():
    for i in range(1578):
        img = cv2.imread(Data_Dir + '/' + str(i) + '.jpg')
        cv2.imwrite(Data_Dir + '/' + str(i + 1578) + '.jpg', cv2.flip(img, 1))        

def train():
    #f = open("log.txt", 'w')
    print("Training...")
    model = my_network(Num_classes).to(device) # load model
    dataset = Data(Data_Dir, Label)
    loader = torch.utils.data.DataLoader(dataset, batch_size = Batch_size, shuffle = True)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=Learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=2)
    
    #kfold = KFold(n_splits = 10, shuffle=True)
    #
    #for fold, (train_id, valid_id) in enumerate(kfold.split(dataset)):
    #    train_sampler = torch.utils.data.SubsetRandomSampler(train_id)
    #    valid_sampler = torch.utils.data.SubsetRandomSampler(valid_id)
    #    
    
    for i in range(Epoch):   
        total_loss = 0 
        n = 0  
        for batch in loader:
            input, label = batch
            x = Variable(input).to(device)
            y = Variable(label).to(device)
            output = model(x)
            optimizer.zero_grad()
            loss = criterion(output, y)
            total_loss += (loss.item() * y.shape[0])
            n += y.shape[0]
            loss.backward()
            optimizer.step()            
        #f.write(str(output) + "  " + str(y) + '\n')
        scheduler.step(total_loss)            
        print("Epoch:", i, " Loss:", total_loss / n, " Learning Rate:", optimizer.param_groups[0]['lr'])
    print("Finished Training")
    torch.save(model.state_dict(), "./w_312552053.pth")
    pass
if __name__ == "__main__":
    train()