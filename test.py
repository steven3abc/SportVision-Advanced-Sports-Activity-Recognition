# import your model from net.py
from net import my_network
import torch
import torch.nn as nn
from torch.autograd import Variable
import cv2
import csv
import os
import pandas as pd
import numpy as np
import fnmatch
Data_Dir = "./dataset/test"
device = torch.device("cuda:0")
Num_classes = 12

class Data_test(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def __len__(self):
        return len(fnmatch.filter(os.listdir(self.data_dir), '*.*'))

    def __getitem__(self, index):
        img_path = self.data_dir + '/' + str(index) + '.jpg'
        im = cv2.imread(img_path)
        img = torch.from_numpy(np.float32(im.transpose(2,0,1)))
        return img

def test():

    model = my_network(12).to(device) # load model
    model.load_state_dict(torch.load("./w_312552053.pth"))
    model.eval()
    
    dataset = Data_test(Data_Dir)
    loader = torch.utils.data.DataLoader(dataset, batch_size = 1, shuffle = False)
    
    
    f = open("./pred_312552053.csv", 'w', newline='')
    writer = csv.writer(f)
    writer.writerow(["name", "label"])
    i = -1
    
    with torch.no_grad(): 
        for data in loader:
            img = data
            img = Variable(img).to(device)
            output = model(img)
            predicted = torch.argmax(output)
            i += 1
            writer.writerow([str(i)+'jpg', str(predicted.item())])
        print("Parameter numbers = {}".format(sum(p.numel() for p in model.parameters())))
        
    pass

if __name__=="__main__":
    test()