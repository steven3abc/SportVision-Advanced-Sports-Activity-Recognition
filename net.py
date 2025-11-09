import torch
import torch.nn as nn
device = "cuda"
# You can add any other package, class and function if you need.

class Inception(nn.Module):
    def __init__(self, in_channel, feature1, feature3, feature5, featurep): #features[1*1, 3*3, 5*5, pool]
        super(Inception, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channel, feature1[0], kernel_size = 1, stride = 1, padding = 0),
            nn.BatchNorm2d(feature1[0]),
            nn.ReLU(True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channel, feature3[0], kernel_size = 1, stride = 1, padding = 0),
            nn.BatchNorm2d(feature3[0]),
            nn.ReLU(True),
            nn.Conv2d(feature3[0], feature3[1], kernel_size = 3, stride = 1, padding =1),
            nn.BatchNorm2d(feature3[1]),
            nn.ReLU(True),
        )
        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channel, feature5[0], kernel_size = 1, stride = 1, padding = 0),
            nn.BatchNorm2d(feature5[0]),
            nn.ReLU(True),
            nn.Conv2d(feature5[0], feature5[1], kernel_size = 5, stride = 1, padding = 2),
            nn.BatchNorm2d(feature5[1]),
            nn.ReLU(True),
        )
        self.branchp = nn.Sequential(
            nn.MaxPool2d(kernel_size = 3, stride = 1, padding = 1),
            nn.Conv2d(in_channel, featurep[0], kernel_size = 1, stride = 1, padding = 0),
            nn.BatchNorm2d(featurep[0]),
            nn.ReLU(True),
        )

    def forward(self, x):
        branch1 = self.branch1(x)
        branch3 = self.branch3(x)
        branch5 = self.branch5(x)
        branchp = self.branchp(x)
        out = torch.cat((branch1, branch3, branch5, branchp), 1)
        return out

class my_network(nn.Module): # Don't modify the name of this class.
    def __init__(self, num_classes):
        super(my_network, self).__init__()
        
        self.norm = nn.InstanceNorm2d(3)
        
        self.before_inception = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size = 7, stride = 2, padding = 3), 
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1),
            nn.Conv2d(64, 64, kernel_size = 1, stride = 1, padding = 0),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 192, kernel_size = 3, stride = 1, padding = 1),
            nn.BatchNorm2d(192),
            nn.ReLU(True),            
            nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
        )
        
        self.incept3a = Inception(192, [64], [96, 128], [16, 32], [32])
        self.incept3b = Inception(256, [128], [128, 192], [32, 96], [64])        
        self.incept3mp = nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
        
        self.incept4a = Inception(480, [192], [96, 208], [16, 48], [64])
        self.incept4b = Inception(512, [160], [112, 224], [24, 64], [64])
        self.incept4c = Inception(512, [128], [128, 256], [24, 64], [64])
        self.incept4d = Inception(512, [112], [144, 288], [32, 64], [64])
        self.incept4e = Inception(528, [256], [160, 320], [32, 128], [128])
        self.incept4mp = nn.MaxPool2d(kernel_size = 3, stride = 2, padding = 1)
        
        self.incept5a = Inception(832, [256], [160, 320], [32, 128], [128])
        self.incept5b = Inception(832, [384], [192, 384], [48, 128], [128])
        
        self.before_class = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Dropout(p = 0.4)            
            )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.Linear(512, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
            nn.Linear(64, num_classes)
            #nn.Softmax()
            )
        
    def forward(self, x):
        x = self.norm(x)
        x = self.before_inception(x)
        x = self.incept3a(x)
        x = self.incept3b(x)
        x = self.incept3mp(x)
        x = self.incept4a(x)
        x = self.incept4b(x)
        x = self.incept4c(x)
        x = self.incept4d(x)
        x = self.incept4e(x)
        x = self.incept4mp(x)
        x = self.incept5a(x)
        x = self.incept5b(x)
        x = self.before_class(x)
        x = x.view(x.size()[0], -1)
        x = self.classifier(x)
        #x = torch.round(x)
        return x
    
    pass