import torch
import torch.nn as nn
import torch
import torch.nn as nn
import torch.nn.functional as F

class NOFeat_2D(nn.Module):
    '''
    A CNN model which adds spp layer so that we can input multi-size tensor
    '''
    def __init__(self,
                layer_sizes):
        super(NOFeat_2D, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        self.act = F.leaky_relu

        index = 0
        for i in range(1, len(layer_sizes) - 2):
            self.convs.append(nn.Conv2d(layer_sizes[i-1], layer_sizes[i], 3, 2, bias=False))
            self.bns.append(nn.BatchNorm2d(layer_sizes[i]))
            index = i

        self.fc1 = nn.Linear(layer_sizes[-3], layer_sizes[-2])
        self.fc2 = nn.Linear(layer_sizes[-2], layer_sizes[-1])
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, x):
        N = x.shape[0]

        for i, conv in enumerate(self.convs[:-1]):
            x = self.bns[i](conv(x))
            x = self.act(x)

        x = self.convs[-1](x)
        x = self.act(x).reshape(N, -1)


        fc1 = self.fc1(x)
        fc1 = self.act(fc1)
        fc2 = self.fc2(fc1)

        output = self.softmax(fc2)
        return output

# class Feat_2D(nn.Module):
#     '''
#     A CNN model which adds spp layer so that we can input multi-size tensor
#     '''
#     def __init__(self,
#                 batch_size,
#                 layer_sizes,
#                 ssp_output_nums):
#         super(Feat_2D, self).__init__()
#         self.batch_size = batch_size
#         self.ssp_output_nums = ssp_output_nums

#         self.convs = torch.nn.ModuleList()
#         self.bns = torch.nn.ModuleList()
#         self.act = F.leaky_relu

#         index = 0
#         for i in range(1, len(layer_sizes) - 2):
#             self.convs.append(nn.Conv2d(layer_sizes[i-1], layer_sizes[i], 3, 2, bias=False))
#             self.bns.append(nn.BatchNorm2d(layer_sizes[i]))
#             index = i

#         self.fc1 = nn.Linear(layer_sizes[-3] * sum([k * k for k in ssp_output_nums]), layer_sizes[-2])
#         self.fc2 = nn.Linear(layer_sizes[-2], layer_sizes[-1])
#         self.softmax = torch.nn.Softmax(dim=1)

#     def forward(self, x):
#         for i, conv in enumerate(self.convs[:-1]):
#             x = self.bns[i](conv(x))
#             x = self.act(x)

#         x = self.convs[-1](x)
#         x = self.act(x)

#         spp = spatial_pyramid_pool(x, self.batch_size, [int(x.size(2)),int(x.size(3))], self.ssp_output_nums)

#         spp = spp.view(x.size(0), -1)
#         fc1 = self.fc1(spp)
#         fc1 = self.act(fc1)
#         fc2 = self.fc2(fc1)

#         output = self.softmax(fc2)
#         return output