import os
import json
import time
import pprint
import argparse
import datetime
# from tqdm import tqdm
from easydict import EasyDict
from tensorboardX import SummaryWriter

import torch
from torch.autograd import Variable
from torch.utils.data import DataLoader

from prototype.utils import makedir, create_logger, get_logger, AverageMeter, accuracy, load_state_model, load_state_optimizer,\
                        parse_config, set_seed, param_group_all, modify_state, split_dataset, gen_uniform_80_80_20_split
from prototype.data import AnlayClsDataset
from prototype.model import model_entry
from prototype.optimizer import optim_entry
from prototype.lr_scheduler import scheduler_entry
from prototype.data.anlay_cord_dataset import extract_features


from .base_solver import BaseSolver

import pdb
# import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

class PAPlacer_Solver(BaseSolver):

    def __init__(self, config_file):
        self.config_file = config_file
        self.config = parse_config(config_file)
        self.setup_env()
        self.build_model()
        self.build_optimizer()
        self.build_lr_scheduler()
        self.build_data()

    def setup_env(self):
        # directories
        self.path = EasyDict()
        self.path.root_path = os.path.dirname(self.config_file)
        self.path.save_path = os.path.join(self.path.root_path, 'checkpoints')
        self.path.event_path = os.path.join(self.path.root_path, 'events')
        self.path.result_path = os.path.join(self.path.root_path, 'results')
        makedir(self.path.save_path)
        makedir(self.path.event_path)
        makedir(self.path.result_path)

        self.tb_logger = SummaryWriter(self.path.event_path)

        # logger
        create_logger(os.path.join(self.path.root_path, 'log.txt'))
        self.logger = get_logger(__name__)
        self.logger.info(f'config: {pprint.pformat(self.config)}')

        # load pretrain checkpoint
        if hasattr(self.config.saver, 'pretrain'):
            self.state = torch.load(self.config.saver.pretrain.path, 'cpu')
            self.logger.info(f"Recovering from {self.config.saver.pretrain.path}, keys={list(self.state.keys())}")
            if hasattr(self.config.saver.pretrain, 'ignore'):
                self.state = modify_state(self.state, self.config.saver.pretrain.ignore)
            if 'last_iter' not in self.state:
                self.state['last_iter'] = 0
            if 'last_epoch' not in self.state:
                self.state['last_epoch'] = -1
        else:
            self.state = {}
            self.state['last_iter'] = 0
            self.state['last_epoch'] = -1

        # others
        torch.backends.cudnn.benchmark = True
        self.seed_base: int = int(self.config.seed_base)
        # set seed
        self.seed: int = self.seed_base
        set_seed(seed=self.seed)

    def build_model(self):
        self.model = model_entry(self.config.model)

        if 'model' in self.state:
            load_state_model(self.model, self.state['model'])
        else:
            load_state_model(self.model, self.state)

    def _build_optimizer(self, opt_config, model):
        # make param_groups
        pconfig = {}

        if opt_config.get('no_wd', False):
            pconfig['conv_b'] = {'weight_decay': 0.0}
            pconfig['linear_b'] = {'weight_decay': 0.0}
            pconfig['bn_w'] = {'weight_decay': 0.0}
            pconfig['bn_b'] = {'weight_decay': 0.0}

        if 'pconfig' in opt_config:
            pconfig.update(opt_config['pconfig'])

        param_group, type2num = param_group_all(model, pconfig)
        opt_config.kwargs.params = param_group
        return optim_entry(opt_config)

    def build_optimizer(self):
        self.optimizer = self._build_optimizer(self.config.optimizer, self.model)
        if 'optimizer' in self.state:
            load_state_optimizer(self.optimizer, self.state['optimizer'])

    def _build_lr_scheduler(self, lr_config, optimizer):
        lr_config.kwargs.optimizer = optimizer
        lr_config.kwargs.last_epoch = self.state['last_epoch']
        return scheduler_entry(lr_config)

    def build_lr_scheduler(self):
        self.lr_scheduler = self._build_lr_scheduler(self.config.lr_scheduler, self.optimizer)

    def build_data(self):
        """
        Specific for Iuductive tasks
        """
        if not getattr(self.config.data, 'max_epoch', False):
            self.config.data.max_epoch = self.config.lr_scheduler.kwargs.T_max

        if self.config.data.task == 'AnlayCls':
            dataset = AnlayClsDataset(**self.config.data['kwargs'])
        else:
            raise NotImplementedError(f'Dataset {self.config.data.task} is not supported!')

        self.dataset = dataset
        train_sampler, _, test_sampler = split_dataset(dataset, gen_uniform_80_80_20_split)
        train_loader = DataLoader(dataset, batch_size=self.config.data.batch_size, sampler=train_sampler)
        test_loader  = DataLoader(dataset, batch_size=self.config.data.batch_size, sampler=test_sampler)
        self.data = {'train_loader': train_loader,  'test_loader': test_loader}

    def _pre_prop(self):
        self.image_size = 64
        self.cords = extract_features(self.config.paplacer.run_dir, self.config.paplacer.path_to_jfile,
                                        self.config.paplacer.path_to_jchan)
        print(len(self.cords))
        print(len(self.cords[0]))
        print(self.cords[0][0])
        print(self.cords[0][0][0])
        print(self.cords[0][0][1])


    def _backprop(self, model):
        model.eval()

        img = torch.zeros((1, 6, self.image_size, self.image_size))
        x_cord_matrix = []
        y_cord_matrix = []

        for i in range(0, 64):
            for j in range(0, 64):
                x_cord_matrix.append(i)
                y_cord_matrix.append(j)

        Cord_X = torch.tensor(x_cord_matrix).reshape(self.image_size, self.image_size)
        Cord_Y = torch.tensor(y_cord_matrix).reshape(self.image_size, self.image_size)


        for cords_type in range(6):
            cords = self.cords[cords_type]
            for n in range(len(cords)):
                x_cords, y_cords, values = cords[n]
                for [x_l, x_h], [y_l, y_h], value in zip(x_cords, y_cords, values):
                    x_l.requires_grad_(), x_h.requires_grad_()
                    y_l.requires_grad_(), y_h.requires_grad_()

        for cords_type in range(6):
            cords = self.cords[cords_type]
            for n in range(len(cords)):
                x_cords, y_cords, values = cords[n]
                for [x_l, x_h], [y_l, y_h], value in zip(x_cords, y_cords, values):
                    # value.cuda()
                    F_X = 1.0 /((1 + torch.exp(-(Cord_X - x_l))) * (1+ torch.exp(-(x_h - Cord_X))) )
                    F_Y = 1.0 /((1 + torch.exp(-(Cord_Y - y_l))) * (1+ torch.exp(-(y_h - Cord_Y))))
                    F = F_X * F_Y
                    img[0, cords_type, :, :] += F * value

        new_img = torch.zeros(size=[1, 2, 64, 64])
        new_img[0, 0, :, :] = img[0, 0, :, :]
        new_img[:, 1, :, :] = torch.sum(img[:, 1:6, :, :], axis=1, keepdim=True)

        # forward
        logits = self.model(new_img)
        print(logits.detach())


        # maximize the probability of layout to be good
        loss = logits[0][0]

        # backward
        loss.backward()
        print(loss.detach())

        grad_value = []
        for cords_type in range(6):
            cords = self.cords[cords_type]
            for n in range(len(cords)):
                x_cords, y_cords, values = cords[n]
                for [x_l, x_h], [y_l, y_h], value in zip(x_cords, y_cords, values):
                    print(x_l.grad.detach(), x_h.grad.detach())
                    print(y_l.grad.detach(), y_h.grad.detach())

        model.train()


    @torch.no_grad()
    def _evaluate(self, model):
        batch_time = AverageMeter(0)
        losses = AverageMeter(0)
        top1 = AverageMeter(0)

        model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        test_iter = len(self.data['test_loader'])
        end = time.time()

        for i, (feature, target) in enumerate(self.data['test_loader']):
            target = target.squeeze().long()
            feature = feature.permute(0, 3, 1, 2).float()

            # forward
            logits = self.model(feature)

            loss = criterion(logits, target)
            prec1, = accuracy(logits, target, topk=(1,))

            losses.update(loss.detach())
            top1.update(prec1.item())

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

        # gather final results
        total_num = losses.count
        loss_sum = losses.avg*losses.count
        top1_sum = top1.avg*top1.count

        final_loss = loss_sum / total_num
        final_top1 = top1_sum /total_num

        self.logger.info(f' Test * Prec@1 {final_top1:.3f}\t\
            Loss {final_loss:.3f}\ttotal_num={total_num}')

    def backprop(self):
        self._pre_prop()
        self._backprop(model=self.model)

    def evaluate(self):
        # self.pre_evel()
        self._evaluate(model=self.model)

def main():
    parser = argparse.ArgumentParser(description='Post-sim Classification Prediction Solver')
    parser.add_argument('--config', required=True, type=str)
    parser.add_argument('--phase', default='train')

    args = parser.parse_args()
    # build solver
    solver = PAPlacer_Solver(args.config)

    # evaluate or fintune or train_search
    if args.phase == 'evaluate':
        solver.evaluate()
    elif args.phase == 'backprop':
        solver.backprop()
    else:
        raise NotImplementedError

if __name__ == '__main__':
    main()