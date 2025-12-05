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
from torch.utils.data.sampler import SubsetRandomSampler

from prototype.utils import makedir, create_logger, get_logger, AverageMeter, accuracy, load_state_model, load_state_optimizer,\
                        parse_config, set_seed, param_group_all, modify_state, split_dataset, gen_uniform_80_80_20_split
from prototype.data import AnlayClsDataset, PretrainedAnlayClsDataset
from prototype.model import model_entry
from prototype.optimizer import optim_entry
from prototype.lr_scheduler import scheduler_entry

from .base_solver import BaseSolver

import pdb
# import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

class AnalayClsSolver(BaseSolver):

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
        self.model = self.model.cuda()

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
        elif self.config.data.task == 'PretrainedAnlayCls':
            dataset = PretrainedAnlayClsDataset(**self.config.data['kwargs'])
        else:
            raise NotImplementedError(f'Dataset {self.config.data.task} is not supported!')

        self.dataset = dataset
        train_sampler, _, test_sampler = split_dataset(dataset, gen_uniform_80_80_20_split)

        if not getattr(self.config.data, 'fast_mode', False):
            train_loader = DataLoader(dataset, batch_size=self.config.data.batch_size, sampler=train_sampler)
        else:
            print(len(self.dataset))
            finetune_size = getattr(self.config.data, 'finetune_size', 20)
            train_sampler = SubsetRandomSampler(list(range(0, finetune_size)))
            train_loader = DataLoader(dataset, batch_size=self.config.data.batch_size, sampler=train_sampler)

        test_loader  = DataLoader(dataset, batch_size=self.config.data.batch_size, sampler=test_sampler)
        self.data = {'train_loader': train_loader,  'test_loader': test_loader}

    def _pre_train(self, model):
        self.meters = EasyDict()
        self.meters.batch_time = AverageMeter(self.config.saver.print_freq)
        self.meters.step_time = AverageMeter(self.config.saver.print_freq)
        self.meters.data_time = AverageMeter(self.config.saver.print_freq)
        self.meters.losses = AverageMeter(self.config.saver.print_freq)
        self.meters.top1 = AverageMeter(self.config.saver.print_freq)

        model.train()
        self.criterion = torch.nn.CrossEntropyLoss()

    def _train(self, model):
        self._pre_train(model=model)

        iter_per_epoch = len(self.data['train_loader'])
        total_step = iter_per_epoch * self.config.data.max_epoch
        end = time.time()

        for epoch in range(0, self.config.data.max_epoch):
            start_step = epoch * iter_per_epoch

            if start_step < self.state['last_iter']:
                continue

            self.lr_scheduler.step()
            # lr_scheduler.get_lr()[0] is the main lr
            current_lr = self.lr_scheduler.get_lr()[0]

            for i, (feature, target) in enumerate(self.data['train_loader']):
                curr_step = start_step + i

                # jumping over trained steps
                if curr_step < self.state['last_iter']:
                    continue

                current_lr = self.lr_scheduler.get_lr()[0]

                # measure data loading time
                self.meters.data_time.update(time.time() - end)

                # transfer input to gpu
                target = target.squeeze().cuda().long()
                feature = feature.permute(0, 3, 1, 2).cuda().float()

                # forward
                logits = self.model(feature[:,:-1,:,:])

                self.optimizer.zero_grad()

                loss = self.criterion(logits, target)
                prec1, = accuracy(logits, target, topk=(1,))

                self.meters.losses.reduce_update(loss.detach())
                self.meters.top1.reduce_update(prec1)

                loss.backward()

                # Clip Grad norm
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)

                self.optimizer.step()

                # measure elapsed time
                self.meters.batch_time.update(time.time() - end)

                # training logger
                if curr_step % self.config.saver.print_freq == 0:
                    self.tb_logger.add_scalar('loss_train', self.meters.losses.avg, curr_step)
                    self.tb_logger.add_scalar('lr', current_lr, curr_step)
                    remain_secs = (total_step - curr_step) * self.meters.batch_time.avg
                    remain_time = datetime.timedelta(seconds=round(remain_secs))
                    finish_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time()+remain_secs))
                    log_msg = f'Iter: [{curr_step}/{total_step}]\t' \
                        f'Time {self.meters.batch_time.val:.3f} ({self.meters.batch_time.avg:.3f})\t' \
                        f'Data {self.meters.data_time.val:.3f} ({self.meters.data_time.avg:.3f})\t' \
                        f'Prec@1 {self.meters.top1.val:.3f} ({self.meters.top1.avg:.3f})\t' \
                        f'Loss {self.meters.losses.val:.4f} ({self.meters.losses.avg:.4f})\t' \
                        f'LR {current_lr:.10f}\t' \
                        f'Remaining Time {remain_time} ({finish_time})'
                    self.logger.info(log_msg)

                end = time.time()

            # testing during training
            if curr_step >= 0 and (epoch + 1) % self.config.saver.val_epoch_freq == 0:
                metrics = self._evaluate(model=model)
                loss_test = metrics['loss']
                prec1_test = metrics['top1']

                # testing logger
                self.tb_logger.add_scalar('loss_test', loss_test, curr_step)
                self.tb_logger.add_scalar('acc1_test', prec1_test, curr_step)

                # save ckpt
                if self.config.saver.save_many:
                    ckpt_name = f'{self.path.save_path}/ckpt_{curr_step}.pth.tar'
                else:
                    ckpt_name = f'{self.path.save_path}/ckpt.pth.tar'

                self.state['model'] = model.state_dict()
                self.state['optimizer'] = self.optimizer.state_dict()
                self.state['last_epoch'] = epoch
                self.state['last_iter'] = curr_step

                torch.save(self.state, ckpt_name)

        metrics = {}
        return metrics

    @torch.no_grad()
    def _evaluate(self, model):
        batch_time = AverageMeter(0)
        losses = AverageMeter(0)
        top1 = AverageMeter(0)
        criterion = torch.nn.CrossEntropyLoss()

        model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        test_iter = len(self.data['test_loader'])
        end = time.time()

        for i, (feature, target) in enumerate(self.data['test_loader']):
            target = target.squeeze().cuda().long()
            feature = feature.permute(0, 3, 1, 2).cuda().float()

            # forward
            logits = self.model(feature[:,:-1,:,:])

            loss = criterion(logits, target)
            prec1, = accuracy(logits, target, topk=(1,))

            losses.update(loss.detach())
            top1.update(prec1.cpu().item())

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

        model.train()
        metrics = {}
        metrics['loss'] = final_loss
        metrics['top1'] = final_top1
        return metrics

    def train(self):
        self._train(model=self.model)

    def evaluate(self):
        self._evaluate(model=self.model)

    def visualize(self):
        data = self.dataset[0]
        feature, label = data
        feature = torch.Tensor(feature).permute(2, 0, 1).unsqueeze(0).float().cuda()

        # forward
        feature.requires_grad = True


        for param in self.model.parameters():
            param.requires_grad = False

        logits = self.model(feature)
        obj = logits[0, 1]

        obj.backward()
        grad_values = feature.grad.detach()

        def chanel_min_max(v, new_max=255.0, new_min=0):
            N, C = v.shape[0], v.shape[1]
            v_max = torch.max(v.reshape(N, C, -1), dim=2)[0]
            v_min = torch.min(v.reshape(N, C, -1), dim=2)[0]
            v_max = v_max.reshape(N, C, 1, 1)
            v_min = v_min.reshape(N, C, 1, 1)
            v_p = (v - v_min)/(v_max - v_min)*(new_max - new_min) + new_min
            return v_p

        normalized_grad_values = chanel_min_max(grad_values)
        print(normalized_grad_values)

        N, C = feature.shape[0], feature.shape[1]
        # fig = plt.figure(figsize=(20, 50))
        # fig.subplots_adjust(left=0, right=1, bottom=0, top=0.8, hspace=0, wspace=0.2)
        # for i in range(C):
        #     ax = fig.add_subplot(12, 5, i+1, xticks=[],yticks=[])
        #     ax.imshow(feature[0][i].detach().cpu().numpy())
        # plt.savefig('feature.png')
        for i in range(C):
            fig = plt.figure(figsize=(64, 64))
            # fig.subplots_adjust(left=0, right=1, bottom=0, top=0.8, hspace=0, wspace=0.2)
            # ax = fig.add_subplot(12, 5, i+1, xticks=[],yticks=[])
            ax = fig.add_subplot(111)
            ax.imshow(feature[0][i].detach().cpu().numpy())
            plt.savefig(f'feature-{i}.pdf')

        N, C = normalized_grad_values.shape[0], normalized_grad_values.shape[1]
        fig = plt.figure(figsize=(20, 50))
        fig.subplots_adjust(left=0, right=1, bottom=0, top=0.8, hspace=0, wspace=0.2)
        for i in range(C):
            ax = fig.add_subplot(12, 5, i+1, xticks=[],yticks=[])
            ax.imshow(normalized_grad_values[0][i].detach().cpu().numpy())
        plt.savefig('gradient_map.png')

def main():
    parser = argparse.ArgumentParser(description='Post-sim Classification Prediction Solver')
    parser.add_argument('--config', required=True, type=str)
    parser.add_argument('--phase', default='train')

    args = parser.parse_args()
    # build solver
    solver = AnalayClsSolver(args.config)

    # evaluate or fintune or train_search
    if args.phase == 'train':
        if solver.state['last_epoch'] <= solver.config.data.max_epoch:
            solver.train()
        else:
            solver.logger.info('Training has been completed to max_epoch!')
    elif args.phase == 'evaluate':
        solver.evaluate()
    elif args.phase == 'visualize':
        solver.visualize()
    else:
        raise NotImplementedError

if __name__ == '__main__':
    main()
