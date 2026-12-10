import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from logging import getLogger
from abc import abstractmethod
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from opacus.utils.batch_memory_manager import BatchMemoryManager
from ..context import TkmArguments
from .trainer_mixin import TkmTrainer

__all__ = [
    "TkmPtTrainer",
]


class TkmPtTrainer(TkmTrainer):
    def __init__(self, args: TkmArguments, model: nn.Module, optimizer: Optimizer, loss_func: nn.Module,
                 train_dataloader: DataLoader, valid_dataloader: DataLoader):
        """ Tsukimiso trainer for PyTorch format

        Args:
            args: args on TkmArguments
            model: model in PyTorch format
            optimizer: optimizer in PyTorch format
            loss_func: loss function in PyTorch format
            train_dataloader: train dataloader in PyTorch format
            valid_dataloader: valid dataloader in PyTorch format
        """
        super().__init__(args, model)
        self._logger = getLogger("TkmPtTrainer")
        self._optimizer = optimizer
        self._loss_func = loss_func
        self._train_dataloader = train_dataloader
        self._valid_dataloader = valid_dataloader

        if self._dp_on:
            self._noise_multiplier = get_noise_multiplier(
                target_epsilon=args.dp_target_eps,
                target_delta=args.dp_target_delta if args.dp_target_delta is not None else 1 / len(train_dataloader.dataset),
                sample_rate=args.batch_size / len(train_dataloader.dataset),
                epochs=self._comm_round,
                accountant="rdp"
            )
            print(f"Calculated Noise Multiplier (σ): {self._noise_multiplier:.4f}")
            privacy_engine = PrivacyEngine()
            self._model, self._optimizer, self._train_dataloader = privacy_engine.make_private(
                module=self._model,
                optimizer=self._optimizer,
                data_loader=self._train_dataloader,
                noise_multiplier=self._noise_multiplier,
                max_grad_norm=1.0,
            )

        self.connect()

    def run(self):
        self.model.to(self.device)

        for _ in range(self._comm_round):
            if self._dp_on:
                with BatchMemoryManager(
                        data_loader=self.train_dataloader,
                        max_physical_batch_size=self._batch_size,
                        optimizer=self.optimizer
                ) as memory_safe_data_loader:
                    self._train_dataloader = memory_safe_data_loader
                    self.model.train()
                    train_metrics = self.train()
            else:
                self.model.train()
                train_metrics = self.train()

            self.model.eval()
            valid_metrics = self.valid()
            print("[Rnd=%d Cl:%s] tra: %s  / val: %s" % (self._round, self.client_id, str(train_metrics), str(valid_metrics)))

            self.update()

    @abstractmethod
    def train(self) -> dict:
        pass

    @abstractmethod
    def valid(self) -> dict:
        pass

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._optimizer

    @property
    def loss_func(self) -> nn.Module:
        return self._loss_func

    @property
    def train_dataloader(self) -> DataLoader:
        return self._train_dataloader

    @property
    def valid_dataloader(self) -> DataLoader:
        return self._valid_dataloader
