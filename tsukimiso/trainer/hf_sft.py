from datasets import Dataset
from logging import getLogger
from transformers import PreTrainedModel, TokenizersBackend
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer
from safetensors.torch import save_model, load_model
from ..context import TkmArguments
from .trainer_mixin import TkmTrainer

__all__ = [
    "TkmHfSftTrainer",
]


class TkmHfSftTrainer(TkmTrainer):
    def __init__(self, args: TkmArguments, model: PreTrainedModel|PeftModel, tokenizer: TokenizersBackend,
                 training_args: SFTConfig, peft_config: LoraConfig|None, train_dataset: Dataset, output_dir: str):
        """ Tsukimiso trainer for Huggingface SftTrainer

        Args:
            args: args on TkmArguments
            model: Huggingface model
            tokenizer: tokenizer
            training_args: SFTConfig
            peft_config: LoraConfig
            train_dataset: train dataset
            output_dir: output directory
        """
        self._logger = getLogger("TkmHfSftTrainer")
        self._tokenizer = tokenizer
        self._output_id = output_dir

        self._trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

        super().__init__(args, self.model)
        self.connect()

    @property
    def model(self):
        return self._trainer.model

    def run(self):
        for _ in range(self._comm_round):
            train_result = self._trainer.train()
            print("[Rnd=%d Cl:%s] loss: %f" % (self._round, self.client_id, train_result.metrics["train_loss"]))

            self.update()

        self._trainer.model.save_pretrained(self._output_id)
        self._tokenizer.save_pretrained(self._output_id)
