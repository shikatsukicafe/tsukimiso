import logging
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTConfig
from logging import basicConfig, getLogger
from multiprocessing import Process, set_start_method, get_start_method
from tsukimiso import TkmArguments
from tsukimiso.trainer.hf_sft import TkmHfSftTrainer

formatter = '%(asctime)s [%(name)s] %(levelname)s :  %(message)s'
basicConfig(level=logging.INFO, format=formatter)
logger = getLogger("TkmHfSft-Trainer")


def _proc_run(conf: TkmArguments, client_id: int):
    model_id = "Qwen/Qwen3.5-2B"
    out_path = "./qwen3.5-2b-customized"
    data_file_path = "training_data/train_data_%d.jsonl" % (client_id + 1)
    dataset = load_dataset("json", data_files=data_file_path, split="train")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    training_args = SFTConfig(
        output_dir=out_path,
        num_train_epochs=conf.inner_loop,
        per_device_train_batch_size=conf.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=conf.inner_loop,
        save_strategy="epoch",
        bf16=True,
        optim="paged_adamw_8bit",
    )

    trainer = TkmHfSftTrainer(conf, model=model, tokenizer=tokenizer,
                              peft_config=peft_config, training_args=training_args, train_dataset=dataset,
                              output_dir=out_path)
    trainer.run()


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("config_path", type=str, help="path of config file")
    args = arg_parser.parse_args()
    conf = TkmArguments.from_yml(args.config_path)

    if get_start_method() == 'fork':
        set_start_method('spawn', force=True)

    clients = []
    for client_id in range(conf.worker_num):
        client = Process(target=_proc_run, args=(conf, client_id,))
        # client start
        client.start()
        clients.append(client)

    # wait for stop clients
    for client in clients:
        client.join()


if __name__ == "__main__":
    main()
