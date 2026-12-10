# LLM New-words example
This is an experimental example demonstrating how to teach an LLM new terms using federated learning.

### Run

#### server side
```shell
uv run tsukimiso
```

#### client side
```shell
# training
uv run run_clients.py conf/llm_newwords.yml

# evaluation
uv run evaluate.py
```
