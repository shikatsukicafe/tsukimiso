import websocket
import torch
import uuid
from torch import nn
from abc import ABCMeta, abstractmethod
from safetensors.torch import save, load
from ..context import TkmArguments
from ..pb import TkmParams


class TkmTrainer(metaclass=ABCMeta):
    def __init__(self, args: TkmArguments, model: nn.Module):
        self._model = model
        self._client_id = str(uuid.uuid4())
        self._device = args.device
        self._round = 0
        self._comm_round = args.round
        self._repo_name = args.repo_name
        self._server_url = args.server_url
        self._batch_size = args.batch_size
        self._dp_on = args.dp
        self._ws = None

    def connect(self):
        ws_target_url = "ws://%s/ws" % self.server_url
        self._ws = websocket.create_connection(ws_target_url)
        self.hello()

    @property
    def model(self) -> nn.Module:
        return self._model

    @abstractmethod
    def run(self):
        pass

    @property
    def repo_name(self) -> str:
        return self._repo_name

    @property
    def server_url(self) -> str:
        return self._server_url

    @property
    def client_id(self) -> str:
        return self._client_id

    @property
    def device(self):
        return self._device

    @property
    def round(self) -> int:
        return self._round

    @torch.no_grad()
    def hello(self) -> None:
        # send hello
        msg = TkmParams()
        msg.op = "hello"
        self._ws.send(msg.SerializeToString(), websocket.ABNF.OPCODE_BINARY)

    @torch.no_grad()
    def update(self) -> None:
        # send update
        msg = TkmParams()
        msg.op = "update"
        msg.id = self._client_id
        msg.params = self.update_pt2st()
        self._ws.send(msg.SerializeToString(), websocket.ABNF.OPCODE_BINARY)

        # get aggregated model
        message = self._ws.recv()
        msg.ParseFromString(message)
        self.update_st2pt(msg.params)

        self._round += 1

    def update_pt2st(self) -> bytes:
        # 1. requires_grad=True のパラメータ名（集合）を named_parameters から取得
        trainable_names = {
            name for name, param in self.model.named_parameters() if param.requires_grad
        }

        # 2. state_dict から対象パラメータのみ抽出し、メモリ共有の重複も除外する
        raw_state_dict = self.model.state_dict()
        seen_ptrs = set()
        trainable_state_dict = {}

        for name, tensor in raw_state_dict.items():
            if name in trainable_names:
                ptr = tensor.data_ptr()
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    # 元のモデルのデバイスを変えないよう tensor 単位で .cpu() を呼ぶ
                    trainable_state_dict[name] = tensor.detach().cpu()

        # 3. bytes 型としてシリアライズ
        return save(trainable_state_dict)

    def update_st2pt(self, buf: bytes) -> None:
        state_dict = load(buf)

        # 凍結されている層のキーが含まれていないため strict=False が必須
        self.model.load_state_dict(state_dict, strict=False)

        # もし共有メモリを持つ層（embed_tokens / lm_head）が学習対象に含まれていた場合に備える
        if hasattr(self.model, "tie_weights"):
            self.model.tie_weights()

        self.model.to(self.device)
