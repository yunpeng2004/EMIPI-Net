from copy import deepcopy
import torch


class ModelEMA:
    def __init__(self, model, decay=.99):
        self.module = deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = float(decay), 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = min(self.decay, (1+self.updates)/(10+self.updates))
        source = dict(model.named_parameters())
        for name, parameter in self.module.named_parameters():
            parameter.lerp_(source[name].detach(), 1-decay)
        buffers = dict(model.named_buffers())
        for name, buffer in self.module.named_buffers():
            buffer.copy_(buffers[name])

    def state_dict(self):
        return {"model": self.module.state_dict(), "decay": self.decay, "updates": self.updates}

    def load_state_dict(self, state):
        self.module.load_state_dict(state["model"], strict=True)
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
