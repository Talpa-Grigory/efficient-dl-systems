import torch

class StaticScaler():
    def __init__(self, init_scale):
        self.init_scale = init_scale

    def scale(self, loss):
        return loss * self.init_scale                        

    def step(self, optimizer: torch.optim.Optimizer):
        for param_group in optimizer.param_groups:
            for param in param_group['params']:
                param.grad /= self.init_scale
            
        optimizer.step()

    def update(self):
        pass

class DynamicScaler():
    def __init__(self, init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=10):
        self.init_scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval

        self.overflow_flag = False
        self.cnt_no_overflow_steps = 0

    def scale(self, loss):
        return loss * self.init_scale                        

    def step(self, optimizer: torch.optim.Optimizer):
        grad_isfinite_stack = []

        for param_group in optimizer.param_groups:
            for param in param_group['params']:
                if param.grad is not None:
                    param.grad /= self.init_scale
                    grad_isfinite_stack.append(param.grad.isfinite().all())

        grad_isfinite_stack = torch.stack(grad_isfinite_stack)
        if grad_isfinite_stack.all():
            optimizer.step()
            self.cnt_no_overflow_steps += 1
        else:
            self.overflow_flag = True

    def update(self):
        if self.overflow_flag:
            self.init_scale *= self.backoff_factor
            self.overflow_flag = False
            self.cnt_no_overflow_steps = 0
        elif self.cnt_no_overflow_steps >= self.growth_interval:
            self.init_scale *= self.growth_factor
            self.cnt_no_overflow_steps = 0
        