import torch
import torch.nn as nn
from torch import Tensor
from math import floor

# ------------------ 自定义 STE ------------------
class floor_ste(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.floor(x)
    @staticmethod
    def backward(ctx, g):
        return g  # straight-through estimator

# ------------------ Intsilu 定义 ------------------
class Intsilu(nn.Module):
    def __init__(self, output_bit=16):
        super().__init__()
        self.output_bit = output_bit
        self.n = 23
        self.register_buffer('act_scaling_factor', torch.zeros(1))

    def int_exp_shift(self, x_int, scaling_factor):
        print('x_int:',x_int)
        x_int = x_int + floor_ste.apply(x_int / 2) - floor_ste.apply(x_int / 2 ** 4)
        print('x_int:',x_int)
        with torch.no_grad():
            x0_int = torch.floor(-1.0 / scaling_factor)
        x_int = torch.max(x_int, self.n * x0_int)
        print('min_x:',self.n * x0_int)
        print('x_int:',x_int)
        q = floor_ste.apply(x_int / x0_int)
        print("q:",q)
        r = x_int - x0_int * q
        print('r:',r)
        exp_int = r / 2 - x0_int
        exp_int = torch.clamp(floor_ste.apply(exp_int * 2 ** (self.n - q)), min=0)
        scaling_factor = scaling_factor / 2 ** self.n
        return exp_int, scaling_factor

    # def forward(self, x, scaling_factor=torch.tensor(0.00457000732)):
    def forward(self, x, scaling_factor=torch.tensor(0.00457000732)):
        if scaling_factor is None:
            # 简单示例：用输入的最大绝对值做缩放
            scaling_factor = x.abs().max() / 127.0
        pre_x_int = x / scaling_factor
        print(pre_x_int)

        x_int_max, _ = pre_x_int.max(dim=-1, keepdim=True)
        x_int = pre_x_int - x_int_max

        exp_int, _ = self.int_exp_shift(x_int, scaling_factor)
        exp_int_max, _ = self.int_exp_shift(-x_int_max, scaling_factor)
        exp_int_sum = exp_int + exp_int_max
        print('===============')
        print(exp_int)
        print('===============')
        print(exp_int_max)
        print('===============')

        exp_int_sum.clamp_max_(2**31-1)
        factor = floor_ste.apply((2**31-1) / exp_int_sum)
        sigmoid_int = floor_ste.apply(exp_int * factor / 2**(31-self.output_bit+1))
        sigmoid_scaling_factor = torch.tensor([1.0 / 2**(self.output_bit-1)],
                                              device=x.device)
        print(sigmoid_int)
        x_int = pre_x_int * sigmoid_int
        scaling_factor = scaling_factor * sigmoid_scaling_factor
        self.act_scaling_factor = scaling_factor
        return x_int * scaling_factor, scaling_factor

# ------------------ Demo ------------------
if __name__ == '__main__':
    silu = Intsilu(output_bit=16).cuda()
    x = (torch.rand(2, 4, device='cuda') * 300 - 150)  # 浮点
    # x = torch.tensor(40.6614,150,-150)  # 浮点
    y, scale = silu(x)

    y_fp =a = torch.nn.functional.silu(x)
    print("Input:\n", x)
    print("Output:\n", y)
    print("Scaling factor returned:", scale.item())
    print(y_fp)