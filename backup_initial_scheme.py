import torch
from safetensors.torch import save_file
import os
import torch.nn as nn

def initial_embedding(model,args):
    Dtype = model.model.embed_tokens.weight.dtype
    Device = model.model.embed_tokens.weight.device
    if args.initialization == "Xavier":
        model.model.embed_tokens.weight = torch.nn.init.xavier_uniform_(model.model.embed_tokens.weight)
    elif args.initialization == "Kaiming":
        model.model.embed_tokens.weight = torch.nn.init.kaiming_uniform_(model.model.embed_tokens.weight)
    elif args.initialization == "erank_kernel":
        construc_weight = kernel_fun(args, model.model.embed_tokens.weight)
        construc_weight = construc_weight.to(dtype=Dtype, device=Device)
        model.model.embed_tokens.weight.data = construc_weight
    elif args.initialization == "erank_basis":
        construc_weight = basis_fun(args, model.model.embed_tokens.weight)
        construc_weight = construc_weight.to(dtype=Dtype, device=Device)
        model.model.embed_tokens.weight.data = construc_weight
    elif args.initialization == "erank_implicit":
        construc_weight = implicit_fun(args, model.model.embed_tokens.weight)
        construc_weight = construc_weight.to(dtype=Dtype, device=Device)
        model.model.embed_tokens.weight.data = construc_weight
        init_qkv_with_custom_gaussian_and_bias(model, args)
        add_qkv_activation(model, args)

    return model


def kernel_fun(args,weight, is_random=False):
    M, N = weight.shape
    x_int=1
    dx_int=1
    x = torch.linspace(-x_int, x_int, M).reshape(-1, 1)
    dx = torch.linspace(-dx_int, dx_int, N).reshape(1, -1)

    if args.init_name == 'exp':
        scale = 1e3
        lamb = 1e5
        fun=lambda x: scale * (torch.exp(-lamb * x ** 2))
    elif args.init_name  == 'sinc':
        scale = args.sinc_scale #1e2
        lamb = args.sinc_lamb #1e5
        fun= lambda x: scale * torch.sinc(lamb * x)
    elif args.init_name  == 'tanh':
        scale = 1e0
        lamb = 1e6
        fun= lambda x: scale * torch.tanh(lamb * x)
    else:
        raise ValueError(f"no '{args.init_name }' kernal function")

    new_weight = fun(x-dx)
    return new_weight

def basis_fun(args,weight, is_random=False):
    M, N = weight.shape
    if args.init_name  == 'fourier':
        scale = 1e-1
        x=torch.linspace(0, 2*torch.pi, M+1)[:M]
        k=torch.arange(N)
        new_weight = scale*torch.real(torch.exp(1j*k.reshape(1, -1)*x.reshape(-1, 1)))
    elif args.init_name  == 'chebyshev':
        scale = 1e-1
        x = torch.cos(torch.pi * torch.arange(M) / (M - 1))
        k = torch.arange(N)
        new_weight = scale*torch.cos(k.reshape(1, -1) * torch.arccos(x.reshape(-1, 1)))
    else:
        raise ValueError(f"no '{args.init_name }' basis function")
    return new_weight

def implicit_fun(args ,weight,exp_max=21290,exp_min=20,eig=None):
    M, N = weight.shape
    if args.init_name  == 'qr':
        scale = 2e-1
        if eig is None:
            alpha=2.01
            eig=torch.tan(torch.linspace(-torch.pi/alpha,torch.pi/alpha,N))
            eig_min,eig_max=torch.min(eig),torch.max(eig)
            eig=exp_min + (eig - eig_min) * (exp_max - exp_min) / (eig_max - eig_min)
        random_matrix = torch.randn(M,N)
        q, _ = torch.linalg.qr(random_matrix)
        q = q[:, :N]

        new_weight = scale*q@torch.diag(torch.sqrt(eig))

        var = new_weight.var(unbiased=False)
        factor = 0.01 / torch.sqrt(var)
        result = factor * new_weight
        print(f'mean:{result.mean()}, variance:{result.var(unbiased=False)}')
        new_weight = result
    else:
        raise ValueError(f"no '{args.init_name }' implicit method")
    return new_weight

def _replace_linear_with_bias(linear: nn.Linear) -> nn.Linear:
    new = nn.Linear(linear.in_features, linear.out_features, bias=True, device=linear.weight.device, dtype=linear.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(linear.weight)
        new.bias.zero_()
    return new

def init_qkv_with_custom_gaussian_and_bias(model, args):
    """
    1) 把所有 attention 的 q_proj/k_proj/v_proj 替换为 bias=True
    2) weight 用 N(0, std^2) 初始化（std=你定制的“tailored variance”）
    3) bias 用 等差数列 + N(0, noise_std^2)
    """
    # 你可以把这些从 args 里传入
    base_std = getattr(args, "qkv_std", None)  # None 就用一个默认公式
    bias_start = getattr(args, "bias_start", 0.0)
    bias_step  = getattr(args, "bias_step",  0.0)
    bias_noise_std = getattr(args, "bias_noise_std", 0.0)

    for name, module in model.named_modules():
        # 找到带 q_proj/k_proj/v_proj 的注意力模块
        if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
            # 1) 确保有 bias
            if module.q_proj.bias is None:
                module.q_proj = _replace_linear_with_bias(module.q_proj)
            if module.k_proj.bias is None:
                module.k_proj = _replace_linear_with_bias(module.k_proj)
            if module.v_proj.bias is None:
                module.v_proj = _replace_linear_with_bias(module.v_proj)

            # 2) tailored variance：给一个常用默认（你可改成自己的）
            #    例：std = initializer_range / sqrt(fan_in) 这种“人为调方差”
            def pick_std(lin: nn.Linear):
                if base_std is not None:
                    return float(base_std)
                fan_in = lin.in_features
                init_range = getattr(model.config, "initializer_range", 0.02)
                return float(init_range / (fan_in ** 0.5))

            for proj_name in ["q_proj", "k_proj", "v_proj"]:
                lin = getattr(module, proj_name)
                std = pick_std(lin)

                with torch.no_grad():
                    # weight ~ N(0, std^2)
                    lin.weight.normal_(mean=0.0, std=std)
                    #lin.weight.div_(lin.weight.norm(dim=1, keepdim=True))
                    lin.weight.mul_(args.hd_coeffs)



                    # bias = arithmetic progression + gaussian noise
                    out_dim = lin.out_features
                    arith = bias_start + bias_step * torch.arange(out_dim, device=lin.weight.device, dtype=lin.weight.dtype)
                    noise = torch.randn(out_dim, device=lin.weight.device, dtype=lin.weight.dtype) * bias_noise_std
                    lin.bias.copy_(arith + noise)
                    lin.bias.mul_(args.hd_coeffs)

class SincAct(nn.Module):
    def forward(self, x):
        return torch.sinc(x)

class CosAct(nn.Module):
    def forward(self, x):
        return torch.cos(x)

class HatAct(nn.Module):
    """
    hat(x) = max(0, 1 - |x|)
    也叫 triangular / tent function
    """
    def forward(self, x):
        return torch.clamp(1.0 - x.abs(), min=0.0)

def _make_act(name: str) -> nn.Module:
    if name == "none":
        return nn.Identity()
    if name == "tanh":
        return nn.Tanh()
    if name == "sinc":
        return SincAct()
    if name == "cos":
        return CosAct()
    if name == "hat":
        return HatAct()
    raise ValueError(f"Unknown qkv_act: {name}")

def add_qkv_activation(model, args):
    """
    将所有 attention 的 q_proj/k_proj/v_proj 变成 Sequential(Linear, act)
    从而让 Q/K/V 都经过 activation: Q=act(UWq), K=act(UWk), V=act(UWv)
    """
    act_name = getattr(args, "qkv_act", "none")
    act = _make_act(act_name)

    # none 就不改
    if act_name == "none":
        return

    for _, module in model.named_modules():
        if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
            # 避免重复包一层
            if isinstance(module.q_proj, nn.Sequential):
                continue

            module.q_proj = nn.Sequential(module.q_proj, _make_act(act_name))
            module.k_proj = nn.Sequential(module.k_proj, _make_act(act_name))
            module.v_proj = nn.Sequential(module.v_proj, _make_act(act_name))
