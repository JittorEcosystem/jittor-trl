"""First-order training with a frozen CUDA readout and dynamic input dimensions."""


def readout_gradient(gradient, weight, torch):
    batch, length, vocab = gradient.shape
    matrix = gradient.reshape(1, batch * length, vocab).contiguous()
    matrix.sync()
    result = torch.bmm(matrix, weight.unsqueeze(0))
    result.sync()
    return result.reshape(batch, length, weight.shape[-1])


def operation(torch):
    class Frozen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            ctx.save_for_backward(weight)
            return torch.nn.functional.linear(x.reshape(-1, x.shape[-1]), weight).reshape(*x.shape[:-1], -1)

        @staticmethod
        def backward(ctx, gradient):
            weight, = ctx.saved_tensors
            return readout_gradient(gradient, weight, torch), None
    return Frozen.apply
