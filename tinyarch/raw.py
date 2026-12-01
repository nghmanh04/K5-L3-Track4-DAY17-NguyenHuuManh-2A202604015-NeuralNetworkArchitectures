"""Bước 1 · Mạng nơ-ron "thô": chỉ có tensor, phép nhân ma trận và autograd.

Không nn.Linear, không optimizer, không F.cross_entropy. Bạn viết ba hàm:
  TODO-1a forward()        x -> logits
  TODO-1b cross_entropy()  logits, nhãn -> một số loss
  TODO-1c sgd_step()       cập nhật trọng số bằng tay
"""
import math
import torch
import torch.nn as nn


class RawMLP(nn.Module):
    """784 -> hidden -> 10. Trọng số là tensor thường (bọc nn.Parameter chỉ để train.py đếm và lưu)."""

    def __init__(self, hidden=64):
        super().__init__()
        # Khởi tạo He: phương sai 2/fan_in, để tín hiệu không to dần hay tắt dần qua ReLU
        self.W1 = nn.Parameter(torch.randn(784, hidden) * math.sqrt(2 / 784))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(hidden, 10) * math.sqrt(2 / hidden))
        self.b2 = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        """x: (B, 1, 28, 28) -> logits (B, 10)."""
        hidden = torch.relu(x.flatten(1) @ self.W1 + self.b1)
        return hidden @ self.W2 + self.b2


def cross_entropy(logits, y):
    """Trung bình của -log p(nhãn đúng), với p = softmax(logits).
    Gợi ý: log softmax = logits - logsumexp(logits) (ổn định số hơn là exp rồi chia)."""
    centered = logits - logits.amax(dim=1, keepdim=True)
    correct = centered.gather(1, y[:, None]).squeeze(1)
    return (centered.logsumexp(dim=1) - correct).mean()


@torch.no_grad()
def sgd_step(params, lr):
    """Sau loss.backward(): mỗi tham số đi ngược gradient một bước lr, rồi xoá gradient."""
    for param in params:
        if param.grad is not None:
            param.add_(param.grad, alpha=-lr)
            param.grad = None
