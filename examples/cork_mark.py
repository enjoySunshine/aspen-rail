import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

beats = Tensor([1.0, 2.0, 3.0, 4.0])
pair = Tensor([1.0, -1.0])
three = Tensor([1.0, 3.0, 2.0])
flat = Tensor([2.0, 2.0, 2.0, 2.0])

show("相加", beats.sum().reshape(1))
attempt("余弦", lambda: beats.dct2())
attempt("正弦", lambda: nn.SineFold()(beats))
attempt("短余", lambda: pair.dct2())
attempt("短正", lambda: nn.SineFold()(pair))
attempt("三余", lambda: three.dct2())
attempt("三正", lambda: nn.SineFold()(three))
attempt("齐余", lambda: flat.dct2())
attempt("齐正", lambda: nn.SineFold()(flat))

def graded(sine):
    x = Tensor([1.0, 2.0, 3.0, 4.0])
    if sine:
        nn.SineFold()(x).sum().backward()
    else:
        x.dct2().sum().backward()
    return x.grad

try:
    show("余记", graded(False))
except Exception as exc:
    traceback.print_exc()
    print("余记", type(exc).__name__, exc)
try:
    show("正记", graded(True))
except Exception as exc:
    traceback.print_exc()
    print("正记", type(exc).__name__, exc)
