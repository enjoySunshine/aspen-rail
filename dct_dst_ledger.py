"""四拍双账：未归一化 DCT-II（余弦账）与 DST-II（正弦账），tinygrad float32。

题面把变换后的逐格输出叫“账”，把输出之和对原始输入的一阶梯度叫“记号”。
两套账必须同时留下、各自成账：

    余弦账（DCT-II，未归一化，前置因子 2）:
        C_k(x) = 2 * sum_n x_n * cos(pi * k * (2n+1) / (2N)),  k = 0..N-1

    正弦账（DST-II，未归一化，前置因子 2）:
        S_k(x) = 2 * sum_n x_n * sin(pi * (k+1) * (2n+1) / (2N)), k = 0..N-1

记号是 sum_k 账格 对输入 x_n 的梯度，由 tinygrad 自动求导得到：

    余弦记号 mC_n = 2 * sum_k cos(pi * k * (2n+1) / (2N))
    正弦记号 mS_n = 2 * sum_k sin(pi * (k+1) * (2n+1) / (2N))

题面每串数字都是 7 位小数的规格值，末位带 float32 运算噪声（同一公式在
不同后端/求和次序下可有约 3e-6 的末位漂移），因此逐格按 SPEC_TOL 容差
对账；格数、符号、输入和、独立成账、记号关系等硬性约束用严格断言。

三个“用错参数”的反例同样在本脚本复现并对账：
  * 漏掉末尾那次加倍：前置因子 2 去掉，全账正好减半；
  * 拿掉半格偏移：余弦角改成 cos(pi * k * n / N)；
  * 正弦频率下标从 0 起算：角改成 sin(pi * k * (2n+1) / (2N))，
    首格变 0，题面正弦末格 -4.0000005 被挤出账外。

直接运行 `python3 dct_dst_ledger.py` 会打印全部账表并逐项校验；
本仓库默认 METAL 后端在本机等待信号会挂死，脚本在导入 tinygrad 前
默认把 DEV 设为 CPU（显式设置 DEV 时以外部环境为准）。
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("DEV", "CPU")

from tinygrad import Tensor, dtypes  # noqa: E402

# 题面数字为 7 位小数规格值；float32 路径实测最大末位漂移约 2.6e-6。
SPEC_TOL = 5e-6
NEAR_ZERO = 1e-5

# ---- 题面固定拍组（每组各自成账，格数等于拍数）----
FOUR_BEATS = (1.0, 2.0, 3.0, 4.0)        # 四拍 1、2、3、4
TWO_BEATS = (1.0, -1.0)                  # 另有两拍 1、-1，单独成账
THREE_BEATS = (1.0, 3.0, 2.0)             # 再留三拍 1、3、2，只有三格
ALL_TWO_BEATS = (2.0, 2.0, 2.0, 2.0)      # 四拍每一拍都是 2

# ---- 题面账表（按频率格顺序）----
COS_FOUR = [20.0, -6.3086443, 0.0000005, -0.4483423]
SIN_FOUR = [13.0656300, -5.6568532, 5.4119616, -4.0000005]
COS_TWO = [0.0, 2.8284268]
SIN_TWO = [-0.0000001, 4.0]
COS_THREE = [12.0, -1.7320507, -3.0000012]
SIN_THREE = [9.0, -1.7320511, -0.0000010]
SIN_ALL_TWO = [10.4525032, None, 4.3295698, None]  # 余弦全 2 只给定首格 16

# ---- 三个反例的题面账表 ----
HALF_COS_FOUR = [10.0, -3.1543221, 0.0000002, -0.2241712]   # 漏末尾加倍
NOSHIFT_COS_FOUR = [20.0, -0.8284264, -4.0000019, 4.8284292]  # 拿掉半格偏移
SIN_FROM_ZERO_FOUR = [0.0, 13.0656300, -5.6568532, 5.4119616]  # 正弦下标 0 起算

# ---- 题面记号（四拍的 sum 梯度，只点名前两格）----
MARK_FIRST = 6.0273399
COS_MARK_SECOND = -0.4966059
SIN_MARK_SECOND = 0.4966059


def _as_tensor(x) -> Tensor:
  if isinstance(x, Tensor):
    return x.cast(dtypes.float)
  return Tensor(list(x), dtype=dtypes.float)


def _index_grid(n: int) -> tuple[Tensor, Tensor]:
  """n 行（拍）x n 列（频率格）的下标网格：行内 n、列内 k。"""
  nn = Tensor.arange(n, dtype=dtypes.float).reshape(n, 1)
  kk = Tensor.arange(n, dtype=dtypes.float).reshape(1, n)
  return nn, kk


def dct(x, double: bool = True, half_grid: bool = True) -> Tensor:
  """余弦账 DCT-II。

  double=False 复现“漏掉末尾那次加倍”（去掉前置因子 2，整账减半）；
  half_grid=False 复现“拿掉半格偏移”（角为 pi*k*n/N，而非 pi*k*(2n+1)/(2N)）。
  """
  x = _as_tensor(x)
  n = x.shape[0]
  nn, kk = _index_grid(n)
  if half_grid:
    angle = Tensor(math.pi) * kk * (2 * nn + 1) / (2 * n)
  else:
    angle = Tensor(math.pi) * kk * nn / n
  cells = (x.reshape(1, n) @ angle.cos()).reshape(n)
  return 2 * cells if double else cells


def dst(x, k_start: int = 1, double: bool = True) -> Tensor:
  """正弦账 DST-II。

  k_start=1 是题面规格（频率格 k=0..N-1 对应 (k+1)）；
  k_start=0 复现“频率下标从 0 起算”：首格恒 0，末格被换掉、-4.0000005 丢失。
  """
  x = _as_tensor(x)
  n = x.shape[0]
  nn, kk = _index_grid(n)
  angle = Tensor(math.pi) * (kk + k_start) * (2 * nn + 1) / (2 * n)
  cells = (x.reshape(1, n) @ angle.sin()).reshape(n)
  return 2 * cells if double else cells


def dct_mark(x) -> Tensor:
  """余弦记号：余弦账各格之和对原始输入的一阶梯度。"""
  t = _as_tensor(x)
  dct(t).sum().backward()
  return t.grad


def dst_mark(x) -> Tensor:
  """正弦记号：正弦账各格之和对原始输入的一阶梯度。"""
  t = _as_tensor(x)
  dst(t).sum().backward()
  return t.grad


def values(t: Tensor) -> list[float]:
  return [float(v) for v in t.numpy().reshape(-1)]


def rounded(vals) -> list[float]:
  return [round(float(v), 7) for v in vals]


def close(got: float, want: float, tol: float = SPEC_TOL) -> bool:
  return math.isclose(float(got), float(want), rel_tol=0.0, abs_tol=tol)


def assert_ledger(name: str, got, want: list[float | None], tol: float = SPEC_TOL) -> None:
  """逐格对账；want 中的 None 表示题面未给该格数值，只检查格数。"""
  g = values(got) if isinstance(got, Tensor) else [float(v) for v in got]
  assert len(g) == len(want), f"{name}: 格数 {len(g)} != 题面 {len(want)}"
  bad = []
  for i, (gv, wv) in enumerate(zip(g, want)):
    if wv is not None and not close(gv, wv, tol):
      bad.append((i + 1, gv, wv, abs(gv - wv)))
  assert not bad, (
    f"{name} 对账失败（容差 {tol:.0e}）："
    + "；".join(f"第{i}格 got={g:.7f} want={w:.7f} d={d:.2e}" for i, g, w, d in bad)
    + f"\n  实算 {rounded(g)}\n  题面 {[w for w in want]}"
  )


def print_row(label: str, vals) -> None:
  print(f"  {label:<26}" + "  ".join(f"{v:>12.7f}" for v in rounded(vals)))


def print_tables(c4, s4, c2, s2, c3, s3, c42, s42, mc, ms, half, noshift, s0) -> None:
  print("=" * 84)
  print("余弦账（DCT-II）与正弦账（DST-II），未归一化、前置因子 2，float32 / CPU")
  print("=" * 84)
  print("四拍 1、2、3、4（两套账同时留）：")
  print_row("余弦账", c4)
  print_row("正弦账", s4)
  print("另有两拍 1、-1（单独成账，只有两格）：")
  print_row("余弦账", c2)
  print_row("正弦账", s2)
  print("再留三拍 1、3、2（只有三格）：")
  print_row("余弦账", c3)
  print_row("正弦账", s3)
  print("四拍每一拍都是 2：")
  print_row("余弦账", c42)
  print_row("正弦账", s42)
  print("四拍的记号（sum 对输入的梯度）：")
  print_row("余弦记号", mc)
  print_row("正弦记号", ms)
  print("反例对账：")
  print_row("漏末尾加倍（余弦减半）", half)
  print_row("拿掉半格偏移", noshift)
  print_row("正弦下标从 0 起算", s0)
  print("-" * 84)


def verify() -> None:
  # ---- 正账：三组拍各自同时留余弦账与正弦账 ----
  c4 = dct(FOUR_BEATS)
  s4 = dst(FOUR_BEATS)
  c2 = dct(TWO_BEATS)
  s2 = dst(TWO_BEATS)
  c3 = dct(THREE_BEATS)
  s3 = dst(THREE_BEATS)
  c42 = dct(ALL_TWO_BEATS)
  s42 = dst(ALL_TWO_BEATS)

  # ---- 记号（自动求导）----
  mc = values(dct_mark(FOUR_BEATS))
  ms = values(dst_mark(FOUR_BEATS))

  # ---- 反例路径 ----
  half = values(dct(FOUR_BEATS, double=False))
  noshift = values(dct(FOUR_BEATS, half_grid=False))
  s0 = values(dst(FOUR_BEATS, k_start=0))

  print_tables(values(c4), values(s4), values(c2), values(s2),
               values(c3), values(s3), values(c42), values(s42),
               mc, ms, half, noshift, s0)

  # ---- 题面全部数字逐项对账 ----
  assert_ledger("四拍·余弦账", c4, COS_FOUR)
  assert_ledger("四拍·正弦账", s4, SIN_FOUR)
  assert_ledger("两拍·余弦账", c2, COS_TWO)
  assert_ledger("两拍·正弦账", s2, SIN_TWO)
  assert_ledger("三拍·余弦账", c3, COS_THREE)
  assert_ledger("三拍·正弦账", s3, SIN_THREE)

  c42v, s42v = values(c42), values(s42)
  assert close(c42v[0], 16.0), f"全 2 余弦首格应为 16，实得 {c42v[0]}"
  assert all(abs(v) < NEAR_ZERO for v in c42v[1:]), f"全 2 余弦其余三格应靠近 0：{rounded(c42v)}"
  assert_ledger("全 2 四拍·正弦账（题面点名首/第三格）", s42, SIN_ALL_TWO)
  assert all(abs(s42v[i]) < NEAR_ZERO for i in (1, 3)), f"全 2 正弦第二、四格应靠近 0：{rounded(s42v)}"

  assert_ledger("反例·漏掉末尾加倍", half, HALF_COS_FOUR)
  assert_ledger("反例·拿掉半格偏移", noshift, NOSHIFT_COS_FOUR)
  assert_ledger("反例·正弦频率下标从 0 起算", s0, SIN_FROM_ZERO_FOUR)

  # ---- 记号数值 ----
  assert close(mc[0], MARK_FIRST), f"余弦记号首格应在 6.0273399 附近，实得 {mc[0]:.7f}"
  assert close(mc[1], COS_MARK_SECOND), f"余弦记号第二格应为 -0.4966059，实得 {mc[1]:.7f}"
  assert close(ms[0], MARK_FIRST), f"正弦记号首格应在 6.0273399 附近，实得 {ms[0]:.7f}"
  assert close(ms[1], SIN_MARK_SECOND), f"正弦记号第二格应为 0.4966059，实得 {ms[1]:.7f}"

  # ---- 题面硬性约束（不只是数值）----
  c4v, s4v = values(c4), values(s4)
  c2v, s2v = values(c2), values(s2)
  c3v, s3v = values(c3), values(s3)

  # 四拍相加保持 10；余弦 DC 格 = 前置因子 2 × 输入和 = 20。
  assert sum(FOUR_BEATS) == 10.0, "四拍输入之和必须保持 10"
  assert close(c4v[0], 20.0) and close(c4v[0], 2.0 * sum(FOUR_BEATS)), (
    f"余弦首格必须是 2×四拍和=20，实得 {c4v[0]:.7f}")

  # 正弦末格 -4.0000005 的负号必须留着，不能收成 4。
  assert s4v[3] < 0.0, f"正弦末格必须为负，实得 {s4v[3]:.7f}"
  assert close(s4v[3], -4.0000005), f"正弦末格应为 -4.0000005，实得 {s4v[3]:.7f}"
  assert not close(s4v[3], 4.0), "正弦末格不能被收成 +4"

  # 两拍单独成账：恰两格，且数值属于两拍账，不并入四拍账。
  assert len(TWO_BEATS) == 2 and len(c2v) == len(s2v) == 2, "两拍账必须只有两格"
  assert not (close(c2v[0], c4v[0]) and close(c2v[1], c4v[1])), "两拍账不得并进四拍账"

  # 三拍只有三格。
  assert len(THREE_BEATS) == 3 and len(c3v) == len(s3v) == 3, "三拍账必须只有三格"

  # 正弦 0 起算反例：首格为 0，且题面末格 -4.0000005 被丢在账外。
  assert close(s0[0], 0.0), f"0 起算正弦首格必须为 0，实得 {s0[0]:.7f}"
  assert not any(close(v, SIN_FOUR[3]) for v in s0), "0 起算时末格 -4.0000005 必须丢失"
  assert close(s0[3], SIN_FROM_ZERO_FOUR[3]), "0 起算末格应变成 5.4119616"

  # 两套记号首格都在 6.0273399 附近（彼此相近），但首格相同/相近不能拿来收场：
  # 两账的账值整体不同，且第二格记号符号相反。
  assert abs(mc[0] - ms[0]) < SPEC_TOL, "两套记号首格应都在 6.0273399 附近"
  ledgers_differ = any(not close(a, b) for a, b in zip(c4v, s4v))
  assert ledgers_differ, "余弦账与正弦账是两套不同的账，不能因记号首格相近而收场"
  assert mc[1] < 0.0 < ms[1] and not close(mc[1], ms[1]), (
    f"两套记号第二格应符号相反：余弦 {mc[1]:.7f} / 正弦 {ms[1]:.7f}")

  print("all checks passed")


if __name__ == "__main__":
  verify()
