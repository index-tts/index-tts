"""CFM.forward() 传给 estimator 的位置参数必须与 DiT.forward() 的签名一致。

纯 CPU、不需要 checkpoint，所以能跑在现有的 `not gpu` CI job 里。

背景（index-tts/index-tts#837）：``CFM.forward()`` 末尾多传了一个 ``prompt_lens``，
它落在 ``DiT.forward()`` 第七个位置参数 ``mask_content`` 上。推理走
``CFM.inference()`` / ``solve_euler()``，那里只传六个参数，所以这个问题只影响
训练和验证路径：

* batch=1 且 ``prompt_lens > 0`` 时 ``mask_content`` 为真，``DiT`` 在 eval 模式下
  把 80 维之后的输入全部置零，损失算的是无条件分支；
* batch>1 时 ``mask_content`` 是多元素张量，对它取布尔值直接抛错。

运行方式：
    uv run --extra test pytest tests/test_cfm_forward.py -v
"""
import pytest

torch = pytest.importorskip("torch")

from indextts.s2mel.modules.flow_matching import CFM  # noqa: E402


IN_CHANNELS = 80
MEL_LEN = 16
PROMPT_LEN = 4
STYLE_DIM = 8
CONTENT_DIM = 8


class _DiTLikeEstimator(torch.nn.Module):
    """按 DiT.forward() 的签名接收参数，并复刻它的 ``mask_content`` 分支。"""

    def __init__(self, in_channels=IN_CHANNELS, content_dim=CONTENT_DIM):
        super().__init__()
        self.mask_content_seen = []
        self.out_proj = torch.nn.Conv1d(in_channels, in_channels, 1)
        self.cond_proj = torch.nn.Linear(content_dim, in_channels)

    def forward(self, x, prompt_x, x_lens, t, style, cond, mask_content=False):
        self.mask_content_seen.append(mask_content)

        # DiT.forward() 在这里对 mask_content 取布尔值；多元素张量会抛 RuntimeError。
        class_dropout = False
        if not self.training and mask_content:
            class_dropout = True

        out = self.out_proj(x)
        # cond: (b, mel_timesteps, content_dim) -> (b, in_channels, mel_timesteps)
        cond = self.cond_proj(cond).transpose(1, 2)
        if class_dropout:
            # DiT 把 in_channels 之后的输入全部置零，等价于丢掉条件
            cond = torch.zeros_like(cond)
        return out + cond


def _make_cfm():
    cfm = CFM.__new__(CFM)  # 跳过 __init__，避免构造完整 DiT 和配置文件
    torch.nn.Module.__init__(cfm)
    cfm.sigma_min = 1e-6
    cfm.in_channels = IN_CHANNELS
    cfm.criterion = torch.nn.MSELoss()
    cfm.zero_prompt_speech_token = False
    cfm.estimator = _DiTLikeEstimator()
    return cfm


def _inputs(batch_size=1):
    x1 = torch.randn(batch_size, IN_CHANNELS, MEL_LEN)
    x_lens = torch.full((batch_size,), MEL_LEN, dtype=torch.long)
    prompt_lens = torch.full((batch_size,), PROMPT_LEN, dtype=torch.long)
    mu = torch.randn(batch_size, MEL_LEN, CONTENT_DIM)
    style = torch.randn(batch_size, STYLE_DIM)
    return x1, x_lens, prompt_lens, mu, style


@pytest.mark.parametrize("batch_size", [1, 2])
def test_forward_does_not_pass_prompt_lens_to_estimator(batch_size):
    """prompt_lens 不是 DiT 的输入，不能落到 mask_content 上。"""
    cfm = _make_cfm().eval()
    x1, x_lens, prompt_lens, mu, style = _inputs(batch_size)

    cfm(x1, x_lens, prompt_lens, mu, style)

    assert cfm.estimator.mask_content_seen == [False]


def test_forward_works_in_eval_mode_with_multiple_prompts():
    """batch>1 时多元素 prompt_lens 曾让 mask_content 的布尔判断抛错。"""
    cfm = _make_cfm().eval()
    x1, x_lens, prompt_lens, mu, style = _inputs(2)

    loss, _ = cfm(x1, x_lens, prompt_lens, mu, style)

    assert torch.isfinite(loss)


def test_forward_eval_loss_matches_train_loss():
    """eval + batch=1 时曾把条件全部丢弃，损失因此与训练分支不同。"""
    cfm = _make_cfm()
    x1, x_lens, prompt_lens, mu, style = _inputs(1)

    # forward() 内部会采样 t 和 z，两次调用前对齐 RNG，才能比较「条件是否被丢弃」
    torch.manual_seed(0)
    cfm.eval()
    eval_loss, _ = cfm(x1, x_lens, prompt_lens, mu, style)

    torch.manual_seed(0)
    cfm.train()
    train_loss, _ = cfm(x1, x_lens, prompt_lens, mu, style)

    assert torch.allclose(eval_loss, train_loss)


def test_inference_path_still_calls_estimator_with_six_arguments():
    """推理路径（solve_euler）不传 mask_content，修复不能改变它。"""
    cfm = _make_cfm().eval()
    x1, x_lens, prompt_lens, mu, style = _inputs(1)

    # solve_euler 的 prompt 参数是 (b, in_channels, prompt_len)
    prompt = torch.randn(1, IN_CHANNELS, PROMPT_LEN)
    t_span = torch.tensor([0.0, 0.5, 1.0])
    cfm.solve_euler(x1.clone(), x_lens, prompt, mu, style, None, t_span, inference_cfg_rate=0.0)

    assert all(seen is False for seen in cfm.estimator.mask_content_seen)
