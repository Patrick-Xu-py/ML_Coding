# 19 · GRPO loss
<!-- lib: torch | minutes: 25 | level: 3 -->

同一个问题，旧策略采样了两个回答，奖励分别为 1 和 3。哪个回答应该变得更容易生成？先算组内平均奖励 2，再算每个回答比平均值高多少。GRPO（Group Relative Policy Optimization）用这个相对分数训练当前策略。[DeepSeekMath](https://arxiv.org/abs/2402.03300)

## 从两个奖励算出优势

实现 `group_advantages(rewards, eps=1e-8)`。输入和输出形状都是 `(B, G)`，B 是问题数，G 是每个问题的回答数。每个奖励减去本组均值，再除以本组的总体标准差加 eps。奖励 [1, 3] 的优势约为 [-1, 1]。同一问题的回答得分全部相等时，优势全为零。

## 从优势算出训练损失

实现 `grpo_loss(logp, old_logp, ref_logp, rewards, mask, clip_eps=0.2, beta=0.04)`，返回一个可反传的标量。三个 logp 都是形状为 `(B, G, T)` 的浮点张量，分别来自当前策略、生成回答的旧策略、冻结的参考策略。每个值都是对应位置实际采到的 token 的自然对数概率。布尔 mask 形状相同，True 表示参与训练的回答 token。每个回答至少包含一个有效 token。

1. 算概率比 r = exp(logp − old_logp)。例如同一个 token 的概率从 0.2 升到 0.3，r 就是 1.5。
2. 把回答的优势 A 分给它的每个有效 token。分别计算 r × A 和 clamp(r, 1 − clip_eps, 1 + clip_eps) × A，取较小值作为策略目标。比如 A = 1、r = 1.5、clip_eps = 0.2，目标取 1.2。如果 A = −1，目标取 −1.5。
3. 令 d = ref_logp − logp。每个 token 的损失为「负策略目标 + beta × (exp(d) − 1 − d)」。后半项约束当前策略偏离参考策略的程度。
4. 每个回答先对自己的有效 token 求平均，再对所有回答求平均，让长短回答各占一票。仅当前策略接收梯度，旧策略、参考策略和奖励都是固定输入。

**面试追问**　如果新旧策略相同，且 beta 为零，为什么平均 loss 可以为零，但梯度仍然能推动策略学习？
