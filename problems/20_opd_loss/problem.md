# 20 · OPD loss（On-Policy Distillation）
<!-- lib: torch | minutes: 20 | level: 3 -->

学生模型自己生成了一句话。每生成一个 token，就让冻结的老师在相同前缀上给这个 token 打分。假设学生给某个词的概率是 0.2，老师给 0.4。老师更看好这个词，所以希望这次更新提高学生生成它的概率。[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)

## 实现一次学生更新

实现 `opd_loss(student_logp, teacher_logp, mask)`。本题采用 sampled-token reverse KL 的策略梯度形式。每个 batch 刚由当前学生采样，只使用一次。两个模型对同一个已采样 token 的自然对数概率已经给出，形状都是 `(B, T)`。同形状布尔 mask 中，True 表示有效回答 token。

1. 每个有效 token 的优势是 A = teacher_logp − student_logp。上例中 A = log(0.4 / 0.2) ≈ 0.693。
2. 把优势视为固定的学习信号。每个 token 的代理损失是 −A × student_logp。先想想：当 A 为正，梯度下降会把这个 token 的 log 概率往哪个方向推？
3. 返回整个 batch 所有有效 token 的平均代理损失。只有学生接收梯度。全为 False 时返回可反传的标量零，学生梯度也全为零。

## 为什么要固定优势？

把前缀固定，reverse KL 是在学生分布下对 log(学生概率 / 老师概率) 取期望。对学生参数求导时，采到各个 token 的概率也随参数变化。这里用采样 token 的策略梯度来表示这部分更新。代理损失的用途是让反向传播得到这个方向，它的数值可以为负。

**面试追问**　如果直接对已采样 token 的 `(student_logp - teacher_logp).mean()` 做反向传播，学生接收到的梯度还包含老师的打分吗？
