# Nominal-to-Innovation Flow

## 总览

可以把它做成一个非常明确的 **Nominal-to-Innovation Flow**：

$$
A_t^- \;\xrightarrow{\text{trend estimation}}\; g_t \;\xrightarrow{\text{extrapolation}}\; \bar A_t^+
$$

$$
\bar A_t^+ \;\xrightarrow{\text{innovation generation}}\; \hat A_t^+ = \bar A_t^+ + \Delta\hat A_t^+.
$$

关键不是把"趋势向量"直接送进扩散头，而是：

> **趋势向量先被解码成与预测 horizon 对齐的名义未来轨迹；生成模型再从这条名义未来轨迹出发，生成环境和任务要求的修正量。**

A2A 当前是把历史序列用 CNN 编成 $z_0$，再从 $z_0$ 流到未来 latent $z_1$。我们则把 source 改成已经外推到未来时间域的 $\bar A_t^+$，source 和 target 在时间位置上完全对应。

---

## 1. 问题定义

历史执行动作：

$$
A_t^- = [a_{t-n+1}, \ldots, a_t] \in \mathbb{R}^{n \times d}.
$$

未来动作 chunk：

$$
A_t^+ = [a_{t+1}, \ldots, a_{t+H}] \in \mathbb{R}^{H \times d}.
$$

目标是构造：

$$
\bar A_t^+ = F_{\text{ext}}(A_t^-),
$$

它表示：

> 假如当前运动趋势自然延续，未来 $H$ 步应该是什么样。

然后定义真实 innovation：

$$
R_t^* = A_t^+ - \bar A_t^+.
$$

生成头只学习：

$$
R_t^* \sim p(R \mid I_{\leq t}, A_t^-).
$$

最终输出：

$$
\hat A_t^+ = \bar A_t^+ + \hat R_t.
$$

---

## 2. 第一步：从历史中估计局部趋势

第一版不要立刻用复杂神经网络，建议使用**带时间权重的局部多项式拟合**。它可解释，也能明确说明"趋势"是什么。

设历史时间为：

$$
s_k = -(n-1-k)\Delta t, \qquad k=0,\ldots,n-1.
$$

以当前动作 $a_t$ 为锚点，拟合：

$$
a(s) \approx a_t + s\,v_t + \frac{1}{2}s^2 b_t.
$$

其中：

- $v_t$：局部一阶趋势；
- $b_t$：局部二阶趋势，不一定是物理加速度，更准确地说是动作曲率。

优化：

$$
(\hat v_t, \hat b_t) = \arg\min_{v,b} \sum_{k=0}^{n-1} w_k \left| a_{t-n+1+k} - a_t - s_k v - \frac{1}{2}s_k^2 b \right|^2 + \lambda_b |b|^2.
$$

权重可令最近帧更重要：

$$
w_k = \exp(\eta s_k).
$$

得到趋势描述：

$$
g_t = [a_t, \hat v_t, \hat b_t, e_t],
$$

其中拟合误差：

$$
e_t = \frac{1}{n} \sum_k \left| a_{t-n+1+k} - \hat a(s_k) \right|^2
$$

表示当前趋势的可信度。

---

## 3. 第二步：把趋势外推到未来 horizon

对于未来第 $h$ 步：

$$
u_h = h \Delta t,
$$

最直接的名义轨迹是：

$$
\bar a_{t+h} = a_t + u_h \hat v_t + \frac{1}{2} u_h^2 \hat b_t.
$$

于是：

$$
\bar A_t^+ = [\bar a_{t+1}, \ldots, \bar a_{t+H}].
$$

但纯二阶外推容易在长 horizon 发散。建议加入趋势可信度门控：

$$
\rho_t = \exp(-\gamma e_t), \qquad 0 < \rho_t \leq 1,
$$

然后：

$$
\bar a_{t+h} = a_t + \rho_t \left( u_h \hat v_t + \frac{1}{2} u_h^2 \hat b_t \right).
$$

含义是：

- 历史运动稳定、拟合误差小时，充分延续趋势；
- 历史抖动、发生接触或执行误差大时，名义轨迹退化到保持当前位置；
- 后续生成头拥有更大的修正空间。

实际实现还应对 $(\hat v_t, \hat b_t)$ 做数据分位数裁剪，避免异常外推。

---

## 4. 不建议直接生成逐帧 residual

最简单可以直接定义：

$$
R_t^* = A_t^+ - \bar A_t^+.
$$

但更推荐在一个**边界约束的 residual basis** 中生成 innovation。

原因是：如果直接预测 $H \times d$ 个残差，网络可能在 chunk 的起点产生突跳，破坏当前位置和速度连续性。

加入当前时刻作为 $s=0$，令未来归一化时间：

$$
s_h = \frac{h}{H}, \qquad h=0,\ldots,H.
$$

构造残差：

$$
r(s) = \sum_{j=1}^{K} c_j \phi_j(s).
$$

选择：

$$
\phi_j(s) = s^2 B_j(s),
$$

其中 $B_j$ 可以是 B-spline、DCT 或普通多项式基。

因为有 $s^2$，天然满足：

$$
r(0) = 0, \qquad r'(0) = 0.
$$

所以：

$$
\hat a(t^+) = a_t, \qquad \dot{\hat a}(t^+) = \hat v_t.
$$

如果希望位置、速度、加速度都连续，则用：

$$
\phi_j(s) = s^3 B_j(s),
$$

此时：

$$
r(0) = r'(0) = r''(0) = 0.
$$

记所有基函数组成矩阵：

$$
\Phi \in \mathbb{R}^{H \times K}.
$$

未来动作写成：

$$
A_t^+ = \bar A_t^+ + \Phi C_t^*,
$$

其中：

$$
C_t^* = \arg\min_C \left| \Phi C - (A_t^+ - \bar A_t^+) \right|^2 + \lambda_C |C|^2.
$$

这个线性求解可以离线预计算：

$$
C_t^* = (\Phi^\top \Phi + \lambda_C I)^{-1} \Phi^\top (A_t^+ - \bar A_t^+).
$$

生成模型只需要预测：

$$
C_t^* \in \mathbb{R}^{K \times d}.
$$

通常 $K < H$，所以生成维度也会下降。

---

## 5. Flow Matching 应该如何定义

这里最优雅的定义不是"从历史系数流到未来系数"，而是：

> **从名义未来轨迹附近，流向真实未来轨迹。**

在 coefficient space 中采样：

$$
C_0 = \sigma_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
$$

目标：

$$
C_1 = C_t^*.
$$

插值路径：

$$
C_\tau = (1-\tau) C_0 + \tau C_1.
$$

目标速度：

$$
U^* = C_1 - C_0.
$$

网络预测：

$$
v_\theta = v_\theta(C_\tau, \tau, c_t, g_t, \bar A_t^+),
$$

其中：

- $c_t$：视觉、语言等任务条件；
- $g_t$：动作趋势描述；
- $\bar A_t^+$：名义未来轨迹。

Flow loss：

$$
\mathcal{L}_{\mathrm{FM}} = \mathbb{E} \left[ \left| v_\theta(C_\tau, \tau, c_t, g_t, \bar A_t^+) - (C_1 - C_0) \right|^2 \right].
$$

在动作空间中，它等价于：

$$
A_\tau = \bar A_t^+ + \Phi C_\tau.
$$

当 $\tau=0$：

$$
A_0 = \bar A_t^+ + \Phi C_0,
$$

也就是名义趋势附近的 source distribution。

当 $\tau=1$：

$$
A_1 = \bar A_t^+ + \Phi C_1 \approx A_t^+.
$$

因此可以准确地说：

$$
p_0 = \mathcal{N}\left( \bar A_t^+, \, \sigma_t^2 \Phi \Phi^\top \right)
$$

而不是从过去动作分布直接出发。

---

## 6. 为什么不能令 $C_0 = 0$

如果始终令：

$$
C_0 = 0,
$$

单步预测就是：

$$
\hat C_1 = v_\theta(0, 0, \text{condition}),
$$

它很容易退化成普通条件回归，失去多模态性。

所以训练时建议：

$$
C_0 = \sigma_t \epsilon.
$$

推理时有两种模式：

确定性控制：

$$
C_0 = 0.
$$

多模态采样：

$$
C_0^{(m)} = \sigma_t \epsilon^{(m)}, \qquad m=1,\ldots,M.
$$

一次生成多条候选轨迹，再由 value、视觉一致性或安全模块选择。

A2A 的实验也显示，完全依赖历史初始化可能更确定，并且对历史误差敏感；加入小幅噪声能增加多模态性并改善部分泛化表现。

---

## 7. 噪声尺度应该与趋势可信度相关

固定噪声可以作为第一版，但更合理的是：

$$
\sigma_t = \sigma_{\min} + \alpha \, \operatorname{clip}(e_t, 0, e_{\max}).
$$

即：

- 趋势拟合稳定时，source 紧贴名义轨迹；
- 历史动作混乱时，扩大 source distribution；
- 网络有机会摆脱错误趋势；
- 不需要对所有样本施加同样大小的噪声。

还可以加入运动变化率：

$$
\sigma_t = f_\sigma\left( e_t, \, |\hat b_t|, \, |\Delta a_t - \Delta a_{t-1}| \right).
$$

第一版不必学习 $f_\sigma$，用简单归一化公式即可。

---

## 8. 推荐的网络结构

不需要再用 CNN 编码动作历史。

```text
历史执行动作 A⁻
      │
      ▼
Weighted local polynomial fit
      │
      ├── trend token g = [a_t, v_t, b_t, error]
      │
      ▼
Nominal extrapolator
      │
      ▼
名义未来轨迹 Ā⁺
      │
      ├──────────────────────────┐
      │                          │
视觉/语言条件 c                  │
      │                          │
      ▼                          │
Innovation Flow Head             │
输入 Cτ，输出 coefficient velocity│
      │                          │
      ▼                          │
Ĉ₁                               │
      │                          │
      ▼                          │
ΦĈ₁                              │
      └───────────＋──────────────┘
                  │
                  ▼
             未来动作 Â⁺
```

Flow head 可继续使用 AdaLN-MLP：

$$
\text{AdaLN condition} = \operatorname{MLP}\left([c_t, g_t, \operatorname{Pool}(\bar A_t^+)]\right).
$$

如果 $K \times d$ 不大，例如 $K=6, d=7$，直接 flatten 后使用 MLP 就够了：

```python
condition = concat(
    visual_feature,
    trend_feature,
    nominal_feature,
    flow_time_embedding,
)

velocity = adaln_mlp(c_tau, condition)
```

如果未来 horizon 较长，则把每个 basis coefficient 当作 token，用小型 Transformer。

---

## 9. 完整训练损失

仅使用 flow loss 可能不足以保证一步推理质量。建议：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + \lambda_a \mathcal{L}_{\mathrm{action}} + \lambda_v \mathcal{L}_{\mathrm{velocity}} + \lambda_j \mathcal{L}_{\mathrm{jerk}}.
$$

一步预测：

$$
\hat C_1 = C_0 + v_\theta(C_0, 0, c_t, g_t, \bar A_t^+).
$$

解码：

$$
\hat A_t^+ = \bar A_t^+ + \Phi \hat C_1.
$$

动作损失：

$$
\mathcal{L}_{\mathrm{action}} = \operatorname{Huber}(\hat A_t^+, A_t^+).
$$

速度损失：

$$
\mathcal{L}_{\mathrm{velocity}} = \operatorname{Huber}(\Delta \hat A_t^+, \Delta A_t^+).
$$

Jerk 损失：

$$
\mathcal{L}_{\mathrm{jerk}} = \left| \Delta^3 \hat A_t^+ \right|_1.
$$

由于残差基已经硬保证 chunk 起点连续性，连续性 loss 不需要承担主要职责。

---

## 10. 训练流程

每个样本离线构造：

```text
输入：
历史动作 A_hist
未来动作 A_future

1. 从 A_hist 拟合 v_t、b_t
2. 计算拟合误差 e_t
3. 外推名义未来 A_nominal
4. 计算 residual:
      R = A_future - A_nominal
5. 用固定 residual basis 拟合 coefficient:
      C_target = pinv(Phi) @ R
6. 缓存：
      trend feature
      A_nominal
      C_target
```

训练时：

```text
1. sample tau ~ Uniform(0, 1)
2. sample epsilon ~ N(0, I)
3. C0 = sigma(error) * epsilon
4. C_tau = (1-tau) * C0 + tau * C_target
5. target velocity = C_target - C0
6. flow head predicts velocity
7. calculate FM loss
8. perform one-step reconstruction
9. calculate action-space losses
```

推理时：

```text
1. 读取最近 n 步执行动作
2. 拟合趋势
3. 外推名义未来 A_nominal
4. 取 C0 = 0 或小噪声
5. 单步：
      C_hat = C0 + v_theta(C0, 0, condition)
6. A_hat = A_nominal + Phi @ C_hat
7. 执行前 k 步，滚动重规划
```

---

## 11. 一个更稳妥的最小可行版本

第一版不要一次加入所有设计，建议按下面实现：

### 趋势模型

先只使用一阶趋势：

$$
\bar a_{t+h} = a_t + \rho_t \, h \Delta t \, \hat v_t.
$$

二阶趋势可能在噪声或接触附近发散。一阶模型跑通后再加入 $\hat b_t$。

### Innovation 表示

先直接使用：

$$
R_t^* = A_t^+ - \bar A_t^+.
$$

验证方法有效后，再换成：

$$
R_t^* = \Phi C_t^*.
$$

### 生成模型

保留 A2A 原来的 AdaLN-MLP flow head，只改变 source/target：

- 原来：history latent $\to$ future latent；
- 现在：nominal future + noise $\to$ real future。

这样代码改动最少，归因也最清楚。

---

## 12. 动作类型必须区分

### 绝对关节位置或绝对末端位姿

可以直接拟合和外推。

### 速度命令

应拟合速度趋势：

$$
v_{t+h}^{\mathrm{nom}} = v_t + h \Delta t \, \hat{\dot v}_t.
$$

必要时先积分到位置空间进行连续性约束。

### Delta action

不建议直接对 delta action 做多项式外推。应先累积为局部状态轨迹：

$$
q_{t-k} = q_t - \sum_{j=t-k+1}^{t} \Delta q_j,
$$

在状态空间拟合趋势，然后再差分得到 nominal delta action。

### SE(3) 位姿

平移部分正常拟合；旋转需要在李代数中处理：

$$
\xi_k = \log(R_t^\top R_{t-k}),
$$

拟合角速度趋势后：

$$
\bar R_{t+h} = R_t \exp(h \Delta t \, \hat\omega_t).
$$

不要直接对四元数四个分量做多项式拟合。

### 夹爪开合

独立使用 binary/event head，不进入连续趋势流。

---

## 13. 最关键的消融

必须用消融证明收益来自"未来外推"，而不只是换了 residual learning：

1. Past coefficient $\rightarrow$ future coefficient；
2. History encoder $\rightarrow$ future action；
3. Zero-order nominal：未来全复制 $a_t$；
4. Constant-velocity nominal；
5. Constant-acceleration nominal；
6. Nominal trajectory as condition only；
7. Nominal trajectory as source；
8. Full-action flow；
9. Innovation flow；
10. Fixed noise；
11. Confidence-adaptive noise。

核心指标除了成功率，还应报告：

$$
\mathbb{E}\left| A_t^+ - \bar A_t^+ \right|,
$$

即 nominal gap；

$$
\mathbb{E} |C_t^*|,
$$

即 innovation energy；

以及：

- 单步生成误差；
- chunk 边界位置跳变；
- chunk 边界速度跳变；
- jerk；
- 历史动作扰动鲁棒性；
- 不同接触阶段的性能。

最有力的结果应该是：

$$
|A^+ - \bar A^+| < |A^+ - A^-_{\text{reparameterized}}|,
$$

以及 innovation 的分布比完整未来动作更集中、更低熵、更容易单步生成。

---

## 一句话概括

$$
\text{历史动作} \rightarrow \text{未来名义轨迹} \rightarrow \text{边界保持的随机修正} \rightarrow \text{真实未来动作}
$$

真正的 source 不再是"过去动作的表示"，而是：

$$
p_0(A^+ \mid A^-) = \mathcal{N}\left( F_{\mathrm{ext}}(A^-), \, \Sigma_{\mathrm{innovation}} \right)
$$

这就是与直接 history-to-future coefficient transport 最本质的区别。
