---
layout: article
title: Diffusion 与 Flow Matching 数学统一理解：三种加噪写法、CFM 等价性与欧拉采样
tags: Diffusion FlowMatching
---

读扩散模型（Diffusion）和流匹配（Flow Matching）论文，最容易劝退的往往不是数学本身，而是各家符号打架：有的把 $t=0$ 设为数据，有的把 $t=1$ 设为数据；有的直接写条件分布，有的写随机插值，有的写前向 SDE；网络预测的目标更是五花八门——噪声 $\epsilon$、原图 $x_0$、分数 $\nabla_x \log p_t$、速度 $u_t$ 各说各话。

实际上，在高斯框架下，这些写法描述的是同一套骨架。这篇笔记以 MIT 6.S184（*An Introduction to Flow Matching and Diffusion Models*）讲义为主线，把生成模型最核心的三个环节串成一条线：
1. **前向加噪**：高斯概率路径、随机插值、前向 SDE 三种写法如何统一，又在什么地方分叉；
2. **训练目标**：把整团噪声推向数据分布的“全局速度场”根本算不出来，为什么只拿单张原图造出的“单点速度”（CFM）去训，效果却一模一样；
3. **推理采样**：学完速度场之后，欧拉法如何把噪声一步步推回数据分布。

<!--more-->

> 交互式图解：[打开 Diffusion & Flow Matching 大白话交互讲解页](/demos/diffusion-flow-matching/)（可动手对比三种加噪走法与 5 套论文进度换算、拖动猫狗向量场验证单图训练误差拆解、体验 ODE/SDE 粒子生成与 Reflow 路线拉直）。

## 1. 加噪的三种写法：高斯情形下其实都是同一回事

一句话结论：三种写法描述的是同一个对象——**给定数据点 $z$，时刻 $t$ 的带噪样本 $x_t$ 服从什么分布**。在高斯情形下，答案都是

$$
x_t = \alpha_t z + \beta_t \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

区别只在于从哪个层级写出来：直接写分布、写一个采样函数，还是写一个生成它的随机过程。

### 1.1 三种表达与层级关系

1. **概率路径（Flow Matching / Rectified Flow）**：直接写出每个时刻的条件分布

   $$
   p_t(x \mid z) = \mathcal{N}(\alpha_t z,\ \beta_t^2 I)
   $$

   它给出的是**分布**。MIT 6.S184 课程约定 $\alpha_0=0,\ \beta_0=1$ 为纯噪声，$\alpha_1=1,\ \beta_1=0$ 为数据。

2. **插值函数（Stochastic Interpolants）**：写一个混合噪声与数据的函数 $x_t = I_t(\epsilon, z)$，其中 $\epsilon \sim \mathcal{N}(0, I)$。它给出的是**采样方法**；取高斯插值 $I_t = \alpha_t z + \beta_t \epsilon$ 时，采出来的样本分布正好就是上面的 $p_t(x \mid z)$。

3. **前向扩散过程（DDPM / Score SDE）**：写一个从数据出发、不断注入噪声的 SDE（扩散时间习惯把数据放在 $t=0$）：

   $$
   \mathrm{d}X_t = a_t(X_t)\,\mathrm{d}t + g_t\,\mathrm{d}W_t, \qquad X_0 = z
   $$

   人话翻译：每走一小步 $\mathrm{d}t$，样本先按漂移项 $a_t$ 缩/移一点，再叠加一点独立的高斯随机抖动 $g_t\,\mathrm{d}W_t$。它给出的是**生成过程**，要解出 SDE 才知道时刻 $t$ 的分布。

   当漂移项是线性的（$a_t(x) = f(t)\,x$）时，每一步都是“线性缩放 + 加高斯噪声”，合起来 $x_t$ 严格仍是高斯分布，等价于 $\alpha_t = m(t),\ \beta_t = \sqrt{v(t)}$ 的概率路径（闭式积分见文末注）。两个最常见的特例：
   - **VP SDE（Variance Preserving，保方差）**：边把数据往 0 缩、边补噪声，让总方差始终控在 1 附近。方程为 $$\mathrm{d}X = -\tfrac{1}{2}b(t)X\,\mathrm{d}t + \sqrt{b(t)}\,\mathrm{d}W$$（Song et al. 原文记为 $\beta(t)$，本文改记为 $b(t)$ 以免与噪声系数 $\beta_t$ 混淆），解得 $$\alpha_t = e^{-\frac{1}{2}\int_0^t b(s)\,\mathrm{d}s}$$，$$\beta_t = \sqrt{1 - \alpha_t^2}$$。离散化后就是熟悉的 DDPM：$$x_n = \sqrt{\bar\alpha_n}\,x_0 + \sqrt{1 - \bar\alpha_n}\,\epsilon$$。
   - **VE SDE（Variance Exploding，方差爆炸）**：数据系数不动，噪声越叠越大。方程为 $$\mathrm{d}X = \sqrt{\mathrm{d}\sigma^2/\mathrm{d}t}\,\mathrm{d}W$$，解得 $\alpha_t = 1$，$\beta_t = \sigma(t)$（取 $\sigma(0) \approx 0$）。

   > *注：线性 SDE 的闭式解为均值系数 $$m(t) = \exp\left(\int_0^t f(s)\,\mathrm{d}s\right)$$、方差 $$v(t) = m(t)^2 \int_0^t \frac{g_s^2}{m(s)^2}\,\mathrm{d}s$$，只需记住“线性漂移 ⇒ 必然闭式高斯”即可。*

三者构成一个单向层级：**随机过程 $\Longrightarrow$ 采样函数 $\Longrightarrow$ 分布**。解 SDE 能得到采样函数，统计采样结果能得到分布；反过来则不唯一——同一个边缘分布可以由许多不同的过程产生。

### 1.2 训练只看单时刻边缘分布，差异藏在跨时刻联合分布里

这一点非常关键。无论是流匹配还是分数匹配，训练损失都长成 $$\mathbb{E}_{t,\,z,\,x \sim p_t(\cdot \mid z)}[\cdots]$$ 的形式：每次随机抽一个单独的时刻 $t$，只用到 $p_t(x \mid z)$。因此，**只要三种写法在每个时刻给出相同的 $(\alpha_t, \beta_t)$（并在相同的预测目标与损失权重下），训练看到的单时刻分布就完全一致**。

它们的真正差异在**跨时刻的联合分布**：
- **插值**：同一对 $(z, \epsilon)$ 在所有时刻共用同一个 $\epsilon$，每条样本轨迹都是从 $\epsilon$ 到 $z$ 的确定曲线（在 **CondOT** 即条件最优传输线性插值 $x_t = t z + (1-t)\epsilon$ 下，就是笔直的线段）。
- **前向 SDE**：每一步都注入新的独立高斯噪声，轨迹像布朗运动一样曲折。
- **概率路径**：只规定每个时刻的边缘分布，根本不管不同时刻之间怎么连线。

```text
前向 SDE（每步新噪声）:  z ~~~/\~/\~~~► ε   (曲折随机游走)
插值 / CondOT（共用 ε）: z ───────────► ε   (确定曲线 / 直线)
概率路径（只管分布切片）: z   |   |   |  ε   (只规定各截面 p_t，不管连线)
```

有意思的是，这些前向轨迹的差异不仅训练时看不到，**也不绑定死你的采样方式**。模型学完每个时刻的边缘分布信息后，推理时既可以走确定性路线（ODE 采样），也可以边走边注入随机噪声（SDE 采样，机理见第 3.2 节）。时间反转 SDE 只是众多合法采样器中的一种。

### 1.3 通用坐标 SNR 与四种预测目标的线性互换

任何高斯加噪方案都由 $(\alpha_t, \beta_t)$ 决定，真正刻画“噪声有多大”的并不是时间标签 $t$，而是**信噪比**：

$$
\mathrm{SNR}(t) = \frac{\alpha_t^2}{\beta_t^2}, \qquad \lambda(t) = \log\frac{\alpha_t^2}{\beta_t^2}
$$

把 $x_t$ 两边除以 $\alpha_t$，得到 $x_t / \alpha_t = z + (\beta_t / \alpha_t)\,\epsilon$。这意味着任何高斯方案缩放之后都可以化成 VE 形式，噪声标准差 $\sigma = \beta / \alpha = 1 / \sqrt{\mathrm{SNR}}$（Karras et al. 的 EDM 框架直接用这个 $\sigma$ 当时间坐标）。要在两篇论文的调度之间换算，只需两步：**先找 SNR 相同的时刻，再按 $\alpha$ 的比值缩放输入**。下表保留各论文习惯符号，$z$ 与 $x_0$ 均表示真实数据：

| 方案 | $x_t$ 写法 | 数据系数 $\alpha$ | 噪声系数 $\beta$ | 数据所在端 |
| :--- | :--- | :--- | :--- | :--- |
| MIT 6.S184（CondOT）/ Rectified Flow（原论文） | $t\,z + (1-t)\,\epsilon$ | $t$ | $1-t$ | $t=1$ |
| SD3（Rectified Flow 反向约定） | $(1-t)\,x_0 + t\,\epsilon$ | $1-t$ | $t$ | $t=0$ |
| DDPM（离散） | $\sqrt{\bar\alpha_n}\,x_0 + \sqrt{1-\bar\alpha_n}\,\epsilon$ | $\sqrt{\bar\alpha_n}$ | $\sqrt{1-\bar\alpha_n}$ | $n=0$ |
| VP SDE | $$e^{-\frac{1}{2}\int b}\,x_0 + \beta\,\epsilon$$ | $$e^{-\frac{1}{2}\int b}$$ | $\sqrt{1-\alpha^2}$ | $t=0$ |
| VE SDE / EDM | $x_0 + \sigma\,\epsilon$ | $1$ | $\sigma$ | $\sigma=0$ |

同理，给定 $x_t$ 和 $(\alpha_t, \beta_t)$，由 $x_t = \alpha_t z + \beta_t \epsilon$ 可知，$z$ 与 $\epsilon$ 之间只差一个线性关系，因此四种主流预测目标可以精确互换（对条件版本是恒等式，对学到的边缘版本取条件期望后线性关系同样成立）：
- 预测噪声 $\epsilon$（DDPM）；
- 预测数据 $z$（$x_0$-prediction）；
- **条件分数**（对数概率密度对 $x$ 的梯度，直觉上是“指向概率更高处”的箭头；对高斯分布，中心 $\alpha_t z$ 概率最高，箭头正好反指向噪声方向）：$$\nabla_x \log p_t(x \mid z) = -\frac{x - \alpha_t z}{\beta_t^2} = -\frac{\epsilon}{\beta_t}$$；
- **条件速度**（Flow Matching，把 $x_t = \alpha_t z + \beta_t \epsilon$ 直接对时间 $t$ 求导，其中 $$\dot{\alpha}_t = \mathrm{d}\alpha_t/\mathrm{d}t$$）：$$u_t(x \mid z) = \dot{\alpha}_t z + \dot{\beta}_t \epsilon = \dot{\alpha}_t z + \frac{\dot{\beta}_t}{\beta_t}(x - \alpha_t z)$$（CondOT 直线路径下就是极简的 $z - \epsilon$）。

因为对原图 $z$ 取条件期望是**线性运算**，这套线性互换关系从条件版本无缝继承到了边缘版本——在高斯路径下，边缘速度场与边缘分数总能线性互换：

$$
u_t(x) = c_t \nabla_x \log p_t(x) + d_t x
$$

（$\alpha_t > 0$ 时闭式系数为 $$d_t = \frac{\dot{\alpha}_t}{\alpha_t},\ c_t = \frac{\dot{\alpha}_t}{\alpha_t}\beta_t^2 - \dot{\beta}_t\beta_t$$；读论文时只需记住**会算速度就能直接换算出分数**即可）。

### 1.4 什么情况下三者不再等价

“三者等价”严格建立在**高斯概率路径**这一前提之上。一旦离开这个前提，边界就会出现：
- **前向 SDE 漂移是非线性的**：$x_t$ 不再服从高斯分布，没有闭式的 $p_t(x \mid z)$，无法直接写成高斯概率路径。
- **初始分布不是高斯**：Flow Matching 和随机插值可以把任意 $$p_{\mathrm{init}}$$ 接到任意 $$p_{\mathrm{data}}$$（比如从低分辨率图像直接流向高分辨率图像），此时已不再是“加高斯噪声”，很难用前向 SDE 表达。
- **一般随机插值**：写成 $x_t = \alpha_t x_0 + \beta_t x_1 + \gamma_t \xi$，两端都可以是任意分布，比高斯概率路径更广义。

---

## 2. 训练目标：为什么 FM 损失与 CFM 损失只差一个常数

从本节开始，全文统一采用 MIT 6.S184 的时间约定：**$t=0$ 为纯噪声，$t=1$ 为数据**。定好了前向路径，接下来要训练神经网络 $u_t^\theta(x)$ 学会把噪声推回数据。

先用画面区分“条件速度”和“边缘速度”：给定一张具体原图 $z$（比如一只猫），带噪点 $x$ 该往哪走一目了然——直奔这只猫去，这就是**条件向量场** $$u_t^{\mathrm{target}}(x \mid z)$$。但推理时模型看不到原图，同一个模糊位置 $x$ 上，可能既有“猫加噪走过来”的轨迹，也有“狗加噪走过来”的轨迹在此交汇：

```text
     z1 (猫)
       ▲
      /  ← 条件速度 u(x | z1)
     x  ───▶ 边缘速度 u(x) = 所有经过 x 的条件速度按后验概率加权平均
      \  ← 条件速度 u(x | z2)
       ▼
     z2 (狗)
```

推理真正需要的是这个“合速度”——**边缘向量场** $$u_t^{\mathrm{target}}(x)$$。这里立刻会撞上一堵墙。

对比两个损失函数——两者采样方式完全相同（$$t \sim \mathrm{Unif}[0,1],\ z \sim p_{\mathrm{data}},\ x \sim p_t(\cdot \mid z)$$），只有回归目标不同：

$$
\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}\big\lVert u_t^\theta(x) - u_t^{\mathrm{target}}(x)\big\rVert^2, \qquad
\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}\big\lVert u_t^\theta(x) - u_t^{\mathrm{target}}(x \mid z)\big\rVert^2
$$

- **FM（Flow Matching）**的目标是边缘向量场 $$u_t^{\mathrm{target}}(x)$$，它依赖后验分布 $$p_t(z \mid x) = \frac{p_t(x \mid z)p_{\mathrm{data}}(z)}{p_t(x)}$$。由于 $$p_{\mathrm{data}}$$ 和 $p_t(x)$ 都未知，**FM 损失根本算不出来**。
- **CFM（Conditional Flow Matching）**的目标是条件向量场 $$u_t^{\mathrm{target}}(x \mid z)$$。因为 $x$ 是我们自己拿 $z$ 和 $\epsilon$ 造出来的，目标有极简解析式（CondOT 直线调度下就是 $z - \epsilon$），**算起来毫不费力**。

为什么拿算得出来的 $$\mathcal{L}_{\mathrm{CFM}}$$ 去训，最终学出来的竟然和 $$\mathcal{L}_{\mathrm{FM}}$$ 一模一样？关键桥梁只有一条：**边缘向量场恰好是条件向量场的后验平均**：

$$
u_t^{\mathrm{target}}(x) = \int u_t^{\mathrm{target}}(x \mid z)\,p_t(z \mid x)\,\mathrm{d}z = \mathbb{E}\big[u_t^{\mathrm{target}}(x \mid z) \mid x\big]
$$

### 2.1 最直观的证明：拆平方（方差分解）

固定 $(x, t)$，简记 $$Y = u_t^{\mathrm{target}}(x \mid z)$$，$$\bar{Y} = u_t^{\mathrm{target}}(x) = \mathbb{E}[Y \mid x]$$，$u = u_t^\theta(x)$。把 CFM 的平方误差以 $\bar{Y}$ 为中转拆开：

$$
\|u - Y\|^2 = \underbrace{\|u - \bar{Y}\|^2}_{\text{①}} - 2\underbrace{(u - \bar{Y})^\top (Y - \bar{Y})}_{\text{②}} + \underbrace{\|Y - \bar{Y}\|^2}_{\text{③}}
$$

在固定 $(x, t)$ 下对后验 $z \mid x$ 取期望：
- **① 不含 $z$**，保持不变，正好就是 FM 的被积式；
- **② 期望为 0**：因为 $u - \bar{Y}$ 只依赖 $(x, t)$ 不依赖 $z$，可以直接提出期望外，剩下的 $$\mathbb{E}[Y - \bar{Y} \mid x] = \bar{Y} - \bar{Y} = 0$$；
- **③ 是后验总方差**（此处对向量随机变量 $Y \in \mathbb{R}^d$ 记 $$\operatorname{Var}(Y \mid x) \triangleq \mathbb{E}[\lVert Y - \bar{Y}\rVert^2 \mid x] = \operatorname{tr}(\operatorname{Cov}(Y \mid x))$$），完全与网络参数 $\theta$ 无关。

再对外层的 $(t, x)$ 取期望，立即得到核心结论：

$$
\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathcal{L}_{\mathrm{FM}}(\theta) + \mathbb{E}\big[\operatorname{Var}(Y \mid x)\big]
$$

这意味着三件事：
1. **梯度完全相同**：$$\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta) = \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)$$；
2. **最优解完全相同**：模型容量足够时，极小化 $$\mathcal{L}_{\mathrm{CFM}}$$ 得到的就是真正的边缘向量场 $$u_t^{\theta^*} = u_t^{\mathrm{target}}$$；
3. **CFM 损失永远降不到 0**：即便网络已经学到完美解，训练 loss 也会停在不可约的后验方差 $$\mathbb{E}[\operatorname{Var}(Y \mid x)]$$ 附近——因为同一个带噪位置 $x$ 可能由许多不同的原图 $z$ 加上不同噪声走到，条件目标 $Y$ 本身存在固有分散度。

打个生活化的类比：用年龄预测身高，拿每个人的真实身高做回归（CFM），和拿同龄人的平均身高做回归（FM），两者损失只差一个“同龄人身高的方差”，最优预测结果一模一样。

注意这个结论成立有两个缺一不可的前提：**第一，网络输入只有 $(x, t)$，看不到 $z$**（否则 $u$ 依赖 $z$，交叉项 ② 提不出期望）；**第二，边缘目标确实等于条件目标的后验平均**。

> **另一种等价证明（展开交叉项，选读，跳过不影响下文）**：MIT 6.S184 课堂上采用的是直接展开 $$\lVert a-b\rVert^2 = \lVert a\rVert^2 - 2a^\top b + \lVert b\rVert^2$$。两个损失的首项 $$\lVert u_t^\theta(x)\rVert^2$$ 相同，末项与 $\theta$ 无关；把边缘向量场公式代入 FM 交叉项后，后验分母 $p_t(x)$ 与外层积分密度 $p_t(x)$ 恰好约掉：
>
> $$
> \mathbb{E}_{t,\,x \sim p_t}\big[u_t^\theta(x)^\top u_t^{\mathrm{target}}(x)\big] = \int_0^1\!\!\iint u_t^\theta(x)^\top u_t^{\mathrm{target}}(x \mid z)\,p_t(x \mid z)\,p_{\mathrm{data}}(z)\,\mathrm{d}z\,\mathrm{d}x\,\mathrm{d}t = \mathbb{E}_{t,z,x}\big[u_t^\theta(x)^\top u_t^{\mathrm{target}}(x \mid z)\big]
> $$
>
> 同样得到 $$\mathcal{L}_{\mathrm{FM}} = \mathcal{L}_{\mathrm{CFM}} + C_1 - C_2$$，其中 $$C_1 = \mathbb{E}\lVert u_t^{\mathrm{target}}(x)\rVert^2$$，$$C_2 = \mathbb{E}\lVert u_t^{\mathrm{target}}(x \mid z)\rVert^2$$。

---

## 3. 采样推理：欧拉法如何把速度场走回数据分布

训练好速度场 $u_t^\theta(x)$ 之后，推理阶段要拿到最终样本 $X_1$。为什么不能让网络一步吐出 $X_1$？因为直接参数化“噪声 → 复杂数据分布”的单步映射很难训，而学习每个位置、每个时刻的局部速度要容易得多。代价是：**网络只告诉你每一处该往哪走，不直接把你送到终点**，你得从起点 $X_0 \sim \mathcal{N}(0, I)$ 出发，把 ODE 积过去：

$$
\frac{\mathrm{d}}{\mathrm{d}t}X_t = u_t^\theta(X_t) \quad\Longrightarrow\quad X_1 = X_0 + \int_0^1 u_t^\theta(X_t)\,\mathrm{d}t
$$

积分里的 $X_t$ 本身未知（速度取决于位置，位置又取决于之前的速度），而且 $u_t^\theta$ 是神经网络，写不出解析解，只能用数值方法一步步往前推。

### 3.1 欧拉法与一个手算算例

最基础的数值求解器就是**欧拉法（Euler Method）**，核心思想就是小学物理的“位移 = 速度 × 时间”：假设在很短的时间步长 $h = 1/n$ 内速度不变，反复执行

```python
h = 1.0 / n
t = 0.0
x = x0  # 采样自标准高斯噪声 N(0, I)
for _ in range(n):
    x = x + h * u(x, t)
    t = t + h
```

用一个简单的解析例子感受步长误差：设 $u_t(x) = -x$，$x_0 = 1$，真实解析解在 $t=1$ 处为 $X_1 = e^{-1} \approx 0.368$。不同步数下欧拉法的结果：

| 步数 $n$ | 步长 $h$ | 欧拉法终点 | 误差来源 |
| ---: | ---: | ---: | :--- |
| 4 | 0.25 | `0.316` | 实际边走边减速，一直用起点速度导致走过头 |
| 10 | 0.10 | `0.349` | 步长缩小，截断误差明显收敛 |
| 100 | 0.01 | `0.366` | 已非常接近真实值 `0.368` |

欧拉法本身是盲目的，它不知道怎么把噪声变成图片——方向知识全部存在参数 $\theta$ 里。把上面代码里的 $u(x, t)$ 换成训练好的网络 $u_t^\theta(x)$，**循环代码一行不用改**，就是流模型的完整推理过程。

### 3.2 流模型（ODE）与扩散模型（SDE）的多步采样

平时在 Stable Diffusion 或 Flux 里调的 “20 steps / 50 steps”，本质上就是上面这段循环跑 20 次或 50 次：**对同一个隐变量 $x$ 串行原地推进**，每步调用一次网络（业界把总网络前向次数记为 **NFE**，Number of Function Evaluations）。要一次生成 4 张图，就从 4 个独立噪声起点打包成 batch 并行跑完整个循环。

流模型（ODE）与扩散模型（SDE）在采样循环上的差别只在一步更新：SDE 每一步除了往前走，还会额外注入一脚独立随机噪声 $$g_t\sqrt{h}\,\epsilon$$（每步独立重采样 $$\epsilon \sim \mathcal{N}(0, I)$$）。直观上，**硬塞噪声会把粒子云“抖散”，所以必须在漂移项中多补一项分数修正 $$+\frac{g_t^2}{2}s_t^\theta(X_t)$$**（其中 $$s_t^\theta(x) \approx \nabla_x \log p_t(x)$$，在高斯路径下可由 $u_t^\theta$ 按 1.3 节线性换算），把抖散的粒子往高概率区域“拉回”一点，正好抵消扩散、保证每时刻边缘分布 $p_t$ 不变：

| 类型 | 每一步更新公式 | 数值求解器 |
| :--- | :--- | :--- |
| 流模型（ODE） | $$X_{t+h} = X_t + h\,u_t^\theta(X_t)$$ | 欧拉法（或 Heun、RK 等高阶求解器） |
| 扩散模型（SDE） | $$X_{t+h} = X_t + h\Big(u_t^\theta(X_t) + \frac{g_t^2}{2}s_t^\theta(X_t)\Big) + g_t\sqrt{h}\,\epsilon$$ | 欧拉–丸山法（Euler–Maruyama） |

需要注意一个初学者最容易搞混的点：**训练时不跑这个多步循环**。训练靠第 2 节的 CFM 损失，随机抽 $(t, z, \epsilon)$ 直接单步监督网络在该点的正确速度（这就是所谓的 **simulation-free**——训练时无需像早期 Neural ODE 那样真跑完多步积分仿真再反传梯度）；只有推理采样时才跑多步循环。

这也解释了为什么近年的 Flow Matching / Rectified Flow 偏爱 **CondOT 直线路径** $x_t = t z + (1-t)\epsilon$：欧拉法的误差来自“轨迹弯曲、速度一直在变”。相比曲率较大的 VP-SDE，直线插值得到的边缘轨迹弯曲度小得多，步长 $h$ 拉大也不容易走偏，因此能用更少的步数（低 NFE）采出高质量样本。

> *细节补充：条件路径是直线并不等价于边缘轨迹完全笔直——不同 $(z, \epsilon)$ 轨迹相交处的合速度仍会拐弯；Rectified Flow 进一步提出 **Reflow**，拿模型自己生成的噪声-样本对重新配对训练，把边缘轨迹迭代拉直。*

> 关联阅读：关于 DiT 在视频生成推理阶段如何围绕多步采样做系统级加速（Cache、蒸馏与并行），可延伸阅读 [视频 DiT 推理加速全景]({% post_url 2026/11/2026-11-10-video-dit-acceleration %})。

---

## 4. 全文收束与读论文 5 步对齐清单

**一句话串讲全篇**：用 $(\alpha_t, \beta_t)$ 统一看清**前向加噪**；靠方差分解让**训练**降维成单步可算的 CFM（simulation-free）；推理时再用欧拉法沿着学到的速度场**多步积分**回数据分布（轨迹越直，所需 NFE 越少）。

以后再翻到任何一篇新的 Diffusion / Flow Matching 论文，不用被陌生符号绕晕，直接按这 5 步快速对齐：

1. **先看时间方向**：数据在 $t=0$ 还是 $t=1$？
2. **统一成 $(\alpha_t, \beta_t)$**：不管原文写分布、插值还是 SDE，先换算成 $x_t = \alpha_t z + \beta_t \epsilon$。
3. **核对字母归属**：看清 $\alpha_t$ 和 $\beta_t$ 分别乘的是数据还是噪声（不少讲义和论文会互换这两个字母）。
4. **确认预测目标**：网络输出的是 $\epsilon$、$z$、分数还是速度？按线性关系心里对齐。
5. **横向对比看 SNR**：比较两套加噪调度时，永远对齐 $\mathrm{SNR}(t) = \alpha_t^2/\beta_t^2$，不要直接拿时间刻度 $t$ 硬比。

---

## 参考

- Peter Holderrieth, Ezra Erives. *An Introduction to Flow Matching and Diffusion Models* (MIT 6.S184 Lecture Notes). [diffusion.csail.mit.edu](https://diffusion.csail.mit.edu/) / [arXiv:2506.02070](https://arxiv.org/abs/2506.02070).
- Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le. *Flow Matching for Generative Modeling*. ICLR 2023, [arXiv:2210.02747](https://arxiv.org/abs/2210.02747).
- Michael S. Albergo, Nicholas M. Boffi, Eric Vanden-Eijnden. *Stochastic Interpolants: A Unifying Framework for Flows and Diffusions*. [arXiv:2303.08797](https://arxiv.org/abs/2303.08797).
- Jonathan Ho, Ajay Jain, Pieter Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239).
- Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, Ben Poole. *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR 2021, [arXiv:2011.13456](https://arxiv.org/abs/2011.13456).
- Xingchao Liu, Chengyue Gong, Qiang Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR 2023, [arXiv:2209.03003](https://arxiv.org/abs/2209.03003).
- Tero Karras, Miika Aittala, Timo Aila, Samuli Laine. *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM). NeurIPS 2022, [arXiv:2206.00364](https://arxiv.org/abs/2206.00364).
- Patrick Esser et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (SD3). ICML 2024, [arXiv:2403.03206](https://arxiv.org/abs/2403.03206).
