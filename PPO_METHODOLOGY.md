# Role of Reinforcement Learning - MaskablePPO (report Section 1, Member 4)

## 1. Why a second RL technique, and why PPO
The project requires two RL techniques. Double DQN (Member 3) is a *value-based, off-policy* method; Proximal Policy Optimisation (PPO) belongs to the
*policy-gradient / actor-critic* family and is *on-policy*. Comparing them on the same environment tests whether the recommendation problem is better served by
learning action values or by learning a stochastic policy directly. PPO suits the problem because (i) the action space is discrete and moderate (80 actions),
(ii) it learns a stochastic policy, which is useful when the state estimate is only a belief about the student (a POMDP), (iii) its clipped update is stable without a replay buffer, and
(iv) the sb3-contrib implementation supports exact invalid-action masking.

## 2. Formulation
The environment is an MDP/POMDP with observation $o_t\in[0,1]^{63}$ (estimated mastery, recent accuracy, retention estimate for 20 topics plus last activity, session progress and frustration),
action $a_t\in\{0,\dots,79\}$ with $a=4k+j$ (topic $k$, activity $j$), reward $r_t=\alpha\,\Delta m_t+\beta\,b_t-\lambda\,c_t-\delta\,v_t-\eta\,u_t$ and discount $\gamma=0.95$ over a horizon of 60.
The hidden true mastery is used only to compute rewards and evaluation metrics; the policy receives $o_t$ and the mask only.

## 3. Actor-critic architecture
Two separate multilayer perceptrons (128-128, tanh) read $o_t$: the **actor** outputs logits $z_\theta(o_t)\in\mathbb R^{80}$ defining $\pi_\theta(a\mid o_t)=\mathrm{softmax}(z_\theta)$; the **critic** outputs the state value $V_\phi(o_t)$.
Both are trained with Adam.

## 4. Objective
Let $\rho_t(\theta)=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{old}}(a_t\mid o_t)$ and $\hat A_t$ the advantage estimate. PPO maximises the clipped surrogate
$$L^{CLIP}(\theta)=\mathbb E_t\big[\min(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)\big],\quad \epsilon=0.2,$$
and the total loss minimised is $-L^{CLIP}+c_v\,\mathbb E_t[(V_\phi(o_t)-\hat R_t)^2]-c_e\,\mathbb E_t[\mathcal H(\pi_\theta(\cdot\mid o_t))]$ with $c_v=0.5$, $c_e=0.01$.
**Generalised advantage estimation:** $\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$, $\delta_t=r_t+\gamma V(o_{t+1})-V(o_t)$, $\lambda=0.95$; episodes cut by the horizon are bootstrapped.
Each update uses a rollout of 1024 steps, 10 epochs and minibatches of 128.

## 5. Invalid-action masking
The environment forbids topics whose prerequisites have estimated mastery below 0.6. MaskablePPO replaces the logits of invalid actions by a large negative number before the softmax,
$\tilde z_i=z_i$ if the action is valid and $-\infty$ (numerically $-10^8$) otherwise, so $\pi_\theta(a\mid o)=0$ for invalid $a$ both when sampling during training and when evaluating, and the entropy and
the log-probabilities used in the ratio $\rho_t$ are computed over valid actions only. The mask comes from `MainLearningEnv.action_masks()` (80 booleans; every one of the four activities of a locked topic is masked).
Because masked agents cannot choose an invalid action, their prerequisite-violation rate is exactly 0 by construction; the ablation measures what is lost without it.

## 6. Differences from Double DQN
| | Double DQN (Member 3) | MaskablePPO (Member 4) |
|---|---|---|
| Learns | $Q(o,a)$ (decomposed into 3 reward heads) | $\pi_\theta$ and $V_\phi$ |
| Data | off-policy replay buffer (300k), 3-step returns, soft target | on-policy rollouts, discarded after each update |
| Exploration | $\epsilon$-greedy, scheduled | policy entropy (sampling) |
| Masking | masked arg-max, invalid actions excluded from targets | masked softmax, probability exactly 0 |
| Warm start | 300 rule-based demonstration episodes | none (trained from scratch) |
| Cost here | ~99 env-steps/s (200k steps = ~35 min) | ~770 env-steps/s (200k = ~4.5 min) on one CPU |

## 7. Why it is appropriate for learning-path recommendation
A stochastic policy naturally varies practice (topic/difficulty) when several actions have similar value, and the clipped update limits destructive policy changes in a noisy simulated-student setting.
Empirically (see COMPARISON_REPORT.md) the deterministic version was not better than DQN, whereas the sampled policy was at least on par; PPO's main advantage observed here is
training speed per wall-clock time and the straightforward masking, not a demonstrated reward advantage.
